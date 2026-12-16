"""Tests for the fixed per-forward-pass cost (ServingProfile.forward_setup_ms)."""

import json
import os
import tempfile
import unittest
from dataclasses import replace

from src.costmodel import CostModel
from src.hardware import load_profile, profile_to_dict, refit_profile
from src.metadata_collector import Tier
from src.policies import PolicySpec
from src.trace import Request
from tests.helpers import EVICT_ALL, make_trace, run, toy_config, toy_profile


class EvictSome:
    """Evicts the listed blocks once they are unpinned."""

    def __init__(self, ctx, ids):
        self.ctx, self.ids, self.name = ctx, ids, "evict-some"

    def relieve(self):
        return [self.ctx.placement.apply(b.block_id, "EVICT") for b in list(self.ctx.collector.blocks_in_tier(Tier.GPU))
                if b.block_id in self.ids]


def second_turn_ttft(spec, setup_ms):
    # Turn 1 builds 5 blocks (4 initial + 1 new); turn 2 reads them back and adds 1 block.
    trace = make_trace([Request(0, 0.0, 0, 1, 1), Request(1, 1.0, 0, 1, 1)], [4], duration_s=2.0)
    cfg = toy_config(profile=replace(toy_profile(), forward_setup_ms=setup_ms))
    _, result = run(trace, spec, cfg)
    return result.metrics.ttft_ms[1]


class TestSimulator(unittest.TestCase):
    def test_default_is_the_token_proportional_model(self):
        # 5 recomputes x 10 ms + new block 10 ms.
        self.assertAlmostEqual(second_turn_ttft(EVICT_ALL, 0.0), 60.0)

    def test_one_setup_per_recompute_run_plus_one_for_the_new_tokens(self):
        self.assertAlmostEqual(second_turn_ttft(EVICT_ALL, 5.0), 60.0 + 5.0 + 5.0)
        # Blocks 0,1 and 3 evicted: two runs of recomputes.
        some = PolicySpec("some", lambda ctx: EvictSome(ctx, {"b0000000", "b0000001", "b0000003"}))
        self.assertAlmostEqual(second_turn_ttft(some, 5.0), 30.0 + 10.0 + 2 * 5.0 + 5.0)

    def test_cost_model_prices_a_recompute_as_a_lone_pass(self):
        cm = CostModel(replace(toy_profile(), forward_setup_ms=5.0), 16)
        self.assertAlmostEqual(cm.recompute_ms_per_mb * cm.block_mb, 15.0)


class TestRefit(unittest.TestCase):
    def test_recovers_setup_and_rate_from_the_measurements(self):
        data = profile_to_dict(toy_profile())
        data["prefill_tokens_per_s"] = 16 / 30.0 * 1000  # old style: one-block rate
        data["measurements"] = {"model": {"block_recompute_ms": 30.0, "block_recompute_tokens_per_s": 16 / 30.0 * 1000,
                                          "long_prefill_tokens_per_s": 8000.0}}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.json")
            with open(path, "w") as fh:
                json.dump(data, fh)
            refit_profile(path)
            p = load_profile(path)
        self.assertAlmostEqual(p.prefill_tokens_per_s, 8000.0)
        self.assertAlmostEqual(p.forward_setup_ms, 30.0 - 2.0)
        self.assertAlmostEqual(p.forward_setup_ms + p.prefill_ms(16), 30.0)


if __name__ == "__main__":
    unittest.main()
