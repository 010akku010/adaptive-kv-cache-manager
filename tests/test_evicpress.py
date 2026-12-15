"""Tests for the EVICPRESS-style baseline."""

import unittest

from src.clock import ManualClock
from src.controller import ControllerConfig
from src.evicpress import EvicPressStylePolicy, evicpress_spec
from src.memory_tracker import MemoryTracker
from src.metadata_collector import MetadataCollector, Tier
from src.placement import TierPlacementManager
from src.policies import PolicyContext
from src.trace import WorkloadConfig, generate_trace
from tests.helpers import run, toy_config, toy_profile

# Toy profile (tests/helpers): 1 MB per 16-token block, recompute 10 ms, transfer 1 ms/MB,
# decompress 0.5 ms/MB, compression saves half.


def make(gpu_mb=10.0, cpu_mb=100.0, alpha=1.0, int8_quality=0.9):
    clock = ManualClock(0.0)
    collector = MetadataCollector(clock=clock)
    tracker = MemoryTracker(gpu_mb, cpu_mb)
    ctx = PolicyContext(collector, tracker, TierPlacementManager(collector, tracker), clock,
                        block_mb=1.0, requests_seen=lambda: 0, profile=toy_profile(), block_tokens=16)
    policy = EvicPressStylePolicy(ctx, alpha=alpha, int8_quality=int8_quality,
                                  controller_config=ControllerConfig(high_watermark=0.85, low_watermark=0.70))
    return policy, collector, tracker


def add_context(collector, tracker, cid, n_blocks, accesses):
    blocks = []
    for i in range(n_blocks):
        b = collector.register_block(f"c{cid}b{i}", size_mb=1.0, location=Tier.EVICTED, compression_benefit_mb=0.5)
        b.context_id = cid
        b.access_count = accesses
        b.migration_cost_ms = 1.0
        tracker.move_block(b, Tier.GPU)
        blocks.append(b)
    return blocks


class TestUtility(unittest.TestCase):
    def test_matches_the_paper_formula(self):
        policy, collector, tracker = make(alpha=1.0, int8_quality=0.9)
        a, b = add_context(collector, tracker, 0, 2, accesses=3)
        # Both uncompressed on GPU: quality 1, no delay -> (1 - 0) x 3.
        self.assertAlmostEqual(policy.utility([(Tier.GPU, False, a), (Tier.GPU, False, b)], 3), 3.0)
        # One block int8 on GPU: quality 1 - 0.1 x 1/2, delay 0.5 ms.
        self.assertAlmostEqual(policy.utility([(Tier.GPU, True, a), (Tier.GPU, False, b)], 3),
                               (0.95 - 0.0005) * 3)
        # Both on the host: 2 x 1 ms swap-in. Both evicted: 2 x 10 ms recompute, exact quality.
        self.assertAlmostEqual(policy.utility([(Tier.CPU, False, a), (Tier.CPU, False, b)], 3), (1 - 0.002) * 3)
        self.assertAlmostEqual(policy.utility([(Tier.EVICTED, False, a), (Tier.EVICTED, False, b)], 3),
                               (1 - 0.020) * 3)


class TestGreedy(unittest.TestCase):
    def test_nothing_happens_below_the_watermark(self):
        policy, collector, tracker = make()
        add_context(collector, tracker, 0, 8, accesses=1)  # 0.8 < 0.85
        self.assertEqual(policy.relieve(), [])

    def test_the_least_used_context_moves_first_and_as_a_whole(self):
        policy, collector, tracker = make(int8_quality=0.9)
        hot = add_context(collector, tracker, 0, 5, accesses=10)
        cold = add_context(collector, tracker, 1, 4, accesses=1)
        results = policy.relieve()
        self.assertLessEqual(tracker.gpu_pressure(), 0.70 + 1e-9)
        self.assertTrue(all(b.location == Tier.GPU and not b.compressed for b in hot))
        # Host is roomy and int8 costs 0.1 quality: offloading (drop 0.004) beats compressing (0.05+).
        self.assertTrue(all(b.location == Tier.CPU for b in cold))
        self.assertEqual({r.executed_action for r in results}, {"MIGRATE"})

    def test_compresses_when_quality_is_cheap_and_the_host_is_full(self):
        policy, collector, tracker = make(cpu_mb=1.0, int8_quality=1.0)
        add_context(collector, tracker, 0, 9, accesses=2)
        results = policy.relieve()
        self.assertEqual({r.executed_action for r in results}, {"COMPRESS"})
        self.assertLessEqual(tracker.gpu_pressure(), 0.70 + 1e-9)

    def test_pinned_blocks_are_never_touched(self):
        policy, collector, tracker = make()
        blocks = add_context(collector, tracker, 0, 9, accesses=1)
        for b in blocks:
            b.pin_count = 1
        self.assertEqual(policy.relieve(), [])

    def test_rejects_bad_parameters(self):
        policy, *_ = make()
        with self.assertRaises(ValueError):
            EvicPressStylePolicy(policy.ctx, alpha=-1.0)
        with self.assertRaises(ValueError):
            EvicPressStylePolicy(policy.ctx, int8_quality=1.5)


class TestInTheSimulator(unittest.TestCase):
    def test_keeps_invariants_and_names(self):
        trace = generate_trace(WorkloadConfig(
            name="z", duration_s=60.0, arrival_rate=5.0, num_contexts=30,
            mean_context_blocks=8.0, max_context_blocks=32, seed=5,
        ))
        sim, result = run(trace, evicpress_spec(), toy_config(gpu_pool_mb=40.0, cpu_pool_mb=20.0))
        self.assertEqual(sim.check_invariants(), [])
        self.assertGreater(result.summary["requests"], 0)
        self.assertEqual(evicpress_spec(alpha=0.05).name, "EVICPRESS-style a=0.05")

    def test_blocks_carry_their_conversation(self):
        trace = generate_trace(WorkloadConfig(
            name="z", duration_s=20.0, arrival_rate=2.0, num_contexts=5,
            mean_context_blocks=4.0, max_context_blocks=16, seed=1,
        ))
        sim, _ = run(trace, evicpress_spec(), toy_config(gpu_pool_mb=400.0, cpu_pool_mb=400.0))
        ids = {b.context_id for b in sim.collector.all_blocks()}
        self.assertNotIn(None, ids)
        self.assertTrue(ids <= set(range(5)))


if __name__ == "__main__":
    unittest.main()
