"""
Replies' KV is stored when decoding finishes (SimConfig.reply_kv_on_decode).

Real-data replays describe each turn's growth as "previous reply + new prompt". A real server
(and the real-GPU engine) has already written the reply's KV while decoding it, so the next turn
reads it from the cache and prefills only its prompt. The toy profile makes every number
hand-checkable: 1 MB blocks, 16 tokens prefill in 10 ms, decode 1 ms per token.
"""

import unittest

from src.costmodel import MsParams
from src.trace import Request
from tests.helpers import NULL_POLICY, make_trace, run, toy_config
from tests.test_costmodel import make_engine


def req(i, t, ctx=0, new=0, out=10):
    return Request(request_id=i, time_s=t, context_id=ctx, new_blocks=new, output_tokens=out)


def two_turns(growth_includes_reply=True, first_reply=20, max_context_blocks=64):
    # Turn 1: 32-token prompt (2 blocks), reply of ``first_reply`` tokens.
    # Turn 2: the trace grows by the reply plus a 12-token prompt (32 + 20 + 12 = 64 tokens -> 2 new blocks).
    new = -(-(32 + first_reply + 12) // 16) - 2
    trace = make_trace([req(0, 0.0, out=first_reply), req(1, 1.0, new=new, out=10)], [2],
                       max_context_blocks=max_context_blocks)
    trace.growth_includes_reply = growth_includes_reply
    return trace


def blocks_of(sim, ctx=0):
    return len(sim._conversations[ctx].block_ids)


class TestReplyKvOnDecode(unittest.TestCase):
    def test_reply_joins_the_cache_when_decoding_ends(self):
        sim, result = run(two_turns(), NULL_POLICY)
        # Turn 2 reads the prompt's 2 blocks and the reply's (52 tokens -> 4 blocks)...
        self.assertEqual(result.metrics.gpu_hits, 4)
        # ...and prefills only its 12-token prompt: 12 / 1600 s = 7.5 ms.
        self.assertEqual(result.metrics.reuse_ttft_ms, [7.5])
        # After turn 2's 10-token reply: 32 + 20 + 12 + 10 = 74 tokens -> 5 blocks.
        self.assertEqual(blocks_of(sim), 5)
        self.assertEqual(sim.check_invariants(), [])

    def test_disabled_keeps_the_reply_out_of_the_cache_until_the_next_turn(self):
        sim, result = run(two_turns(), NULL_POLICY, toy_config(reply_kv_on_decode=False))
        self.assertEqual(result.metrics.gpu_hits, 2)  # only the first prompt was cached
        self.assertEqual(result.metrics.reuse_ttft_ms, [20.0])  # reply + prompt prefilled: 32 tokens
        self.assertEqual(blocks_of(sim), 4)

    def test_synthetic_traces_are_unaffected(self):
        on = run(two_turns(growth_includes_reply=False), NULL_POLICY)[1]
        off = run(two_turns(growth_includes_reply=False), NULL_POLICY, toy_config(reply_kv_on_decode=False))[1]
        self.assertEqual(on.metrics.reuse_ttft_ms, off.metrics.reuse_ttft_ms)
        self.assertEqual(on.metrics.gpu_hits, off.metrics.gpu_hits)

    def test_a_reply_still_decoding_joins_before_the_next_turn_reads(self):
        # A 2000-token reply decodes for 2 s, but the next turn arrives at 1 s: the user has the
        # reply, so its KV must be in the context the next turn reads (as on a real server).
        trace = two_turns(first_reply=2000, max_context_blocks=512)
        sim, result = run(trace, NULL_POLICY, toy_config(gpu_pool_mb=1000.0, cpu_pool_mb=1000.0))
        self.assertEqual(result.metrics.gpu_hits, 127)  # 32 + 2000 tokens -> 127 blocks
        # Only the prompt is prefilled: the trace's growth is 126 blocks, so 126 x 16 - 2000 = 16 tokens.
        self.assertEqual(result.metrics.reuse_ttft_ms, [10.0])
        self.assertEqual(blocks_of(sim), 129)  # 32 + 2000 + 16 + 10 tokens: the reply counted once
        self.assertTrue(all(b.pin_count == 0 for b in sim.collector.all_blocks()))
        self.assertEqual(sim.check_invariants(), [])

    def test_context_cap_is_respected(self):
        sim, _ = run(two_turns(first_reply=2000, max_context_blocks=8), NULL_POLICY,
                     toy_config(gpu_pool_mb=1000.0, cpu_pool_mb=1000.0))
        self.assertEqual(blocks_of(sim), 8)


class TestHostPriceKnee(unittest.TestCase):
    """cpu_price_knee: host memory is free until the host is this full."""

    def price(self, utilization, knee, multiplier=1.0):
        engine, _, _ = make_engine(cpu_free=lambda: 100.0,
                                   params=MsParams(cpu_price_multiplier=multiplier, cpu_price_knee=knee))
        engine._cpu_utilization = lambda: utilization
        return engine.cpu_price_ms_per_mb()

    def test_default_has_no_knee(self):
        self.assertEqual(MsParams().cpu_price_knee, 0.0)
        self.assertAlmostEqual(self.price(0.5, 0.0), 2.5)  # 1 x 0.5^2 x 10 ms/MB

    def test_free_below_the_knee(self):
        for u in (0.0, 0.3, 0.5):
            self.assertEqual(self.price(u, 0.5), 0.0)

    def test_rescaled_above_the_knee(self):
        self.assertAlmostEqual(self.price(0.75, 0.5), 2.5)  # ((0.75 - 0.5) / 0.5)^2 x 10
        self.assertAlmostEqual(self.price(1.0, 0.5), 10.0)  # a full host costs the same as without a knee


class TestKneePolicy(unittest.TestCase):
    """The knee variant is runnable by name but stays out of the frozen final evaluation."""

    def test_registered_as_extra_only(self):
        from src.experiment import HOST_PRICE_KNEE, extra_policy_specs, full_policy_specs
        full = {s.name for s in full_policy_specs()}
        extra = {s.name: s for s in extra_policy_specs()}
        self.assertEqual(len(full), 21)
        self.assertIn("Ours-ms+host+cm+knee", extra)
        self.assertFalse(full & set(extra))
        self.assertEqual(HOST_PRICE_KNEE, 0.5)

    def test_runs_in_the_simulator(self):
        from src.experiment import extra_policy_specs
        spec = extra_policy_specs()[0]
        _, result = run(two_turns(), spec)
        self.assertEqual(result.metrics.gpu_hits, 4)  # roomy toy pools: same reuse as with no policy


if __name__ == "__main__":
    unittest.main()
