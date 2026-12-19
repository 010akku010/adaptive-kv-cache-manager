"""The decision engine's view of vLLM's offload tier (src/vllm_ext/scoring.py); no vLLM needed."""

import unittest

from src.clock import ManualClock
from src.hardware import load_profile
from src.vllm_ext.scoring import BlockTable


def table(clock=None):
    return BlockTable(load_profile("results/gpu/profile.json"), clock=clock or ManualClock(), rescore_interval_s=0.0)


def pos(key):
    return 16 * (key[1] + 1)


def fill(t, name, n, chain=None):
    chain = chain or t.new_chain()
    for i in range(n):
        t.add((name, i), chain, pos((name, i)))
    return [(name, i) for i in range(n)]


class TestPrefixAwareness(unittest.TestCase):
    def test_tail_goes_before_head(self):
        t = table()
        keys = fill(t, "a", 4)
        self.assertEqual(t.victims(2, set(keys), set()), [("a", 3), ("a", 2)])

    def test_dropping_a_middle_block_kills_its_successors(self):
        t = table()
        keys = fill(t, "a", 4)
        t.victims(1, {("a", 1)}, set())  # only the second block may go
        self.assertTrue(t.entries[("a", 2)].dead and t.entries[("a", 3)].dead)
        self.assertFalse(t.entries[("a", 0)].dead)
        self.assertEqual(t.eviction_cost_ms(("a", 3)), 0.0)
        t.remove(("a", 1))
        self.assertEqual(sorted(t.victims(2, set(keys) - {("a", 1)}, set())), [("a", 2), ("a", 3)])

    def test_reuse_revives_a_dead_block(self):
        t = table()
        fill(t, "a", 3)
        t.victims(1, {("a", 0)}, set())
        t.touch([("a", 2)], t.new_chain(), pos)
        self.assertFalse(t.entries[("a", 2)].dead)


class TestCostRanking(unittest.TestCase):
    def test_frequently_reused_conversation_is_kept(self):
        clock = ManualClock()
        t = table(clock)
        hot = fill(t, "hot", 2)
        for _ in range(6):
            clock.advance(1.0)
            t.touch(hot, t.new_chain(), pos, count=True)
        cold = fill(t, "cold", 2)  # newer, but used once
        clock.advance(20.0)
        victims = t.victims(2, set(hot + cold), set())
        self.assertEqual(sorted(victims), sorted(cold))

    def test_old_blocks_lose_value(self):
        clock = ManualClock()
        t = table(clock)
        old = fill(t, "old", 1)
        clock.advance(120.0)
        new = fill(t, "new", 1)
        self.assertLess(t.eviction_cost_ms(old[0]), t.eviction_cost_ms(new[0]))
        self.assertEqual(t.victims(1, set(old + new), set()), old)

    def test_protected_and_impossible(self):
        t = table()
        keys = fill(t, "a", 2)
        self.assertEqual(t.victims(1, set(keys), {("a", 1)}), [("a", 0)])
        self.assertIsNone(t.victims(3, set(keys), set()))
        self.assertEqual(t.victims(0, set(keys), set()), [])

    def test_cost_is_reads_times_recompute(self):
        t = table()
        (k,) = fill(t, "a", 1)
        e = t.entries[k].block
        self.assertAlmostEqual(t.eviction_cost_ms(k), t.engine.expected_reads(e) * t.cost_model.recompute_ms(e))


if __name__ == "__main__":
    unittest.main()
