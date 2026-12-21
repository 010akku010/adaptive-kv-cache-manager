"""Stage 2 of the vLLM integration (src/vllm_ext/tier.py): store decisions and slot bookkeeping; no vLLM needed."""

import random
import unittest

from src.clock import ManualClock
from src.costmodel import MsParams
from src.experiment import HOST_PRICE_KNEE, HOST_PRICE_MULTIPLIER
from src.hardware import load_profile
from src.vllm_ext.tier import FULL, INT8, SKIP, OffloadTier, PageFormat

PROFILE = load_profile("results/gpu/profile.json")
FMT = PageFormat(page_bytes=8192, head_dim=64)  # Qwen2.5-0.5B on the T4: one layer of a 16-token block
KNEE = MsParams(cpu_price_multiplier=HOST_PRICE_MULTIPLIER, compress_migrate=True, cpu_price_knee=HOST_PRICE_KNEE)


def tier(num_slots=20, mode="adaptive", params=KNEE):
    return OffloadTier(num_slots, FMT, PROFILE, mode=mode, params=params, clock=ManualClock())


def pos(key):
    return 16 * (key[1] + 1)


def store(t, name, n, chain=None, ok=True):
    keys = [(name, i) for i in range(n)]
    out = t.prepare_store(keys, chain or t.new_chain(), pos)
    if out is not None:
        t.complete_store(out.plan.keys, success=ok)
    return keys, out


class TestPageFormat(unittest.TestCase):
    def test_qwen_page(self):
        self.assertEqual(FMT.values, 4096)
        self.assertEqual(FMT.groups, 64)
        self.assertEqual(FMT.int8_bytes, 4096 + 128)
        self.assertEqual(FMT.slot_bytes, 4224)
        self.assertEqual(FMT.full_slots, 2)
        self.assertEqual([FMT.slots_for(k) for k in (FULL, INT8, SKIP)], [2, 1, 0])

    def test_rejects_pages_it_cannot_split(self):
        with self.assertRaises(ValueError):
            PageFormat(page_bytes=8192, head_dim=96)  # 4096 values are not whole 96-vectors
        with self.assertRaises(ValueError):
            PageFormat(page_bytes=8191, head_dim=64)


class TestDecision(unittest.TestCase):
    def test_empty_tier_stores_full_and_a_filling_one_int8(self):
        t = tier(num_slots=100)
        self.assertEqual(t.decide(), FULL)
        t._free = t._free[:30]  # 70 % used
        self.assertEqual(t.decide(), INT8)

    def test_a_lower_knee_switches_to_int8_earlier(self):
        def first_int8(knee):
            params = MsParams(cpu_price_multiplier=HOST_PRICE_MULTIPLIER, compress_migrate=True, cpu_price_knee=knee)
            t = tier(num_slots=200, params=params)
            for used in range(200):
                t._free = list(range(200 - used))
                if t.decide() == INT8:
                    return used / 200
            return 1.0
        at = [first_int8(k) for k in (0.0, 0.25, 0.5)]
        self.assertTrue(at[0] < at[1] < at[2], at)
        self.assertGreaterEqual(at[2], 0.5)  # nothing is compressed below the knee

    def test_without_the_host_price_everything_is_full(self):
        t = tier(num_slots=100, params=MsParams(compress_migrate=True))
        t._free = t._free[:1]
        self.assertEqual(t.decide(), FULL)

    def test_fixed_modes(self):
        for mode in (FULL, INT8):
            self.assertEqual(tier(mode=mode).decide(), mode)
        with self.assertRaises(ValueError):
            tier(mode="nope")


class TestStoresAndLoads(unittest.TestCase):
    def test_full_store_takes_two_slots_and_int8_one(self):
        t = tier(num_slots=10, mode=FULL)
        keys, out = store(t, "a", 2)
        self.assertEqual(out.plan.keys, keys)
        self.assertTrue(all(b != -1 for _, b in out.plan.slots))
        self.assertEqual(out.plan.int8, [False, False])
        self.assertAlmostEqual(t.utilization(), 0.4)
        t2 = tier(num_slots=10, mode=INT8)
        _, out2 = store(t2, "a", 2)
        self.assertEqual([b for _, b in out2.plan.slots], [-1, -1])
        self.assertAlmostEqual(t2.utilization(), 0.2)
        t.check()
        t2.check()

    def test_pending_blocks_are_not_hits_or_victims(self):
        t = tier(num_slots=4, mode=FULL)
        out = t.prepare_store([("a", 0)], t.new_chain(), pos)
        self.assertEqual(t.lookup(("a", 0)), "pending")
        self.assertIsNone(t.prepare_store([("b", 0), ("b", 1)], t.new_chain(), pos))  # nothing evictable
        t.complete_store(out.plan.keys)
        self.assertEqual(t.lookup(("a", 0)), "hit")
        t.check()

    def test_eviction_makes_room_and_reports_victims(self):
        t = tier(num_slots=4, mode=FULL)
        store(t, "a", 2)
        _, out = store(t, "b", 1)
        self.assertEqual(len(out.evicted), 1)
        self.assertEqual(out.evicted, [("a", 1)])  # the tail of the older chain
        self.assertEqual(t.lookup(("a", 1)), "miss")
        t.check()

    def test_a_pinned_block_is_never_evicted(self):
        t = tier(num_slots=4, mode=FULL)
        store(t, "a", 2)
        plan = t.prepare_load([("a", 0), ("a", 1)], t.new_chain(), pos)
        self.assertEqual(plan.int8, [False, False])
        self.assertIsNone(t.prepare_store([("b", 0)], t.new_chain(), pos))
        t.complete_load(plan.keys)
        self.assertIsNotNone(t.prepare_store([("b", 0)], t.new_chain(), pos))
        t.check()

    def test_offered_blocks_are_protected_from_eviction(self):
        t = tier(num_slots=4, mode=FULL)
        store(t, "a", 2)
        out = t.prepare_store([("a", 0), ("a", 1), ("b", 0)], t.new_chain(), pos)
        self.assertIsNone(out)  # the only victims are the blocks being offered again
        t.check()

    def test_failed_store_frees_its_slots(self):
        t = tier(num_slots=4, mode=FULL)
        store(t, "a", 2, ok=False)
        self.assertEqual(t.utilization(), 0.0)
        self.assertEqual(t.stats.store_failures, 2)
        t.check()

    def test_reoffered_block_is_not_stored_twice(self):
        t = tier(num_slots=10, mode=FULL)
        store(t, "a", 2)
        out = t.prepare_store([("a", 0), ("a", 1), ("a", 2)], t.new_chain(), pos)
        self.assertEqual(out.plan.keys, [("a", 2)])
        t.check()

    def test_load_of_a_missing_block_is_an_error(self):
        t = tier()
        with self.assertRaises(KeyError):
            t.prepare_load([("x", 0)], 1, pos)
        with self.assertRaises(RuntimeError):
            store(t, "a", 1)
            t.complete_load([("a", 0)])

    def test_int8_doubles_what_the_tier_holds(self):
        full, int8 = tier(num_slots=40, mode=FULL), tier(num_slots=40, mode=INT8)
        for t in (full, int8):
            for c in range(40):
                store(t, f"c{c}", 1)
        self.assertEqual(len(full.entries), 20)
        self.assertEqual(len(int8.entries), 40)

    def test_random_workload_keeps_the_invariants(self):
        rng = random.Random(0)
        for mode in ("adaptive", FULL, INT8):
            t = tier(num_slots=64, mode=mode)
            pinned = []
            for step in range(2000):
                t.clock.advance(0.05)
                op = rng.random()
                if op < 0.5:
                    name, n = f"c{rng.randrange(30)}", rng.randrange(1, 5)
                    keys = [(name, i) for i in range(n)]
                    out = t.prepare_store(keys, t.new_chain(), pos)
                    if out is not None:
                        t.complete_store(out.plan.keys, success=rng.random() > 0.05)
                elif op < 0.8:
                    hits = [k for k in list(t.entries)[:6] if t.lookup(k) == "hit"]
                    if hits:
                        t.prepare_load(hits, t.new_chain(), pos)
                        pinned.append(hits)
                elif pinned:
                    t.complete_load(pinned.pop(rng.randrange(len(pinned))))
                t.check()
            self.assertGreater(t.stats.evicted, 0, mode)
            if mode == "adaptive":
                self.assertGreater(t.stats.stored_int8, 0)
                self.assertGreater(t.stats.stored_full, 0)

    def test_reset(self):
        t = tier()
        store(t, "a", 3)
        t.reset()
        self.assertEqual((t.utilization(), t.lookup(("a", 0))), (0.0, "miss"))
        t.check()


if __name__ == "__main__":
    unittest.main()
