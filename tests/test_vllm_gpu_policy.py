"""Stage 3, the GPU-tier policies (src/vllm_ext/gpu_policy.py): choosers on CPU; the vLLM hooks if vLLM is installed."""

import unittest

from src.clock import ManualClock
from src.hardware import load_profile
from src.vllm_ext.gpu_policy import CostAwareChooser, FifoChooser, GpuTracker, MtdsChooser, make_chooser

PROFILE = load_profile("results/gpu/profile.json")


def cost_aware(host=None, clock=None):
    host = host if host is not None else {}
    return CostAwareChooser(PROFILE, lookup=host.get, rescore_interval_s=0.0, clock=clock or ManualClock())


def cache(chooser, ids, start_pos=16):
    for i, b in enumerate(ids):
        chooser.cached(b, f"h{b}".encode(), start_pos + 16 * i)


class TestFifo(unittest.TestCase):
    def test_earliest_cached_free_block_goes_first(self):
        c = FifoChooser()
        cache(c, [5, 3, 9, 1])
        self.assertEqual(c.choose(2, {3, 9, 1}, 1.0), [3, 9])  # 5 is in use

    def test_none_when_not_enough_are_free(self):
        c = FifoChooser()
        cache(c, [1, 2])
        self.assertIsNone(c.choose(2, {1}, 1.0))

    def test_uncached_blocks_are_forgotten(self):
        c = FifoChooser()
        cache(c, [1, 2, 3])
        c.uncached(1)
        self.assertEqual(c.choose(1, {1, 2, 3}, 1.0), [2])


class TestMtds(unittest.TestCase):
    def setup(self):
        c = MtdsChooser()
        cache(c, [1, 2, 3, 4])
        for _ in range(10):
            c.released([])  # ten requests seen
        c.hit([1, 1, 3])  # block 1 read twice (0.2 of requests), block 3 once (0.1)
        return c

    def test_low_utilization_blocks_go_first_above_level_two(self):
        c = self.setup()
        # U2 = 0.1: blocks 2 and 4 (never read) are below it, oldest first; 3 (0.1) is not.
        self.assertEqual(c.choose(2, {1, 2, 3, 4}, occupancy=0.95), [2, 4])

    def test_then_least_recently_used(self):
        c = self.setup()
        self.assertEqual(c.choose(3, {1, 2, 3, 4}, occupancy=0.95), [2, 4, 1])  # 1 was hit before 3

    def test_below_level_one_it_is_plain_lru(self):
        c = self.setup()
        self.assertEqual(c.threshold(0.5), 0.0)
        self.assertEqual(c.choose(1, {1, 2, 3, 4}, occupancy=0.5), [2])

    def test_thresholds_are_static(self):
        c = MtdsChooser()
        self.assertEqual((c.threshold(0.8), c.threshold(0.95)), (0.01, 0.10))
        with self.assertRaises(ValueError):
            MtdsChooser(level1=0.9, level2=0.8)


class TestCostAware(unittest.TestCase):
    def test_a_block_with_a_host_copy_goes_before_one_without(self):
        host = {b"h1": "full"}
        c = cost_aware(host)
        c.cached(1, b"h1", 16)
        c.cached(2, b"h2", 16)
        c.released([1])
        c.released([2])
        self.assertEqual(c.choose(1, {1, 2}, 1.0), [1])

    def test_full_copy_is_cheaper_to_lose_than_int8(self):
        host = {b"h1": "int8", b"h2": "full"}
        c = cost_aware(host)
        c.cached(1, b"h1", 16)
        c.cached(2, b"h2", 16)
        c.released([1])
        c.released([2])
        self.assertEqual(c.choose(1, {1, 2}, 1.0), [2])
        self.assertLess(c._ms["full"], c._ms["int8"])
        self.assertLess(c._ms["int8"], c._ms[None])

    def test_tail_of_a_chain_goes_before_its_head(self):
        c = cost_aware()
        cache(c, [1, 2, 3])
        c.released([3, 2, 1])
        self.assertEqual(c.choose(1, {1, 2, 3}, 1.0), [3])

    def test_tail_goes_first_even_when_the_head_has_a_host_copy(self):
        # Alone, block 1 (host copy) is cheaper to lose than block 2 (none); but dropping 1
        # would make 2 unreachable, so 1 is priced with 2 behind it and 2 goes first.
        c = cost_aware({b"h1": "full"})
        cache(c, [1, 2])
        c.released([2, 1])
        self.assertEqual(c.choose(1, {1, 2}, 1.0), [2])
        self.assertEqual(c.table.stats.dead_victims, 0)

    def test_a_head_is_priced_with_the_blocks_behind_it(self):
        c = cost_aware({b"h1": "full", b"h2": "full", b"h3": "full"})
        cache(c, [1, 2])  # a chain of two blocks with host copies
        c.released([2, 1])
        c.cached(3, b"h3", 16)  # a lone block like either of them
        c.released([3])
        self.assertEqual(c.choose(2, {1, 2, 3}, 1.0), [2, 3])  # the head, with 2 behind it, is kept

    def test_blocks_behind_a_dropped_block_are_dead_and_go_first(self):
        clock = ManualClock()
        c = cost_aware(clock=clock)
        cache(c, [1, 2, 3, 4])
        c.released([4, 3, 2, 1])
        self.assertEqual(c.choose(1, {2}, 1.0), [2])  # only block 2 may go
        c.uncached(2)
        self.assertTrue(c.is_dead(3) and c.is_dead(4))
        self.assertFalse(c.is_dead(1))
        self.assertEqual(sorted(c.choose(2, {1, 3, 4}, 1.0)), [3, 4])

    def test_a_frequently_reused_block_is_kept(self):
        clock = ManualClock()
        c = cost_aware(clock=clock)
        c.cached(1, b"h1", 16)
        c.cached(2, b"h2", 16)
        c.released([1])
        c.released([2])
        for _ in range(5):
            c.hit([1])
            c.released([1])
        clock.advance(1.0)
        self.assertEqual(c.choose(1, {1, 2}, 1.0), [2])

    def test_a_hit_revives_a_dead_block(self):
        c = cost_aware()
        cache(c, [1, 2])
        c.released([2, 1])
        c.choose(1, {1}, 1.0)
        self.assertTrue(c.is_dead(2))
        c.hit([2])
        self.assertFalse(c.is_dead(2))


class TestTracker(unittest.TestCase):
    def test_counts_and_fallback(self):
        tr = GpuTracker(cost_aware(), "cost-aware")  # no host copies: tail first
        tr.cached(1, b"h1", 16)
        tr.cached(2, b"h2", 32)
        tr.released([2, 1])
        tr.hit([1])
        self.assertEqual(tr.choose(1, {1, 2}, 1.0), [2])  # tail first: 2 holds tokens 17-32
        self.assertIsNone(tr.choose(3, {1, 2}, 1.0))
        tr.sample(0.25)
        snap = tr.snapshot()
        self.assertEqual((snap["victims"], snap["fallbacks"], snap["hits"], snap["resident"]), (1, 1, 1, 2))
        self.assertEqual(snap["mean_usage"], 0.25)

    def test_unwritable_stats_path_does_not_fail_allocation(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            tr = GpuTracker(FifoChooser(), "fifo", stats_path=os.path.join(d, "missing-dir", "stats.json"))
            tr.cached(1, b"h1", 16)
            self.assertEqual(tr.choose(1, {1}, 1.0), [1])
            tr.maybe_write(force=True)  # the directory does not exist: ignored

    def test_mtds_clear_forgets_requests(self):
        c = MtdsChooser()
        c.released([])
        c.clear()
        self.assertEqual(c.requests, 0)

    def test_make_chooser(self):
        self.assertIsInstance(make_chooser("fifo"), FifoChooser)
        self.assertIsInstance(make_chooser("mtds"), MtdsChooser)
        self.assertIsInstance(make_chooser("cost-aware", PROFILE), CostAwareChooser)
        with self.assertRaises(ValueError):
            make_chooser("random")


try:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    HAVE_VLLM = True
except ImportError:
    HAVE_VLLM = False


@unittest.skipUnless(HAVE_VLLM, "needs vLLM (run on Kaggle)")
class TestInstalledInVllm(unittest.TestCase):
    """vLLM's real BlockPool (pure Python, no GPU needed) with the FIFO policy installed."""

    @classmethod
    def setUpClass(cls):
        import os

        from src.vllm_ext import gpu_policy

        os.environ.pop("KVCM_GPU_STATS", None)
        gpu_policy.uninstall()
        assert gpu_policy.install("fifo")

    @classmethod
    def tearDownClass(cls):
        from src.vllm_ext import gpu_policy

        gpu_policy.uninstall()  # later tests and engines get vLLM's own LRU back

    def pool(self):
        return BlockPool(num_gpu_blocks=9, enable_caching=True, hash_block_size=16)

    def cache_blocks(self, pool, blocks, tag):
        for i, b in enumerate(blocks):
            h = make_block_hash_with_group_id(f"{tag}{i}".encode().ljust(32, b"."), 0)
            pool._insert_block_hash(h, b, 16 * (i + 1))

    def test_fifo_victims_replace_vllm_lru_order(self):
        pool = self.pool()
        a = pool.get_new_blocks(4)
        self.cache_blocks(pool, a, "a")
        b = pool.get_new_blocks(4)
        self.cache_blocks(pool, b, "b")
        pool.free_blocks(reversed(b))  # b freed first: LRU would reuse b, FIFO reuses a (cached first)
        pool.free_blocks(reversed(a))
        got = pool.get_new_blocks(2)
        self.assertEqual({x.block_id for x in got}, {a[0].block_id, a[1].block_id})
        for x in got:
            self.assertIsNone(x.block_hash)  # evicted from the prefix cache
            self.assertEqual(x.ref_cnt, 1)
        self.assertEqual(pool.get_num_free_blocks(), 6)
        tr = pool.__dict__["_kvcm_tracker"]
        self.assertEqual(tr.stats.victims, 2)
        self.assertEqual(tr.stats.resident, 6)

    def test_hits_take_blocks_out_of_the_free_queue_as_before(self):
        pool = self.pool()
        a = pool.get_new_blocks(3)
        self.cache_blocks(pool, a, "c")
        pool.free_blocks(reversed(a))
        pool.touch([a[0]])
        self.assertEqual(a[0].ref_cnt, 1)
        self.assertEqual(pool.get_num_free_blocks(), 7)
        got = pool.get_new_blocks(7)  # 5 never-cached blocks first, then 2 cached ones, never the touched one
        self.assertNotIn(a[0].block_id, {x.block_id for x in got})
        self.assertEqual(pool.get_num_free_blocks(), 0)


if __name__ == "__main__":
    unittest.main()
