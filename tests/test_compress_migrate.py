"""Tests for the compound COMPRESS_MIGRATE action: placement, cost model, metrics, simulator."""

import unittest

from src.clock import ManualClock
from src.costmodel import CostModel, MsImportanceEngine, MsParams
from src.memory_tracker import MemoryTracker
from src.metadata_collector import MetadataCollector, Tier
from src.metrics import SimMetrics
from src.placement import PlacementResult, TierPlacementManager, offloaded_mb
from src.policies import PolicySpec, ms_adaptive_spec
from src.trace import Request, WorkloadConfig, generate_trace
from tests.helpers import ActOnAll, make_trace, run, toy_config, toy_profile

COMPRESS_MIGRATE_ALL = PolicySpec("cm-all", lambda ctx: ActOnAll(ctx, "COMPRESS_MIGRATE"))


class Fixture:
    def __init__(self, gpu_mb=10.0, cpu_mb=10.0):
        self.clock = ManualClock(0.0)
        self.collector = MetadataCollector(clock=self.clock)
        self.tracker = MemoryTracker(gpu_mb, cpu_mb)
        self.pm = TierPlacementManager(self.collector, self.tracker)

    def add(self, bid, size=1.0, saving=0.5, tier=Tier.GPU):
        block = self.collector.register_block(bid, size_mb=size, location=Tier.EVICTED,
                                              compression_benefit_mb=size * saving)
        if tier != Tier.EVICTED:
            self.tracker.move_block(block, tier)
        return block


class TestPlacement(unittest.TestCase):
    def test_frees_the_whole_block_and_stores_it_compressed_on_the_host(self):
        f = Fixture()
        block = f.add("a")
        r = f.pm.apply("a", "COMPRESS_MIGRATE")
        self.assertEqual((r.executed_action, r.fallback_reason), ("COMPRESS_MIGRATE", None))
        self.assertAlmostEqual(r.freed_gpu_mb, 1.0)
        self.assertEqual(block.location, Tier.CPU)
        self.assertTrue(block.compressed)
        self.assertAlmostEqual(block.size_mb, 0.5)
        self.assertEqual(block.compression_benefit_mb, 0.0)
        self.assertAlmostEqual(f.tracker.gpu.used_mb, 0.0)
        self.assertAlmostEqual(f.tracker.cpu.used_mb, 0.5)
        self.assertAlmostEqual(offloaded_mb(f.collector, r), 0.5)

    def test_fits_a_host_that_plain_migrate_cannot_use(self):
        f = Fixture(cpu_mb=0.6)
        f.add("a"), f.add("b")
        self.assertEqual(f.pm.apply("a", "MIGRATE").executed_action, "EVICT")  # 1 MB does not fit
        self.assertEqual(f.pm.apply("b", "COMPRESS_MIGRATE").executed_action, "COMPRESS_MIGRATE")

    def test_evicts_uncompressed_when_even_the_small_copy_does_not_fit(self):
        f = Fixture(cpu_mb=0.4)
        block = f.add("a")
        r = f.pm.apply("a", "COMPRESS_MIGRATE")
        self.assertEqual((r.executed_action, r.fallback_reason), ("EVICT", "cpu_full"))
        self.assertEqual(block.location, Tier.EVICTED)
        self.assertFalse(block.compressed)
        self.assertAlmostEqual(f.tracker.cpu.used_mb, 0.0)

    def test_already_compressed_block_is_simply_migrated(self):
        f = Fixture()
        block = f.add("a")
        f.pm.apply("a", "COMPRESS")
        r = f.pm.apply("a", "COMPRESS_MIGRATE")
        self.assertEqual((r.executed_action, r.fallback_reason), ("MIGRATE", "already_compressed"))
        self.assertEqual(block.location, Tier.CPU)
        self.assertAlmostEqual(f.tracker.cpu.used_mb, 0.5)

    def test_already_compressed_block_with_full_host_is_evicted(self):
        f = Fixture(cpu_mb=0.1)
        f.add("a")
        f.pm.apply("a", "COMPRESS")
        r = f.pm.apply("a", "COMPRESS_MIGRATE")
        self.assertEqual((r.executed_action, r.fallback_reason), ("EVICT", "cpu_full"))

    def test_pinned_and_off_gpu_blocks_are_left_alone(self):
        f = Fixture()
        pinned = f.add("p")
        pinned.pin_count = 1
        f.add("h", tier=Tier.CPU)
        self.assertEqual(f.pm.apply("p", "COMPRESS_MIGRATE").fallback_reason, "pinned")
        self.assertEqual(f.pm.apply("h", "COMPRESS_MIGRATE").fallback_reason, "not_on_gpu")
        self.assertFalse(pinned.compressed)


class TestCostModel(unittest.TestCase):
    def engine(self, cpu_free=100.0, **params):
        clock = ManualClock(0.0)
        eng = MsImportanceEngine(CostModel(toy_profile(), 16), params=MsParams(**params), clock=clock,
                                 cpu_free_mb=lambda: cpu_free, cpu_utilization=lambda: 0.5)
        collector = MetadataCollector(clock=clock)
        block = collector.register_block("a", size_mb=1.0, location=Tier.GPU, compression_benefit_mb=0.5)
        block.migration_cost_ms = 1.0
        return eng, block

    def test_not_offered_unless_enabled(self):
        eng, block = self.engine()
        self.assertNotIn("COMPRESS_MIGRATE", eng.compute_action_values(block, 0.9))

    def test_cost_and_benefit_match_the_formula(self):
        # Toy profile: 1 MB block, transfer 1 ms/MB (no setup), decompress 0.5 ms/MB.
        eng, block = self.engine(compress_migrate=True, quality_penalty_ms=0.5)
        values = eng.compute_action_values(block, 0.9)
        reads = eng.expected_reads(block)
        est = values["COMPRESS_MIGRATE"]
        # swap-in of the 0.5 MB compressed copy + decompress (0.5 x 1 MB) + quality penalty
        self.assertAlmostEqual(est.cost, reads * (0.5 + 0.5 + 0.5))
        self.assertAlmostEqual(est.benefit, values["MIGRATE"].benefit)  # frees the whole block

    def test_host_price_is_charged_on_the_compressed_bytes_only(self):
        eng, block = self.engine(compress_migrate=True, cpu_price_multiplier=2.0)
        values = eng.compute_action_values(block, 0.9)
        reads = eng.expected_reads(block)
        host = eng.cpu_price_ms_per_mb()
        self.assertGreater(host, 0.0)
        no_price = reads * (0.5 + 0.5 + eng.params.quality_penalty_ms)
        self.assertAlmostEqual(values["COMPRESS_MIGRATE"].cost - no_price, host * 0.5)
        self.assertAlmostEqual(values["MIGRATE"].cost - reads * 1.0, host * 1.0)

    def test_offered_when_only_the_compressed_copy_fits(self):
        eng, block = self.engine(cpu_free=0.6, compress_migrate=True)
        values = eng.compute_action_values(block, 0.9)
        self.assertNotIn("MIGRATE", values)
        self.assertIn("COMPRESS_MIGRATE", values)
        eng, block = self.engine(cpu_free=0.4, compress_migrate=True)
        self.assertNotIn("COMPRESS_MIGRATE", eng.compute_action_values(block, 0.9))

    def test_not_offered_for_a_compressed_block(self):
        eng, block = self.engine(compress_migrate=True)
        block.compressed, block.compression_benefit_mb = True, 0.0
        self.assertNotIn("COMPRESS_MIGRATE", eng.compute_action_values(block, 0.9))

    def test_victim_score_considers_the_compound_action(self):
        eng, block = self.engine(compress_migrate=True, quality_penalty_ms=0.0)
        with_cm = eng.victim_score(block)
        eng.params.compress_migrate = False
        without = eng.victim_score(block)
        self.assertLessEqual(with_cm, without)

    def test_preferred_to_migrate_when_host_memory_is_dear_and_quality_cheap(self):
        from src.decision_engine import DecisionEngine
        def best_off_gpu(multiplier):
            eng, block = self.engine(compress_migrate=True, cpu_price_multiplier=multiplier, quality_penalty_ms=0.01)
            values = eng.compute_action_values(block, 0.9)
            # Among the actions that take the block off the GPU entirely:
            return DecisionEngine().decide({a: values[a] for a in ("MIGRATE", "COMPRESS_MIGRATE", "EVICT")})[0]

        # Toy numbers: 1 expected read, host price 2.5 x multiplier ms/MB, recompute 10 ms.
        # multiplier 2: MIGRATE 1 + 5 = 6 ms, COMPRESS_MIGRATE 1.01 + 2.5 = 3.51 ms, EVICT 10 ms.
        self.assertEqual(best_off_gpu(2.0), "COMPRESS_MIGRATE")
        # Host memory so dear that even half a block there costs more than a recompute.
        self.assertEqual(best_off_gpu(50.0), "EVICT")


class TestMetrics(unittest.TestCase):
    def test_counts_as_a_migration_and_records_the_moved_bytes(self):
        m = SimMetrics()
        m.record_action(PlacementResult("a", "COMPRESS_MIGRATE", "COMPRESS_MIGRATE", 1.0), 0.5, 0.5)
        m.record_action(PlacementResult("b", "MIGRATE", "MIGRATE", 1.0), 1.0)
        s = m.summary()
        self.assertEqual((s["migrations"], s["compress_migrations"], s["compressions"]), (2, 1, 0))
        self.assertAlmostEqual(s["migrated_out_mb"], 1.5)
        self.assertAlmostEqual(s["migrate_out_ms"], 1.5)


class TestSimulator(unittest.TestCase):
    def test_host_round_trip_of_compressed_blocks(self):
        # One conversation of 4 blocks, offloaded compressed after the first turn, then read again.
        trace = make_trace([Request(0, 0.0, 0, 1, 1), Request(1, 2.0, 0, 1, 1)], [4], duration_s=3.0)
        sim, result = run(trace, COMPRESS_MIGRATE_ALL, toy_config())
        s = result.summary
        self.assertEqual(sim.check_invariants(), [])
        self.assertGreater(s["compress_migrations"], 0)
        self.assertEqual(s["recompute_ratio"], 0.0)  # every read came back from the host
        self.assertAlmostEqual(s["compressed_read_ratio"], 1.0)
        # Each block was offloaded at half size: 0.5 MB at 1 MB/ms.
        self.assertAlmostEqual(s["migrated_out_mb"], 0.5 * s["migrations"])

    def test_engine_with_the_compound_action_keeps_invariants(self):
        trace = generate_trace(WorkloadConfig(
            name="z", duration_s=30.0, arrival_rate=4.0, num_contexts=20,
            mean_context_blocks=8.0, max_context_blocks=32, seed=2,
        ))
        spec = ms_adaptive_spec("cm", params=MsParams(compress_migrate=True, cpu_price_multiplier=2.0))
        sim, result = run(trace, spec, toy_config(gpu_pool_mb=40.0, cpu_pool_mb=20.0))
        self.assertEqual(sim.check_invariants(), [])
        self.assertGreater(result.summary["requests"], 0)

    def test_disabled_by_default_reproduces_the_four_action_engine(self):
        trace = generate_trace(WorkloadConfig(
            name="z", duration_s=30.0, arrival_rate=4.0, num_contexts=20,
            mean_context_blocks=8.0, max_context_blocks=32, seed=4,
        ))
        cfg = toy_config(gpu_pool_mb=40.0, cpu_pool_mb=20.0)
        _, a = run(trace, ms_adaptive_spec("x"), cfg)
        _, b = run(trace, ms_adaptive_spec("x", params=MsParams(compress_migrate=False)), cfg)
        self.assertEqual(a.summary, b.summary)
        self.assertEqual(a.summary["compress_migrations"], 0)


if __name__ == "__main__":
    unittest.main()
