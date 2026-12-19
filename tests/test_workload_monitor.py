"""Tests for the Workload Monitor and the controller headroom it drives."""

import unittest

from src.clock import ManualClock
from src.controller import ControllerConfig
from src.costmodel import CostModel, MsImportanceEngine
from src.memory_tracker import MemoryTracker
from src.metadata_collector import MetadataCollector, Tier
from src.policies import ms_adaptive_spec
from src.signals import Signals
from src.trace import WorkloadConfig, generate_trace
from src.workload_monitor import (
    BURSTY,
    HIGH_CONCURRENCY,
    LONG_CONTEXT,
    STEADY,
    MonitorConfig,
    WorkloadMonitor,
)
from tests.helpers import run, toy_config, toy_profile


def make_monitor(config=None, gpu_mb=100.0):
    clock = ManualClock(0.0)
    signals = Signals()
    collector = MetadataCollector(clock=clock)
    tracker = MemoryTracker(gpu_mb, 100.0)
    engine = MsImportanceEngine(CostModel(toy_profile(), 16), clock=clock)
    cc = ControllerConfig()
    mon = WorkloadMonitor(signals, clock, collector, tracker, engine, cc,
                          config or MonitorConfig(min_requests=5, adapt_recency=True, adapt_headroom=True))
    mon.observe()  # start the first bin before any traffic arrives
    return mon, clock, signals, collector, tracker, engine, cc


def add_gpu_block(collector, tracker, bid, size_mb=1.0, pinned=False):
    block = collector.register_block(bid, size_mb=size_mb, location=Tier.EVICTED)
    tracker.move_block(block, Tier.GPU)
    if pinned:
        block.pin_count = 1
    return block


def drive(mon, clock, signals, per_second, reads_per_request=0, start=0.0):
    """Feed ``per_second[i]`` requests in second i, observing every 0.1 s."""
    t = start
    for count in per_second:
        for k in range(10):
            clock.set(t + k * 0.1)
            if k == 1:  # mid-bin, away from the boundaries
                for _ in range(count):
                    signals.record_request()
                    for _ in range(reads_per_request):
                        signals.record_gpu_hit()
            mon.observe()
        t += 1.0
    clock.set(t)
    return mon.observe()


class TestMonitorConfig(unittest.TestCase):
    def test_rejects_bad_values(self):
        for bad in (
            dict(bin_s=0.0),
            dict(short_window_s=0.5, bin_s=1.0),
            dict(long_window_s=2.0, short_window_s=5.0),
            dict(burst_dispersion=1.0),
            dict(concurrency_share=0.0),
            dict(max_surge=0.5),
            dict(max_headroom=1.0),
            dict(headroom_gain=-1.0),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    MonitorConfig(**bad)

    def test_controller_headroom_validation_and_effect(self):
        with self.assertRaises(ValueError):
            ControllerConfig(headroom=1.0)
        cc = ControllerConfig(high_watermark=0.85, low_watermark=0.70)
        self.assertEqual((cc.effective_high, cc.effective_low), (0.85, 0.70))
        cc.headroom = 0.1
        self.assertAlmostEqual(cc.effective_high, 0.75)
        self.assertAlmostEqual(cc.effective_low, 0.60)


class TestClassification(unittest.TestCase):
    def test_steady_poisson_like_traffic(self):
        mon, clock, signals, *_ = make_monitor()
        state = drive(mon, clock, signals, [5] * 60)
        self.assertEqual(state.label, STEADY)
        self.assertAlmostEqual(state.rate_long, 5.0, places=6)
        self.assertAlmostEqual(state.dispersion, 0.0, places=6)  # perfectly even counts
        self.assertEqual(state.surge, 1.0)

    def test_bursty_traffic_has_high_dispersion(self):
        mon, clock, signals, *_ = make_monitor()
        state = drive(mon, clock, signals, ([20] * 5 + [0] * 15) * 3)
        self.assertEqual(state.label, BURSTY)
        self.assertGreater(state.dispersion, 3.0)

    def test_long_context_from_reads_per_request(self):
        # 10 reads of a 1 MB block per request = 10% of a 100 MB GPU (threshold 8%).
        mon, clock, signals, collector, tracker, *_ = make_monitor()
        add_gpu_block(collector, tracker, "b0")  # tells the monitor the block size
        state = drive(mon, clock, signals, [5] * 30, reads_per_request=10)
        self.assertEqual(state.label, LONG_CONTEXT)
        self.assertAlmostEqual(state.blocks_per_request, 10.0)
        self.assertAlmostEqual(state.context_share, 0.10)

    def test_high_concurrency_from_pinned_memory(self):
        mon, clock, signals, collector, tracker, *_ = make_monitor()
        for i in range(60):
            add_gpu_block(collector, tracker, f"b{i}", pinned=True)  # 60% of the GPU pinned
        state = drive(mon, clock, signals, [5] * 30)
        self.assertEqual(state.label, HIGH_CONCURRENCY)
        self.assertAlmostEqual(state.pinned_peak, 0.6)

    def test_too_little_traffic_keeps_the_previous_label(self):
        mon, clock, signals, *_ = make_monitor(MonitorConfig(min_requests=1000))
        state = drive(mon, clock, signals, ([20] * 5 + [0] * 15) * 3)
        self.assertEqual(state.label, STEADY)

    def test_pinned_peak_is_forgotten_after_the_window(self):
        mon, clock, signals, collector, tracker, *_ = make_monitor()
        blocks = [add_gpu_block(collector, tracker, f"b{i}", pinned=True) for i in range(60)]
        drive(mon, clock, signals, [5] * 5)
        for b in blocks:
            b.pin_count = 0
        state = drive(mon, clock, signals, [5] * 20, start=5.0)
        self.assertEqual(state.pinned_peak, 0.0)


class TestAdjustments(unittest.TestCase):
    def test_surge_lowers_frequency_weight_and_calm_restores_it(self):
        mon, clock, signals, _, _, engine, _ = make_monitor()
        base = engine.weights.frequency
        drive(mon, clock, signals, [2] * 55)
        self.assertAlmostEqual(engine.weights.frequency, base)
        drive(mon, clock, signals, [16] * 5, start=55.0)  # short-window rate ~4x the long one
        self.assertLess(engine.weights.frequency, base / 2)
        self.assertGreaterEqual(engine.weights.frequency, base / mon.config.max_surge - 1e-9)
        drive(mon, clock, signals, [2] * 60, start=60.0)
        self.assertAlmostEqual(engine.weights.frequency, base)
        self.assertTrue(any("frequency weight" in r for rec in mon.history for r in rec.reasons))

    def test_headroom_follows_pinned_share_and_is_bounded(self):
        mon, clock, signals, collector, tracker, _, cc = make_monitor()
        blocks = [add_gpu_block(collector, tracker, f"b{i}", pinned=True) for i in range(60)]
        drive(mon, clock, signals, [5] * 5)
        # 0.5 x (0.6 - 0.2) = 0.2, which is also the cap.
        self.assertAlmostEqual(cc.headroom, 0.2)
        for b in blocks[:30]:
            b.pin_count = 0
        drive(mon, clock, signals, [5] * 15, start=5.0)
        self.assertAlmostEqual(cc.headroom, 0.5 * (0.3 - 0.2))
        for b in blocks:
            b.pin_count = 0
        drive(mon, clock, signals, [5] * 15, start=20.0)
        self.assertEqual(cc.headroom, 0.0)

    def test_adjustments_are_off_by_default(self):
        cfg = MonitorConfig()
        self.assertFalse(cfg.adapt_recency)
        self.assertFalse(cfg.adapt_headroom)

    def test_switches_disable_each_adjustment(self):
        cfg = MonitorConfig(min_requests=5, adapt_recency=False, adapt_headroom=False)
        mon, clock, signals, collector, tracker, engine, cc = make_monitor(cfg)
        for i in range(60):
            add_gpu_block(collector, tracker, f"b{i}", pinned=True)
        base = engine.weights.frequency
        drive(mon, clock, signals, [2] * 55 + [16] * 5)
        self.assertEqual(engine.weights.frequency, base)
        self.assertEqual(cc.headroom, 0.0)
        self.assertEqual(mon.state.label, HIGH_CONCURRENCY)  # still classifies


class TestInSimulator(unittest.TestCase):
    def test_monitor_runs_in_the_simulator_and_keeps_invariants(self):
        trace = generate_trace(WorkloadConfig(
            name="b", duration_s=30.0, arrival_rate=4.0, arrival="bursty", num_contexts=20,
            mean_context_blocks=8.0, max_context_blocks=32, seed=3,
        ))
        spec = ms_adaptive_spec("mon", monitor_config=MonitorConfig(min_requests=5))
        sim, result = run(trace, spec, toy_config())
        self.assertEqual(sim.check_invariants(), [])
        self.assertGreater(result.summary["requests"], 0)
        self.assertTrue(sim.policy.monitor.history)

    def test_disabled_monitor_matches_the_plain_engine(self):
        """With both adjustments off the monitor only observes: results are identical."""
        trace = generate_trace(WorkloadConfig(
            name="z", duration_s=30.0, arrival_rate=4.0, num_contexts=20,
            mean_context_blocks=8.0, max_context_blocks=32, seed=5,
        ))
        off = MonitorConfig(adapt_recency=False, adapt_headroom=False)
        _, plain = run(trace, ms_adaptive_spec("a"), toy_config())
        _, observed = run(trace, ms_adaptive_spec("a", monitor_config=off), toy_config())
        self.assertEqual(plain.summary, observed.summary)

    def test_spec_builds_independent_weights(self):
        from src.importance_engine import ImportanceWeights
        shared = ImportanceWeights()
        spec = ms_adaptive_spec("w", weights=shared, monitor_config=MonitorConfig())
        trace = generate_trace(WorkloadConfig(name="z", duration_s=5.0, num_contexts=5,
                                              mean_context_blocks=4.0, seed=1))
        sim, _ = run(trace, spec, toy_config())
        self.assertIsNot(sim.policy.engine.weights, shared)


if __name__ == "__main__":
    unittest.main()
