"""Tests for the tuner's host-memory price rule (dual ascent on host evictions)."""

import unittest

from src.costmodel import MsParams
from src.policies import ms_adaptive_spec
from src.trace import WorkloadConfig, generate_trace
from src.tuner import TunerConfig
from tests.helpers import run, toy_config
from tests.test_tuner import feed, make_tuner


class TestHostPriceRule(unittest.TestCase):
    def setUp(self):
        self.cfg = TunerConfig(adapt_tau=False, adapt_watermarks=False, adapt_quality=False,
                               adapt_host_price=True, max_host_eviction_ratio=0.02)
        self.tuner, self.engine, _, self.signals, _ = make_tuner(self.cfg, params=MsParams(cpu_price_multiplier=1.0))

    def step(self, host_evictions, accesses=100):
        feed(self.signals, accesses=accesses)
        for _ in range(host_evictions):
            self.signals.record_cpu_eviction()
        return self.tuner.step()

    def test_over_budget_raises_the_price(self):
        rec = self.step(5)  # 0.05 per read > 0.02
        self.assertAlmostEqual(self.engine.params.cpu_price_multiplier, 1.5)
        self.assertAlmostEqual(rec.cpu_price_multiplier, 1.5)
        self.assertTrue(any("over budget" in r for r in rec.reasons))

    def test_well_under_budget_lowers_it(self):
        self.step(0)
        self.assertAlmostEqual(self.engine.params.cpu_price_multiplier, 1.0 / 1.15)

    def test_dead_band_and_thin_windows_change_nothing(self):
        self.assertEqual(self.step(2).reasons, ())  # 0.02: not over, not under 0.01
        self.assertEqual(self.step(10, accesses=20).reasons, ())  # below min_accesses
        self.assertEqual(self.engine.params.cpu_price_multiplier, 1.0)

    def test_starts_from_zero_and_stays_in_range(self):
        tuner, engine, _, signals, _ = make_tuner(self.cfg, params=MsParams(cpu_price_multiplier=0.0))
        feed(signals)
        for _ in range(50):
            signals.record_cpu_eviction()
        tuner.step()
        self.assertAlmostEqual(engine.params.cpu_price_multiplier, 0.05 * 1.5)
        for _ in range(100):
            feed(signals)
            tuner.step()
        self.assertAlmostEqual(engine.params.cpu_price_multiplier, self.cfg.host_price_min)
        for _ in range(100):
            feed(signals)
            for _ in range(50):
                signals.record_cpu_eviction()
            tuner.step()
        self.assertAlmostEqual(engine.params.cpu_price_multiplier, self.cfg.host_price_max)

    def test_off_by_default(self):
        tuner, engine, _, signals, _ = make_tuner(TunerConfig(adapt_tau=False), params=MsParams(cpu_price_multiplier=1.0))
        feed(signals)
        for _ in range(50):
            signals.record_cpu_eviction()
        tuner.step()
        self.assertEqual(engine.params.cpu_price_multiplier, 1.0)

    def test_rejects_bad_config(self):
        for bad in (dict(max_host_eviction_ratio=1.5), dict(host_slack=1.0), dict(host_raise_factor=1.0),
                    dict(host_price_min=0.0), dict(host_price_min=5.0, host_price_max=1.0)):
            with self.assertRaises(ValueError):
                TunerConfig(**bad)


class TestHostPriceInTheSimulator(unittest.TestCase):
    def test_a_starved_host_drives_the_price_up(self):
        trace = generate_trace(WorkloadConfig(
            name="z", duration_s=120.0, arrival_rate=6.0, num_contexts=40,
            mean_context_blocks=8.0, max_context_blocks=32, seed=3,
        ))
        spec = ms_adaptive_spec("host-dual", tuner_config=TunerConfig(adapt_host_price=True))
        sim, result = run(trace, spec, toy_config(gpu_pool_mb=40.0, cpu_pool_mb=8.0))
        self.assertEqual(sim.check_invariants(), [])
        tuner = sim.policy.tuner
        self.assertGreater(result.summary["cpu_evictions"], 0)
        self.assertGreater(max(r.cpu_price_multiplier for r in tuner.history), 0.0)


if __name__ == "__main__":
    unittest.main()
