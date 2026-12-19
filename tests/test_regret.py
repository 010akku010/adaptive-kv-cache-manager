"""Rule 5 of the tuner: importance weights corrected from action outcomes (the proposal's regret rule)."""

import unittest

from src.policies import ms_adaptive_spec
from src.signals import Signals
from src.tuner import TunerConfig
from tests.helpers import make_trace, run, toy_config
from tests.test_tuner import make_tuner

REGRET = TunerConfig(adapt_quality=False, adapt_watermarks=False, adapt_weights=True, min_actions=10)


def act(signals, clock, n, action, read_back):
    """``n`` actions, of which ``read_back`` have their block read 1 s later."""
    for i in range(n):
        signals.record_action(f"{action}{i}", action, clock.now())
    clock.advance(1.0)
    for i in range(read_back):
        signals.record_block_read(f"{action}{i}", clock.now())


class TestRegretSignals(unittest.TestCase):
    def test_read_inside_the_window_is_a_regret(self):
        s = Signals(regret_window_s=10.0)
        s.record_action("a", "MIGRATE", 0.0)
        s.record_action("b", "COMPRESS_MIGRATE", 0.0)
        s.record_action("c", "COMPRESS", 0.0)
        s.record_block_read("a", 5.0)
        s.record_block_read("b", 15.0)  # too late: not a regret
        s.record_block_read("c", 1.0)
        snap = s.snapshot()
        self.assertEqual((snap.migrations, snap.migration_regrets), (2, 1))
        self.assertEqual((snap.compressions, snap.compression_regrets), (1, 1))

    def test_only_the_first_read_counts_and_keep_is_ignored(self):
        s = Signals()
        s.record_action("a", "EVICT", 0.0)
        s.record_action("k", "KEEP", 0.0)
        s.record_block_read("a", 1.0)
        s.record_block_read("a", 2.0)
        s.record_block_read("k", 1.0)
        snap = s.snapshot()
        self.assertEqual((snap.evictions, snap.eviction_regrets, snap.migrations), (1, 1, 0))

    def test_old_actions_are_forgotten(self):
        s = Signals(regret_window_s=1.0)
        s.record_action("a", "MIGRATE", 0.0)
        s.record_action("b", "MIGRATE", 5.0)  # prunes "a"
        self.assertNotIn("a", s._recent)


class TestRegretRule(unittest.TestCase):
    def test_read_back_migrations_raise_the_migration_weight(self):
        tuner, engine, _, signals, clock = make_tuner(REGRET)
        tuner.maybe_step()
        act(signals, clock, 20, "MIGRATE", 10)  # 50 % regrets > 25 % target
        clock.advance(10.0)
        rec = tuner.step()
        self.assertAlmostEqual(engine.weights.migration_cost, 1.25)
        self.assertAlmostEqual(rec.migration_weight, 1.25)
        self.assertTrue(any("migration-cost weight" in r for r in rec.reasons))

    def test_weight_relaxes_home_and_is_capped(self):
        tuner, engine, _, signals, clock = make_tuner(REGRET)
        for _ in range(10):
            act(signals, clock, 20, "MIGRATE", 20)
            tuner.step()
        self.assertAlmostEqual(engine.weights.migration_cost, REGRET.migration_weight_max)
        for _ in range(20):
            act(signals, clock, 20, "MIGRATE", 0)
            tuner.step()
        self.assertAlmostEqual(engine.weights.migration_cost, 1.0)

    def test_read_back_compressions_lower_the_compression_weight(self):
        tuner, engine, _, signals, clock = make_tuner(REGRET)
        act(signals, clock, 20, "COMPRESS", 15)
        tuner.step()
        self.assertAlmostEqual(engine.weights.compression_benefit, 1 / 1.25)

    def test_too_few_actions_change_nothing(self):
        tuner, engine, _, signals, clock = make_tuner(REGRET)
        act(signals, clock, 5, "MIGRATE", 5)
        tuner.step()
        self.assertEqual(engine.weights.migration_cost, 1.0)

    def test_off_by_default(self):
        self.assertFalse(TunerConfig().adapt_weights)

    def test_simulator_reports_actions_to_the_signals(self):
        spec = ms_adaptive_spec("t", tuner_config=REGRET)
        from src.trace import Request
        reqs = [Request(i, 0.2 * i, i % 4, 2, 4) for i in range(40)]
        sim, _ = run(make_trace(reqs, [8, 8, 8, 8]), spec, toy_config(gpu_pool_mb=12.0, cpu_pool_mb=100.0))
        snap = sim.signals.snapshot()
        self.assertGreater(snap.migrations + snap.evictions + snap.compressions, 0)


if __name__ == "__main__":
    unittest.main()
