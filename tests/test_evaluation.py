"""
Tests for the Review 1 scenario sweep (src/scenarios.py) and evaluation
harness (src/evaluate.py). These are lightweight sanity/regression tests
on the synthetic simulation -- they check structural properties (every
scenario produces a result for every policy, ratios sum to 1, pressure
ordering behaves as expected) rather than asserting exact numbers, since
the underlying formulas are expected to be tuned over time.

Run with:
    python -m unittest discover -s tests -v
"""

import unittest

from src.evaluate import run_full_comparison, run_scenario
from src.scenarios import SCENARIOS, get_scenario
from src.simulator import build_hot_cold_workload, build_synthetic_workload


class TestScenarios(unittest.TestCase):
    def test_four_scenarios_defined(self):
        self.assertEqual(len(SCENARIOS), 4)
        keys = {s.key for s in SCENARIOS}
        self.assertEqual(
            keys,
            {"low_pressure", "medium_pressure", "high_pressure", "hot_cold_mixed"},
        )

    def test_get_scenario_looks_up_by_key(self):
        scenario = get_scenario("high_pressure")
        self.assertEqual(scenario.key, "high_pressure")

    def test_get_scenario_raises_on_unknown_key(self):
        with self.assertRaises(KeyError):
            get_scenario("does-not-exist")

    def test_pressure_scenarios_are_ordered_low_to_high(self):
        low = get_scenario("low_pressure").config.target_gpu_fill_ratio
        medium = get_scenario("medium_pressure").config.target_gpu_fill_ratio
        high = get_scenario("high_pressure").config.target_gpu_fill_ratio
        self.assertLess(low, medium)
        self.assertLess(medium, high)

    def test_hot_cold_workload_is_bimodal(self):
        scenario = get_scenario("hot_cold_mixed")
        specs = build_hot_cold_workload(scenario.config)
        hot = [s for s in specs if s["access_count"] >= 25]
        cold = [s for s in specs if s["access_count"] <= 3]
        # Every block should land clearly in the hot or cold bucket --
        # that separation is the point of this workload.
        self.assertEqual(len(hot) + len(cold), len(specs))
        self.assertGreater(len(hot), 0)
        self.assertGreater(len(cold), 0)

    def test_synthetic_workload_is_reproducible(self):
        config = SCENARIOS[0].config
        first = build_synthetic_workload(config)
        second = build_synthetic_workload(config)
        self.assertEqual([b["block_id"] for b in first], [b["block_id"] for b in second])
        self.assertAlmostEqual(first[0]["size_mb"], second[0]["size_mb"])


class TestEvaluationHarness(unittest.TestCase):
    def test_run_scenario_covers_all_four_policies(self):
        results = run_scenario(get_scenario("medium_pressure"))
        policies = {r["policy"] for r in results}
        self.assertEqual(
            policies, {"Ours (Adaptive)", "FIFO", "LRU", "MTDS-static"}
        )

    def test_full_comparison_covers_all_scenarios_and_policies(self):
        results = run_full_comparison()
        # 4 scenarios x 4 policies = 16 result rows.
        self.assertEqual(len(results), 16)
        for r in results:
            s = r["summary"]
            total_ratio = s["gpu_hit_ratio"] + s["cpu_hit_ratio"] + s["miss_ratio"]
            # Each ratio is independently rounded to 4dp in summary(), so
            # the sum can be off by a few 1e-4 units of rounding noise.
            self.assertAlmostEqual(total_ratio, 1.0, places=3)
            self.assertGreaterEqual(s["requests"], 0)

    def test_low_pressure_favors_keep_over_disruptive_actions(self):
        """
        Sanity check on the *shape* of the result, not exact numbers:
        under low GPU pressure, the adaptive engine should not be
        migrating/evicting the majority of blocks -- KEEP should be the
        dominant action.
        """
        results = run_scenario(get_scenario("low_pressure"))
        ours = next(r for r in results if r["policy"] == "Ours (Adaptive)")
        actions = ours["summary"]["actions"]
        total_actions = sum(actions.values())
        self.assertGreater(actions["KEEP"] / total_actions, 0.5)

    def test_high_pressure_produces_non_keep_actions(self):
        """
        Under high GPU pressure, at least one non-KEEP action should be
        taken -- otherwise the engine isn't actually responding to
        pressure, which would defeat the project's core claim.
        """
        results = run_scenario(get_scenario("high_pressure"))
        ours = next(r for r in results if r["policy"] == "Ours (Adaptive)")
        actions = ours["summary"]["actions"]
        non_keep = actions["MIGRATE"] + actions["COMPRESS"] + actions["EVICT"]
        self.assertGreater(non_keep, 0)

    def test_compress_action_is_actually_reachable(self):
        """
        Regression test for the Review 1 finding that COMPRESS was
        mathematically dominated by EVICT for every block (see
        reports/REVIEW1_RESULTS.md, Section 3). After retuning, COMPRESS
        must be selected at least once somewhere in the scenario sweep.
        """
        results = run_full_comparison()
        ours = [r for r in results if r["policy"] == "Ours (Adaptive)"]
        total_compress = sum(r["summary"]["actions"]["COMPRESS"] for r in ours)
        self.assertGreater(total_compress, 0)

    def test_adaptive_engine_beats_or_matches_baselines_on_miss_ratio(self):
        """
        Under real pressure, the adaptive engine should not have a worse
        miss (full-recompute) ratio than the best of FIFO/LRU/MTDS-static
        -- this was the headline gap identified in the first Review 1
        evaluation pass and is the main thing the retuning targeted.
        """
        for key in ["medium_pressure", "high_pressure", "hot_cold_mixed"]:
            results = run_scenario(get_scenario(key))
            by_policy = {r["policy"]: r for r in results}
            ours_miss = by_policy["Ours (Adaptive)"]["summary"]["miss_ratio"]
            baseline_miss = min(
                by_policy[p]["summary"]["miss_ratio"] for p in ["FIFO", "LRU", "MTDS-static"]
            )
            self.assertLessEqual(ours_miss, baseline_miss + 1e-9, f"scenario={key}")

    def test_mtds_static_is_uniform_within_each_scenario(self):
        """MTDS-static must apply exactly one action to every block in a
        given run -- that uniformity is the documented baseline limitation."""
        for scenario in SCENARIOS:
            results = run_scenario(scenario)
            mtds = next(r for r in results if r["policy"] == "MTDS-static")
            non_zero_actions = [k for k, v in mtds["summary"]["actions"].items() if v > 0]
            self.assertLessEqual(len(non_zero_actions), 1, f"scenario={scenario.key}")


if __name__ == "__main__":
    unittest.main()
