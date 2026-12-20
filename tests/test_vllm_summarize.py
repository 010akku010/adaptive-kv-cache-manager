"""Tests for src/vllm_ext/summarize.py (no vLLM needed)."""

import unittest

from src.vllm_ext.summarize import summarize


def row(config, seed, mean, p99=100.0, cached=0.5, stats=None):
    return {"config": config, "seed": seed, "policy_stats": stats,
            "summary": {"reuse_ttft_mean_ms": mean, "reuse_ttft_p50_ms": mean, "reuse_ttft_p99_ms": p99,
                        "cached_share": cached}}


class TestSummarize(unittest.TestCase):
    def test_paired_deltas_against_the_baseline(self):
        rows = [row("offload-lru", 0, 100.0), row("offload-lru", 1, 200.0),
                row("adaptive", 0, 90.0), row("adaptive", 1, 210.0)]
        text = summarize(rows)
        line = next(x for x in text.splitlines() if x.startswith("adaptive") and "%" in x)
        # differences -10 and +10 ms: mean 0; ratios -10 % and +5 %: mean -2.5 %; lower on one seed of two
        self.assertIn("0.0", line)
        self.assertIn("-2.5%", line)
        self.assertTrue(line.rstrip().endswith("1/2"))

    def test_a_rerun_replaces_the_earlier_row(self):
        rows = [row("offload-lru", 0, 100.0), row("offload-lru", 0, 50.0)]
        self.assertIn("50.0 ±0.0", summarize(rows))

    def test_only_common_seeds_are_paired(self):
        rows = [row("offload-lru", 0, 100.0), row("adaptive", 0, 80.0), row("adaptive", 1, 1000.0)]
        line = next(x for x in summarize(rows).splitlines() if x.startswith("adaptive") and "%" in x)
        self.assertIn("-20.0", line)
        self.assertTrue(line.rstrip().endswith("1/1"))

    def test_tier_counters_appear_only_for_stage_two_runs(self):
        plain = summarize([row("offload-lru", 0, 1.0), row("cost-aware", 0, 1.0, stats={"victims": 3})])
        self.assertNotIn("tier counters", plain)
        tier = summarize([row("adaptive", 0, 1.0, stats={"stored_int8": 4, "stored_full": 2})])
        self.assertIn("tier counters", tier)

    def test_no_baseline_no_paired_table(self):
        self.assertNotIn("Paired", summarize([row("adaptive", 0, 1.0)]))


if __name__ == "__main__":
    unittest.main()
