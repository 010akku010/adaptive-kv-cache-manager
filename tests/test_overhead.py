"""Smoke test for the decision-engine overhead benchmark."""

import unittest

from src.costmodel import MsParams
from src.overhead import build, measure


class TestOverhead(unittest.TestCase):
    def test_setup_is_under_pressure_and_a_step_sheds_to_the_low_watermark(self):
        _, controller = build(200, MsParams())
        self.assertAlmostEqual(controller.tracker.gpu.utilization, 0.9, places=6)
        actions = controller.step()
        self.assertGreater(len(actions), 0)
        self.assertLessEqual(controller.tracker.gpu.utilization, 0.70 + 1e-9)

    def test_measure_reports_positive_timings(self):
        row = measure(200, MsParams(compress_migrate=True, cpu_price_multiplier=2.0), repeats=1)
        self.assertEqual(row["blocks"], 200)
        for key in ("score_us_per_block", "rank_us_per_block", "shed_step_ms", "shed_us_per_action"):
            self.assertGreater(row[key], 0.0)


if __name__ == "__main__":
    unittest.main()
