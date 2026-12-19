"""Tests for the GPU queue model and the throughput metrics."""

import unittest

from src.experiment import scale_load
from src.metrics import SimMetrics
from src.realtrace import ReplayConfig
from src.trace import Request, WorkloadConfig
from tests.helpers import NULL_POLICY, make_trace, run, toy_config


def two_simultaneous_requests():
    # Toy profile: 16-token block = 10 ms of prefill, no fixed overhead.
    # Request 0: new conversation, 2 initial + 1 new block -> 30 ms of GPU work.
    # Request 1: new conversation, 1 initial + 1 new block -> 20 ms, arrives at the same instant.
    return make_trace([Request(0, 0.0, 0, 1, 1), Request(1, 0.0, 1, 1, 1)], [2, 1], duration_s=3.0)


class TestQueueModel(unittest.TestCase):
    def test_without_queue_requests_do_not_wait(self):
        _, result = run(two_simultaneous_requests(), NULL_POLICY, toy_config())
        s = result.summary
        self.assertAlmostEqual(s["ttft_p99_ms"], 30.0)
        self.assertEqual(s["queue_wait_mean_ms"], 0.0)

    def test_with_queue_the_second_request_waits_for_the_first(self):
        _, result = run(two_simultaneous_requests(), NULL_POLICY, toy_config(gpu_queue=True))
        s = result.summary
        self.assertAlmostEqual(s["ttft_mean_ms"], (30.0 + 50.0) / 2)
        self.assertAlmostEqual(s["queue_wait_mean_ms"], 15.0)
        self.assertAlmostEqual(s["queue_wait_p99_ms"], 30.0)

    def test_throughput_metrics(self):
        _, result = run(two_simultaneous_requests(), NULL_POLICY, toy_config(gpu_queue=True, ttft_slo_ms=40.0))
        s = result.summary
        self.assertAlmostEqual(s["gpu_busy_ms"], 50.0)
        self.assertAlmostEqual(s["capacity_rps"], 40.0)  # 2 requests per 50 ms of GPU time
        self.assertAlmostEqual(s["offered_rps"], round(2 / 3, 3))
        self.assertAlmostEqual(s["compute_load"], round(0.05 / 3, 4))
        self.assertAlmostEqual(s["slo_attainment"], 0.5)  # 30 ms meets 40 ms; 50 ms does not
        self.assertAlmostEqual(s["goodput_rps"], round(1 / 3, 3))

    def test_queue_is_idle_again_after_a_gap(self):
        trace = make_trace([Request(0, 0.0, 0, 1, 1), Request(1, 1.0, 1, 1, 1)], [2, 1], duration_s=3.0)
        _, result = run(trace, NULL_POLICY, toy_config(gpu_queue=True))
        self.assertEqual(result.summary["queue_wait_mean_ms"], 0.0)

    def test_metrics_without_a_window_report_zero_rates(self):
        m = SimMetrics()
        m.record_request(10.0, False)
        s = m.summary()
        self.assertEqual((s["offered_rps"], s["goodput_rps"], s["compute_load"]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(s["capacity_rps"], 100.0)


class TestLoadScaling(unittest.TestCase):
    def test_scales_synthetic_and_replay_rates(self):
        self.assertAlmostEqual(scale_load(WorkloadConfig(arrival_rate=5.0), 1.5).arrival_rate, 7.5)
        self.assertAlmostEqual(scale_load(ReplayConfig(target_rate=2.0), 2.0).target_rate, 4.0)
        with self.assertRaises(ValueError):
            scale_load(WorkloadConfig(), 0.0)


if __name__ == "__main__":
    unittest.main()
