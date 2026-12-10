"""Tests for real-trace replay (ShareGPT conversation structure + BurstGPT arrival timing)."""

import math
import os
import tempfile
import unittest
from collections import defaultdict
from dataclasses import replace

from src.experiment import ALL_WORKLOADS, build_trace
from src.hardware import DEFAULT_PROFILE, load_profile, save_profile
from src.realtrace import (
    REAL_WORKLOAD,
    Arrival,
    ReplayConfig,
    build_replay_trace,
    parse_burstgpt,
    parse_sharegpt,
    read_arrivals,
    read_conversations,
    replay_data_available,
    write_arrivals,
    write_conversations,
)
from src.trace import WORKLOADS, generate_trace


def words(n):
    return "abcd" * n  # exactly n tokens at 4 characters per token


class TestParseShareGPT(unittest.TestCase):
    def test_turns_pair_user_with_assistant(self):
        recs = [{"id": "a", "conversations": [
            {"from": "human", "value": words(10)}, {"from": "gpt", "value": words(30)},
            {"from": "human", "value": words(5)}, {"from": "gpt", "value": words(7)},
        ]}]
        self.assertEqual(parse_sharegpt(recs), [[(10, 30), (5, 7)]])

    def test_split_parts_are_joined_back_into_one_conversation(self):
        recs = [
            {"id": "x_0", "conversations": [{"from": "human", "value": words(1)}, {"from": "gpt", "value": words(2)}]},
            {"id": "x_1", "conversations": [{"from": "human", "value": words(3)}, {"from": "gpt", "value": words(4)}]},
            {"id": "y", "conversations": [{"from": "human", "value": words(5)}, {"from": "gpt", "value": words(6)}]},
        ]
        self.assertEqual(parse_sharegpt(recs), [[(1, 2), (3, 4)], [(5, 6)]])

    def test_leading_assistant_trailing_user_and_double_user_are_handled(self):
        recs = [{"id": "a", "conversations": [
            {"from": "gpt", "value": words(9)},  # no prompt before it: skipped
            {"from": "human", "value": words(2)}, {"from": "human", "value": words(3)},  # merged
            {"from": "gpt", "value": words(4)},
            {"from": "human", "value": words(8)},  # no reply: dropped
        ]}]
        self.assertEqual(parse_sharegpt(recs), [[(5, 4)]])

    def test_conversations_without_a_complete_turn_are_dropped(self):
        recs = [{"id": "a", "conversations": [{"from": "human", "value": "hi"}]}, {"id": "b"}]
        self.assertEqual(parse_sharegpt(recs), [])


class TestParseBurstGPT(unittest.TestCase):
    ROWS = [
        {"Timestamp": "20", "Model": "GPT-4", "Request tokens": "5", "Response tokens": "6", "Log Type": "API log"},
        {"Timestamp": "5", "Model": "ChatGPT", "Request tokens": "1", "Response tokens": "2",
         "Log Type": "Conversation log"},
        {"Timestamp": "9", "Model": "ChatGPT", "Request tokens": "3", "Response tokens": "0",
         "Log Type": "Conversation log"},
    ]

    def test_failed_requests_dropped_and_sorted(self):
        self.assertEqual(parse_burstgpt(self.ROWS), [Arrival(5.0, 1, 2), Arrival(20.0, 5, 6)])

    def test_filters(self):
        self.assertEqual(parse_burstgpt(self.ROWS, model="GPT-4"), [Arrival(20.0, 5, 6)])
        self.assertEqual(parse_burstgpt(self.ROWS, log_type="Conversation log"), [Arrival(5.0, 1, 2)])


class TestDerivedFiles(unittest.TestCase):
    def test_round_trip(self):
        convs = [[(10, 20), (3, 4)], [(7, 8)]]
        arrivals = [Arrival(1.0, 2, 3), Arrival(2.5, 4, 5)]
        with tempfile.TemporaryDirectory() as d:
            write_conversations(os.path.join(d, "c.json.gz"), convs, source="test")
            write_arrivals(os.path.join(d, "a.csv.gz"), arrivals)
            self.assertEqual(read_conversations(os.path.join(d, "c.json.gz")), convs)
            self.assertEqual(read_arrivals(os.path.join(d, "a.csv.gz")), arrivals)

    def test_calibrated_profile_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.json")
            save_profile(DEFAULT_PROFILE, path, measurements={"note": "kept for the report"})
            self.assertEqual(load_profile(path), DEFAULT_PROFILE)


class TestBuildReplayTrace(unittest.TestCase):
    # 30 conversations of 1-4 turns, and a steady but irregular arrival log.
    CONVS = [[(16 * (1 + i % 3) + 5, 40 + i) for _ in range(1 + i % 4)] for i in range(30)]
    TIMES = [float(i // 3) for i in range(3000)]  # three requests per logged second
    CFG = ReplayConfig(duration_s=100.0, target_rate=2.0, max_active_sessions=8, min_think_time_s=5.0)

    def build(self, cfg=None):
        return build_replay_trace(cfg or self.CFG, self.CONVS, self.TIMES)

    def test_deterministic_and_seed_dependent(self):
        self.assertEqual(self.build().requests, self.build().requests)
        self.assertNotEqual(self.build().requests, self.build(self.CFG.with_seed(1)).requests)

    def test_rate_and_time_window(self):
        trace = self.build()
        times = [r.time_s for r in trace.requests]
        self.assertEqual(len(times), 200)  # target_rate x duration, exactly
        self.assertEqual(times, sorted(times))
        self.assertTrue(all(0.0 <= t < 100.0 for t in times))

    def test_turns_are_sent_in_order_and_never_exceed_the_conversation(self):
        trace = self.build()
        per_ctx = defaultdict(list)
        for r in trace.requests:
            per_ctx[r.context_id].append(r)
        conv_of = {}
        for ctx, reqs in per_ctx.items():
            self.assertEqual(reqs[0].new_blocks, 0)  # a first turn adds only its initial context
            # Identify the conversation by its first reply length (unique per conversation here).
            conv_of[ctx] = next(c for c in self.CONVS if c[0][1] == reqs[0].output_tokens)
            self.assertLessEqual(len(reqs), len(conv_of[ctx]))
            self.assertEqual(trace.initial_blocks[ctx], math.ceil(conv_of[ctx][0][0] / 16))

    def test_context_growth_is_previous_reply_plus_new_prompt(self):
        convs = [[(20, 30), (10, 50), (16, 1)]]
        cfg = replace(self.CFG, max_active_sessions=1, min_think_time_s=0.0, target_rate=0.05)
        trace = build_replay_trace(cfg, convs, self.TIMES)
        r = trace.requests
        # tokens: 20 -> 20+30+10=60 -> 60+50+16=126 ; blocks: 2 -> 4 -> 8
        self.assertEqual(trace.initial_blocks[0], 2)
        self.assertEqual([x.new_blocks for x in r[:3]], [0, 2, 4])
        self.assertEqual([x.output_tokens for x in r[:3]], [30, 50, 1])
        self.assertEqual(r[3].context_id, 1)  # finished conversations make room for the next one

    def test_think_time_is_respected_when_other_sessions_are_free(self):
        cfg = replace(self.CFG, max_active_sessions=40)  # ~10 sessions busy at a time, 30 free
        trace = self.build(cfg)
        last = {}
        violations = 0
        for r in trace.requests:
            if r.context_id in last and r.time_s - last[r.context_id] < cfg.min_think_time_s:
                violations += 1
            last[r.context_id] = r.time_s
        self.assertLess(violations, 0.05 * len(trace.requests))

    def test_window_too_short_is_rejected(self):
        with self.assertRaises(ValueError):
            build_replay_trace(replace(self.CFG, target_rate=100.0), self.CONVS, self.TIMES[:50])

    def test_simulator_runs_on_a_replay_trace(self):
        from src.eventsim import EventSimulator
        from src.policies import ms_adaptive_spec
        from tests.helpers import toy_config

        sim = EventSimulator(self.build(), toy_config(), ms_adaptive_spec())
        result = sim.run()
        self.assertGreater(result.summary["requests"], 0)
        self.assertEqual(sim.check_invariants(), [])


class TestExperimentIntegration(unittest.TestCase):
    def test_build_trace_dispatches_on_workload_type(self):
        cfg = WORKLOADS["zipf"].with_seed(3)
        self.assertEqual(build_trace(cfg).requests, generate_trace(cfg).requests)
        self.assertIn("real", ALL_WORKLOADS)
        self.assertIsInstance(ALL_WORKLOADS["real"], ReplayConfig)

    @unittest.skipUnless(replay_data_available(), "data/real/ not prepared (scripts/fetch_traces.py)")
    def test_real_workload_builds_from_the_committed_data(self):
        trace = build_trace(REAL_WORKLOAD.with_seed(0))
        self.assertEqual(len(trace.requests), round(REAL_WORKLOAD.target_rate * REAL_WORKLOAD.duration_s))
        self.assertGreater(len(trace.initial_blocks), REAL_WORKLOAD.max_active_sessions)


if __name__ == "__main__":
    unittest.main()
