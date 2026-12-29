"""The live dashboard (src/live.py): pacing never changes results, and polls return exactly what is new."""

import math
import threading
import time
import unittest
from dataclasses import replace

from src.dashboard import record, render_html
from src.experiment import ALL_WORKLOADS, REGIMES, build_trace, full_policy_specs
from src.live import LIVE_LOG, LiveRun, LiveSession, Pacer, parse_since

POLICIES = ["Ours-ms+host+cm", "LRU+offload"]


DURATION = 90.0  # long enough for memory pressure, so every policy acts


def session(speed=math.inf, duration=DURATION, policies=POLICIES):
    return LiveSession("bursty", "host-starved", policies, speed=speed, duration=duration, seed=0)


class TestLiveSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.done = session()  # one unpaced run, shared by the tests that only read it
        cls.done.start()
        cls.done.join(300)

    def test_unpaced_live_run_matches_the_replay_recording(self):
        s = self.done
        self.assertTrue(s.done)
        specs = {p.name: p for p in full_policy_specs()}
        trace = build_trace(replace(ALL_WORKLOADS["bursty"].with_seed(0), duration_s=DURATION))
        for run in s.runs:
            self.assertIsNone(run.error)
            ref = record(trace, specs[run.name], REGIMES["host-starved"])
            self.assertEqual(run.summary, ref["summary"])
            self.assertEqual(run.samples, ref["samples"])
            self.assertTrue(0 < run.log_total <= LIVE_LOG)  # short run: both logs hold every entry
            self.assertEqual(list(run.log), ref["log"])

    def test_polls_return_only_what_is_new(self):
        s = self.done
        full = s.state()
        counts = [[len(r["samples"]), r["log_total"]] for r in full["runs"]]
        self.assertTrue(full["done"])
        self.assertTrue(all(c[0] > 0 for c in counts))
        again = s.state(counts)
        for r in again["runs"]:
            self.assertEqual((r["samples"], r["log"]), ([], []))
        part = s.state([[c[0] - 3, c[1] - 2] for c in counts])
        for r in part["runs"]:
            self.assertEqual((len(r["samples"]), len(r["log"])), (3, 2))

    def test_pacing_holds_simulated_time_to_wall_clock(self):
        s = session(speed=20.0, duration=600.0, policies=["LRU+offload"])
        began = time.monotonic()  # before the pacer's own start, so elapsed is never too short
        s.start()
        time.sleep(1.0)
        now = s.state()["now"]
        elapsed = time.monotonic() - began  # measured: a busy machine sleeps longer than asked
        s.stop()
        s.join(10)
        self.assertLessEqual(now, 20.0 * elapsed + 2.0)  # at most ~speed x elapsed (plus one sample)
        self.assertTrue(s.done)
        self.assertEqual(s.runs[0].error, "stopped")

    def test_initial_page_is_in_live_mode(self):
        html = render_html(session().initial_data())
        self.assertIn('"live":true', html)
        self.assertIn("startLive", html)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            session(policies=["no such policy"])
        with self.assertRaises(ValueError):
            session(policies=[])
        with self.assertRaises(ValueError):
            Pacer(0.0, threading.Event())


class TestLiveRun(unittest.TestCase):
    def test_log_keeps_the_most_recent_entries(self):
        r = LiveRun("x")
        r.add_log([[i] for i in range(LIVE_LOG + 10)])
        self.assertEqual(r.log_total, LIVE_LOG + 10)
        self.assertEqual(r.since(0, 0)["log"][0], [10])  # older entries are gone
        self.assertEqual(r.since(0, LIVE_LOG + 5)["log"], [[i] for i in range(LIVE_LOG + 5, LIVE_LOG + 10)])

    def test_parse_since(self):
        self.assertEqual(parse_since("[[3, 4], [0, 1]]"), [[3, 4], [0, 1]])
        self.assertEqual(parse_since("[[-1, 2]]"), [[0, 2]])
        for junk in (None, "", "x", "[1]", "[[1]]"):
            self.assertEqual(parse_since(junk), [])


class TestLiveApp(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient  # noqa: F401
        except ImportError:
            self.skipTest("fastapi (and httpx) not installed")

    def test_endpoints(self):
        from fastapi.testclient import TestClient

        from src.live import create_app
        s = session()
        client = TestClient(create_app(s))
        self.assertIn("startLive", client.get("/").text)
        self.assertEqual(client.get("/api/meta").json()["policies"], POLICIES)
        s.start()
        s.join(120)
        st = client.get("/api/state", params={"since": "[[0,0],[0,0]]"}).json()
        self.assertTrue(st["done"])
        self.assertEqual(len(st["runs"]), 2)
        self.assertTrue(client.post("/api/stop").json()["stopped"])


if __name__ == "__main__":
    unittest.main()
