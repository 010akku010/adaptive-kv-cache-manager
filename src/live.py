"""
live.py -- the live dashboard: tier decisions as they are made.

The proposal's "live dashboard of real-time tier decisions". It shows the same
panels as the replay dashboard (``dashboard.py``) but fills them while the
system runs: each policy replays the trace in its own thread, paced so that
simulated time advances at ``speed`` simulated seconds per wall-clock second,
and the browser polls a small FastAPI server once a second for what is new.

    pip install -e ".[live]"            # fastapi + uvicorn
    python -m src.live --workload bursty --regime host-starved --speed 5
    # then open http://127.0.0.1:8000

Endpoints
---------
* ``GET /``           the dashboard page (``dashboard_template.html`` in live mode);
* ``GET /api/meta``   the run's fixed description (workload, pools, policies);
* ``GET /api/state``  what is new since the counts the client already holds:
  ``?since=[[samples, log], ...]`` (one pair per policy), returning the new
  per-second samples, the new decision-log entries and the totals so far;
* ``POST /api/stop``  stops the run early.

Pacing only delays the simulator between events; it never changes what the
simulator does, so a live run ends with exactly the results of an unpaced run
(``tests/test_live.py`` checks this). ``LiveSession`` holds all the logic and
does not import FastAPI, so it can be tested and reused without it.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections import deque
from dataclasses import replace
from typing import Any, Deque, Dict, List, Optional, Sequence

from src.dashboard import SUMMARY_KEYS, RecordingPolicy, render_html
from src.eventsim import EventSimulator, SimConfig
from src.experiment import (
    ALL_WORKLOADS,
    REAL_WORKLOAD,
    REGIMES,
    build_trace,
    extra_policy_specs,
    full_policy_specs,
    replay_data_available,
)
from src.hardware import load_profile
from src.placement import PlacementResult
from src.policies import CachePolicy, PolicyContext, PolicySpec

LIVE_LOG = 5000  # decision-log entries the server keeps per policy (the most recent)
DEFAULT_POLICIES = "Ours-ms+host+cm,EVICPRESS-style,Ladder 1,LRU+offload"


class Pacer:
    """Holds simulated time to ``speed`` x wall-clock time from a shared start."""

    def __init__(self, speed: float, stop: threading.Event) -> None:
        if not speed > 0:
            raise ValueError("speed must be positive (use math.inf for no pacing)")
        self.speed, self.stop = speed, stop
        self.start = time.monotonic()

    def wait_until(self, sim_t: float) -> None:
        if math.isinf(self.speed):
            return
        delay = self.start + sim_t / self.speed - time.monotonic()
        if delay > 0:
            self.stop.wait(delay)  # returns at once when the run is stopped


class _Stopped(Exception):
    """Raised inside a simulator thread to end its run early."""


class LiveRecorder(RecordingPolicy):
    """A ``RecordingPolicy`` that is paced and publishes each sample and decision as it happens."""

    def __init__(self, ctx: PolicyContext, inner: CachePolicy, run: "LiveRun", pacer: Pacer,
                 sample_s: float = 1.0) -> None:
        super().__init__(ctx, inner, sample_s)
        self.run, self.pacer = run, pacer

    def relieve(self) -> List[PlacementResult]:
        if self.pacer.stop.is_set():
            raise _Stopped()
        self.pacer.wait_until(self.ctx.clock.now())
        logged = len(self.log)
        results = super().relieve()
        self.run.add_log(self.log[logged:])
        del self.log[:]  # the run keeps the live window; nothing is capped by MAX_LOG
        return results

    def _sample(self, now: float) -> None:
        super()._sample(now)
        summary = self.sim.metrics.summary() if self.sim is not None else {}
        self.run.add_sample(self.samples[-1], {k: summary.get(k) for k in SUMMARY_KEYS}, now)


class LiveRun:
    """One policy's growing record. Written by its simulator thread, read by the server."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.samples: List[Dict[str, Any]] = []
        self.log: Deque[list] = deque(maxlen=LIVE_LOG)
        self.log_total = 0  # entries ever logged; the client's "since" counts against this
        self.summary: Dict[str, Any] = {k: None for k in SUMMARY_KEYS}
        self.now = 0.0
        self.done = False
        self.error: Optional[str] = None
        self.final: Optional[Dict[str, Any]] = None  # the full SimResult summary once finished
        self._lock = threading.Lock()

    def add_log(self, entries: Sequence[list]) -> None:
        if entries:
            with self._lock:
                self.log.extend(entries)
                self.log_total += len(entries)

    def add_sample(self, row: Dict[str, Any], summary: Dict[str, Any], now: float) -> None:
        with self._lock:
            self.samples.append(row)
            self.summary = summary
            self.now = now

    def finish(self, summary: Dict[str, Any]) -> None:
        with self._lock:
            self.final = summary
            self.summary = {k: summary.get(k) for k in SUMMARY_KEYS}

    def since(self, n_samples: int, n_log: int) -> Dict[str, Any]:
        with self._lock:
            first_kept = self.log_total - len(self.log)
            start = max(n_log, first_kept) - first_kept
            return {
                "name": self.name,
                "samples": self.samples[max(0, n_samples):],
                "log": list(self.log)[start:],
                "log_total": self.log_total,
                "summary": dict(self.summary),
                "now": self.now,
                "done": self.done,
                "error": self.error,
            }


class LiveSession:
    """Runs every policy on one trace, in parallel threads, and answers the dashboard's polls."""

    def __init__(self, workload: str, regime: str, policies: Sequence[str], speed: float = 5.0,
                 duration: Optional[float] = None, seed: int = 0, profile_file: Optional[str] = None,
                 sample_s: float = 1.0) -> None:
        specs = {s.name: s for s in full_policy_specs() + extra_policy_specs()}
        unknown = [p for p in policies if p not in specs]
        if unknown:
            raise ValueError(f"unknown policies {unknown}; choose from {sorted(specs)}")
        if not policies:
            raise ValueError("give at least one policy")
        if workload not in ALL_WORKLOADS:
            raise ValueError(f"unknown workload {workload!r}; choose from {sorted(ALL_WORKLOADS)}")
        wl = ALL_WORKLOADS[workload].with_seed(seed)
        if duration is not None:
            wl = replace(wl, duration_s=duration)
        config: SimConfig = REGIMES[regime]
        if profile_file:
            config = replace(config, profile=load_profile(profile_file))
        self.trace = build_trace(wl)
        self.config = config
        self.specs = [specs[p] for p in policies]
        self.sample_s = sample_s
        self.speed = speed
        self.stop_event = threading.Event()
        self.runs = [LiveRun(s.name) for s in self.specs]
        self.meta = {
            "live": True, "workload": workload, "regime": regime, "seed": seed,
            "duration_s": self.trace.config.duration_s, "warmup_s": config.warmup_s,
            "gpu_mb": config.gpu_pool_mb, "cpu_mb": config.cpu_pool_mb, "profile": config.profile.name,
            "high_watermark": 0.85, "low_watermark": 0.70, "requests": len(self.trace.requests),
            "speed": None if math.isinf(speed) else speed,
        }
        self._threads: List[threading.Thread] = []

    # -- running -------------------------------------------------------
    def start(self) -> None:
        if self._threads:
            raise RuntimeError("session already started")
        pacer = Pacer(self.speed, self.stop_event)  # one start time: all policies advance together
        for spec, run in zip(self.specs, self.runs):
            t = threading.Thread(target=self._run_one, args=(spec, run, pacer), name=f"live-{spec.name}", daemon=True)
            self._threads.append(t)
            t.start()

    def _run_one(self, spec: PolicySpec, run: LiveRun, pacer: Pacer) -> None:
        holder: Dict[str, LiveRecorder] = {}

        def build(ctx: PolicyContext) -> CachePolicy:
            holder["p"] = LiveRecorder(ctx, spec.build(ctx), run, pacer, self.sample_s)
            return holder["p"]

        try:
            sim = EventSimulator(self.trace, self.config, PolicySpec(spec.name, build))
            rec = holder["p"]
            rec.sim = sim
            result = sim.run()
            rec._sample(self.trace.config.duration_s)
            run.finish(result.summary)
        except _Stopped:
            run.error = "stopped"
        except Exception as exc:  # shown on the page instead of dying silently in a thread
            run.error = f"{type(exc).__name__}: {exc}"
        finally:
            run.done = True

    def stop(self) -> None:
        self.stop_event.set()

    def join(self, timeout: Optional[float] = None) -> None:
        for t in self._threads:
            t.join(timeout)

    @property
    def done(self) -> bool:
        return all(r.done for r in self.runs)

    # -- answering the page --------------------------------------------
    def initial_data(self) -> Dict[str, Any]:
        """The dashboard's DATA object before anything has run (live mode)."""
        return {**self.meta, "runs": [{"name": r.name, "summary": {k: None for k in SUMMARY_KEYS},
                                       "samples": [], "log": []} for r in self.runs]}

    def state(self, since: Optional[Sequence[Sequence[int]]] = None) -> Dict[str, Any]:
        since = list(since or [])
        runs = []
        for i, r in enumerate(self.runs):
            n_s, n_l = (since[i] if i < len(since) else (0, 0))
            runs.append(r.since(int(n_s), int(n_l)))
        running = [r.now for r in self.runs if not r.done]
        now = min(running) if running else max(r.now for r in self.runs)
        return {"now": now, "done": self.done, "runs": runs}


def parse_since(raw: Optional[str]) -> List[List[int]]:
    """``[[samples, log], ...]`` from the query string; anything malformed counts as nothing held."""
    if not raw:
        return []
    try:
        value = json.loads(raw)
        return [[max(0, int(a)), max(0, int(b))] for a, b in value]
    except (ValueError, TypeError):
        return []


def create_app(session: LiveSession):
    """The FastAPI app serving ``session``. Imported lazily: the core does not need FastAPI."""
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="KV cache manager - live dashboard")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return render_html(session.initial_data())

    @app.get("/api/meta")
    def meta() -> JSONResponse:
        return JSONResponse({**session.meta, "policies": [r.name for r in session.runs]})

    @app.get("/api/state")
    def state(since: Optional[str] = None) -> JSONResponse:
        return JSONResponse(session.state(parse_since(since)))

    @app.post("/api/stop")
    def stop() -> JSONResponse:
        session.stop()
        return JSONResponse({"stopped": True})

    return app


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Serve the live dashboard of tier decisions.")
    p.add_argument("--workload", default="bursty", choices=sorted(ALL_WORKLOADS))
    p.add_argument("--regime", default="host-starved", choices=sorted(REGIMES))
    p.add_argument("--policies", default=DEFAULT_POLICIES, help="comma list (at most 4 read well)")
    p.add_argument("--speed", type=float, default=5.0, help="simulated seconds per wall-clock second")
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile-file", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        p.error('the live dashboard needs FastAPI and uvicorn: pip install -e ".[live]"')
    if args.workload == REAL_WORKLOAD.name and not replay_data_available():
        p.error("the 'real' workload needs data/real/ (run: python scripts/fetch_traces.py)")
    names = [n.strip() for n in args.policies.split(",") if n.strip()]
    session = LiveSession(args.workload, args.regime, names, args.speed, args.duration, args.seed, args.profile_file)
    app = create_app(session)
    session.start()
    print(f"live dashboard: http://{args.host}:{args.port}  ({len(names)} policies, {args.speed:g}x)")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        session.stop()


if __name__ == "__main__":
    main()
