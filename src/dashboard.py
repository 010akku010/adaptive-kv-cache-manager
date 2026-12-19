"""
dashboard.py

The system dashboard: what the Workload Monitor sees, what the engine decides
and why, and what that does to memory and latency -- second by second, for
one or more policies replaying the same trace.

It runs the simulator with a recording wrapper around each policy and writes
ONE self-contained HTML file (no network, no install: open it in a browser).
The page replays the run: a time slider and a play button move a cursor
through it, and every panel shows the system up to that moment.

Panels
------
* headline numbers for the selected policy (mean / P99 reuse TTFT, recompute
  and compressed-read shares, GPU-time capacity in requests/s);
* GPU and host memory in use, with the shedding watermarks;
* the traffic class the Workload Monitor assigns (steady / bursty /
  long-context / high-concurrency);
* actions per second by kind (COMPRESS, MIGRATE, COMPRESS_MIGRATE, EVICT);
* mean TTFT per second for every policy (the comparison);
* the decision log at the cursor: block, action, Net Utility (ms), importance
  and memory pressure before -> after (our engine; baselines log actions only);
* a comparison table of all policies.

    python -m src.dashboard --workload bursty --regime host-starved \\
        --policies "Ours-ms+host+cm,EVICPRESS-style,Ladder 1,LRU+offload" \\
        --duration 300 --out results/dashboard.html

The recording only reads state; results are identical to an unrecorded run.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

from src.eventsim import EventSimulator, SimConfig
from src.experiment import ALL_WORKLOADS, REGIMES, build_trace, full_policy_specs
from src.hardware import load_profile
from src.placement import PlacementResult
from src.policies import CachePolicy, PolicyContext, PolicySpec
from src.workload_monitor import WorkloadMonitor

ACTIONS = ("COMPRESS", "MIGRATE", "COMPRESS_MIGRATE", "EVICT")
MAX_LOG = 20000  # decision-log entries kept per policy (the earliest are kept)
# Run totals shown in the headline tiles and the comparison table.
SUMMARY_KEYS = ("reuse_ttft_mean_ms", "reuse_ttft_p99_ms", "ttft_mean_ms", "recompute_ratio", "compressed_read_ratio",
                "gpu_hit_ratio", "capacity_rps", "oom_events", "forced_evictions", "compressions", "migrations",
                "compress_migrations", "evictions", "migrated_out_mb", "swapped_in_mb")


class RecordingPolicy:
    """Wraps a policy: forwards every call and records what it saw and did."""

    def __init__(self, ctx: PolicyContext, inner: CachePolicy, sample_s: float = 1.0) -> None:
        self.ctx, self.inner, self.sample_s = ctx, inner, sample_s
        self.name = inner.name
        # A monitor of our own, observation only (no engine, no adjustments), so
        # every policy's traffic is classified the same way.
        self.monitor = WorkloadMonitor(ctx.signals, ctx.clock, ctx.collector, ctx.tracker)
        self.sim: Optional[EventSimulator] = None
        self.samples: List[Dict[str, Any]] = []
        self.log: List[list] = []
        self._next_sample = 0.0
        self._window_actions = {a: 0 for a in ACTIONS}
        self._ttft_seen = 0
        self._last_snapshot = ctx.signals.snapshot()

    def relieve(self) -> List[PlacementResult]:
        now = self.ctx.clock.now()
        self.monitor.observe()
        pressure_before = self.ctx.tracker.gpu_pressure()
        results = self.inner.relieve()
        decisions = getattr(self.inner, "last_decisions", None)
        for i, r in enumerate(results):
            if r.executed_action in self._window_actions:
                self._window_actions[r.executed_action] += 1
            if len(self.log) < MAX_LOG and r.executed_action != "KEEP":
                d = decisions[i] if decisions is not None and i < len(decisions) else None
                self.log.append([
                    round(now, 2), r.block_id, r.requested_action, r.executed_action,
                    round(d.net_utility, 3) if d else None,
                    round(d.importance, 3) if d else None,
                    round(d.pressure_before if d else pressure_before, 3),
                    round(d.pressure_after, 3) if d else None,
                    r.fallback_reason,
                ])
        if now >= self._next_sample:
            self._sample(now)
            self._next_sample = now + self.sample_s
        return results

    def _sample(self, now: float) -> None:
        tracker, sim = self.ctx.tracker, self.sim
        snap = self.ctx.signals.snapshot()
        w = snap.minus(self._last_snapshot)
        self._last_snapshot = snap
        ttft: List[float] = []
        if sim is not None:
            ttft = sim.metrics.ttft_ms[self._ttft_seen:]
            self._ttft_seen = len(sim.metrics.ttft_ms)
        row: Dict[str, Any] = {
            "t": round(now, 2),
            "gpu": round(tracker.gpu.utilization, 4),
            "cpu": round(tracker.cpu.utilization, 4),
            "label": self.monitor.state.label,
            "requests": w.requests,
            "accesses": w.accesses,
            "recompute": round(w.recompute_ratio, 4),
            "compressed": round(w.compressed_ratio, 4),
            "ttft": round(statistics.fmean(ttft), 2) if ttft else None,
            **{a: n for a, n in self._window_actions.items()},
        }
        tuner = getattr(self.inner, "tuner", None)
        if tuner is not None:
            row["quality_penalty_ms"] = round(tuner.engine.params.quality_penalty_ms, 3)
            row["host_price"] = round(tuner.engine.params.cpu_price_multiplier, 3)
        self.samples.append(row)
        self._window_actions = {a: 0 for a in ACTIONS}


def record(trace, spec: PolicySpec, config: SimConfig, sample_s: float = 1.0) -> Dict[str, Any]:
    """Run one policy on ``trace`` with recording; returns its dashboard data."""
    holder: Dict[str, RecordingPolicy] = {}

    def build(ctx: PolicyContext) -> CachePolicy:
        holder["p"] = RecordingPolicy(ctx, spec.build(ctx), sample_s)
        return holder["p"]

    sim = EventSimulator(trace, config, PolicySpec(spec.name, build))
    rec = holder["p"]
    rec.sim = sim
    result = sim.run()
    rec._sample(trace.config.duration_s)
    s = result.summary
    return {"name": spec.name, "summary": {k: s.get(k) for k in SUMMARY_KEYS}, "samples": rec.samples, "log": rec.log}


def build_dashboard(workload: str, regime: str, policies: Sequence[str], duration: Optional[float] = None,
                    seed: int = 0, profile_file: Optional[str] = None, sample_s: float = 1.0) -> Dict[str, Any]:
    specs = {s.name: s for s in full_policy_specs()}
    unknown = [p for p in policies if p not in specs]
    if unknown:
        raise ValueError(f"unknown policies {unknown}; choose from {sorted(specs)}")
    wl = ALL_WORKLOADS[workload].with_seed(seed)
    if duration is not None:
        wl = replace(wl, duration_s=duration)
    config = REGIMES[regime]
    if profile_file:
        config = replace(config, profile=load_profile(profile_file))
    trace = build_trace(wl)
    runs = [record(trace, specs[p], config, sample_s) for p in policies]
    return {
        "workload": workload, "regime": regime, "seed": seed, "duration_s": trace.config.duration_s,
        "warmup_s": config.warmup_s, "gpu_mb": config.gpu_pool_mb, "cpu_mb": config.cpu_pool_mb,
        "profile": config.profile.name, "high_watermark": 0.85, "low_watermark": 0.70,
        "requests": len(trace.requests), "runs": runs,
    }


def render_html(data: Dict[str, Any]) -> str:
    template_path = os.path.join(os.path.dirname(__file__), "dashboard_template.html")
    with open(template_path, encoding="utf-8") as fh:
        template = fh.read()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return template.replace("/*__DATA__*/null", payload)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Write the replayable system dashboard (one HTML file).")
    p.add_argument("--workload", default="bursty", choices=sorted(ALL_WORKLOADS))
    p.add_argument("--regime", default="host-starved", choices=sorted(REGIMES))
    p.add_argument("--policies", default="Ours-ms+host+cm,EVICPRESS-style,Ladder 1,LRU+offload",
                   help="comma list (at most 4 read well)")
    p.add_argument("--duration", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile-file", default=None)
    p.add_argument("--out", default="results/dashboard.html")
    args = p.parse_args(argv)
    names = [n.strip() for n in args.policies.split(",") if n.strip()]
    data = build_dashboard(args.workload, args.regime, names, args.duration, args.seed, args.profile_file)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(render_html(data))
    for run in data["runs"]:
        s = run["summary"]
        print(f"{run['name']:<28} reuse TTFT {s['reuse_ttft_mean_ms']:8.1f} ms  log {len(run['log'])} actions")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
