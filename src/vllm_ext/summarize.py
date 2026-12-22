"""
summarize.py -- tables for the vLLM replay results (no vLLM needed).

    python -m src.vllm_ext.summarize results/vllm/vllm_real_05b_run6.json --baseline offload-lru

Per configuration: reuse TTFT mean / P50 / P99 and the share of reused prompt
tokens served from cache, as mean +/- std over seeds; then each configuration
against the baseline on the same seeds (paired: mean of per-seed differences,
and on how many seeds it was lower). Tier counters from ``policy_stats`` when
the run recorded them.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List

METRICS = (("reuse_ttft_mean_ms", "mean", 1), ("reuse_ttft_p50_ms", "P50", 1), ("reuse_ttft_p99_ms", "P99", 0),
           ("cached_share", "cached", 3))
SERVING = (("throughput_tok_s", "tok/s", 1), ("e2e_mean_ms", "e2e mean (ms)", 0), ("gpu_util_mean", "GPU util %", 1))
GPU_KEYS = ("victims", "victims_with_host_copy", "dead_victims", "fallbacks", "hits", "mean_usage",
            "mean_resident_blocks", "choose_s", "hook_s")
TIER_KEYS = ("stored_full", "stored_int8", "skipped", "evicted", "loaded_full", "loaded_int8", "allocation_failures",
             "manager_s")


def _ms(values: List[float], d: int) -> str:
    if not values:
        return "-"
    m = statistics.fmean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{m:.{d}f} ±{s:.{d}f}"


def summarize(rows: List[Dict[str, Any]], baseline: str = "offload-lru") -> str:
    by_cfg: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_cfg[r["config"]][r["seed"]] = r  # a re-run of the same (config, seed) replaces the earlier one
    seeds = sorted({s for c in by_cfg.values() for s in c})
    out = [f"Reuse TTFT (ms) and cached share, mean ± std over seeds {seeds}", ""]
    head = f"{'config':<15}" + "".join(f"{label:>18}" for _, label, _ in METRICS)
    out += [head, "-" * len(head)]
    for cfg, runs in by_cfg.items():
        cells = []
        for key, _, d in METRICS:
            vals = [r["summary"][key] for r in runs.values() if r["summary"].get(key) is not None]
            cells.append(f"{_ms(vals, d):>18}")
        out.append(f"{cfg:<15}" + "".join(cells))
    base = by_cfg.get(baseline)
    if base:
        out += ["", f"Paired against {baseline} on the same seeds (negative = faster)", ""]
        head = f"{'config':<15}{'Δmean (ms)':>14}{'Δmean %':>10}{'ΔP99 (ms)':>12}{'lower mean':>12}"
        out += [head, "-" * len(head)]
        for cfg, runs in by_cfg.items():
            if cfg == baseline:
                continue
            common = sorted(set(runs) & set(base))
            if not common:
                continue
            dm = [runs[s]["summary"]["reuse_ttft_mean_ms"] - base[s]["summary"]["reuse_ttft_mean_ms"] for s in common]
            dp = [runs[s]["summary"]["reuse_ttft_mean_ms"] / base[s]["summary"]["reuse_ttft_mean_ms"] - 1 for s in common]
            d99 = [runs[s]["summary"]["reuse_ttft_p99_ms"] - base[s]["summary"]["reuse_ttft_p99_ms"] for s in common]
            wins = sum(x < 0 for x in dm)
            out.append(f"{cfg:<15}{statistics.fmean(dm):>14.1f}{100 * statistics.fmean(dp):>9.1f}%"
                       f"{statistics.fmean(d99):>12.0f}{f'{wins}/{len(common)}':>12}")
    serving = {cfg: runs for cfg, runs in by_cfg.items()
               if any(r["summary"].get("throughput_tok_s") is not None for r in runs.values())}
    if serving:
        out += ["", "Serving: output throughput, end-to-end latency, GPU utilization (mean ± std over seeds)", ""]
        head = f"{'config':<15}" + "".join(f"{label:>18}" for _, label, _ in SERVING)
        out += [head, "-" * len(head)]
        for cfg, runs in serving.items():
            cells = []
            for key, _, d in SERVING:
                vals = [r["summary"][key] for r in runs.values() if r["summary"].get(key) is not None]
                cells.append(f"{_ms(vals, d):>18}")
            out.append(f"{cfg:<15}" + "".join(cells))
    gpu = {cfg: [r["gpu_policy_stats"] for r in runs.values() if r.get("gpu_policy_stats")]
           for cfg, runs in by_cfg.items()}
    gpu = {c: g for c, g in gpu.items() if g}
    if gpu:
        out += ["", "Stage-3 GPU-tier counters (mean over seeds)", ""]
        head = f"{'config':<15}" + "".join(f"{k:>14}" for k in GPU_KEYS)
        out += [head, "-" * len(head)]
        for cfg, stats in gpu.items():
            cells = [f"{statistics.fmean(s.get(k, 0) or 0 for s in stats):>14.3f}" for k in GPU_KEYS]
            out.append(f"{cfg:<15}" + "".join(cells))
    tiers = {cfg: [r["policy_stats"] for r in runs.values() if r.get("policy_stats")] for cfg, runs in by_cfg.items()}
    tiers = {c: t for c, t in tiers.items() if t and any(k in t[0] for k in TIER_KEYS)}
    if tiers:
        out += ["", "Stage-2 tier counters (mean over seeds)", ""]
        head = f"{'config':<15}" + "".join(f"{k:>14}" for k in TIER_KEYS)
        out += [head, "-" * len(head)]
        for cfg, stats in tiers.items():
            cells = [f"{statistics.fmean(s.get(k, 0) or 0 for s in stats):>14.1f}" for k in TIER_KEYS]
            out.append(f"{cfg:<15}" + "".join(cells))
    return "\n".join(out)


def main(argv=None) -> None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")  # ± and Δ, also on a Windows console
    p = argparse.ArgumentParser(description="Summarize vLLM replay results.")
    p.add_argument("path")
    p.add_argument("--baseline", default="offload-lru")
    args = p.parse_args(argv)
    with open(args.path) as fh:
        print(summarize(json.load(fh), args.baseline))


if __name__ == "__main__":
    main()
