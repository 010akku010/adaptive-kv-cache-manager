"""
paired.py -- every configuration against a baseline (default offload-lru), pooling the seeds of
several vLLM replay files, with a 95 % t interval on the per-seed difference.

    python -m src.vllm_ext.paired results/vllm/vllm_real_05b_run9_g512.json results/vllm/vllm_real_05b_run10_g512.json
    python -m src.vllm_ext.paired --baseline base-mtds results/vllm/vllm_real_05b_run13.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from typing import Dict, List, Tuple

# t(0.975, df) for small df
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
     11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
     20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
     29: 2.045, 30: 2.042}
T_ABOVE_30 = 2.042  # conservative: the true value is smaller beyond 30 degrees of freedom
KEYS = ("reuse_ttft_mean_ms", "reuse_ttft_p50_ms", "reuse_ttft_p99_ms", "e2e_mean_ms", "throughput_tok_s")


def paired(paths: List[str], baseline: str = "offload-lru") -> str:
    rows: Dict[Tuple[str, int], dict] = {}
    order: List[str] = []
    for p in paths:
        with open(p) as fh:
            for r in json.load(fh):
                rows[(r["config"], r["seed"])] = r["summary"]
                if r["config"] not in order:
                    order.append(r["config"])
    seeds = sorted(s for c, s in rows if c == baseline)
    out = [f"seeds {seeds}, baseline {baseline}"]
    for cfg in order:
        ss = [s for s in seeds if (cfg, s) in rows]
        if not ss:
            continue
        cells = [f"{cfg:14} n={len(ss)}"]
        for key, label in (("reuse_ttft_mean_ms", "mean"), ("reuse_ttft_p50_ms", "P50"), ("reuse_ttft_p99_ms", "P99"),
                           ("cached_share", "cached"), ("throughput_tok_s", "tok/s"), ("gpu_util_mean", "GPU%")):
            vals = [float(v) for v in (rows[(cfg, s)].get(key) for s in ss) if v is not None]
            if len(vals) == len(ss):
                cells.append(f"{label} {st.fmean(vals):8.3f}" if key == "cached_share" else f"{label} {st.fmean(vals):8.1f}")
        out.append("  ".join(cells))
    for cfg in order:
        if cfg == baseline:
            continue
        ss = [s for s in seeds if (cfg, s) in rows]
        if len(ss) < 2:
            continue
        for key in KEYS:
            if any(rows[(cfg, s)].get(key) is None or rows[(baseline, s)].get(key) is None for s in ss):
                continue
            d = [rows[(cfg, s)][key] - rows[(baseline, s)][key] for s in ss]
            pct = [rows[(cfg, s)][key] / rows[(baseline, s)][key] - 1 for s in ss]
            h = T.get(len(d) - 1, T_ABOVE_30) * st.stdev(d) / len(d) ** 0.5
            sig = "SIG" if abs(st.fmean(d)) > h else "ns"
            label = key.replace("reuse_ttft_", "").replace("_ms", "").replace("_tok_s", "")
            out.append(f"{cfg:14}{label:11} diff {st.fmean(d):+9.1f} ±{h:7.1f} {sig:3}  mean pct {100 * st.fmean(pct):+6.1f}%  "
                       f"lower on {sum(x < 0 for x in d)}/{len(d)}  pct per seed {[round(100 * x) for x in pct]}")
    return "\n".join(out)


def main(argv=None) -> None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")  # ± and Δ, also on a Windows console
    p = argparse.ArgumentParser(description="Paired comparison of vLLM replay results against a baseline.")
    p.add_argument("paths", nargs="+")
    p.add_argument("--baseline", default="offload-lru")
    args = p.parse_args(argv)
    print(paired(args.paths, args.baseline))


if __name__ == "__main__":
    main()
