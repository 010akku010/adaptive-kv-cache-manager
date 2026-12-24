"""Summarise real-engine replays: mean/P99 TTFT, compressed reads, recomputes, paired 95 % CIs (t).

    python results/gpu/summarize_gpu.py results/gpu/engine_real_v3_05b.json [more.json ...]
"""
import json
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.analysis import t_critical  # noqa: E402

BASE = "LRU+offload"


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds]
    if len(d) < 2:
        return float("nan"), float("nan")
    return statistics.fmean(d), t_critical(len(d) - 1) * statistics.stdev(d) / len(d) ** 0.5


def main(paths):
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")  # ± and Δ, also on a Windows console
    for path in paths:
        rows = json.load(open(path))
        by = defaultdict(dict)
        for r in rows:
            by[r["policy"]][r["seed"]] = r["summary"]
        seeds = sorted({r["seed"] for r in rows})
        print(f"\n=== {os.path.basename(path)}  model={rows[0]['model']}  seeds={seeds}")
        ttft = {p: {k: v["reuse_ttft_mean_ms"] for k, v in s.items()} for p, s in by.items()}
        print(f"{'policy':22} {'mean':>7} {'d vs LRU+off':>15} {'d vs EVIC':>14} {'d vs L1':>13} {'P99':>6} {'CR':>5} {'rec':>6} {'n':>2}")
        for p, s in by.items():
            def m(k, s=s):
                return statistics.fmean(x[k] for x in s.values())
            cols = []
            for b in (BASE, "EVICPRESS-style", "Ladder 1"):
                if b in ttft and p != b:
                    d, h = paired(ttft[p], ttft[b])
                    sig = "*" if abs(d) > h else " "
                    cols.append(f"{d:+6.1f}±{h:4.1f}{sig}")
                else:
                    cols.append("---")
            print(f"{p:22} {m('reuse_ttft_mean_ms'):7.1f} {cols[0]:>15} {cols[1]:>14} {cols[2]:>13} "
                  f"{m('reuse_ttft_p99_ms'):6.0f} {m('compressed_read_ratio'):5.2f} {m('recompute_ratio'):6.3f} {len(s):2}")


if __name__ == "__main__":
    main(sys.argv[1:])
