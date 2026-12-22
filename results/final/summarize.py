"""Summarise the final evaluation (results/final/*.json) into the paper's tables.

    python results/final/summarize.py > results/final/summary.txt
"""
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.analysis import paired_difference  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = ["LRU", "LRU+offload", "MTDS-style", "EVICPRESS-style", "Ladder 0.25", "Ladder 1", "Ours-v1", "Ours-ms",
       "Ours-ms+tuner b=0.2", "Ours-ms+host+cm", "Ours-ms+cm+dual", "Ours-ms+host+cm+sess"]
OURS = ["Ours-ms", "Ours-ms+host+cm", "Ours-ms+cm+dual", "Ours-ms+host+cm+sess"]
RIVALS = ["LRU+offload", "MTDS-style", "EVICPRESS-style", "Ladder 1"]
WL = ["zipf", "bursty", "uniform", "long_context", "real"]


def load():
    cells = {}
    for path in glob.glob(os.path.join(HERE, "*.json")):
        w, regime, prof = os.path.basename(path)[:-5].rsplit("_", 2)
        rows = json.load(open(path))
        for r in rows:
            r["regime"] = regime  # paired_difference matches on it
        cells[(w, regime, prof)] = rows
    return cells


def mean(rows, policy, metric):
    v = [r["summary"][metric] for r in rows if r["policy"] == policy]
    return statistics.fmean(v) if v else float("nan")


def main():
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")  # ± and Δ, also on a Windows console
    cells = load()
    print(f"cells: {len(cells)}  seeds: {sorted({r['seed'] for rows in cells.values() for r in rows})}")
    for prof in ["assumed", "t4"]:
        for regime in ["default", "host-starved"]:
            present = [w for w in WL if (w, regime, prof) in cells]
            if not present:
                continue
            print(f"\n=== mean reuse TTFT (ms) [compressed-read share], profile={prof}, regime={regime} ===")
            print(f"{'policy':24}" + "".join(f"{w:>18}" for w in present))
            for p in KEY:
                line = f"{p:24}"
                for w in present:
                    rows = cells[(w, regime, prof)]
                    line += f"{mean(rows, p, 'reuse_ttft_mean_ms'):10.1f} [{mean(rows, p, 'compressed_read_ratio'):.2f}]"
                print(line)
            print(f"{'(P99) Ours-ms+cm+dual':24}" + "".join(
                f"{mean(cells[(w, regime, prof)], 'Ours-ms+cm+dual', 'reuse_ttft_p99_ms'):18.0f}" for w in present))
            print(f"{'(P99) LRU+offload':24}" + "".join(
                f"{mean(cells[(w, regime, prof)], 'LRU+offload', 'reuse_ttft_p99_ms'):18.0f}" for w in present))
            print("--- capacity_rps (requests/s of GPU time)")
            for p in ["LRU+offload", "EVICPRESS-style", "Ladder 1", "Ours-ms+host+cm", "Ours-ms+cm+dual"]:
                print(f"{p:24}" + "".join(f"{mean(cells[(w, regime, prof)], p, 'capacity_rps'):18.2f}" for w in present))
            print("--- paired difference in mean reuse TTFT, ours - rival (ms, 95% CI); * = significant")
            for a in OURS:
                for b in RIVALS:
                    line = f"{a[:20]:20} - {b[:15]:15}"
                    for w in present:
                        d, h, n = paired_difference(cells[(w, regime, prof)], a, b, "reuse_ttft_mean_ms", w, regime)
                        base = mean(cells[(w, regime, prof)], b, "reuse_ttft_mean_ms")
                        sig = "*" if abs(d) > h else " "
                        line += f" {d:+7.1f}±{h:4.1f}{sig}({100 * d / base:+4.0f}%)"
                    print(line)


if __name__ == "__main__":
    main()
