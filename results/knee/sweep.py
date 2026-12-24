"""Host-price knee sweep on the tuning seeds (100-102), assumed hardware.

Re-runs, on the current code, the check behind HOST_PRICE_KNEE = 0.5 (src/experiment.py):
the fixed-price compress-and-migrate policy with knees 0, 0.25, 0.5, 0.75 and 0.9 on
five cells (zipf, bursty and uniform in the default regime, real traffic in both regimes).

    python -m results.knee.sweep > results/knee/sweep.txt
"""
import json
import os
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor

from src.costmodel import MsParams
from src.experiment import ALL_WORKLOADS, HOST_PRICE_MULTIPLIER, REGIMES, TUNING_SEEDS, run_experiment
from src.policies import ms_adaptive_spec

KNEES = (0.0, 0.25, 0.5, 0.75, 0.9)
CELLS = (("zipf", "default"), ("bursty", "default"), ("uniform", "default"),
         ("real", "host-starved"), ("real", "default"))
OUT = "results/knee/sweep.json"


def _specs():
    return [ms_adaptive_spec(f"knee {k:g}", params=MsParams(cpu_price_multiplier=HOST_PRICE_MULTIPLIER,
                                                            compress_migrate=True, cpu_price_knee=k))
            for k in KNEES]


def _cell(cell):
    wl, regime = cell
    return [{"workload": wl, "regime": regime, "policy": r.policy, "seed": r.seed,
             "reuse_ttft_mean_ms": r.summary["reuse_ttft_mean_ms"],
             "compressed_read_ratio": r.summary["compressed_read_ratio"]}
            for r in run_experiment([ALL_WORKLOADS[wl]], _specs(), TUNING_SEEDS, REGIMES[regime])]


def main() -> None:
    with ProcessPoolExecutor(max_workers=len(CELLS)) as pool:
        rows = [row for part in pool.map(_cell, CELLS) for row in part]
    # JSON first, under a unique temporary name, so the text summary below is only printed
    # once the JSON it describes is in place.
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(OUT), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(rows, f, indent=1)
    os.replace(tmp, OUT)
    print(f"seeds {list(TUNING_SEEDS)}; mean reuse TTFT in ms [compressed-read share]")
    print(f"{'cell':22s}" + "".join(f"{'knee ' + format(k, 'g'):>17s}" for k in KNEES))
    for wl, regime in CELLS:
        line = f"{wl + '/' + regime:22s}"
        for k in KNEES:
            sel = [x for x in rows if x["workload"] == wl and x["regime"] == regime and x["policy"] == f"knee {k:g}"]
            line += f"{statistics.fmean(x['reuse_ttft_mean_ms'] for x in sel):10.1f} "
            line += f"[{statistics.fmean(x['compressed_read_ratio'] for x in sel):.2f}]"
        print(line)


if __name__ == "__main__":
    main()
