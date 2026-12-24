"""Workload-monitor ablation on the tuning seeds (100-102), host-starved regime.

Re-runs the paper's "what did not help" check on the current code: the fixed-price
compress-and-migrate policy with the monitor off, with concurrency headroom on, and
with recency emphasis on.

    python -m results.monitor.ablation > results/monitor/ablation.txt
"""
import json
import os
import statistics

from src.costmodel import MsParams
from src.experiment import ALL_WORKLOADS, HOST_PRICE_MULTIPLIER, REGIMES, TUNING_SEEDS, run_experiment
from src.policies import ms_adaptive_spec
from src.workload_monitor import MonitorConfig

PARAMS = MsParams(cpu_price_multiplier=HOST_PRICE_MULTIPLIER, compress_migrate=True)
SPECS = [
    ms_adaptive_spec("host+cm", params=PARAMS),
    ms_adaptive_spec("host+cm, headroom on", params=PARAMS, monitor_config=MonitorConfig(adapt_headroom=True)),
    ms_adaptive_spec("host+cm, recency on", params=PARAMS, monitor_config=MonitorConfig(adapt_recency=True)),
]

OUT = "results/monitor/ablation.json"


def main() -> None:
    rows = []
    for wl in ("bursty", "long_context"):
        for r in run_experiment([ALL_WORKLOADS[wl]], SPECS, TUNING_SEEDS, REGIMES["host-starved"]):
            rows.append({"workload": r.workload, "policy": r.policy, "seed": r.seed,
                         "reuse_ttft_mean_ms": r.summary["reuse_ttft_mean_ms"]})
    for wl in ("bursty", "long_context"):
        for spec in SPECS:
            v = [x["reuse_ttft_mean_ms"] for x in rows if x["workload"] == wl and x["policy"] == spec.name]
            print(f"{wl:13s} {spec.name:22s} mean reuse TTFT {statistics.fmean(v):7.1f} ms  seeds {len(v)}")
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rows, f, indent=1)
    os.replace(tmp, OUT)  # never leave a half-written file


if __name__ == "__main__":
    main()
