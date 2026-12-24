"""Average KV working set of a workload: the KV of conversations touched in the last minute.

Averaged over seeds 0-4, either over time (sampled once a second from 60 s on) or over request
arrivals after 60 s (what requests see; bursts weigh more), with the
assumed model's block size (Llama-3.2-1B, 16-token blocks). Used for the comparison between the
"real" and "zipf" workloads quoted in docs/USER_MANUAL.md and src/realtrace.py.

    python scripts/working_set.py
"""
import os
import statistics
import sys

sys.path.insert(0, os.getcwd())

from src.experiment import ALL_WORKLOADS, build_trace  # noqa: E402
from src.hardware import T4_LLAMA_3_2_1B  # noqa: E402

BLOCK_MB = T4_LLAMA_3_2_1B.block_size_mb(16)


def working_set_gb(name: str, seeds=range(5), window_s: float = 60.0, per_arrival: bool = False) -> float:
    samples = []
    for seed in seeds:
        trace = build_trace(ALL_WORKLOADS[name].with_seed(seed))
        requests = sorted(trace.requests, key=lambda r: r.time_s)
        end = int(max(r.time_s for r in requests))
        size, last, i = {}, {}, 0
        times = [r.time_s for r in requests if r.time_s >= window_s] if per_arrival else range(int(window_s), end + 1)
        for t in times:
            while i < len(requests) and requests[i].time_s <= t:
                r = requests[i]
                start = trace.initial_blocks[r.context_id] if r.context_id < len(trace.initial_blocks) else 0
                size[r.context_id] = size.get(r.context_id, start) + r.new_blocks
                last[r.context_id] = r.time_s
                i += 1
            samples.append(sum(size[c] for c, seen in last.items() if seen >= t - window_s) * BLOCK_MB / 1000)
    return statistics.fmean(samples)


if __name__ == "__main__":
    for name in ("real", "zipf"):
        print(f"{name:5s} over time {working_set_gb(name):.2f} GB, over arrivals {working_set_gb(name, per_arrival=True):.2f} GB")
