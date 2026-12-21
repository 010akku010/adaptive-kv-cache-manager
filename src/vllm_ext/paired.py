"""
paired.py -- paired comparison of adaptive and adaptive-int8 against offload-lru, pooling the seeds
of several vLLM replay files, with a 95 % t interval on the per-seed difference.

    python -m src.vllm_ext.paired results/vllm/vllm_real_05b_run9_g512.json results/vllm/vllm_real_05b_run10_g512.json
"""
import json
import statistics as st
import sys

# t(0.975, df) for small df
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
rows = {}
for p in sys.argv[1:]:
    for r in json.load(open(p)):
        rows[(r["config"], r["seed"])] = r["summary"]
base = "offload-lru"
seeds = sorted(s for c, s in rows if c == base)
print("seeds", seeds)
for cfg in ("offload-lru", "adaptive", "adaptive-int8"):
    ss = [s for s in seeds if (cfg, s) in rows]
    m = [rows[(cfg, s)]["reuse_ttft_mean_ms"] for s in ss]
    print(f"{cfg:14} n={len(ss)} mean {st.fmean(m):7.1f}  P50 {st.fmean(rows[(cfg, s)]['reuse_ttft_p50_ms'] for s in ss):6.1f}"
          f"  P99 {st.fmean(rows[(cfg, s)]['reuse_ttft_p99_ms'] for s in ss):6.0f}"
          f"  cached {st.fmean(rows[(cfg, s)]['cached_share'] for s in ss):.3f}")
for cfg in ("adaptive", "adaptive-int8"):
    ss = [s for s in seeds if (cfg, s) in rows]
    for key in ("reuse_ttft_mean_ms", "reuse_ttft_p50_ms", "reuse_ttft_p99_ms"):
        d = [rows[(cfg, s)][key] - rows[(base, s)][key] for s in ss]
        pct = [rows[(cfg, s)][key] / rows[(base, s)][key] - 1 for s in ss]
        h = T[len(d) - 1] * st.stdev(d) / len(d) ** 0.5
        sig = "SIG" if abs(st.fmean(d)) > h else "ns"
        print(f"{cfg:14}{key[11:-3]:5} diff {st.fmean(d):+8.1f} ±{h:6.1f} {sig:3}  mean pct {100 * st.fmean(pct):+6.1f}%  "
              f"lower on {sum(x < 0 for x in d)}/{len(d)}  pct per seed {[round(100 * x) for x in pct]}")
