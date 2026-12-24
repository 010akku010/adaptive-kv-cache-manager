# Adaptive Multi-Tier KV Cache Manager

A cost-benefit approach to managing the KV cache of LLM serving systems across
GPU memory, CPU memory and compressed storage.

When an LLM generates text it keeps a **KV cache** of everything processed so
far. That cache is large and GPU memory is scarce, so when the GPU fills up a
server must decide, per block of cache, whether to **keep** it, **migrate** it to
CPU memory, **compress** it, or **evict** it (and recompute it later if needed).
Classical policies such as LRU apply one fixed rule to every block, and tiered
systems such as MTDS (the project's base paper) use thresholds set in advance and
never compress. This project instead prices each action for each block in
milliseconds: its millisecond engine sheds blocks cheapest relief first, and each one gets the action with the best
**Net Utility = Benefit − Cost** (KEEP is not offered once shedding has started), using recency,
frequency, migration cost, compression benefit and GPU memory pressure.

## Quick start

```bash
python -m pip install -e ".[dev]"          # Python 3.10+; the core needs no packages
kv-demo                                    # terminal demo: baseline vs adaptive engine, side by side
open docs/demo/index.html                  # the same as an interactive page in the browser
python -m unittest discover -s tests       # 399 tests, about 1-10 min depending on the machine (those needing torch, vLLM or CUDA are skipped without them)
python -m src.experiment --seeds 3         # event-driven experiment, all synthetic workloads
python -m src.experiment --workloads real --seeds 3     # replay of real traces (ShareGPT + BurstGPT)
python -m src.analysis results/full_host_starved.json   # paired statistics on saved results
```

Without installing, run the same commands from the repository folder with `python -m src.demo`.

On a GPU (Kaggle/Colab T4 is enough): `pip install -e ".[gpu]"` and `bash scripts/gpu_phase2.sh`
calibrates the hardware model, measures the accuracy cost of compression and replays the traces on a
real model. See [`docs/GPU_GUIDE.md`](docs/GPU_GUIDE.md).

## Documentation

| Document | For |
|---|---|
| [`docs/INSTALLATION.md`](docs/INSTALLATION.md) | Setting up and checking the installation |
| [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md) | Running the demo and experiments, reading results, using the library |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Design, decision pipeline, data flow, platform assumptions |
| [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) | Test evidence by category, acceptance criteria |
| [`docs/GPU_GUIDE.md`](docs/GPU_GUIDE.md) | Running the real-hardware phase: where, which model, in what order |
| [`docs/VLLM.md`](docs/VLLM.md) | The vLLM plug-in: how it works, what it covers, how to run it, results |
| [`src/README.md`](src/README.md) | Module map, evaluation results and known limitations |
| [`data/real/README.md`](data/real/README.md) | The real-trace data: sources, licences, how it is derived |

## Status

The implementation is complete; see [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) for a comparison with
the original plan. Besides the decision pipeline, controller, baselines, simulator, cost model, tuner,
evaluation, demo, packaging and CI, Phase II added:

- **The full Zeroth Review pipeline:**
  - a Workload Monitor (steady / bursty / long-context / high-concurrency);
  - a fifth action, COMPRESS_MIGRATE (int8-compress, then offload);
  - a host-memory price that the tuner can adjust online (dual ascent);
  - conversation-aware frequency;
  - throughput metrics (GPU-time capacity, goodput);
  - an overhead benchmark;
  - a replayable dashboard: `python -m src.dashboard`, then open `results/dashboard.html`;
  - a live dashboard of tier decisions as they are made (FastAPI): `pip install -e ".[live]"`,
    `python -m src.live`, then open http://127.0.0.1:8000;
  - the proposal's regret rule in the Adaptive Weight Tuner: in a 10 s window with at least 10
    migrations, if blocks read back within 10 s of being migrated exceed a quarter of them, it raises the
    migration-cost weight (`TunerConfig.adapt_weights`; off by default, as it changed mean
    TTFT by under 1 %, and so are the Workload Monitor's two adjustments, which did not help).
- **More baselines:** an EVICPRESS-style joint compression/eviction baseline (Feng et al., 2025) next to
  FIFO, LRU, LRU+offload, MTDS-style and a static compress-first ladder (the final evaluation has 21
  policies: 8 baselines and 13 variants of our engine).
- **Real traffic:** ShareGPT conversations arriving on BurstGPT timing (`src/realtrace.py`). As on a real
  server, a reply's KV is stored when decoding ends, so the next turn prefills only its new prompt
  (`SimConfig.reply_kv_on_decode`).
- **Real hardware:** a Hugging Face engine (`src/gpu/`) where the unchanged policies move, quantise and
  recompute real KV tensors, with calibration, accuracy and real-replay results on a Kaggle T4
  (`results/gpu/`):
  - int8 KV blocks change perplexity by less than 0.07 %;
  - on real traffic with Qwen2.5-0.5B, the engine with compress-and-migrate lowers the mean TTFT of
    requests that continue a conversation by 18-22 % and P99 by 66-72 % against LRU offloading
    (43-49 % lower mean with Qwen2.5-1.5B);
  - with a roomy host pool and Qwen2.5-0.5B nothing is recomputed, and LRU offloading is within 1 % of the
    fastest policy;
    the fixed host price then compresses for no gain (9 % slower), while the self-adjusting price
    does not;
  - a host price that is free below 50 % host utilization (`Ours-ms+host+cm+knee`, fourth run) shows no
    significant difference from LRU offloading with a roomy host and keeps the gains with a small one (-18 % with Qwen2.5-0.5B,
    -50 % with Qwen2.5-1.5B, the fastest policy measured there).
- **Final evaluation:** 10 held-out seeds, both host regimes, and both the assumed and the measured
  T4 hardware (`results/final/`).

- **vLLM 0.34 plug-in** (`src/vllm_ext/`, [`docs/VLLM.md`](docs/VLLM.md)): without modifying vLLM, the
  engine runs vLLM's CPU offloading tier, choosing which host blocks to drop (position-aware) and whether
  each offloaded block is kept at full precision or as int8 (quantized on the GPU), and can also choose
  which GPU prefix-cache blocks vLLM reuses:
  - full-precision blocks come back exactly (replies identical to vLLM's own offloading, Qwen2.5-0.5B
    and -1.5B);
  - with 512 MiB GPU and host pools (Qwen2.5-0.5B, 8 seeds), int8 on the host tier lowers mean TTFT by
    27 % and P99 by 31 % against vLLM's LRU offloading (averages of the per-seed changes; 881 vs 1196 ms
    and 5281 vs 6853 ms as means). The engine's own choice (default knee) gained 15 % there and 21 % in a
    later 5-seed run, faster than LRU on 12 of 13 seeds, but not significant
    on its own. Lowering the knee did not help;
  - with Qwen2.5-1.5B (3 seeds, heavily loaded), the engine is faster than LRU offloading on every seed,
    by 15 % in mean and P99 on average (8-19 % per seed; significant for P99, not for the mean);
  - on the GPU tier (20 seeds, Qwen2.5-0.5B), our engine on both tiers is faster than the proposal's
    FIFO and MTDS-style baselines on 19 of 20 seeds (−39 % and −34 % mean TTFT on seeds 0-9,
    significant; −24 % and −21 % on seeds 10-19, run after a fix to the policy, not significant), but **not better than vLLM's own LRU on the GPU**: our host tier with vLLM's LRU there
    was faster on 19 of 20 seeds, so that is the recommended setup. No run isolates our GPU tier against FIFO
    or MTDS-style: those baselines also use a full-precision host tier, so the gain over them includes our int8 host tier. A block cannot be compressed in place
    on the GPU: vLLM's attention reads one KV dtype.
