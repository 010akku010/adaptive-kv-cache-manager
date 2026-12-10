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
milliseconds and chooses the one with the best **Net Utility = Benefit − Cost**,
using recency, frequency, migration cost, compression benefit and GPU memory
pressure.

## Quick start

```bash
python -m pip install -e ".[dev]"          # Python 3.10+; the core needs no packages
kv-demo                                    # terminal demo: baseline vs adaptive engine, side by side
open docs/demo/index.html                  # the same as an interactive page in the browser
python -m unittest discover -s tests       # 251 tests, 2-6 min depending on the machine (16 need torch, skipped without it)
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
| [`src/README.md`](src/README.md) | Module map, evaluation results and known limitations |
| [`data/real/README.md`](data/real/README.md) | The real-trace data: sources, licences, how it is derived |

## Status

Implementation complete. On top of the decision pipeline, controller, baselines, event-driven simulator,
millisecond cost model, Adaptive Weight Tuner, held-out statistical evaluation, demo, packaging, CI and
documentation, Phase II added:

- **Replay of real traces**: real ShareGPT conversations arriving on real BurstGPT timing (`src/realtrace.py`),
  evaluated with the same 17 policies and held-out seeds.
- **A real-hardware engine** (`src/gpu/`): a Hugging Face model serving multi-turn conversations with a
  tiered KV cache, where every policy (unchanged) moves, int8-compresses and evicts real tensors and TTFT
  is measured; tested on CPU, including that its output equals the uncached model's.
- **Calibration** of every hardware number the simulator assumes, and **measurement of the accuracy
  cost** of compressed KV blocks (perplexity, top-1 agreement, KL divergence).

What remains is running the GPU tools on a GPU (about one Kaggle session; see
[`docs/GPU_GUIDE.md`](docs/GPU_GUIDE.md)). vLLM integration is future work, for the reasons given there.
See [`src/README.md`](src/README.md) for results and their known limitations.
