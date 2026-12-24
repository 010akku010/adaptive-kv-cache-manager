# User Manual

This project is a KV cache manager for LLM serving. When a language model generates text it keeps
a **KV cache** of everything it has processed. The cache is large and GPU memory is scarce, so a
server must decide, for each block of cache, whether to **keep** it on the GPU, **migrate** it to
CPU memory, **compress** it, or **evict** it (and recompute it later if it is needed again).
This software makes that decision with a cost-benefit score and lets you measure how well it does,
on a simulated GPU, on a real GPU or inside vLLM. See `docs/ARCHITECTURE.md` for how it is built.

## 1. Watch the demo

**In the browser.** Open `docs/demo/index.html`. Pick a scenario at the top and press Play.

| Area | What it shows |
|---|---|
| Two panels | The same traffic handled by a baseline (LRU + offload) and by the adaptive engine. |
| GPU / CPU bars | How full each memory tier is. |
| "Where the blocks are" | How many cached blocks are on the GPU, on the CPU, compressed, or evicted. |
| Counters | Cumulative migrations, compressions, evictions and requests served. |
| Latency chart | Time to first token (TTFT) over time. Lower is better. Click or drag to jump. |
| Decision log | The adaptive engine's latest decisions. |
| Result table | Mean, median and 99th-percentile TTFT for the whole run. |

The three scenarios are: **Uniform traffic** (every conversation equally likely to return),
**Long documents** (a few very long conversations) and **Scarce host memory** (the CPU tier is
small, so offloading is no longer free).

**In the terminal.**

```bash
python -m src.demo                              # uniform traffic, 4x speed
python -m src.demo --workload long_context      # choose a workload
python -m src.demo --host-starved --speed 0     # scarce host memory, print everything at once
python -m src.demo --json recording.json        # save the recording
```

| Option | Meaning |
|---|---|
| `--workload` | `uniform`, `zipf`, `bursty` or `long_context` |
| `--seed` | Random seed (same seed, same traffic) |
| `--duration` | Seconds of simulated traffic (default 120) |
| `--host-starved` | Use a 512 MB CPU pool instead of 4 GB |
| `--speed` | Playback speed; `0` prints all frames immediately |
| `--json FILE` | Also save the recording |

### The live dashboard

Watch the decision engine and up to three other policies handle the same traffic while it runs.

```bash
pip install -e ".[live]"                          # FastAPI and uvicorn
python -m src.live                                # bursty traffic, scarce host memory, 5x speed
python -m src.live --workload real --regime default --speed 2 \
    --policies "Ours-ms+host+cm+knee,LRU+offload"
```

Open http://127.0.0.1:8000. The page shows memory per tier, the traffic class, actions per second,
TTFT per policy, the latest decisions with their Net Utility, and running totals; it adds a second
every second. Drag the slider back to look at an earlier moment; drag it to the right end to follow
the run again.

| Option | Meaning |
|---|---|
| `--workload`, `--regime`, `--seed`, `--duration` | The traffic and memory, as for experiments |
| `--policies` | Comma list of policy names (at most four read well) |
| `--speed` | Simulated seconds per real second |
| `--host`, `--port` | Where to serve (default 127.0.0.1:8000) |

Pacing only slows the simulator down: a live run ends with exactly the numbers of an unpaced run.
`python -m src.dashboard` writes the same panels to one HTML file for replaying a finished run.

### In Docker

The image holds the simulator, the experiments and the dashboard (CPU only):

```bash
docker build -t kv-cache-manager .
docker run --rm -p 127.0.0.1:8000:8000 kv-cache-manager                        # the live dashboard on http://localhost:8000
docker run --rm -p 127.0.0.1:8000:8000 kv-cache-manager python -m src.live --host 0.0.0.0 --workload real --speed 2
docker run --rm kv-cache-manager python -m src.demo --workload zipf  # any other entry point
```

Pass `--host 0.0.0.0` whenever you override the command with `src.live`, or the page is not reachable
from outside the container. The dashboard has no login, and anyone who can reach it can stop a run,
so the commands above publish it on this machine only (`127.0.0.1`). The vLLM plug-in is not in this
image: it needs a CUDA GPU (section 2b).

## 2. Run an experiment

```bash
python -m src.experiment --seeds 3                                  # 4 workloads, a few policies
python -m src.experiment --regime host-starved --set full --seeds 5 --jobs 2 --out results/run.json
python -m src.analysis results/run.json                             # paired statistics
python -m src.plots results/run.json --out results/figures          # figures (needs matplotlib)
```

| Option | Meaning |
|---|---|
| `--workloads` | Comma-separated list of `zipf`, `bursty`, `uniform`, `long_context`, `real`; `all` = the four synthetic ones |
| `--seeds N` | Run seeds 0 to N-1 |
| `--regime` | `default` (4 GB CPU pool) or `host-starved` (512 MB) |
| `--set` | `basic` (default: the first version of our engine, `Ours (Adaptive)`, and four baselines; the millisecond engine MTKV-CA is in `full`), `full` (all 21 policies of the final evaluation) or `extra` (those 21 plus the later `+knee` and `+knee+regret` variants) |
| `--jobs N` | Worker processes |
| `--duration` | Override trace length in seconds |
| `--profile-file FILE` | Use hardware numbers measured by `src.gpu.calibrate` instead of the assumed ones |
| `--out FILE` | Save raw results as JSON |

The final evaluation (21 policies, 10 seeds) took between about 18 minutes and 5.5 hours per
configuration (workload, regime and hardware profile) in one process on a laptop, depending on the workload and the machine's other load
(`results/final/done.log`).

**The `real` workload** replays real ShareGPT conversations (turn counts and prompt/reply lengths)
arriving on the timing of a real BurstGPT request log; each seed replays a different period of that
log. Its load is set so the active working set is comparable to the `zipf` workload's
(KV of conversations touched in the last minute, counted as the simulator does: 3.2 GB averaged
over time and 3.6 GB over arrivals, vs 3.1 GB for `zipf`; `scripts/working_set.py`). For policies that
compress little, about 9% of block reads (8.7-9.9% in the final
10-seed evaluation, default regime) find the GPU
full of blocks pinned by running requests and are served without being cached (fewer for policies
that compress heavily). The data is in
`data/real/` (see its README for sources and licences).

## 2a. Run on real hardware

With `pip install -e ".[gpu]"` and a CUDA GPU:

```bash
python -m src.gpu.calibrate --model Qwen/Qwen2.5-0.5B-Instruct --out results/gpu/profile.json
python -m src.gpu.quality   --model Qwen/Qwen2.5-0.5B-Instruct --text-file wikitext2_test.txt
python -m src.gpu.engine    --model Qwen/Qwen2.5-0.5B-Instruct --workload real --seeds 1 \
                            --profile-file results/gpu/profile.json --out results/gpu/engine.json
```

`calibrate` measures the hardware numbers the simulator assumes; `quality` measures perplexity,
top-1 agreement and KL divergence as more KV blocks are served compressed; `engine` replays a trace
on the real model with a real tiered KV cache and measures TTFT. [`GPU_GUIDE.md`](GPU_GUIDE.md) gives
the full procedure.

## 2b. Run inside vLLM

With `pip install -e ".[vllm]"` (vLLM 0.34) and a CUDA GPU, the engine runs as a plug-in for vLLM's CPU
offloading tier and its GPU prefix cache:

```bash
python -m src.vllm_ext.replay --config adaptive --seed 0 --gpu-pool-mb 512 --cpu-pool-mb 512 \
                              --out results/vllm/run.json
python -m src.vllm_ext.summarize results/vllm/run.json
```

`--config` picks the tiers: `offload-lru` (vLLM's own), `cost-aware` (our host-tier eviction), `adaptive`
(our host-tier eviction and our full-precision/int8 choice), `mtkv-ca` (`adaptive` plus our GPU-tier
eviction), the baselines `base-fifo` and `base-mtds` (FIFO / MTDS-style on both tiers), and ablations.
`adaptive` is the recommended setup: on the T4, `mtkv-ca` beat the baselines but not `adaptive`, which
leaves vLLM's LRU on the GPU. [`VLLM.md`](VLLM.md) explains each one, the correctness check
(`src.vllm_ext.check`) and the measured results.

### How to read the results

- **TTFT** is the time from a request arriving to its first token, for requests that continue an
  existing conversation, after a warm-up period. Lower is better.
- **GPU hit** is the share of block reads served directly from GPU memory.
- **Recompute** is the share of reads that had to rebuild an evicted block.
- **Compr. reads** is the share of reads served from compressed data. Compression is lossy, so
  this is a *quality exposure*. The simulator cannot measure the accuracy cost.
- `src.analysis` prints paired differences between policies with 95% intervals. A `*` means the
  interval excludes zero. It also compares the tuned engine with a static baseline at equal
  compressed-read share, which is the fair comparison.

## 3. Use the library

```python
from dataclasses import replace
from src.eventsim import EventSimulator, SimConfig
from src.demo import ours_spec, baseline_spec
from src.trace import WORKLOADS, generate_trace

trace = generate_trace(replace(WORKLOADS["zipf"].with_seed(0), duration_s=120))
result = EventSimulator(trace, SimConfig(cpu_pool_mb=512.0), ours_spec()).run()
print(result.summary["reuse_ttft_mean_ms"], result.summary["compressed_read_ratio"])
```

To define your own policy, build a `PolicySpec` (see `src/policies.py`): a name and a function that
receives a `PolicyContext` and returns an object with a `relieve()` method.

### The main settings

| Setting | Where | Meaning |
|---|---|---|
| `max_compressed_read_ratio` | `TunerConfig` | Target cap on the share of reads served compressed (the quality budget). |
| `cpu_price_multiplier` | `MsParams` | How strongly host memory use is discouraged. 0 turns it off. |
| `price_multiplier`, `reuse_scale`, `quality_penalty_ms` | `MsParams` | Exchange rates of the cost model (see `src/README.md`). |
| `gpu_pool_mb`, `cpu_pool_mb` | `SimConfig` | Memory pool sizes. Pools are scaled down so pressure appears quickly. |
| `high_watermark`, `low_watermark` | `ControllerConfig` | GPU pressure at which relief starts (85%) and stops (70%). |

## 4. Limits you should know about

- Unless you pass `--profile-file`, hardware speeds are assumed typical values for a T4-class GPU and
  a ~1B-parameter model, not measurements. `src.gpu.calibrate` measures them.
- The synthetic workloads are statistical models of conversation traffic. The `real` workload uses
  recorded conversations and arrival timing, but which session an arrival belongs to is modelled,
  and token counts are estimated from text length.
- The simulator does not measure accuracy loss from compression; `src.gpu.quality` measures it on a
  real model.
- The engine does not yet beat a simple static "compress first" baseline on every workload; the
  evaluation in `src/README.md` lists where it wins and where it loses.
- Inside vLLM the engine chooses which blocks each tier drops and how host copies are stored, but it
  cannot compress a block that stays on the GPU, and its GPU-tier choice was not better than vLLM's
  own LRU ([`VLLM.md`](VLLM.md)).
