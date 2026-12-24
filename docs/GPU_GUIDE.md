# GPU Guide: running Phase II on real hardware

The GPU phase is implemented, tested on CPU (`src/gpu/`, `tests/test_gpu.py`) and has been run on a
Kaggle T4: the measured numbers are in `results/gpu/` and in the paper. This guide says how to repeat
the runs: where, in what order, what each step produces, and what to watch out for. Times below are
the ones measured on the T4 (`results/gpu/STATUS_run*.txt`) unless marked otherwise.

## 1. Where to run

The project's target from the Zeroth Review is a free-tier **NVIDIA T4** (16 GB, PCIe 3.0 x16).

| Option | GPU | Limits | Use it for |
|---|---|---|---|
| **Kaggle Notebooks** (recommended) | T4 (or 2x T4), P100 | weekly GPU quota (about 30 h), sessions up to 12 h | everything; sessions are long enough for full runs and outputs persist |
| Google Colab (free) | T4 | shorter, interruptible sessions | short checks; save results often |
| Any lab/PC with an NVIDIA GPU | any CUDA GPU | none | the same commands work unchanged |

Kaggle: *Create > New Notebook*, then *Settings > Accelerator > GPU T4*, and *Internet on*.

## 2. Which model

| Model | Why | Note |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` (default) | small, fast, no access request | 24 layers, 2 KV heads, head dim 64 |
| `Qwen/Qwen2.5-1.5B-Instruct` | matches the simulator's `t4-qwen2.5-1.5b` profile | 28 layers, 2 KV heads, head dim 128 |
| `meta-llama/Llama-3.2-1B-Instruct` | matches the simulator's default profile | gated: accept the licence on Hugging Face and log in with a token |

T4-specific settings, already the defaults: **fp16** (Turing GPUs have no native bf16) and
PyTorch's built-in attention (FlashAttention-2 does not support Turing).

## 3. The runs, in order

`scripts/gpu_phase2.sh` runs all of them. In a Kaggle cell:

```bash
!git clone https://github.com/010akku010/adaptive-kv-cache-manager.git
%cd adaptive-kv-cache-manager
!bash scripts/gpu_phase2.sh                     # or: !bash scripts/gpu_phase2.sh Qwen/Qwen2.5-1.5B-Instruct
```

Run a step on its own by copying its command from the script. Start step 4 with `--seeds 1`
to see how long one run takes before launching all of them.

### Step 1: calibrate (under a minute on the T4)

```bash
python -m src.gpu.calibrate --model Qwen/Qwen2.5-0.5B-Instruct --out results/gpu/profile_qwen05.json
```

Measures every number `hardware.py` currently **assumes**: PCIe bandwidth and per-transfer setup
time (a line fitted to copies of 1-64 blocks), the cost of recomputing one block on top of a prefix,
decode time per token, and the real int8 quantizer's memory saving and dequantize time. The
recompute rate is measured per 16-token block, not as long-prefill throughput, because that is the
quantity the policies trade against a transfer and fixed per-forward overhead dominates it.

**For the report:** a table of assumed vs measured values. One difference is already known: the
int8 format saves 46% of a block's memory (with head dim 64 the fp16 scales cost 1/16 + 1/64 of the
int8 data: 46.1%; 46.5% with head dim 128), not the 50% the simulator assumes.

### Step 2: re-run the simulator with measured numbers (CPU only; locally 18-43 min per workload with 21 policies and 10 seeds in one process, so about 2-3 h for the five workloads below)

```bash
python -m src.experiment --workloads zipf,bursty,uniform,long_context,real --regime host-starved \
    --set full --seeds 10 --profile-file results/gpu/profile_qwen05.json \
    --out results/gpu/sim_calibrated_host-starved.json
python -m src.analysis results/gpu/sim_calibrated_*.json
```

**For the report:** do the conclusions survive real hardware numbers? If recompute turns out much
more expensive relative to a transfer than assumed, offloading gains matter more; if PCIe is slower,
compression gains matter more.

### Step 3: measure the accuracy cost of compression (about 1 min on the T4)

```bash
python -m src.gpu.quality --model Qwen/Qwen2.5-0.5B-Instruct --text-file results/gpu/wikitext2_test.txt \
    --which oldest --out results/gpu/quality_oldest.json
```

For compressed shares of 0-100% of a context's KV blocks it reports perplexity change, top-1
agreement with the uncompressed model, and KL divergence. This replaces the project's largest open
caveat ("the accuracy cost of compression is not measured") with a number, and lets the tuner's
quality budget be **chosen from data**: e.g. the largest compressed-read share whose perplexity
change stays under 1%. `--which oldest` matches what cold-first policies compress; `--which random`
is the comparison.

### Step 4: real-engine replay (17-42 min on the T4 for 6-9 policies and 3-5 seeds)

```bash
python -m src.gpu.engine --model Qwen/Qwen2.5-0.5B-Instruct --workload real --duration 200 --seeds 3 \
    --policies "LRU+offload,MTDS-style,Ladder 0.25,Ours-ms,Ours-ms+tuner b=0.2" \
    --profile-file results/gpu/profile_qwen05.json --out results/gpu/engine_real.json
```

Replays the same traces on the real model with a real tiered KV cache: every MIGRATE is a real
GPU-to-host copy, every COMPRESS a real int8 quantization, every recompute a real forward pass, and
TTFT is wall-clock time. The output JSON has the same format as the simulator's, so
`python -m src.analysis` works on it.

**For the report:** (a) the policy ranking on real hardware; (b) simulator validation: simulated vs
measured TTFT for the same trace and policy (run the simulator with `--duration 200` for this; see
Pitfalls). Agreement in *ranking* is the claim to aim for; the
absolute numbers will differ because of the simplifications listed below.

## 4. How the engine works (for the Architecture chapter)

```
trace request ──► TieredKVEngine.serve()
                    │ 1. policy.relieve()            same policy objects as the simulator
                    │ 2. gather the conversation's blocks in order:
                    │      GPU      → use (dequantize if int8)
                    │      host     → make room, copy back over PCIe        (timed)
                    │      evicted  → recompute exactly on top of the prefix (timed)
                    │ 3. prefill the new prompt, first token  → TTFT (wall clock)
                    │ 4. cut new 16-token spans into blocks, register on GPU
                    ▼
TensorPlacementManager (subclass of the shared TierPlacementManager)
   base class decides the action and its fallbacks → subclass moves the real tensor
```

Because every policy, ours and the baselines, acts only through the placement manager, **no
policy code changed** to run on real hardware. The tests check the property that matters most: after
a host round trip or an exact recompute, the engine's next token equals what the model produces
from the full text with no cache at all.

Simplifications to state: requests run one at a time (no batching: the GPU-time capacity it reports, `capacity_rps`, adds up
each request's measured TTFT work and is not a batched throughput); only
the first reply token is generated autoregressively, and the rest of the reply joins the context in one
teacher-forced pass; host blocks are always copied back (no load-vs-recompute choice); the memory
pools budget the persistent blocks, not the transient working copy.

## 5. vLLM

Done in December, after steps 1-4, as a plug-in for vLLM 0.34's CPU offloading tier and its GPU prefix
cache: see [`VLLM.md`](VLLM.md). The two concerns this section used to raise were handled as follows.

1. **Prefix-cache semantics.** vLLM reuses a conversation's blocks only up to the first missing one, so
   the plug-in's eviction is position-aware: dropping a block also costs every block after it, and
   blocks whose predecessor is gone are dropped first (`src/vllm_ext/scoring.py`).
2. **Version churn.** The plug-in targets vLLM 0.34.0 (pinned in the `vllm` extra), whose
   `OffloadingConnector` accepts an external `CachePolicy` and an external `OffloadingSpec`. vLLM's
   FlashAttention 2 does not support the T4; vLLM falls back to another attention backend on its own.

vLLM has no policy hook for its GPU prefix cache, so the plug-in wraps vLLM's `BlockPool` (stage 3) to
choose which cached GPU blocks are evicted first. Compressing a block that stays on the GPU is the one
action it cannot take: vLLM's attention kernels read one KV dtype for the whole cache. Measured on the
T4, our complete two-tier setup beats the complete FIFO and MTDS-style setups. That comparison includes our
int8 host tier (theirs is full precision) and does not isolate our GPU-tier policy; with our host tier held
fixed, our GPU-tier choice is not better than vLLM's own LRU ([`VLLM.md`](VLLM.md), section 4b).

## 6. Pitfalls

- **Never report CPU-measured numbers as GPU numbers.** All tools run on CPU for testing and print a
  warning when no GPU is found.
- Run the GPU steps **in a fresh session** without other notebooks on the same GPU; contention
  distorts the timings.
- Kaggle sessions end: write results per step (the script does) and download `results/gpu/`
  after each step.
- Keep the seeds and the duration: simulated and engine runs with the same `--seeds` and `--duration`
  replay identical traces, which is what makes the simulator-vs-hardware comparison fair. The engine
  example uses 200 s, the simulator's default is 400 s, so step 2 as written (the
  script's 400 s, as in the published evaluation) does not replay the engine's traces. For the
  simulator-vs-hardware comparison (b) in step 4, re-run step 2's command with `--duration 200`.
