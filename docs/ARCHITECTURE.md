# System Architecture

## Overview

The system has two halves. The **manager** decides what to do with each block of KV cache. The
**simulator** replays request traffic against a manager so its decisions can be measured. The
manager contains no simulator code, so the same decision modules also run on real serving engines:
our Hugging Face engine (`src/gpu/`) and vLLM (`src/vllm_ext/`).

```mermaid
flowchart LR
    T[Trace generator<br/>trace.py] --> S[Event simulator<br/>eventsim.py]
    H[Hardware profile<br/>hardware.py] --> S
    S -- reads, writes, tick --> P[Policy<br/>policies.py]
    P --> C[Controller<br/>controller.py]
    C --> I[Importance + cost model<br/>importance_engine.py, costmodel.py]
    I --> D[Decision engine<br/>decision_engine.py]
    D --> M[Placement manager<br/>placement.py]
    M --> R[(Memory tracker<br/>memory_tracker.py)]
    M --> B[(Block metadata<br/>metadata_collector.py)]
    S -- signals --> U[Adaptive weight tuner<br/>tuner.py]
    U -- adjusts --> I
    U -- adjusts --> C
    S --> X[Metrics<br/>metrics.py]
    X --> A[Analysis and plots<br/>analysis.py, plots.py]
    X --> E[Demo recorder<br/>demo.py]
```

## The decision pipeline

Every 100 ms of simulated time the controller checks GPU pressure (used / capacity).

1. **Trigger.** Relief starts when pressure passes the high watermark (85%) and stops at the low
   watermark (70%). The gap prevents flip-flopping.
2. **Choose victims.** Blocks are ranked by *relief cost per MB* (the cheapest way to free each
   megabyte) in a heap. Pinned blocks, those being read by a running request, are never touched.
3. **Score each action.** For one block, every action has a cost and a benefit in milliseconds:

   | Action | Cost (expected future delay) |
   |---|---|
   | KEEP | 0 |
   | MIGRATE | expected reads × swap-in time, plus a price for the host memory it uses |
   | COMPRESS | expected reads × (decompression time + quality penalty) |
   | COMPRESS_MIGRATE | expected reads × (swap-in time of the int8 copy + decompression time + quality penalty), plus the host price of the int8 copy |
   | EVICT | expected reads × recompute time |

   The **benefit** of an action is the memory it frees, valued at a *shadow price* that grows with the
   square of GPU pressure. **Net Utility = Benefit − Cost.** Expected reads come from a recency and
   frequency score.
4. **Decide.** The decision engine picks the action with the highest Net Utility among those that free memory:
   KEEP is not offered once relief has started, since the controller sheds until it reaches the low watermark
   (or runs out of unpinned victims, or of its per-step action limit).
5. **Execute.** The placement manager moves the block, updates the memory tracker atomically, and falls
   back safely when an action is impossible (host full, already compressed, pinned).

## Adaptive weight tuner

A feedback loop that runs every 10 s of simulated time and reads counters from the simulator
(among them the compressed-read share, recomputations, forced evictions, host evictions and
out-of-memory events). It raises or lowers the
quality penalty to keep the compressed-read share near a configured budget, and lowers the
watermarks after forced evictions or out-of-memory events (raising them again after quiet windows). Two optional rules complete it: one sets the price of host
memory by dual ascent on host overflows (`+dual`), the other raises the weight on migration cost, or
lowers the one on compression benefit, when too many migrated or compressed blocks are read again
within 10 s (`+regret`). Bounds on every output prevent runaway behaviour
(anti-windup).

## Data flow of one request

```mermaid
sequenceDiagram
    participant R as Request
    participant S as Simulator
    participant G as GPU tier
    participant C as CPU tier
    R->>S: arrives (conversation id, new tokens)
    S->>S: pin the conversation's blocks
    loop each existing block
        alt on GPU
            S->>G: read (add decompress time if compressed)
        else on CPU
            S->>C: swap in over PCIe, or recompute if cheaper
        else evicted
            S->>S: recompute from tokens
        end
    end
    S->>G: allocate blocks for new tokens (force-evict if full)
    S-->>R: TTFT = overhead + forward setup + prefill + block access time
    Note over S: blocks unpinned when the request completes
```

## Modules

| Layer | Modules |
|---|---|
| Core model | `metadata_collector.py` (block records, tiers), `memory_tracker.py` (capacity accounting), `clock.py` |
| Scoring and decisions | `importance_engine.py` (v1 score), `costmodel.py` (millisecond model), `decision_engine.py` |
| Control | `controller.py`, `placement.py`, `tuner.py`, `signals.py`, `workload_monitor.py` (traffic classification) |
| Policies | `policies.py` (ours, the ladder, FIFO, LRU, LRU+offload, MTDS-style), `evicpress.py` (EVICPRESS-style), `baselines.py` |
| Simulation | `hardware.py`, `trace.py`, `realtrace.py`, `eventsim.py`, `metrics.py`, `performance_monitor.py` |
| Evaluation | `experiment.py`, `analysis.py`, `plots.py`, `overhead.py` (decision cost per block) |
| Real hardware | `gpu/kv_quant.py`, `gpu/tensor_store.py`, `gpu/engine.py`, `gpu/calibrate.py`, `gpu/quality.py` |
| vLLM 0.34 plug-in | `vllm_ext/policy.py`, `scoring.py` (host-tier eviction), `spec.py`, `tier.py` (full/int8 host tier), `gpu_policy.py` (GPU prefix-cache eviction), `replay.py`, `check.py`, `summarize.py`, `paired.py` (see `docs/VLLM.md`) |
| Demo | `demo.py`, `demo_page.py`, `docs/demo/`, `dashboard.py` (replay page), `live.py` (live dashboard, FastAPI) |
| Review 1 harness (kept as a record) | `evaluate.py`, `simulator.py`, `workload.py` |

## Workloads: synthetic and real

`trace.py` generates synthetic traces (Zipf popularity, Poisson or bursty arrivals). `realtrace.py`
builds traces from real data instead: conversation structure (turns, prompt and reply lengths) from
ShareGPT, arrival timing from the BurstGPT request log. Both produce the same `Trace` object, so
every policy, the simulator and the GPU engine consume either without change.

## The real-hardware engine

```mermaid
flowchart LR
    T[Trace<br/>trace.py / realtrace.py] --> E[TieredKVEngine<br/>gpu/engine.py]
    LM[Hugging Face model] <--> E
    E -- tick, make room --> P[Policy<br/>policies.py, unchanged]
    P --> C[Controller + cost model + decision engine]
    C --> TM[TensorPlacementManager<br/>gpu/tensor_store.py]
    TM -- decides action, fallbacks --> M[TierPlacementManager<br/>placement.py]
    TM -- moves real tensors --> G[(GPU blocks<br/>fp16 or int8)]
    TM -- moves real tensors --> H[(Host blocks<br/>pinned memory)]
    Q[gpu/kv_quant.py<br/>int8 KV quantizer] --> TM
    E --> X[Metrics<br/>metrics.py, same format]
```

`TensorPlacementManager` subclasses the shared placement manager: the base class decides what an
action means (including fallbacks), the subclass applies the executed action to the block's tensor.
So the policies, ours and the baselines, run on real memory with no code changes, and the engine's
results come out in the simulator's format for direct comparison. The engine follows the
simulator's request steps (`eventsim.py`) with three differences: an evicted block is recomputed
*exactly* (its tokens are run through the model on top of the preceding blocks), latencies are
measured with a wall clock, and requests run one at a time. Details and simplifications are in
`docs/GPU_GUIDE.md`.

## Platform assumptions (hardware documentation)

The simulator's platform is a model, defined in `hardware.py`. These are its default values;
`src/gpu/calibrate.py` measures each of them on a real GPU and writes a profile that replaces them
(`--profile-file`):

| Quantity | Value | Basis |
|---|---|---|
| GPU class | NVIDIA T4-like | Typical entry-level inference GPU |
| Model | ~1B parameters | Sets the KV bytes per token |
| PCIe transfer | 12 GB/s effective, plus a fixed setup cost per transfer | Assumed typical value, not measured |
| Recompute | tokens / 6,000 tokens per second prefill throughput | Assumed typical value, not measured |
| Compression | removes 50% of a block's size; dequantisation costs 0.05 ms per MB | Assumed (8-bit style quantisation). The real int8 format in `gpu/kv_quant.py` removes about 46% (46.1% with head dim 64, where its fp16 scales cost 1/16 + 1/64 of the int8 data; 46.5% with head dim 128) |
| Block size | 16 tokens | vLLM's default |
| Memory pools | 1 GB GPU, 4 GB (or 512 MB) CPU | Scaled down so pressure appears quickly |

Results labelled "simulated" use these assumed values unless a calibrated profile is named.
