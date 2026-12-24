# The vLLM plug-in

This project's decision engine (called MTKV-CA in the paper) runs inside **vLLM 0.34** as a plug-in, on
both of vLLM's tiers: the CPU (host) offloading tier and the GPU prefix cache. vLLM's source is not
modified: everything loads through vLLM's extension points (the `OffloadingConnector`'s policy and spec
hooks, and the `vllm.general_plugins` entry point). The code is in `src/vllm_ext/`.

## 1. What it does, and what it does not

vLLM keeps the KV cache in 16-token GPU blocks. With the `OffloadingConnector`, blocks also get copied to a
CPU (host) memory pool, and a later request that needs them loads them back instead of recomputing them.
vLLM lets two parts of that tier be replaced, and we replace both:

| Stage | vLLM extension point | Our code | What our engine decides |
|---|---|---|---|
| 1 | `eviction_policy` + `cache_policy_module_path` (a `CachePolicy`) | `policy.py`, `scoring.py` | **Which host blocks to drop** when the host pool is full: the cheapest expected delay first, by the millisecond cost model |
| 2 | `spec_name` + `spec_module_path` (an `OffloadingSpec`: manager + worker) | `spec.py`, `tier.py` | **How to keep each block vLLM offloads**: full precision (2 host slots), int8 (1 slot), or not at all; and, as in stage 1, which blocks to drop |
| 3 | `vllm.general_plugins` entry point (also installed when vLLM imports `spec.py` or `policy.py`) | `gpu_policy.py` | **Which GPU blocks vLLM reuses** when it needs room: the cheapest expected delay first, where a block with a host copy costs a PCIe load and one without costs a recompute |

**Position-aware eviction (both stages).** A prefix cache recomputes every block after the first missing
one. Dropping block *i* of a conversation therefore also costs every later block. `scoring.BlockTable`
tracks each block's position in its conversation. Blocks whose predecessor is already gone ("dead") are
dropped first, and dropping a block marks its successors dead. On the GPU tier a block is also priced
with every later block of its chain, since dropping it makes them unreachable; otherwise a head with a
cheap host copy would go before its own tail (runs 13-14, fixed in `21c4c81`).

**int8 on the GPU (stage 2).** `Int8Worker` quantizes a block on the GPU before copying it to the host:
symmetric absmax, one fp16 scale per head vector of 64 values. One int8 page (4096 values + 64 scales
= 4224 bytes) fills one host slot. A full-precision page fills two slots. Loads copy the slot back to a
GPU staging buffer, dequantize on the GPU, and write the block into vLLM's KV tensors. All copies use
vLLM's own batched copy operation (`swap_blocks_batch`) on side streams.

**The decision (stage 2).** For each batch of blocks vLLM offers, `OffloadTier.decide()` prices a fresh
block with the same `MsImportanceEngine` used by the simulator and the Transformers engine. It compares
MIGRATE (full precision), COMPRESS_MIGRATE (int8) and EVICT (do not store) and picks the highest net
utility. The host memory price is zero below the *knee* (default 0.5 of the host pool) and rises above it,
so a lightly used host keeps full precision.

**The GPU tier (stage 3).** vLLM keeps finished requests' blocks on the GPU as a prefix cache. When it
needs room, it reuses the block freed longest ago (LRU). vLLM has no policy hook here, so
`gpu_policy.install()` wraps six methods of vLLM's `BlockPool` (allocate, free, prefix hit, hash insert,
hash removal and prefix-cache reset). It changes only *which* free cached blocks are reused first: never which blocks are free,
never the KV data. The policy is chosen with `KVCM_GPU_POLICY`:
- `cost-aware` (ours) prices losing each block's GPU copy as expected reads × the cheapest way back:
  a PCIe load if stage 2 holds a host copy (about 0.03 ms for a full-precision copy on the T4; an int8
  copy adds dequantisation and the quality penalty, about 0.6 ms in all), otherwise a recompute (about
  30 ms). It is position-aware, as on the host tier.
- `fifo` and `mtds` are the proposal's baselines on the GPU tier: FIFO, and the base paper's static
  thresholds (`policies.MTDSStylePolicy`, ported). `policy.MTDSPolicy` is the same rule on the host tier.

Together, stages 2 and 3 give every block that leaves the GPU one of the proposal's actions: KEEP (not
chosen), MIGRATE (a full-precision host copy), COMPRESS_MIGRATE (an int8 host copy) or EVICT (no copy).

**What is not covered (limits):**
- **COMPRESS in place on the GPU** (an int8 block that stays on the GPU) is not possible inside vLLM:
  its attention kernels read one KV dtype for the whole cache. It is used in the simulator and in our
  Transformers engine. The controller's watermarks (shedding before memory runs out) are not used
  either: vLLM frees GPU blocks only when it needs them.
- One GPU, one KV-cache group, one GPU block per offloaded chunk, fp16 or bf16 KV
  (`AdaptiveOffloadingSpec` checks these and refuses other setups).
- Measured on one GPU type (T4) and two models (Qwen2.5-0.5B and Qwen2.5-1.5B); the GPU tier (stage 3)
  only with Qwen2.5-0.5B and 512 MiB pools.

So inside vLLM the engine can make the eviction and placement decisions on both tiers. In-place GPU
compression is the one action it cannot take there. **Measured, though, our GPU-tier choice is not better
than vLLM's own LRU** (section 4b): the recommended setup is our host tier (`adaptive`) with vLLM's LRU on
the GPU.

## 2. How to run it

Needs a CUDA GPU and `pip install -e ".[vllm]"` (vLLM 0.34.0). On Kaggle's T4 the job scripts install it.

```bash
# correctness: 8 conversations, two rounds, greedy; compare replies with vLLM's own offloading
python -m src.vllm_ext.check run --config offload-lru   --out results/vllm/check.json
python -m src.vllm_ext.check run --config adaptive-full --out results/vllm/check.json
python -m src.vllm_ext.check run --config adaptive-int8 --out results/vllm/check.json
python -m src.vllm_ext.check compare results/vllm/check.json

# latency: replay 200 s of real traffic (ShareGPT on BurstGPT timing) through vLLM
KVCM_STATS=results/vllm/stats.json python -m src.vllm_ext.replay --config adaptive --seed 0 \
    --gpu-pool-mb 512 --cpu-pool-mb 512 --duration 200 --out results/vllm/run.json

# tables: mean/std over seeds and paired 95 % intervals against offload-lru
python -m src.vllm_ext.summarize results/vllm/run.json
python -m src.vllm_ext.paired results/vllm/run.json
```

Configurations (`--config`):

| Name | What it sets |
|---|---|
| `gpu-only` | no offloading (vLLM's prefix cache only) |
| `offload-lru`, `offload-arc` | vLLM's built-in offloading with its LRU / ARC eviction |
| `offload-fifo` | vLLM's offloading with FIFO eviction (`policy.FIFOPolicy`) |
| `cost-aware` | stage 1: vLLM's offloading, our eviction (`policy.CostAwarePolicy`) |
| `adaptive` | stage 2: our tier, knee 0.5 |
| `adaptive-k25`, `adaptive-k0` | stage 2 with knee 0.25 / 0 (int8 from ~37 % / ~16 % host use) |
| `adaptive-full`, `adaptive-int8` | stage 2 ablations: always full precision / always int8 |
| `base-fifo` | FIFO on both tiers (`policy.FIFOPolicy` + GPU `fifo`) |
| `base-mtds` | MTDS-style static thresholds on both tiers (`policy.MTDSPolicy` + GPU `mtds`) |
| `mtkv-ca` | our engine on both tiers: stage 2 (knee 0.5) + GPU `cost-aware` |
| `mtkv-ca-full` | as `mtkv-ca` with full precision only (for the exactness check) |

The host tier column is what the config sets; every config other than the last four keeps vLLM's LRU on
the GPU. Besides TTFT, the replay records end-to-end latency, output throughput (generated tokens per
second) and GPU utilization (NVML, sampled every 0.5 s).

Settings in `kv_connector_extra_config` for our spec: `tier_mode` (`adaptive`, `full`, `int8`),
`host_price_knee`, `host_price_multiplier`, `head_dim`. Environment: `KVCM_PROFILE` (the hardware profile
the cost model uses, default `results/gpu/profile.json`), `KVCM_GPU_POLICY` (set by the replay from the
config), `KVCM_GPU_STATS` (the GPU policy's counters) and `KVCM_STATS` (a JSON file the tier rewrites
with its counters).

## 3. Results (Kaggle T4, Qwen2.5-0.5B unless stated; files in `results/vllm/`)

How to read the numbers: a percentage change is the mean of the per-seed changes against the baseline on
the same seed (`src.vllm_ext.paired`, "mean pct"); it can differ from the ratio of the means in the table
(for example int8's P99 below: −31 % per seed on average, 5281 against 6853 ms as means). The ± interval is
the 95 % confidence interval of the paired difference in ms; "significant" means it excludes zero.

**Correctness** (`check_report.txt`, run 9). With every block at full precision, all 8 conversations give
exactly the replies and log-probabilities of vLLM's own offloading. With every block in int8, 7 of 8 replies
are identical (88 % of tokens before the first difference; mean |Δ log-prob| 0.017). The worker's GPU
tests (`tests/test_vllm_worker.py`) pass on the T4: full precision restores byte-for-byte, and the int8
error stays within half a quantization step.

**Latency, 512 MiB GPU and host pools, 8 seeds** (runs 9 and 10, `summary_g512_8seeds.txt`), mean reuse
TTFT (time to first token of requests that continue a conversation):

| Host tier | Mean (ms) | Δ vs LRU (95 % CI) | P99 (ms) | Reused tokens from cache |
|---|---|---|---|---|
| vLLM LRU offloading | 1196 | — | 6853 | 0.48 |
| ours, knee 0.5 (`adaptive`) | 1076 | −120 ± 237 (−15 %, 7/8 seeds) | 5742 | 0.78 |
| int8 for every block | **881** | **−315 ± 301 (−27 %, 8/8 seeds)** | **5281** | 0.79 |

int8 lowers mean and P99 TTFT significantly; the median does not change significantly. The server is
heavily loaded here (mean TTFT above a second). Our tier with the default knee keeps the first ~58 % of
the host at full precision, which costs it most of int8's gain.

**Other pool sizes.** 768 MiB GPU pool (3 seeds): no difference in the mean is significant, and int8 raises
the median by 26-38 %. 1 GB (run 5): offloading itself barely matters (cached share without and with it: 0.805 and 0.807 on
seed 0, 0.777 and 0.770 on seed 1). 256 MiB (run 8): the server is saturated (mean TTFT 17-25 s), so that
run measures queueing.

**Knee sweep and Qwen2.5-1.5B** (runs 11 and 12): see section 4. **The GPU tier** (runs 13-16): section 4b.

## 4. Knee sweep and Qwen2.5-1.5B

**Knee sweep** (run 11, `summary_run11_knee.txt`): Qwen2.5-0.5B, 512 MiB pools, 5 seeds, all five
configurations in one Kaggle session. Mean reuse TTFT against vLLM's LRU offloading:

| Host tier | Mean (ms) | vs LRU | P99 (ms) | vs LRU | Reused tokens from cache |
|---|---|---|---|---|---|
| vLLM LRU offloading | 1135 | — | 7473 | — | 0.48 |
| int8 for every block | 840 | −28 %, 5/5 seeds, significant | 5239 | −38 %, significant | 0.78 |
| ours, knee 0.5 (default) | 856 | −21 %, 5/5 seeds, not significant | 5688 | −26 %, significant | 0.78 |
| ours, knee 0.25 | 1155 | −13 %, 4/5 seeds, not significant | 5099 | not significant | 0.79 |
| ours, knee 0 | 1027 | −19 %, 4/5 seeds, not significant | 5167 | not significant | 0.79 |

A lower knee does **not** help. No knee differs significantly from int8-for-every-block, and the
default knee 0.5 is the best of the three here. Two of the five seeds hit traffic bursts that saturate
the server (mean TTFT 1.3-3.4 s, varying from run to run), which makes the runs noisy. The earlier gap
between the default knee and int8 (−15 % against −27 % over runs 9-10) is within that noise, not an
effect of the knee. The default stays at 0.5.

**Qwen2.5-1.5B** (run 12, `summary_run12_15b.txt`, `check15_report.txt`):
- Correctness: full precision gives 8 of 8 replies identical to vLLM's own offloading, with zero
  log-probability difference; int8 also gives 8 of 8 identical replies (mean |Δ log-prob| 0.006).
- Latency, GPU and host pools of 1180 MiB (2.3× the 0.5B pools, since its blocks are 2.3× larger), 3 seeds.
  This setup turned out to be **saturated**: mean TTFT is 10-16 s, against about 1 s with
  Qwen2.5-0.5B (the data does not separate queueing from compute). Against LRU offloading, our tier (knee 0.5) lowers mean TTFT by 15 % and
  P99 by 15 % on average per seed, and is faster on all 3 seeds (8-19 % per seed; P99 significant, mean not). int8 for every block: −19 % mean and −16 %
  P99, both significant. Knee 0: −16 % mean (significant) and −13 % P99 (significant), close to knee 0.5. Offloading itself
  matters here: without it (`gpu-only`), mean TTFT is 23 % higher than with LRU offloading on average per
  seed (higher on all 3 seeds, not significant).

## 4b. The GPU tier (stage 3)

Runs 13-16: Qwen2.5-0.5B, 512 MiB GPU and host pools, 200 s replay, five configurations per seed in one
Kaggle session. `mtkv-ca` is our engine on both tiers; `adaptive` is our host tier with vLLM's LRU on the
GPU; `base-fifo` and `base-mtds` are the proposal's baselines on both tiers. Mean reuse TTFT
(`summary_run13_14_stage3.txt`, `summary_run15_16_stage3.txt`):

| Config | Seeds 0-9, before the fix (ms) | Seeds 10-19, after the fix (ms) |
|---|---|---|
| vLLM LRU offloading (`offload-lru`) | 1038 | 1955 |
| FIFO on both tiers (`base-fifo`) | 1616 | 2602 |
| MTDS-style on both tiers (`base-mtds`) | 1425 | 2446 |
| ours on the host, LRU on the GPU (`adaptive`) | **877** | **1858** |
| ours on both tiers (`mtkv-ca`) | 998 | 1998 |

Paired changes of `mtkv-ca` (mean of per-seed changes; significant = the 95 % interval of the paired
difference excludes zero):

| Against | Seeds 0-9 | Seeds 10-19 |
|---|---|---|
| `base-fifo` | mean −39 %, P99 −39 %, 10/10 seeds, both significant | mean −24 %, 9/10 seeds, not significant; end-to-end latency −8 %, significant |
| `base-mtds` | mean −34 %, P99 −32 %, 10/10 seeds, both significant | mean −21 %, 9/10 seeds, not significant |
| `offload-lru` | mean −8 %, P99 −17 %, not significant | mean +4 %, P99 −12 %, not significant |
| `adaptive` | mean **+14 %**, 0/10 seeds faster, significant | mean +11 %, 1/10 seeds faster, not significant; P50 +24 %, 0/10 seeds faster |

- **Correct.** With every configuration (including `mtkv-ca-full`, `base-fifo`, `base-mtds`), all 8 check
  conversations give the replies of vLLM's own offloading (`check13_report.txt`, `check17_report.txt`);
  the GPU policy only reorders which free cached blocks are reused. Its tests pass on the T4, including
  two that install it into vLLM's `BlockPool` (`run13_log_03_worker_tests.txt`, ..., `run16_...`).
- **Against the proposal's baselines** our engine on both tiers is faster on 19 of 20 seeds; significant
  on seeds 0-9. Those baselines keep vLLM's full-precision host tier, so the comparison also credits our
  int8 host tier: no run isolates our GPU tier against FIFO or MTDS-style. Seeds 10-19 carry heavier load (mean TTFT about 2 s) and wider intervals.
- **Against vLLM's LRU on the GPU it is not better.** The same host tier with vLLM's LRU on the GPU
  (`adaptive`) was faster on 19 of 20 seeds. Both use the cache equally (cached share 0.76-0.78), so the
  difference is *where* reused blocks come from: our choice drops GPU blocks that have a host copy first
  (96-98 % of its victims, per seed on average), so more reuses wait for a load from the host.
- **What was fixed in between.** In runs 13-14, 80 % of our GPU victims were dead blocks (per seed on average): a chain's head,
  cheap to reload from its host copy, went before its own tail. `21c4c81` prices a block with the chain
  behind it. Dead victims fell to 71 % (runs 15-16), and the gap to `adaptive` did not close.
- **Likely cause (not measured directly).** The cost model prices a host load at its PCIe and
  dequantization time, calibrated on our own engine. In vLLM a request whose blocks must be loaded also
  waits for the connector and extra scheduler steps, so a GPU hit is worth more than the model says.
  The victim choice also runs in vLLM's scheduler: 0.31-0.43 ms per allocation, and 2.4-3.2 s with the
  policy's other hooks per replay (each replay of 200 s of traffic took 211-341 s); FIFO / MTDS-style:
  about 0.2 ms and 1.3-1.4 s.
- **A modelling limit.** `BlockTable` keeps each block in one chain, the request that released it last.
  When several conversations share a cached prefix, dropping that prefix does not price or mark dead the
  other conversations' later blocks. Tracking prefixes as a tree would fix this; it is not done.

## 5. History

| Run | Commit | What it showed |
|---|---|---|
| 5 | stage 1 | every policy tied at a 1 GB GPU pool; stage 1's scheduler-side scoring was slow (fixed in `fe56306`, 12× cheaper) |
| 7 | stage 2 | worker tests pass; the end-to-end check could not start (its model length exceeded its GPU blocks; fixed) |
| 8 | `fe56306` | 256 MiB pool saturated; int8 more than doubled the cached share (0.29 to 0.71) but a per-layer worker was slow (fixed in `1f6b294`) |
| 9 | `1f6b294` | correctness check passes; 512 and 768 MiB pools, 3 seeds |
| 10 | `1f6b294` | 5 more seeds at 512 MiB |
| 11 | `498a313` | knee sweep: a lower knee does not help; the default (0.5) is within noise of int8 |
| 12 | `498a313` | Qwen2.5-1.5B: correct (full exact, int8 8/8); faster than LRU on every seed, in a saturated setup |
| 13-14 | `252d9ba` | stage 3, 10 seeds: correct (all configs 8/8 identical); ours on both tiers beat FIFO and MTDS-style on both tiers, but was slower than ours on the host with vLLM's LRU on the GPU (80 % of its GPU victims were dead blocks; fixed in `21c4c81`) |
| 15-16 | `21c4c81` | stage 3 after the fix, new seeds 10-19: correct; still faster than FIFO / MTDS-style on 9/10 seeds, still not faster than vLLM's LRU on the GPU (section 4b) |
