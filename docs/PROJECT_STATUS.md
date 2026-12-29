# Project status against the original plan (24 December 2026)

This document compares the project with what we promised: the approved abstract, the Zeroth Review plan
(`Project_Full_Detail.docx`) and the KTU CSD416 Phase II syllabus. Part 2 explains what has been
built and how it works.

---

## Part 1: Where the project stands

### 1.1 Objectives of the Zeroth Review plan

| # | Objective | Status | Notes |
|---|---|---|---|
| 1 | Adaptive importance score from five factors (recency, frequency, migration cost, compression benefit, GPU pressure) | **Done** | `importance_engine.py`, then re-expressed in milliseconds in `costmodel.py` |
| 2 | Cost-benefit decision engine (keep / migrate / compress / evict), **integrated with vLLM** | **Engine done; vLLM integrated (both tiers; GPU tier not better than vLLM's LRU)** | A fifth action, compress-and-migrate, was added. The main GPU results come from our own engine on Hugging Face Transformers. On vLLM 0.34 the engine runs as a plug-in for vLLM's CPU offloading tier and its GPU prefix cache (`src/vllm_ext/`, see 1.4) |
| 3 | Tier Placement Manager across GPU/CPU | **Done** | `placement.py`; `gpu/tensor_store.py` applies every action to real tensors |
| 4 | Workload-aware adaptation and a self-tuning weight mechanism | **Done; parts off by default** | Workload Monitor (`workload_monitor.py`): classifies traffic (on); its two adjustments (recency emphasis under surges, concurrency headroom) are implemented but off by default because they did not help on the tuning seeds. Adaptive Weight Tuner (`tuner.py`): quality budget and watermarks (on); host price by dual ascent (used by `Ours-ms+cm+dual`); the proposal's regret rule (in a 10 s window with at least 10 migrations, if blocks fetched back within 10 s of being migrated exceed a quarter of them, it raises the migration-cost weight) is implemented and tested but off by default: over 5 seeds on all five workloads and both regimes it changed mean TTFT by at most 1.3 ms, under 1 %, never significantly (`results/regret/`). The headline variant `Ours-ms+host+cm` runs without the tuner |
| 5 | Benchmark against FIFO, LRU and MTDS-style baselines | **Done, and extended** | Also LRU+offload, a static compress-first ladder and an EVICPRESS-style baseline. The final evaluation has 21 policies: 8 baselines and 13 variants of our engine |
| 6 | Measurable improvement in GPU use and latency | **Done** | Measured on a real T4 (requests that continue a conversation): 18-22 % lower mean TTFT and 66-72 % lower P99 than LRU offloading (Qwen2.5-0.5B); 43-49 % lower mean TTFT with Qwen2.5-1.5B |

### 1.2 Metrics the abstract promised

| Metric | Status |
|---|---|
| GPU memory utilisation | Reported (`mean_gpu_util`, saturation ratio) |
| Cache hit ratio | Reported (GPU hit ratio and GPU+host hit ratio) |
| Time-to-first-token | Reported (mean, P50, P99), simulated and measured on a GPU |
| Throughput | Reported since 15 Dec: GPU-time capacity (requests/s), goodput, SLO attainment; optional GPU queue model |
| Migration overhead | Reported (MB migrated and swapped in, transfer time, PCIe queue wait) |
| "Minimal runtime overhead" | Measured (`src/overhead.py`, `results/overhead/`): 9-16 µs to score a block and 0.05-0.11 ms per action (medians of three runs on a laptop CPU; the final evaluation's single run, `results/final/overhead.txt`, gave 6-19 µs and 0.03-0.10 ms), against ~30 ms for one recomputation |

### 1.3 Deliverables

| Deliverable (plan / syllabus) | Status |
|---|---|
| Working prototype | **Done** (simulator and real-GPU engine). **The vLLM plug-in runs on a T4**: exact for full-precision blocks; int8 for every host-tier block -27 % mean TTFT (8 seeds); on both tiers faster than FIFO / MTDS-style on both tiers; with our host tier held fixed, our GPU tier is not faster than vLLM's LRU |
| Evaluation harness with baseline comparisons | **Done**: multi-seed, held-out seeds, paired 95 % confidence intervals |
| Live dashboard of tier decisions | **Done** (19 Dec): `src/live.py` serves the decisions live with FastAPI while the policies run; `src/dashboard.py` writes the same panels to one HTML file for replay |
| Documented results across workloads | **Done**: 4 synthetic workloads plus real traffic (ShareGPT + BurstGPT), simulation plus a T4 GPU |
| Phase II report in the standard format | **To do.** The v3 draft (10 Dec) is a short IEEE-style paper; the syllabus asks for the standard report format (30 marks) |
| Paper for a conference | **Done** (`docs/report/conference/`): 6 pages in the IEEE conference template, all numbers from the final simulation (real-traffic cells re-run on 19 Dec), the third and fourth GPU runs and the vLLM runs 9-16 (updated 24 Dec); all author emails filled in (27 Dec) |
| Project diary / daily log (7 of the guide's 30 marks) | **Not in the repository.** The team must keep it; git history (72 commits, not counting merges, on 14 days) can support it |
| Work breakdown and individual contributions | Team task: record who did what for the guide's 9-mark item |
| Project expo, IPR | Optional |

### 1.4 What was dropped or changed, and why (say this before the examiners ask)

- **vLLM integration, done late and in a narrower form.** The plan scheduled it for months 4-5.
  Our main GPU results come from our own serving engine on Hugging Face Transformers, in which the
  unchanged policies move, quantise and recompute real KV tensors. vLLM's block manager has no
  per-block migrate or compress hooks, so in December we used its CPU offloading connector (stages 1
  and 2) and wrapped its GPU block pool (stage 3):
  1. **Stage 1** (`src/vllm_ext/policy.py`, `scoring.py`): our cost model, with a position-aware
     eviction cost (vLLM's prefix cache recomputes every block after the first missing one),
     chooses which blocks the CPU tier drops.
  2. **Stage 2** (`src/vllm_ext/spec.py`, `tier.py`): for each block vLLM offloads, the engine
     chooses to store it at full precision or as int8. The int8 path quantizes on the GPU. Per
     block, the engine picks the action with the highest net utility from the same cost model.
  3. **Stage 3** (`src/vllm_ext/gpu_policy.py`): the engine chooses which free GPU prefix-cache
     blocks vLLM reuses, pricing each as expected reads x the cheapest way back (host load or
     recompute). The proposal's FIFO and MTDS-style baselines run on both tiers for comparison.
  - **Results (runs 5-10, 21 Dec; `results/vllm/`):**
    - Correctness:
      - The worker's GPU tests pass on the T4.
      - End to end (`check_report.txt`), full-precision mode gives exactly the replies and
        log-probabilities of vLLM's own offloading: 8 of 8 conversations.
      - With every block in int8, 7 of 8 replies are identical.
    - Latency, 512 MiB GPU and host pools, 8 seeds, against vLLM's LRU offloading
      (`summary_g512_8seeds.txt`):
      - int8 for every offloaded block: mean reuse TTFT 881 vs 1196 ms; per seed, -27 % mean and -31 %
        P99 on average (both significant; percentages are means of per-seed changes, see `docs/VLLM.md`). The cached share rises from 0.48 to 0.79.
      - Our engine with the knee: -15 %, faster on 7 of 8 seeds, not significant (run 11 below
        shows this gap to int8 is within noise).
    - With a 768 MiB GPU pool (3 seeds), no difference in the mean is significant, and int8 raises the
      median by 26-38 %.
    - Runs 5 (1 GB pool, offloading barely used) and 8 (256 MiB, saturated) are kept as records.
    - Run 11 (knee sweep, 5 seeds, one session): a lower knee does not help. The default knee gives
      -21 % mean (faster on 5/5 seeds) and -26 % P99 (significant) against LRU offloading, within noise
      of int8 for every block.
    - Run 12 (Qwen2.5-1.5B, 3 seeds, saturated): full precision exact and int8 8/8 identical replies;
      our tier faster on every seed, -15 % mean and P99 on average (8-19 % per seed; P99 significant, mean not).
    - Runs 13-16 (stage 3, Qwen2.5-0.5B, 512 MiB pools, 20 seeds): every configuration gives replies
      identical to vLLM's own (8/8). Our engine on both tiers is faster than FIFO and MTDS-style on both
      tiers on 19 of 20 seeds (seeds 0-9: -39 % and -34 % mean, significant; seeds 10-19, heavier load:
      -24 % and -21 %, not significant). It is **not better than vLLM's LRU on the GPU**: our host tier
      with LRU on the GPU was faster on 19 of 20 seeds (+14 % for ours on both tiers on seeds 0-9,
      significant). A fix between the two rounds (`21c4c81`) did not close the gap. The recommended
      vLLM setup is therefore our host tier with vLLM's LRU on the GPU.
    - Details: `docs/VLLM.md`.
  - Within vLLM, int8 compression only happens on the CPU tier: vLLM's attention reads one KV dtype,
    so a block that stays on the GPU cannot be compressed.
- **SSD tier.** Dropped by the team: the project tiers GPU and host memory only, as the
  proposal's scope line ("single-GPU <-> CPU tiering") already says.
- **Tech stack.** The live dashboard uses FastAPI (optional extra `live`), and one page serves both
  live and replay, so Streamlit was not needed. A `Dockerfile` packages the simulator, the
  experiments and the dashboard (CPU; built and run on Docker 29.10: the dashboard streams from the
  container). The core needs only the Python standard library.

### 1.5 Timeline against the plan

| Planned month | Milestone | Outcome |
|---|---|---|
| 1 | GPU access, vLLM setup, literature | GPU access via Kaggle (T4); literature done; vLLM set up in December (see 1.4) |
| 2 | Memory Tracker, Metadata Collector, FIFO/LRU baselines | Done (Review 1) |
| 3-4 | Importance Engine, Decision Engine, Workload Monitor, Weight Tuner | Done |
| 4-5 | Placement Manager integration with vLLM | Placement done on our own real-GPU engine; vLLM plug-in for its CPU tier and GPU prefix cache built and measured in December |
| 5 | Baseline comparison, experiments, dashboard, report | Experiments, dashboard, final 10-seed evaluation, four GPU runs and the conference paper done (19 Dec); report to do |

**Overall:** the system and its evaluation (every objective in 1.1 except the dropped SSD tier) are
built and measured; section 1.4 says where results fall short, such as vLLM's GPU tier. Not finished are these
deliverables: the report in the standard format, the diary and
the final presentation.

### 1.6 Work done on 16 December before writing the paper

1. **Collected the second Kaggle GPU run.** It had finished on 15 Dec but was never downloaded:
   - the new variants measured on a real T4 (5 seeds);
   - a second, larger model (Qwen2.5-1.5B): calibration, accuracy cost, and 3 seeds of the
     engine replay (run 3, after fixing the out-of-memory failure of run 2 with chunked prefill);
   - a roomy-host replay (4 GB host pool, 3 seeds).
2. **Fixed the simulator's recompute cost model.** Every forward pass now pays a fixed setup of
   about 28 ms on the T4. The old calibrated profile charged long prefills about 18 times too much.
3. **Ran the final evaluation.** 21 policies, 10 held-out seeds, synthetic and real traffic,
   both host regimes, and both the assumed and the measured T4 hardware.
4. **Investigated why Ladder 1 seemed to beat our engine on bursty traffic.** It doesn't: over 5
   seeds the two tie within noise. The dashboard showed one unlucky seed.

### 1.7 Work done on 19 December

1. **Simulator: a reply's KV is stored when decoding ends.** Real-traffic turns grow by "previous
   reply + new prompt"; the simulator used to prefill the reply again on the next turn, which the
   GPU engine (like any server) never does. The three real-traffic cells of the final evaluation
   were re-run. The fixed-price variant now beats LRU+offload on real traffic with the T4 profile
   (80.3 vs 98.6 ms) instead of tying it, which removes the simulator/GPU disagreement the paper
   had left unexplained. It is now significantly faster than LRU+offload in all 15 configurations.
2. **Host-price knee.** `Ours-ms+host+cm+knee`: host memory is free below 50 % utilization (knee
   tuned on seeds 100-102). Kept out of `--set full` so the frozen 21-policy evaluation is unchanged.
3. **Fourth Kaggle run** (`results/gpu/engine_real_v4_*.json`, `summary_run4.txt`): six policies,
   both models, both host pools, in one session. See 2.5.
4. **Paper updated** with both (new Table III), still 6 pages.

### 1.8 Work done 20-22 December

1. **vLLM knee sweep and Qwen2.5-1.5B in vLLM** (runs 11 and 12): a lower knee does not help; the
   plug-in is exact with the larger model too. See 1.4.
2. **vLLM stage 3** (`gpu_policy.py`): the engine on vLLM's GPU prefix cache, plus FIFO and MTDS-style
   on both tiers (runs 13-16, 20 seeds). Faster than those baselines, not faster than vLLM's own LRU
   on the GPU. See 1.4 and `docs/VLLM.md` section 4b.
3. **Docker image** for the simulator, the experiments and the live dashboard.
4. **Audit** of every documented number against the result files; corrections in `aeb24f9`.

---

## Part 2: What is implemented, in detail

### 2.1 The problem

An LLM keeps a KV cache for every conversation: the attention keys and values of every token seen
so far, stored in blocks of 16 tokens. On a T4 with Qwen2.5-0.5B one block is 0.2 MB. Multi-turn
chat reuses and grows these caches, so GPU memory fills up. For each block the server must then
choose:

| Action | Frees on GPU | Costs later if the block is read again |
|---|---|---|
| KEEP | nothing | nothing |
| MIGRATE to host | all of it | a PCIe copy back (~0.03 ms per block on a T4) |
| COMPRESS (int8) | ~46 % | dequantisation (~0.1 ms) and a tiny accuracy loss |
| COMPRESS+MIGRATE | all of it, and about half the host space (54 %) | about half the copy, plus dequantisation |
| EVICT | all of it | a full recomputation (~30 ms per block on a T4) |

### 2.2 The pipeline (one module per box of the Zeroth Review architecture)

1. **Workload Monitor** (`workload_monitor.py`): labels traffic steady, bursty, long-context or
   high-concurrency, using only signals a real server has (arrival counts, block reads, pinned
   memory).
2. **Memory Tracker** (`memory_tracker.py`): enforces the GPU and host pool sizes and reports
   pressure.
3. **Metadata Collector** (`metadata_collector.py`): per-block last access, access count, size,
   tier and conversation.
4. **Importance and cost model** (`importance_engine.py`, `costmodel.py`): turns the five factors
   into, for each action, a *cost* (expected future delay in ms) and a *benefit* (MB freed times a
   shadow price that rises with the square of GPU pressure).
5. **Decision Engine** (`decision_engine.py`): Net Utility = Benefit − Cost; picks the best action.
   KEEP is the zero point, but it is not offered while the controller sheds memory (step 6), so each
   victim gets the best of the actions that free memory.
6. **Pressure-driven controller** (`controller.py`): starts shedding at 85 % GPU use, stops at 70 %,
   and takes victims in order of cheapest relief per MB.
7. **Tier Placement Manager** (`placement.py`): executes the action with fallbacks (for example,
   MIGRATE to a full host becomes EVICT).
8. **Performance Monitor** (`performance_monitor.py`, `metrics.py`): TTFT percentiles, hit ratios,
   transfers, recomputations, throughput.
9. **Adaptive Weight Tuner** (`tuner.py`): every 10 s it
   - raises or lowers the quality penalty so that the share of compressed reads stays within the
     operator's budget;
   - optionally adjusts the host-memory price by dual ascent;
   - optionally corrects the importance weights from outcomes (the proposal's regret rule): in a
     10 s window with at least 10 migrations, when more than 25 % of them are read again within 10 s,
     the migration-cost weight is raised; in the same way (at least 10 compressions, more than 25 % read again), the compression-benefit
     weight is lowered;
   - lowers the watermarks after forced evictions or out-of-memory events.

### 2.3 Platforms the same policy code runs on

- **Event-driven simulator** (`eventsim.py`): replays timestamped requests. Costs follow a hardware
  profile, either assumed or measured. Each forward pass pays a fixed setup plus a per-token prefill
  time.
- **Real traffic** (`realtrace.py`): ShareGPT conversations arriving on BurstGPT timing.
- **Real-GPU engine** (`src/gpu/engine.py`): a Transformers model serving multi-turn chats. Every
  policy action happens to real tensors, and TTFT is measured. Tests confirm that after an offload
  or a recompute the model predicts exactly what the uncached model predicts.
- **GPU tools**:
  - `calibrate.py` measures PCIe, forward-pass setup, prefill, decode and dequantisation;
  - `quality.py` measures perplexity, top-1 agreement and KL with compressed blocks;
  - `kv_quant.py` is the int8 quantiser.
- **Dashboard** (`dashboard.py`): a replayable HTML view of one run.
- **Tests**: 399 automated tests (`docs/TEST_REPORT.md`); CI on Python 3.10, 3.11 and 3.13.

### 2.4 Baselines

| Policy | What it is |
|---|---|
| FIFO, LRU | Evict only |
| LRU+offload | LRU victims go to host memory |
| MTDS-style | The base paper's two-level threshold eviction (re-implemented) |
| EVICPRESS-style | Joint compression and eviction per conversation with EVICPRESS's utility (re-implemented) |
| Ladder *f* | Static compress-first-then-offload, with at most a fraction *f* of blocks compressed |

### 2.5 Results so far

| Finding | Evidence |
|---|---|
| Real T4, Qwen2.5-0.5B, real traffic, 5 seeds, mean TTFT of requests that continue a conversation: our engine with compress-and-migrate gets 42.2-44.4 ms, against LRU+offload 53.8, EVICPRESS-style 51.3 and MTDS-style 77.8. P99 falls from 424 ms to 117-146 ms | `results/gpu/engine_real_v3_05b.json` |
| Real T4, Qwen2.5-1.5B (3 seeds), same measure: 140-156 ms with compress-and-migrate, against 273 for LRU+offload, 203 for EVICPRESS-style and 288 for MTDS-style | `results/gpu/engine_real_v3_15b.json` |
| Real T4, roomy host (4 GB, 3 seeds): nothing is recomputed and LRU+offload (39.2 ms) is within 1 % of the fastest policy (EVICPRESS-style, 39.0 ms); the fixed host price compresses for no gain (42.8 ms), the self-adjusting price does not (39.7 ms) | `results/gpu/engine_real_v3_05b_roomy.json` |
| Real T4, fourth run: the knee variant ties LRU+offload with a 4 GB host (0.5B: 38.1 vs 37.7 ms, no compressed reads; the fixed price is 41.3) and keeps the small-host gains (0.5B: 43.4 vs 53.1 ms; 1.5B, 5 seeds: 119.5 vs 237.8 ms, fastest of six). +dual is as good in both regimes (41.1 and 38.3 ms with 0.5B) | `results/gpu/summary_run4.txt` |
| int8 KV blocks cost almost no accuracy: with every block compressed, perplexity changes by +0.07 % (0.5B) and −0.01 % (1.5B), and top-1 agreement is 99.6 % | `results/gpu/quality_*.json` |
| The static compress-everything ladder matches our latency, but serves more reads from compressed blocks: 81 % against our 32-48 % with Qwen2.5-0.5B, 78 % against 63-73 % with Qwen2.5-1.5B | same files |
| Simulation, 15 configurations x 10 held-out seeds: Ours-ms+host+cm (fixed host price, compress-and-migrate, no tuner) is significantly faster than LRU+offload and MTDS-style in all 15 and than EVICPRESS-style in 12; against Ladder 1 it wins 5, ties 8 and loses 2. GPU-time capacity is 1.18-3.2x that of LRU+offload | `results/final/summary.txt` |

**Honest caveats:**
- On vLLM, the significant gains come from the CPU tier (int8; our default knee is within noise of
  it). Our engine on both of vLLM's tiers beats FIFO and MTDS-style on both tiers, a comparison that includes our
  int8 host tier; with our host tier held fixed, our GPU-tier choice is not better than vLLM's own LRU.
- The MTDS-style and EVICPRESS-style baselines re-implement the published decision rules; they are
  not the original systems.
- The simulator's pools are scaled down so that small models feel memory pressure.
- On latency alone, the static ladder is as good as our engine.
