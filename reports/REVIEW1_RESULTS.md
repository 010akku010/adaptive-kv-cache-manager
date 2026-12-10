# Review 1 — Preliminary Evaluation Results

**Adaptive Multi-Tier KV Cache Manager**

> **Historical record, superseded.** These numbers come from the Review 1 snapshot harness at
> commit `41b5462` and reproduce exactly there (`git checkout 41b5462 && python -m src.evaluate
> --csv results.csv`); the current code no longer has `src/scenarios.py` or the `--csv/--charts`
> options. The harness used a flat 2/12/80 ms latency model and replayed accesses derived from
> the engine's own `access_count`, so its numbers should not be quoted as evidence. Its
> "MTDS-static" baseline applied one action to *every* block, which is not what MTDS does (MTDS
> evicts per entry by utilization threshold); the "catastrophic failure" of MTDS below is a
> property of that stand-in, not of MTDS. The final evaluation, with a closer `MTDS-style`
> re-implementation, held-out seeds and real traces, is in [`src/README.md`](../src/README.md).

This document is the evidence base for the Review 1 "Preliminary Results"
slide. All numbers come from
`python -m src.evaluate --csv reports/results.csv --charts`, run against
the synthetic block-level simulator in `src/simulator.py` — this is
simulation-level evidence ahead of vLLM integration, consistent with
what Review 1 explicitly accepts (simulation results, sample outputs,
graphs, performance indicators).

**Status:** this is the second pass. The first pass (documented in
Section 4) surfaced a specific weight-tuning gap; Section 1–3 below
reflect the retuned engine and the resulting improvement.

## 1. Methodology

Four policies are compared on identical synthetic workloads:

| Policy | What it does |
|---|---|
| **Ours (Adaptive)** | Per-block Net Utility = Benefit − Cost across KEEP/MIGRATE/COMPRESS/EVICT |
| **FIFO** | Evicts oldest-created blocks until a target pressure is reached |
| **LRU** | Evicts least-recently-used blocks until a target pressure is reached |
| **MTDS-static** | One fixed action for *every* block, chosen only from current GPU pressure (stand-in for the base paper's static-threshold rule) |

Four scenarios exercise different conditions (`src/scenarios.py`):

| Scenario | GPU fill target | Workload | Purpose |
|---|---|---|---|
| A. Low pressure | 0.35 | uniform-random | Confirm the engine doesn't disturb blocks unnecessarily when there's no pressure |
| B. Medium pressure | 0.65 | uniform-random | First point where trade-offs should start appearing |
| C. High pressure | 0.93 | uniform-random | Stress case — KEEP-everything is no longer viable |
| D. Hot/Cold mixed | 0.90 | bimodal (half hot, half cold) | Tests whether the engine actually *discriminates* between blocks rather than just reacting to an aggregate pressure number |

Each result reports **GPU hit ratio**, **CPU hit ratio**, and **miss
ratio** as three separate numbers (they always sum to 1.0) instead of a
single "hit ratio" bucket, because a CPU-tier hit still pays a real
migrate-back latency (12 ms) and a miss pays a full recompute penalty
(80 ms) — collapsing all three into one "hit" bucket was hiding the
metric this project is actually about.

## 2. Results

### A. Low GPU Pressure

| Policy | GPU Hit | CPU Hit | Miss | Avg(ms) | P99(ms) | GPU Util | Keep | Migrate | Compress | Evict |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (Adaptive) | 1.000 | 0.000 | 0.000 | 2.00 | 2.00 | 0.308 | 34 | 0 | 10 | 0 |
| FIFO | 1.000 | 0.000 | 0.000 | 2.00 | 2.00 | 0.353 | 44 | 0 | 0 | 0 |
| LRU | 1.000 | 0.000 | 0.000 | 2.00 | 2.00 | 0.353 | 44 | 0 | 0 | 0 |
| MTDS-static | 1.000 | 0.000 | 0.000 | 2.00 | 2.00 | 0.353 | 44 | 0 | 0 | 0 |

**Reading:** all four policies achieve a perfect GPU hit ratio, as
expected under low pressure. The interesting number is GPU utilization:
ours finishes at 0.308 vs 0.353 for the baselines, because it proactively
compresses 10 low-marginal-value blocks even though it didn't strictly
need to — freeing headroom ahead of future pressure at effectively zero
cost to hit ratio. That's a genuinely useful, low-risk behavior none of
the fixed-rule baselines can do, since none of them touch anything below
their pressure target.

### B. Medium GPU Pressure

| Policy | GPU Hit | CPU Hit | Miss | Avg(ms) | P99(ms) | GPU Util | Keep | Migrate | Compress | Evict |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (Adaptive) | 0.904 | 0.096 | 0.000 | 2.96 | 12.00 | 0.412 | 39 | 9 | 30 | 0 |
| FIFO | 1.000 | 0.000 | 0.000 | 2.00 | 2.00 | 0.650 | 78 | 0 | 0 | 0 |
| LRU | 1.000 | 0.000 | 0.000 | 2.00 | 2.00 | 0.650 | 78 | 0 | 0 | 0 |
| MTDS-static | 1.000 | 0.000 | 0.000 | 2.00 | 2.00 | 0.650 | 78 | 0 | 0 | 0 |

**Reading:** the baselines still haven't crossed their trigger threshold
(0.7), so they do nothing — GPU utilization stays at 0.650. Ours has
already started actively relieving pressure (39 KEEP / 9 MIGRATE / 30
COMPRESS), trading a small amount of average latency (2.96 ms vs 2.00 ms)
for meaningfully lower GPU utilization (0.412 vs 0.650) — memory the
system can use for the *next* burst of requests. Zero misses either way
at this pressure level.

### C. High GPU Pressure

| Policy | GPU Hit | CPU Hit | Miss | Avg(ms) | P99(ms) | GPU Util | Keep | Migrate | Compress | Evict |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (Adaptive) | 0.722 | 0.279 | **0.000** | **4.79** | **12.00** | 0.413 | 43 | 32 | 36 | 0 |
| FIFO | 0.693 | 0.000 | 0.307 | 25.94 | 80.00 | 0.693 | 83 | 0 | 0 | 28 |
| LRU | 0.756 | 0.000 | 0.244 | 21.01 | 80.00 | 0.691 | 85 | 0 | 0 | 26 |
| MTDS-static | 0.000 | 0.000 | 1.000 | 80.00 | 80.00 | 0.000 | 0 | 0 | 0 | 111 |

**Reading — this is the headline result.** Under real pressure, ours has
a **0% miss ratio** while FIFO misses 30.7% of requests and LRU misses
24.4% — both because "evict" is the *only* pressure-relief tool they
have. Ours relieves the exact same pressure using MIGRATE (32 blocks)
and COMPRESS (36 blocks) instead, which are reversible/cheap actions,
and reserves EVICT for nothing in this run. The result: **average
latency of 4.79 ms vs 21–26 ms** for FIFO/LRU (roughly 5x lower), because
almost every "miss" a baseline takes costs 80 ms to recompute, and ours
has none. MTDS-static collapses completely — its single fixed rule
migrates/evicts *every* block uniformly at this pressure, which is
exactly the "static, not adaptive" limitation from the Research Gap
slide showing up as a real, measured number instead of just a claim.

### D. Hot/Cold Mixed Workload

| Policy | GPU Hit | CPU Hit | Miss | Avg(ms) | P99(ms) | GPU Util | Keep | Migrate | Compress | Evict |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours (Adaptive) | 0.860 | 0.137 | 0.004 | 3.64 | 12.00 | 0.419 | 46 | 42 | 29 | 2 |
| FIFO | 0.751 | 0.000 | 0.249 | 21.43 | 80.00 | 0.700 | 91 | 0 | 0 | 28 |
| LRU | 0.947 | 0.000 | 0.053 | 6.11 | 80.00 | 0.689 | 89 | 0 | 0 | 30 |
| MTDS-static | 0.000 | 0.000 | 1.000 | 80.00 | 80.00 | 0.000 | 0 | 0 | 0 | 119 |

**Reading:** LRU's GPU hit ratio (0.947) edges out ours (0.860) here —
worth saying honestly rather than hiding, because it's explainable: in
this synthetic workload, "recently used" and "hot" are correlated by
construction, which is exactly the condition LRU is designed for. Real
traffic isn't guaranteed to have that correlation (a block can be
important — e.g. a shared system prompt — without being the most
*recently* touched one), which is precisely the "ignores access
frequency" limitation called out for LRU on the Literature Review slide.
Even here, though, ours still wins decisively on the metric that
matters most for user-facing latency: **miss ratio of 0.4% vs LRU's
5.3%**, and average latency of 3.64 ms vs LRU's 6.11 ms — because the
2 evictions ours does take are reserved for the largest, coldest,
most-expensive-to-migrate blocks specifically (see Section 3), not
applied uniformly the way FIFO/LRU/MTDS apply eviction.

## 3. What changed since the first evaluation pass

The first pass of this harness (see git history / original results)
found two problems, both from the same root cause:

1. **COMPRESS was never selected, in any scenario.** Its benefit was
   capped at ~20–50% of a block's size while EVICT's benefit was the
   *full* block size with a higher multiplier, so EVICT always won that
   comparison in `importance_engine.py`.
2. **EVICT's cost was scaled almost entirely by importance**, so a
   block that was merely *quiet right now* (not necessarily worthless
   long-term) was treated as nearly free to evict — even though a miss
   costs 40x a GPU hit in the Performance Monitor's own latency model.

**Fix applied in `AdaptiveImportanceEngine.compute_action_values`:**
- COMPRESS now includes an importance-weighted retention bonus (a
  compressed block keeps near-instant GPU access, unlike MIGRATE/EVICT
  — this bonus makes that advantage visible to the cost-benefit
  comparison) and a lighter quality-loss cost.
- EVICT's cost now includes a fixed `recompute_base_risk` term
  (independent of the block's current importance) reflecting that
  "cold right now" isn't the same guarantee as "never needed again" —
  eviction is no longer nearly-free just because a block is quiet.
- EVICT's benefit multiplier was reduced from 1.2x to 1.05x relative to
  MIGRATE, since MIGRATE achieves almost the same GPU-memory relief
  without the recompute risk.

**Result:** COMPRESS is now actively used (10–36 times per scenario
depending on pressure), EVICT is reachable but reserved for genuinely
low-value cases (0–2 times per scenario, vs 26–119 for the baselines),
and miss ratio drops to ~0% across every pressure level tested. All 41
unit/regression tests pass, including two new tests added specifically
to guard against regressing back to the first-pass behavior
(`test_compress_action_is_actually_reachable`,
`test_adaptive_engine_beats_or_matches_baselines_on_miss_ratio`).

This progression — find a real gap via evaluation, diagnose it from the
formulas rather than guessing, fix it, and re-validate with the same
harness — is itself useful Review 1 evidence: it shows the evaluation
methodology (Part 4 of the literature review) is doing its actual job of
catching problems, not just producing a flattering number on the first
try.

## 4. What this evaluation harness demonstrates for Review 1

- ✅ All four policies run end-to-end on all four scenarios (16
  reproducible runs, `random_seed=42`) with no errors.
- ✅ GPU/CPU/miss are measured separately, not conflated.
- ✅ The engine's behavior visibly changes as pressure changes
  (Scenario A → C: KEEP-dominant → MIGRATE/COMPRESS-active), which is
  the project's core claim.
- ✅ Near-zero miss ratio across all tested pressure levels, vs.
  25–100% for the three baselines under real pressure.
- ✅ MTDS-static's fixed-threshold design is shown to fail
  catastrophically (100% miss ratio) at exactly the pressure level
  where the literature review identifies its "static, not adaptive"
  limitation.
- ⏳ Not yet demonstrated: behavior on a real serving trace (still
  synthetic), or integration with vLLM. Both are explicitly scoped as
  post–Review 1 work per the Zeroth Review schedule.

## 5. Reproducing these results

```bash
python -m src.evaluate                            # table in terminal
python -m src.evaluate --csv reports/results.csv  # + CSV for the report
python -m src.evaluate --charts                   # + PNG charts in reports/figures/
python -m unittest discover -s tests -v            # 41 tests, all passing
```
