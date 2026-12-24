# Test Report

Generated 2026-12-24 by `scripts/make_test_report.py`. Python 3.10.11, Windows 11, 8 CPU cores. All runs are deterministic (fixed seeds).

## Summary

**399 tests, 373 passed, 0 failed, 26 skipped, in 344 s.**

| Category | What it checks | Tests | Passed | Failed | Skipped | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| Unit | One module in isolation, with hand-computed expected values. | 267 | 265 | 0 | 2 | 61.8 |
| Integration | Several modules wired together: controller + tracker + placement, the event simulator, the evaluation harness, real-trace replay, the real-tensor engine (a tiny local model on CPU; its next-token output must equal the uncached model's), and the vLLM int8 worker (needs CUDA; run on the Kaggle T4, skipped elsewhere). | 99 | 75 | 0 | 24 | 108.1 |
| Functional | The user-facing demo and the live dashboard: recording, replay, live polling and export behave as documented. | 20 | 20 | 0 | 0 | 25.9 |
| Stress | Heavy load, tiny memory pools and bursty traffic; the simulator's invariants must still hold. | 5 | 5 | 0 | 0 | 61.0 |
| Performance | Wall-clock budgets that catch a quadratic slow-down. | 2 | 2 | 0 | 0 | 9.4 |
| Acceptance | The project's headline claims (AC1-AC6) checked end to end. | 6 | 6 | 0 | 0 | 69.3 |

## By test module

| Module | Category | Tests | Passed | Time (s) |
|---|---|---:|---:|---:|
| `test_acceptance` | Acceptance | 6 | 6 | 69.3 |
| `test_analysis` | Unit | 16 | 16 | 0.0 |
| `test_clock` | Unit | 7 | 7 | 0.0 |
| `test_compress_migrate` | Unit | 17 | 17 | 1.8 |
| `test_controller` | Integration | 16 | 16 | 0.0 |
| `test_core_modules` | Unit | 26 | 26 | 0.0 |
| `test_costmodel` | Unit | 24 | 24 | 0.0 |
| `test_demo` | Functional | 12 | 12 | 18.0 |
| `test_evaluate_harness` | Integration | 12 | 12 | 0.2 |
| `test_eventsim` | Integration | 20 | 20 | 89.6 |
| `test_evicpress` | Unit | 8 | 8 | 1.9 |
| `test_forward_setup` | Unit | 4 | 4 | 0.0 |
| `test_gpu` | Integration | 19 | 0 | 0.0 |
| `test_host_price` | Unit | 7 | 7 | 6.3 |
| `test_live` | Functional | 8 | 8 | 7.9 |
| `test_memory_capacity` | Unit | 7 | 7 | 0.0 |
| `test_overhead` | Unit | 2 | 2 | 0.0 |
| `test_placement` | Unit | 9 | 9 | 0.0 |
| `test_plots` | Unit | 1 | 1 | 2.2 |
| `test_realtrace` | Integration | 17 | 17 | 18.3 |
| `test_regret` | Unit | 9 | 9 | 0.1 |
| `test_reply_kv` | Integration | 10 | 10 | 0.0 |
| `test_session_aware` | Unit | 4 | 4 | 3.0 |
| `test_stress` | Stress + Performance | 7 | 7 | 70.4 |
| `test_throughput` | Unit | 6 | 6 | 0.0 |
| `test_trace_hardware_metrics` | Unit | 22 | 22 | 0.7 |
| `test_tuner` | Unit | 33 | 33 | 45.2 |
| `test_vllm_gpu_policy` | Unit | 21 | 19 | 0.0 |
| `test_vllm_scoring` | Unit | 7 | 7 | 0.0 |
| `test_vllm_summarize` | Unit | 5 | 5 | 0.0 |
| `test_vllm_tier` | Unit | 17 | 17 | 0.2 |
| `test_vllm_worker` | Integration | 5 | 0 | 0.0 |
| `test_workload_monitor` | Unit | 15 | 15 | 0.3 |

## Acceptance criteria

| ID | Requirement | Result |
|---|---|---|
| AC1 | Using the host tier beats eviction-only policies (FIFO, LRU) by more than 3x on zipf traffic | pass |
| AC2 | The adaptive engine beats LRU+offload on zipf traffic when host memory is scarce (2 of 2 seeds) | pass |
| AC3 | With plentiful host memory the demo engine (with the host-memory price) is at least 15% faster than LRU+offload on uniform traffic | pass |
| AC4 | Tail latency (P99 TTFT) improves, not only the mean (uniform traffic, one seed) | pass |
| AC5 | A smaller quality budget leads to less compressed reading | pass |
| AC6 | No block goes uncached for lack of GPU room (zero OOM events) on short uniform and bursty runs with plentiful host memory; longer runs do have OOM events (see `src/README.md`) | pass |

## How the tests were kept honest

- Expected values in cost-model, tuner and simulator tests are computed by hand on a toy hardware profile (1 MB blocks, 1 ms transfers, 10 ms recompute) so a reader can check the arithmetic.
- Each bug found during development has a regression test. The regression test for phantom out-of-memory events (which made the tuner collapse its watermarks) was confirmed by re-introducing the bug and watching it fail.
- The simulator checks its own invariants after stress runs: tracked memory equals the sum of block sizes in each tier, no tier exceeds capacity, and no block stays pinned.
- Acceptance tests use short traces (150 s, 1-2 seeds) to stay fast. The full evidence (21 policies, 15 configurations, 10 held-out seeds, 400 s, paired 95% intervals) is in `results/final/`.

## Not covered

- The simulator has no model of compression error. `src/gpu/quality.py` measures it, and is tested on CPU with a tiny local model only.
- Tests that need PyTorch (`test_gpu`), CUDA (`test_vllm_worker`) or vLLM (two in `test_vllm_gpu_policy`) are skipped on a machine without them. All three were run on the Kaggle T4: `test_gpu` 19/19 passed (`results/gpu/run4_log_03_gpu_tests.txt`), `test_vllm_worker` 5/5 passed (`results/vllm/run8_log_03_worker_tests.txt`, and again before every later vLLM run), and `test_vllm_worker` with `test_vllm_gpu_policy` 24/24 passed at `21c4c81`, none skipped (`results/vllm/run16_log_03_worker_tests.txt`); `test_vllm_gpu_policy` again with vLLM installed at `28ef092`, 21/21, none skipped (`results/vllm/cpu_28ef092_gpu_policy_tests.txt`).
- Full-size models are exercised by the GPU runs (`results/gpu/`, `results/vllm/`), not by unit tests. The vLLM plug-in's end-to-end correctness check is `src/vllm_ext/check.py` (`results/vllm/check_report.txt`; with the GPU-tier policies, `check13_report.txt` and `check17_report.txt`).
- Wall-clock budgets are generous so they do not fail on slow CI machines; they are not benchmarks.
