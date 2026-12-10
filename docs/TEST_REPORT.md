# Test Report

Generated 2026-12-10 by `scripts/make_test_report.py`. Python 3.10.11, Windows 11, 8 CPU cores. All runs are deterministic (fixed seeds).

## Summary

**251 tests, 251 passed, 0 failed, 0 skipped, in 329 s.**

| Category | What it checks | Tests | Passed | Failed | Skipped | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| Unit | One module in isolation, with hand-computed expected values. | 145 | 145 | 0 | 0 | 97.0 |
| Integration | Several modules wired together: controller + tracker + placement, the event simulator, the evaluation harness, real-trace replay, and the real-tensor engine (a tiny local model on CPU; its next-token output must equal the uncached model's). | 81 | 81 | 0 | 0 | 67.8 |
| Functional | The user-facing demo: recording, replay and export behave as documented. | 12 | 12 | 0 | 0 | 11.0 |
| Stress | Heavy load, tiny memory pools and bursty traffic; the simulator's invariants must still hold. | 5 | 5 | 0 | 0 | 97.2 |
| Performance | Wall-clock budgets that catch a quadratic slow-down. | 2 | 2 | 0 | 0 | 4.6 |
| Acceptance | The project's headline claims (AC1-AC6) checked end to end. | 6 | 6 | 0 | 0 | 47.0 |

## By test module

| Module | Category | Tests | Passed | Time (s) |
|---|---|---:|---:|---:|
| `test_acceptance` | Acceptance | 6 | 6 | 47.0 |
| `test_analysis` | Unit | 16 | 16 | 0.0 |
| `test_clock` | Unit | 7 | 7 | 0.0 |
| `test_controller` | Integration | 16 | 16 | 0.0 |
| `test_core_modules` | Unit | 26 | 26 | 0.0 |
| `test_costmodel` | Unit | 24 | 24 | 0.0 |
| `test_demo` | Functional | 12 | 12 | 11.0 |
| `test_evaluate_harness` | Integration | 12 | 12 | 0.1 |
| `test_eventsim` | Integration | 20 | 20 | 53.8 |
| `test_gpu` | Integration | 16 | 16 | 1.6 |
| `test_memory_capacity` | Unit | 7 | 7 | 0.0 |
| `test_placement` | Unit | 9 | 9 | 0.0 |
| `test_plots` | Unit | 1 | 1 | 1.1 |
| `test_realtrace` | Integration | 17 | 17 | 12.2 |
| `test_stress` | Stress + Performance | 7 | 7 | 101.8 |
| `test_trace_hardware_metrics` | Unit | 22 | 22 | 1.2 |
| `test_tuner` | Unit | 33 | 33 | 94.8 |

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
- Acceptance tests use short traces (80-150 s, 1-2 seeds) to stay fast. The full evidence (5 held-out seeds, 400 s, paired 95% intervals) is in `results/analysis.txt`.

## Not covered

- The simulator has no model of compression error. `src/gpu/quality.py` measures it, and is tested on CPU with a tiny local model only.
- The real-model engine is tested on CPU with a tiny local model; nothing is tested on a GPU or with a full-size model (that is the pending GPU phase).
- Wall-clock budgets are generous so they do not fail on slow CI machines; they are not benchmarks.
