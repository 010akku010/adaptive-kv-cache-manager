"""
Run the whole test suite and write docs/TEST_REPORT.md.

Every test is assigned to one of the categories the Review 2 guidelines ask for (unit, integration,
functional, stress, performance, acceptance) by the table below, so the report shows evidence per category.

Usage:
    python scripts/make_test_report.py            # runs everything (2-6 minutes depending on the machine)
"""

from __future__ import annotations

import os
import platform
import sys
import time
import unittest
from collections import OrderedDict
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CATEGORY_OF_MODULE = {
    "test_clock": "Unit",
    "test_core_modules": "Unit",
    "test_costmodel": "Unit",
    "test_tuner": "Unit",
    "test_placement": "Unit",
    "test_memory_capacity": "Unit",
    "test_analysis": "Unit",
    "test_plots": "Unit",
    "test_trace_hardware_metrics": "Unit",
    "test_controller": "Integration",
    "test_evaluate_harness": "Integration",
    "test_eventsim": "Integration",
    "test_realtrace": "Integration",
    "test_gpu": "Integration",
    "test_demo": "Functional",
    "test_acceptance": "Acceptance",
    "test_compress_migrate": "Unit",
    "test_evicpress": "Unit",
    "test_forward_setup": "Unit",
    "test_host_price": "Unit",
    "test_regret": "Unit",
    "test_session_aware": "Unit",
    "test_throughput": "Unit",
    "test_workload_monitor": "Unit",
    "test_vllm_scoring": "Unit",
    "test_vllm_tier": "Unit",
    "test_vllm_summarize": "Unit",
    "test_vllm_gpu_policy": "Unit",
    "test_reply_kv": "Integration",
    "test_live": "Functional",
    "test_vllm_worker": "Integration",
    "test_overhead": "Unit",
}
CATEGORY_ORDER = ["Unit", "Integration", "Functional", "Stress", "Performance", "Acceptance"]
DESCRIPTION = {
    "Unit": "One module in isolation, with hand-computed expected values.",
    "Integration": "Several modules wired together: controller + tracker + placement, the event simulator, the evaluation harness, real-trace replay, the real-tensor engine (a tiny local model on CPU; its next-token output must equal the uncached model's), and the vLLM int8 worker (needs CUDA; run on the Kaggle T4, skipped elsewhere).",
    "Functional": "The user-facing demo and the live dashboard: recording, replay, live polling and export behave as documented.",
    "Stress": "Heavy load, tiny memory pools and bursty traffic; the simulator's invariants must still hold.",
    "Performance": "Wall-clock budgets that catch a quadratic slow-down.",
    "Acceptance": "The project's headline claims (AC1-AC6) checked end to end.",
}


def os_name() -> str:
    """Operating system name; Python reports Windows 11 as release "10", so use the build number."""
    if platform.system() == "Windows":
        build = int(platform.version().split(".")[-1]) if platform.version().split(".")[-1].isdigit() else 0
        return "Windows 11" if build >= 22000 else f"Windows {platform.release()}"
    return f"{platform.system()} {platform.release()}"


def category(test_id: str) -> str:
    module = test_id.split(".")[1] if test_id.startswith("tests.") else test_id.split(".")[0]
    if module == "test_stress":
        return "Performance" if "TestPerformance" in test_id else "Stress"
    return CATEGORY_OF_MODULE.get(module, "Unit")


class Collector(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows: list[tuple[str, str, float]] = []
        self._t0 = 0.0

    def startTest(self, test):
        self._t0 = time.perf_counter()
        super().startTest(test)

    def _add(self, test, outcome):
        self.rows.append((test.id(), outcome, time.perf_counter() - self._t0))

    def addSuccess(self, test):
        super().addSuccess(test)
        self._add(test, "pass")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._add(test, "FAIL")

    def addError(self, test, err):
        super().addError(test, err)
        self._add(test, "ERROR")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._add(test, "skip")


def main() -> int:
    suite = unittest.defaultTestLoader.discover(os.path.join(ROOT, "tests"), top_level_dir=ROOT)
    runner = unittest.TextTestRunner(resultclass=Collector, verbosity=0, stream=open(os.devnull, "w"))
    start = time.perf_counter()
    result = runner.run(suite)
    wall = time.perf_counter() - start

    per_cat: dict[str, list[tuple[str, str, float]]] = OrderedDict((c, []) for c in CATEGORY_ORDER)
    per_module: dict[str, list[tuple[str, str, float]]] = {}
    for row in result.rows:
        per_cat.setdefault(category(row[0]), []).append(row)
        per_module.setdefault(row[0].split(".")[1], []).append(row)

    def counts(rows):
        return (
            len(rows),
            sum(r[1] == "pass" for r in rows),
            sum(r[1] in ("FAIL", "ERROR") for r in rows),
            sum(r[1] == "skip" for r in rows),
            sum(r[2] for r in rows),
        )

    lines = [
        "# Test Report",
        "",
        f"Generated {date.today().isoformat()} by `scripts/make_test_report.py`. "
        f"Python {platform.python_version()}, {os_name()}, "
        f"{os.cpu_count()} CPU cores. All runs are deterministic (fixed seeds).",
        "",
        "## Summary",
        "",
        f"**{len(result.rows)} tests, {counts(result.rows)[1]} passed, {counts(result.rows)[2]} failed, "
        f"{counts(result.rows)[3]} skipped, in {wall:.0f} s.**",
        "",
        "| Category | What it checks | Tests | Passed | Failed | Skipped | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for cat, rows in per_cat.items():
        n, p, f, s, t = counts(rows)
        lines.append(f"| {cat} | {DESCRIPTION[cat]} | {n} | {p} | {f} | {s} | {t:.1f} |")

    lines += ["", "## By test module", "", "| Module | Category | Tests | Passed | Time (s) |", "|---|---|---:|---:|---:|"]
    for module, rows in sorted(per_module.items()):
        n, p, _, _, t = counts(rows)
        cats = sorted({category(r[0]) for r in rows}, key=CATEGORY_ORDER.index)
        lines.append(f"| `{module}` | {' + '.join(cats)} | {n} | {p} | {t:.1f} |")

    lines += [
        "",
        "## Acceptance criteria",
        "",
        "| ID | Requirement | Result |",
        "|---|---|---|",
    ]
    ac = {
        "AC1": "Using the host tier beats eviction-only policies (FIFO, LRU) by more than 3x on zipf traffic",
        "AC2": "The adaptive engine beats LRU+offload on zipf traffic when host memory is scarce (2 of 2 seeds)",
        "AC3": "With plentiful host memory the demo engine (with the host-memory price) is at least 15% faster "
        "than LRU+offload on uniform traffic",
        "AC4": "Tail latency (P99 TTFT) improves, not only the mean (uniform traffic, one seed)",
        "AC5": "A smaller quality budget leads to less compressed reading",
        "AC6": "No block goes uncached for lack of GPU room (zero OOM events) on short uniform and bursty runs "
        "with plentiful host memory; longer runs do have OOM events (see `src/README.md`)",
    }
    outcomes = {r[0].split("test_")[-1][:3]: r[1] for r in result.rows if "test_acceptance" in r[0]}
    for key, text in ac.items():
        lines.append(f"| {key} | {text} | {outcomes.get(key, 'not run')} |")

    lines += [
        "",
        "## How the tests were kept honest",
        "",
        "- Expected values in cost-model, tuner and simulator tests are computed by hand on a toy hardware "
        "profile (1 MB blocks, 1 ms transfers, 10 ms recompute) so a reader can check the arithmetic.",
        "- Each bug found during development has a regression test. The regression test for phantom out-of-memory "
        "events (which made the tuner collapse its watermarks) was confirmed by re-introducing the bug and watching it fail.",
        "- The simulator checks its own invariants after stress runs: tracked memory equals the sum of block sizes "
        "in each tier, no tier exceeds capacity, and no block stays pinned.",
        "- Acceptance tests use short traces (150 s, 1-2 seeds) to stay fast. The full evidence (21 policies, "
        "15 configurations, 10 held-out seeds, 400 s, paired 95% intervals) is in `results/final/`.",
        "",
        "## Not covered",
        "",
        "- The simulator has no model of compression error. `src/gpu/quality.py` measures it, and is tested on "
        "CPU with a tiny local model only.",
        "- Tests that need PyTorch (`test_gpu`), CUDA (`test_vllm_worker`) or vLLM (two in `test_vllm_gpu_policy`) are skipped on a machine without "
        "them. All three were run on the Kaggle T4: `test_gpu` 19/19 passed (`results/gpu/run4_log_03_gpu_tests.txt`), "
        "`test_vllm_worker` 5/5 passed (`results/vllm/run8_log_03_worker_tests.txt`, and again before every later "
        "vLLM run), and `test_vllm_worker` with `test_vllm_gpu_policy` 24/24 passed at `21c4c81`, none skipped "
        "(`results/vllm/run16_log_03_worker_tests.txt`); `test_vllm_gpu_policy` again with vLLM installed at `28ef092`, "
        "21/21, none skipped (`results/vllm/cpu_28ef092_gpu_policy_tests.txt`).",
        "- Full-size models are exercised by the GPU runs (`results/gpu/`, `results/vllm/`), not by unit tests. The "
        "vLLM plug-in's end-to-end correctness check is `src/vllm_ext/check.py` (`results/vllm/check_report.txt`; with the GPU-tier policies, `check13_report.txt` and `check17_report.txt`).",
        "- Wall-clock budgets are generous so they do not fail on slow CI machines; they are not benchmarks.",
        "",
    ]
    failed = [r for r in result.rows if r[1] in ("FAIL", "ERROR")]
    if failed:
        lines += ["## Failures", ""] + [f"- `{r[0]}`" for r in failed] + [""]

    out = os.path.join(ROOT, "docs", "TEST_REPORT.md")
    with open(out, "w") as fh:
        fh.write("\n".join(lines))
    print(f"{len(result.rows)} tests, {len(failed)} failed; wrote {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
