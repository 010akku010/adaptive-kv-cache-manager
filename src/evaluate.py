"""
evaluate.py

Review 1 preliminary comparison harness: runs FOUR policies -- our
adaptive Cost-Benefit Decision Engine, FIFO, LRU, and a simplified
MTDS-style static-threshold baseline -- across FOUR workload scenarios
(low / medium / high GPU pressure, and a hot/cold mixed workload; see
`src/scenarios.py`), and reports a GPU/CPU/miss hit-ratio breakdown,
latency percentiles, GPU utilization, and the action distribution for
each (policy, scenario) pair.

Why four scenarios instead of one:
-----------------------------------
Running everything at a single fixed pressure level (the original
version of this script) can't demonstrate the project's actual research
claim -- that *adaptive* placement responds to *changing* conditions.
A single scenario where the GPU comfortably fits everything makes every
policy look identical (~100% hit ratio for everyone), which is a
meaningless comparison. Sweeping GPU pressure from low to high, plus a
dedicated hot/cold scenario, is what actually exercises the differences
between a per-block adaptive engine and fixed-rule baselines.

Why GPU/CPU/miss are reported separately:
------------------------------------------
The original single "hit ratio" bucket counted a CPU-tier hit (which
still pays a real migrate-back latency) the same as an instant GPU hit.
Since this project's entire contribution is *where* a block ends up, not
just *whether* it's still reachable, GPU hit ratio is reported as its
own column -- it is the metric most directly tied to the Decision
Engine's job.

This is a methodology-honesty script, not a "make our engine win" script:
all numbers below come from the synthetic workload generator in
`src/simulator.py` and the existing engine/baseline formulas, unmodified
for this evaluation. Per Part 4 of the literature review (evaluation
methodology), the point of a preliminary evaluation is to show credible,
non-cherry-picked behavior -- not a single flattering headline number.

Run with:
    python -m src.evaluate                  # table only
    python -m src.evaluate --csv results.csv # also write a CSV
    python -m src.evaluate --charts          # also save PNG charts to
                                              # reports/figures/
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from typing import Dict, List

from src.baselines import BaselinePolicy, FIFOPolicy, LRUPolicy, MTDSStaticThresholdPolicy
from src.decision_engine import DecisionEngine
from src.importance_engine import AdaptiveImportanceEngine, ImportanceWeights
from src.memory_tracker import MemoryTracker
from src.metadata_collector import KVBlock, MetadataCollector, Tier
from src.performance_monitor import PerformanceMonitor
from src.scenarios import SCENARIOS, Scenario
from src.simulator import SimulationConfig


def _load_blocks(
    collector: MetadataCollector,
    tracker: MemoryTracker,
    scenario: Scenario,
) -> None:
    """Populate GPU with the scenario's synthetic block set, up to target pressure."""
    now = time.time()
    for spec in scenario.workload_fn(scenario.config):
        block = collector.register_block(
            block_id=spec["block_id"],
            size_mb=spec["size_mb"],
            migration_cost_ms=spec["migration_cost_ms"],
            compression_benefit_mb=spec["compression_benefit_mb"],
        )
        block.last_access = now - spec["last_access_offset_s"]
        block.access_count = spec["access_count"]
        tracker.add_block(block)
        if tracker.gpu_pressure() >= scenario.config.target_gpu_fill_ratio:
            break


def _apply_action(collector: MetadataCollector, tracker: MemoryTracker, block: KVBlock, action: str) -> None:
    """Same bookkeeping-only execution used by TierPlacementManager in simulator.py."""
    if action == "KEEP":
        return
    if action == "MIGRATE":
        tracker.move_block(block, Tier.CPU)
    elif action == "COMPRESS":
        new_size = max(0.0, block.size_mb - block.compression_benefit_mb)
        tracker.remove_block(block)
        block.compressed = True
        block.size_mb = new_size
        tracker.add_block(block)
    elif action == "EVICT":
        tracker.remove_block(block)
        block.location = Tier.EVICTED


def _simulate_access_trace(blocks: List[KVBlock], monitor: PerformanceMonitor, seed: int = 7) -> None:
    """
    Replay simulated future requests against the post-decision block
    placement: each block is "requested" a number of times proportional
    to its original access_count (hotter blocks get requested more),
    and the monitor records the resulting latency based on wherever
    that block ended up (GPU / CPU / EVICTED).
    """
    rng = random.Random(seed)
    for block in blocks:
        num_requests = max(1, block.access_count // 5)
        for _ in range(num_requests):
            monitor.record_access(block.location)
    rng.shuffle(monitor.latencies_ms)  # order doesn't matter for percentiles; kept for realism


def run_our_engine(scenario: Scenario) -> Dict:
    collector = MetadataCollector()
    tracker = MemoryTracker(scenario.config.gpu_capacity_mb, scenario.config.cpu_capacity_mb)
    _load_blocks(collector, tracker, scenario)

    importance_engine = AdaptiveImportanceEngine(weights=ImportanceWeights())
    decision_engine = DecisionEngine()
    monitor = PerformanceMonitor()

    for block in list(collector.blocks_in_tier(Tier.GPU)):
        values = importance_engine.compute_action_values(block, tracker.gpu_pressure())
        action, _ = decision_engine.decide(values)
        monitor.record_decision(action)
        _apply_action(collector, tracker, block, action)

    _simulate_access_trace(list(collector.all_blocks()), monitor)
    return {
        "policy": "Ours (Adaptive)",
        "scenario": scenario.key,
        "summary": monitor.summary(),
        "final_state": tracker.snapshot(),
    }


def run_baseline(policy: BaselinePolicy, scenario: Scenario) -> Dict:
    collector = MetadataCollector()
    tracker = MemoryTracker(scenario.config.gpu_capacity_mb, scenario.config.cpu_capacity_mb)
    _load_blocks(collector, tracker, scenario)

    monitor = PerformanceMonitor()
    gpu_blocks = list(collector.blocks_in_tier(Tier.GPU))
    actions = policy.select_actions(gpu_blocks, tracker.gpu_pressure(), scenario.config.gpu_capacity_mb)

    for block in gpu_blocks:
        action = actions[block.block_id]
        monitor.record_decision(action)
        _apply_action(collector, tracker, block, action)

    _simulate_access_trace(list(collector.all_blocks()), monitor)
    return {
        "policy": policy.name,
        "scenario": scenario.key,
        "summary": monitor.summary(),
        "final_state": tracker.snapshot(),
    }


def run_scenario(scenario: Scenario) -> List[Dict]:
    """Run all four policies against one scenario."""
    return [
        run_our_engine(scenario),
        run_baseline(FIFOPolicy(), scenario),
        run_baseline(LRUPolicy(), scenario),
        run_baseline(MTDSStaticThresholdPolicy(), scenario),
    ]


def run_full_comparison(scenarios: List[Scenario] = None) -> List[Dict]:
    """Run all four policies against all four scenarios (16 runs total)."""
    scenarios = scenarios or SCENARIOS
    results: List[Dict] = []
    for scenario in scenarios:
        results.extend(run_scenario(scenario))
    return results


def print_full_comparison(results: List[Dict]) -> None:
    scenario_labels = {s.key: s.label for s in SCENARIOS}
    current_scenario = None
    header = (
        f"{'POLICY':<16}{'GPU HIT':>9}{'CPU HIT':>9}{'MISS':>7}"
        f"{'AVG(ms)':>10}{'P99(ms)':>10}{'GPU UTIL':>10}"
    )
    for r in results:
        if r["scenario"] != current_scenario:
            current_scenario = r["scenario"]
            print(f"\n=== {scenario_labels.get(current_scenario, current_scenario)} ===")
            print(header)
            print("-" * len(header))
        s, fs = r["summary"], r["final_state"]
        print(
            f"{r['policy']:<16}{s['gpu_hit_ratio']:>9.3f}{s['cpu_hit_ratio']:>9.3f}"
            f"{s['miss_ratio']:>7.3f}{s['avg_latency_ms']:>10.2f}{s['p99_latency_ms']:>10.2f}"
            f"{fs['gpu_utilization']:>10.3f}"
        )
        print(f"{'':<16}actions: {s['actions']}")


def write_csv(results: List[Dict], path: str) -> None:
    fieldnames = [
        "scenario", "policy", "requests", "gpu_hit_ratio", "cpu_hit_ratio",
        "miss_ratio", "hit_ratio", "avg_latency_ms", "p50_latency_ms",
        "p90_latency_ms", "p99_latency_ms", "gpu_utilization",
        "keep", "migrate", "compress", "evict",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            s, fs = r["summary"], r["final_state"]
            actions = s["actions"]
            writer.writerow({
                "scenario": r["scenario"],
                "policy": r["policy"],
                "requests": s["requests"],
                "gpu_hit_ratio": s["gpu_hit_ratio"],
                "cpu_hit_ratio": s["cpu_hit_ratio"],
                "miss_ratio": s["miss_ratio"],
                "hit_ratio": s["hit_ratio"],
                "avg_latency_ms": s["avg_latency_ms"],
                "p50_latency_ms": s["p50_latency_ms"],
                "p90_latency_ms": s["p90_latency_ms"],
                "p99_latency_ms": s["p99_latency_ms"],
                "gpu_utilization": fs["gpu_utilization"],
                "keep": actions.get("KEEP", 0),
                "migrate": actions.get("MIGRATE", 0),
                "compress": actions.get("COMPRESS", 0),
                "evict": actions.get("EVICT", 0),
            })
    print(f"\nWrote {len(results)} rows to {path}")


# Backward-compatible single-scenario helpers (used by earlier tooling /
# ad-hoc scripts that only want the original fixed-pressure comparison).
def run_comparison(config: SimulationConfig = None) -> List[Dict]:
    scenario = SCENARIOS[2]  # high_pressure, closest to the original default
    if config is not None:
        scenario = Scenario(
            key="custom", label="Custom", description="", config=config,
            workload_fn=SCENARIOS[2].workload_fn,
        )
    return run_scenario(scenario)


def print_comparison(results: List[Dict]) -> None:
    print_full_comparison(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Review 1 preliminary evaluation.")
    parser.add_argument("--csv", metavar="PATH", help="write full results to a CSV file")
    parser.add_argument("--charts", action="store_true", help="save PNG comparison charts to reports/figures/")
    args = parser.parse_args()

    results = run_full_comparison()
    print_full_comparison(results)

    if args.csv:
        write_csv(results, args.csv)

    if args.charts:
        from src.generate_charts import generate_all_charts
        generate_all_charts(results)


if __name__ == "__main__":
    main()
