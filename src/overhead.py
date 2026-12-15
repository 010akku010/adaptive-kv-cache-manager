"""
overhead.py

Measures the decision engine's own runtime: what the abstract calls "minimal
runtime overhead". Nothing else in the project times the policy itself (the
simulator's clock is simulated, and the GPU engine's TTFT includes model work).

What is timed, for a GPU tier holding N blocks (pressure 0.9, the host with room):

* ``score``  -- one block's action values and its Net Utility decision
  (``compute_action_values`` + ``DecisionEngine.decide``);
* ``rank``   -- one block's victim score (the controller's heap key);
* ``shed``   -- one full controller step from 0.90 down to the 0.70 watermark:
  ranking all N blocks plus deciding and executing every action it takes,
  reported per step and per action taken.

Each configuration is timed several times and the median is reported, in
microseconds, on whatever CPU runs it (the policy runs on the host CPU in a
real server too).

    python -m src.overhead                      # N = 1k, 10k, 100k
    python -m src.overhead --blocks 1000,20000 --out results/overhead.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.clock import ManualClock
from src.controller import ControllerConfig, PressureDrivenController
from src.costmodel import CostModel, MsImportanceEngine, MsParams
from src.decision_engine import DecisionEngine
from src.hardware import DEFAULT_PROFILE
from src.memory_tracker import MemoryTracker
from src.metadata_collector import MetadataCollector, Tier
from src.placement import TierPlacementManager

VARIANTS: Dict[str, MsParams] = {
    "Ours-ms": MsParams(),
    "Ours-ms+host+cm": MsParams(cpu_price_multiplier=2.0, compress_migrate=True),
}


def build(n_blocks: int, params: MsParams, seed: int = 0) -> Tuple[MsImportanceEngine, PressureDrivenController]:
    """N standard blocks on a GPU at 90% use, with varied ages and access counts."""
    rng = random.Random(seed)
    clock = ManualClock(1000.0)
    profile = DEFAULT_PROFILE
    cost_model = CostModel(profile, 16)
    block_mb = cost_model.block_mb
    collector = MetadataCollector(clock=clock)
    tracker = MemoryTracker(gpu_capacity_mb=n_blocks * block_mb / 0.9, cpu_capacity_mb=n_blocks * block_mb * 4)
    for i in range(n_blocks):
        block = collector.register_block(
            f"b{i:07d}", size_mb=block_mb, location=Tier.EVICTED,
            compression_benefit_mb=block_mb * profile.compression_savings,
        )
        block.migration_cost_ms = profile.transfer_ms(block_mb)
        block.access_count = rng.randint(0, 20)
        block.last_access = 1000.0 - rng.uniform(0.0, 300.0)
        tracker.move_block(block, Tier.GPU)
    engine = MsImportanceEngine(
        cost_model, params=params, clock=clock,
        cpu_free_mb=lambda: tracker.cpu.free_mb, cpu_utilization=lambda: tracker.cpu.utilization,
    )
    controller = PressureDrivenController(
        collector, tracker, engine, DecisionEngine(), TierPlacementManager(collector, tracker),
        ControllerConfig(high_watermark=0.85, low_watermark=0.70),
    )
    return engine, controller


def _median_us(fn: Callable[[], int], repeats: int) -> Tuple[float, int]:
    """Median wall time of ``fn`` in microseconds, and the count it returns."""
    times, count = [], 0
    for _ in range(repeats):
        start = time.perf_counter()
        count = fn()
        times.append((time.perf_counter() - start) * 1e6)
    return statistics.median(times), count


def measure(n_blocks: int, params: MsParams, repeats: int = 5) -> Dict[str, float]:
    engine, controller = build(n_blocks, params)
    blocks = list(controller.collector.blocks_in_tier(Tier.GPU))
    decide = DecisionEngine().decide
    sample = blocks[: min(len(blocks), 5000)]

    def score() -> int:
        for b in sample:
            decide(engine.compute_action_values(b, 0.9))
        return len(sample)

    def rank() -> int:
        for b in sample:
            engine.victim_score(b)
        return len(sample)

    score_us, n_scored = _median_us(score, repeats)
    rank_us, n_ranked = _median_us(rank, repeats)

    shed_times: List[float] = []
    actions = 0
    for r in range(repeats):
        _, ctrl = build(n_blocks, params, seed=r)
        start = time.perf_counter()
        actions = len(ctrl.step())
        shed_times.append((time.perf_counter() - start) * 1e6)
    shed_us = statistics.median(shed_times)
    return {
        "blocks": n_blocks,
        "score_us_per_block": round(score_us / n_scored, 3),
        "rank_us_per_block": round(rank_us / n_ranked, 3),
        "shed_step_ms": round(shed_us / 1000.0, 3),
        "shed_actions": actions,
        "shed_us_per_action": round(shed_us / actions, 3) if actions else 0.0,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Time the decision engine (microseconds, host CPU).")
    p.add_argument("--blocks", default="1000,10000,100000", help="comma list of GPU block counts")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    rows = []
    print(f"CPU: {platform.processor() or platform.machine()} | Python {platform.python_version()}")
    print(f"{'variant':<18}{'blocks':>8}{'score us/blk':>14}{'rank us/blk':>13}{'shed step ms':>14}"
          f"{'actions':>9}{'us/action':>11}")
    for name, params in VARIANTS.items():
        for n in (int(x) for x in args.blocks.split(",")):
            row = {"variant": name, **measure(n, params, args.repeats)}
            rows.append(row)
            print(f"{name:<18}{n:>8}{row['score_us_per_block']:>14.2f}{row['rank_us_per_block']:>13.2f}"
                  f"{row['shed_step_ms']:>14.2f}{row['shed_actions']:>9}{row['shed_us_per_action']:>11.2f}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"cpu": platform.processor() or platform.machine(),
                       "python": platform.python_version(), "rows": rows}, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
