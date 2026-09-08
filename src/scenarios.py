"""
scenarios.py

Defines the four workload scenarios used for the Review 1 preliminary
evaluation. A single fixed workload (as in the original evaluate.py) only
tells us "what does the engine do under one specific condition" -- it
can't demonstrate the project's actual research claim, which is that
*adaptive* placement responds to *changing* conditions in a way static
thresholds cannot.

Each scenario pairs a `SimulationConfig` with a workload-generation
function from `simulator.py`:

    A. LOW_PRESSURE     - GPU has plenty of headroom -> KEEP should
                           dominate. This is a deliberately "boring"
                           result: it demonstrates the engine does NOT
                           migrate/evict/compress unnecessarily when
                           there's no pressure to justify it.
    B. MEDIUM_PRESSURE   - GPU is moderately full -> the engine should
                           start trading off KEEP against MIGRATE for
                           less-important blocks.
    C. HIGH_PRESSURE     - GPU is nearly full -> KEEP-everything is no
                           longer viable; MIGRATE/COMPRESS/EVICT should
                           all appear, weighted by each block's
                           importance and cost profile.
    D. HOT_COLD_MIXED    - A bimodal hot/cold access pattern at high
                           pressure -> the scenario best suited to show
                           the engine *discriminating* between blocks
                           (keep the hot half, shed the cold half) rather
                           than just reacting to an aggregate pressure
                           number.

None of these outcomes are forced -- the action counts in each scenario
come directly from the existing Adaptive Importance Engine and Decision
Engine formulas. Only the workload and target GPU fill ratio change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

from src.simulator import (
    SimulationConfig,
    build_hot_cold_workload,
    build_synthetic_workload,
)

WorkloadFn = Callable[[SimulationConfig], List[dict]]


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    description: str
    config: SimulationConfig
    workload_fn: WorkloadFn


SCENARIOS: List[Scenario] = [
    Scenario(
        key="low_pressure",
        label="A. Low GPU Pressure",
        description="Plenty of GPU headroom; expect KEEP to dominate.",
        config=SimulationConfig(
            num_blocks=200,
            gpu_capacity_mb=4096.0,
            cpu_capacity_mb=16384.0,
            target_gpu_fill_ratio=0.35,
            random_seed=42,
        ),
        workload_fn=build_synthetic_workload,
    ),
    Scenario(
        key="medium_pressure",
        label="B. Medium GPU Pressure",
        description="Moderate fill; expect KEEP + some MIGRATE.",
        config=SimulationConfig(
            num_blocks=200,
            gpu_capacity_mb=4096.0,
            cpu_capacity_mb=16384.0,
            target_gpu_fill_ratio=0.65,
            random_seed=42,
        ),
        workload_fn=build_synthetic_workload,
    ),
    Scenario(
        key="high_pressure",
        label="C. High GPU Pressure",
        description="GPU nearly full; expect MIGRATE/COMPRESS/EVICT to appear.",
        config=SimulationConfig(
            num_blocks=200,
            gpu_capacity_mb=4096.0,
            cpu_capacity_mb=16384.0,
            target_gpu_fill_ratio=0.93,
            random_seed=42,
        ),
        workload_fn=build_synthetic_workload,
    ),
    Scenario(
        key="hot_cold_mixed",
        label="D. Hot/Cold Mixed Workload",
        description="Bimodal access pattern under high pressure; tests per-block discrimination.",
        config=SimulationConfig(
            num_blocks=200,
            gpu_capacity_mb=4096.0,
            cpu_capacity_mb=16384.0,
            target_gpu_fill_ratio=0.90,
            random_seed=42,
        ),
        workload_fn=build_hot_cold_workload,
    ),
]


def get_scenario(key: str) -> Scenario:
    for scenario in SCENARIOS:
        if scenario.key == key:
            return scenario
    raise KeyError(f"Unknown scenario '{key}'. Known scenarios: {[s.key for s in SCENARIOS]}")
