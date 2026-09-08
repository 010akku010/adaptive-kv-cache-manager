"""
generate_charts.py

Renders the evaluation results from `src/evaluate.py` as PNG charts for
direct use in the Review 1 slide deck / report. Kept as a separate module
(rather than folded into evaluate.py) so that `evaluate.py` has no hard
dependency on matplotlib -- the comparison table always works even in an
environment where matplotlib isn't installed.

Produces, per scenario:
    - a grouped bar chart of GPU hit ratio / CPU hit ratio / miss ratio
      per policy
    - a bar chart of final GPU utilization per policy
    - a stacked bar chart of the action distribution (KEEP/MIGRATE/
      COMPRESS/EVICT) per policy

And one cross-scenario chart:
    - GPU hit ratio for "Ours (Adaptive)" vs the best baseline, across
      all four scenarios, to show the adaptive/static gap widening as
      pressure increases.

Run with:
    python -m src.evaluate --charts
or directly:
    python -m src.generate_charts
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

from src.scenarios import SCENARIOS

OUTPUT_DIR = "reports/figures"
POLICY_ORDER = ["Ours (Adaptive)", "FIFO", "LRU", "MTDS-static"]
POLICY_COLORS = {
    "Ours (Adaptive)": "#2563eb",
    "FIFO": "#f59e0b",
    "LRU": "#10b981",
    "MTDS-static": "#ef4444",
}
ACTION_COLORS = {
    "KEEP": "#2563eb",
    "MIGRATE": "#f59e0b",
    "COMPRESS": "#10b981",
    "EVICT": "#ef4444",
}


def _by_scenario(results: List[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = {}
    for r in results:
        grouped.setdefault(r["scenario"], []).append(r)
    return grouped


def _ordered(rows: List[Dict]) -> List[Dict]:
    by_policy = {r["policy"]: r for r in rows}
    return [by_policy[p] for p in POLICY_ORDER if p in by_policy]


def plot_hit_breakdown(scenario_key: str, rows: List[Dict], out_dir: str) -> str:
    rows = _ordered(rows)
    policies = [r["policy"] for r in rows]
    gpu = [r["summary"]["gpu_hit_ratio"] for r in rows]
    cpu = [r["summary"]["cpu_hit_ratio"] for r in rows]
    miss = [r["summary"]["miss_ratio"] for r in rows]

    x = range(len(policies))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(x, gpu, label="GPU hit", color="#2563eb")
    ax.bar(x, cpu, bottom=gpu, label="CPU hit", color="#93c5fd")
    bottom2 = [g + c for g, c in zip(gpu, cpu)]
    ax.bar(x, miss, bottom=bottom2, label="Miss (recompute)", color="#ef4444")
    ax.set_xticks(list(x))
    ax.set_xticklabels(policies, rotation=15, ha="right")
    ax.set_ylabel("Fraction of requests")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Request outcome breakdown — {scenario_key}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, f"{scenario_key}_hit_breakdown.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_gpu_utilization(scenario_key: str, rows: List[Dict], out_dir: str) -> str:
    rows = _ordered(rows)
    policies = [r["policy"] for r in rows]
    util = [r["final_state"]["gpu_utilization"] for r in rows]
    colors = [POLICY_COLORS.get(p, "#888888") for p in policies]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.bar(policies, util, color=colors)
    ax.set_ylabel("Final GPU utilization")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"GPU utilization after placement — {scenario_key}")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    path = os.path.join(out_dir, f"{scenario_key}_gpu_utilization.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_action_distribution(scenario_key: str, rows: List[Dict], out_dir: str) -> str:
    rows = _ordered(rows)
    policies = [r["policy"] for r in rows]
    actions = ["KEEP", "MIGRATE", "COMPRESS", "EVICT"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bottoms = [0] * len(policies)
    for action in actions:
        counts = [r["summary"]["actions"].get(action, 0) for r in rows]
        ax.bar(policies, counts, bottom=bottoms, label=action, color=ACTION_COLORS[action])
        bottoms = [b + c for b, c in zip(bottoms, counts)]
    ax.set_ylabel("Number of blocks")
    ax.set_title(f"Action distribution — {scenario_key}")
    ax.legend(loc="upper right", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    path = os.path.join(out_dir, f"{scenario_key}_action_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cross_scenario_gpu_hit_ratio(results: List[Dict], out_dir: str) -> str:
    grouped = _by_scenario(results)
    scenario_order = [s.key for s in SCENARIOS]
    labels = [s.label.split(". ", 1)[-1] for s in SCENARIOS]

    ours = []
    best_baseline = []
    for key in scenario_order:
        rows = {r["policy"]: r for r in grouped[key]}
        ours.append(rows["Ours (Adaptive)"]["summary"]["gpu_hit_ratio"])
        baseline_vals = [
            rows[p]["summary"]["gpu_hit_ratio"] for p in ["FIFO", "LRU", "MTDS-static"] if p in rows
        ]
        best_baseline.append(max(baseline_vals))

    x = range(len(scenario_order))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(x, ours, marker="o", label="Ours (Adaptive)", color="#2563eb", linewidth=2)
    ax.plot(x, best_baseline, marker="s", label="Best baseline", color="#f59e0b", linewidth=2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("GPU hit ratio")
    ax.set_ylim(0, 1.05)
    ax.set_title("GPU hit ratio across scenarios: adaptive vs best baseline")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "cross_scenario_gpu_hit_ratio.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cross_scenario_miss_ratio(results: List[Dict], out_dir: str) -> str:
    """
    The single most important chart for the Review 1 story: miss ratio
    (fraction of requests that needed full recomputation) per policy,
    across all four scenarios. This is where the adaptive engine's
    avoidance of unnecessary eviction shows up most clearly -- unlike
    the GPU hit ratio chart, this isn't sensitive to *where* a hit came
    from, only to how often the far more expensive miss case happens.
    """
    grouped = _by_scenario(results)
    scenario_order = [s.key for s in SCENARIOS]
    labels = [s.label.split(". ", 1)[-1] for s in SCENARIOS]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    width = 0.2
    x = list(range(len(scenario_order)))
    for i, policy in enumerate(POLICY_ORDER):
        vals = []
        for key in scenario_order:
            rows = {r["policy"]: r for r in grouped[key]}
            vals.append(rows[policy]["summary"]["miss_ratio"] if policy in rows else 0.0)
        offsets = [xi + (i - 1.5) * width for xi in x]
        ax.bar(offsets, vals, width=width, label=policy, color=POLICY_COLORS.get(policy, "#888888"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Miss ratio (full recompute)")
    ax.set_title("Miss ratio across scenarios — lower is better")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, "cross_scenario_miss_ratio.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generate_all_charts(results: List[Dict], out_dir: str = OUTPUT_DIR) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    grouped = _by_scenario(results)
    paths = []
    for scenario_key, rows in grouped.items():
        paths.append(plot_hit_breakdown(scenario_key, rows, out_dir))
        paths.append(plot_gpu_utilization(scenario_key, rows, out_dir))
        paths.append(plot_action_distribution(scenario_key, rows, out_dir))
    paths.append(plot_cross_scenario_gpu_hit_ratio(results, out_dir))
    paths.append(plot_cross_scenario_miss_ratio(results, out_dir))
    print(f"\nSaved {len(paths)} charts to {out_dir}/")
    for p in paths:
        print(f"  {p}")
    return paths


if __name__ == "__main__":
    from src.evaluate import run_full_comparison
    generate_all_charts(run_full_comparison())
