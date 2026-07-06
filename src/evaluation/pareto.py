"""
Accuracy-Robustness-Efficiency Pareto surface (Section 3.6.4).

Each configuration D0-D3 is a point in three dimensions:
  Axis 1  Clean accuracy      = clean-test F1
  Axis 2  Adversarial robust. = macro-F1 across the three isolated attacks
  Axis 3  Efficiency          = 1000 / mean latency (messages/second)

We compute the non-dominated (Pareto) frontier and render the three pairwise
2-D projections the thesis specifies (Accuracy-vs-Robustness,
Accuracy-vs-Efficiency, Robustness-vs-Efficiency).
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np


def pareto_frontier(points: Dict[str, Dict[str, float]]) -> List[str]:
    """
    ``points`` maps configuration name -> {clean, robustness, efficiency}.
    Returns the list of non-dominated configuration names (maximise all three).
    """
    names = list(points)
    dominated = set()
    for a in names:
        for b in names:
            if a == b:
                continue
            pa, pb = points[a], points[b]
            ge_all = all(pb[k] >= pa[k] for k in ("clean", "robustness", "efficiency"))
            gt_any = any(pb[k] > pa[k] for k in ("clean", "robustness", "efficiency"))
            if ge_all and gt_any:
                dominated.add(a)
                break
    return [n for n in names if n not in dominated]


def plot_pareto_projections(points: Dict[str, Dict[str, float]],
                            frontier: List[str],
                            out_path: str) -> str:
    """Render the three 2-D projections to a single figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [
        ("clean", "robustness", "Clean F1", "Adversarial macro-F1"),
        ("clean", "efficiency", "Clean F1", "Throughput (msg/s)"),
        ("robustness", "efficiency", "Adversarial macro-F1", "Throughput (msg/s)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (xk, yk, xl, yl) in zip(axes, pairs):
        for name, p in points.items():
            on_front = name in frontier
            ax.scatter(p[xk], p[yk],
                       s=140,
                       marker="*" if on_front else "o",
                       edgecolors="black",
                       zorder=3)
            ax.annotate(name, (p[xk], p[yk]),
                        textcoords="offset points", xytext=(6, 6))
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.3)
        ax.set_title(f"{xl} vs {yl}")
    fig.suptitle("Accuracy-Robustness-Efficiency Pareto projections", fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
