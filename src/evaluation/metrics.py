"""
Classification and adversarial metrics (Sections 3.6.1 - 3.6.2).

All quantities are derived from the confusion matrix. Confidence intervals use
bootstrap resampling (classification metrics) or the Wilson score interval
(evasion rate), matching the reporting conventions in the thesis.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import numpy as np

from config import CONFIG


# ---------------------------------------------------------------------------
# Confusion matrix and point metrics
# ---------------------------------------------------------------------------
@dataclass
class ClassificationMetrics:
    precision: float
    recall: float
    f1: float
    fpr: float
    tp: int
    tn: int
    fp: int
    fn: int

    def as_dict(self, dp: Optional[int] = None) -> Dict:
        dp = dp if dp is not None else CONFIG.evaluation.decimal_places
        d = asdict(self)
        for k in ("precision", "recall", "f1", "fpr"):
            d[k] = round(d[k], dp)
        return d


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tp, tn, fp, fn


def classification_metrics(y_true, y_pred) -> ClassificationMetrics:
    tp, tn, fp, fn = _confusion(y_true, y_pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0          # TP/(TP+FP)
    recall = tp / (tp + fn) if (tp + fn) else 0.0             # TP/(TP+FN)
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0                # FP/(FP+TN)
    return ClassificationMetrics(precision, recall, f1, fpr, tp, tn, fp, fn)


# ---------------------------------------------------------------------------
# Adversarial metrics
# ---------------------------------------------------------------------------
def evasion_rate(records) -> float:
    """Adversarial examples classified as ham / total attempted (Section 3.6.1)."""
    total = len(records)
    if total == 0:
        return 0.0
    evaded = sum(1 for r in records if r["attack_success"])
    return evaded / total


def recovery_rate(f1_defense: float, f1_attacked: float, f1_baseline: float) -> float:
    """
    (F1_Dk - F1_D0,adv) / (F1_baseline - F1_D0,adv) * 100%  (Section 3.6.1).
    """
    denom = f1_baseline - f1_attacked
    if abs(denom) < 1e-12:
        return float("nan")
    return 100.0 * (f1_defense - f1_attacked) / denom


def macro_f1(f1_char: float, f1_homoglyph: float, f1_injection: float) -> float:
    """Unweighted mean across the three isolated attacks (Section 3.6.2)."""
    return (f1_char + f1_homoglyph + f1_injection) / 3.0


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------
def bootstrap_f1_ci(y_true, y_pred,
                    n_boot: Optional[int] = None,
                    alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile bootstrap CI for F1 (Section 3.6.2)."""
    n_boot = n_boot or CONFIG.evaluation.bootstrap_samples
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.size
    rng = np.random.RandomState(CONFIG.repro.seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        stats[b] = classification_metrics(y_true[idx], y_pred[idx]).f1
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return lo, hi


def wilson_interval(successes: int, total: int,
                    alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (evasion rate CIs)."""
    if total == 0:
        return 0.0, 0.0
    from scipy.stats import norm

    z = norm.ppf(1 - alpha / 2)
    p = successes / total
    denom = 1 + z ** 2 / total
    center = (p + z ** 2 / (2 * total)) / denom
    half = (z * np.sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2))) / denom
    return float(center - half), float(center + half)
