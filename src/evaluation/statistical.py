"""
Statistical significance testing (Section 3.1.5).

McNemar's test compares two classifiers on the *same* test instances (paired
correct/incorrect outcomes); Cohen's h reports the effect size for the
proportion differences. Both are used for Phase1-vs-Phase2 and Phase2-vs-Phase3
comparisons at alpha = 0.05.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from config import CONFIG


@dataclass
class McNemarResult:
    statistic: float
    p_value: float
    significant: bool
    b: int  # correct under A, wrong under B
    c: int  # wrong under A, correct under B


def mcnemar_test(y_true, pred_a, pred_b,
                 alpha: float | None = None) -> McNemarResult:
    """
    Paired comparison of two classifiers' correctness on the same instances.
    Uses the exact binomial variant for small discordant counts.
    """
    alpha = alpha if alpha is not None else CONFIG.evaluation.significance_alpha
    y_true = np.asarray(y_true)
    correct_a = np.asarray(pred_a) == y_true
    correct_b = np.asarray(pred_b) == y_true

    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())

    try:
        from statsmodels.stats.contingency_tables import mcnemar
        table = [[0, b], [c, 0]]
        exact = (b + c) < 25
        res = mcnemar(table, exact=exact, correction=not exact)
        stat = float(res.statistic)
        p = float(res.pvalue)
    except Exception:
        # Fallback: chi-square with continuity correction.
        if b + c == 0:
            stat, p = 0.0, 1.0
        else:
            stat = (abs(b - c) - 1) ** 2 / (b + c)
            from scipy.stats import chi2
            p = float(1 - chi2.cdf(stat, df=1))

    return McNemarResult(stat, p, p < alpha, b, c)


def cohens_h(p1: float, p2: float) -> float:
    """
    Effect size for two proportions (Section 3.1.5):
        h = 2*arcsin(sqrt(p1)) - 2*arcsin(sqrt(p2))
    |h| < 0.2 small, 0.2-0.5 medium, >= 0.5 large.
    """
    phi1 = 2 * np.arcsin(np.sqrt(np.clip(p1, 0, 1)))
    phi2 = 2 * np.arcsin(np.sqrt(np.clip(p2, 0, 1)))
    return float(abs(phi1 - phi2))


def effect_label(h: float) -> str:
    if h < 0.2:
        return "small"
    if h < 0.5:
        return "medium"
    return "large"
