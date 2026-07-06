"""
Hybrid soft-vote ensemble (Section 3.3.3).

  P_ens(spam|m) = w_NB * P_NB(spam|m) + w_BERT * P_BERT(spam|m)

Weights are chosen by a one-dimensional grid search on the validation split
(retaining equal weighting unless a configuration is significantly better),
and the decision threshold is raised, if necessary, to hold the validation
False Positive Rate at or below 1% (Section 3.3.3).

``EnsembleModelWrapper`` adapts the ensemble to TextAttack's ``ModelWrapper``
interface so the very same object attacked in Phase 2 is the object trained in
Phase 1 -- no proxy, no surrogate.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np

from config import CONFIG
from src.utils.logging_utils import get_logger

logger = get_logger("models.ensemble")


class HybridEnsemble:
    def __init__(self, nb_model, bert_model,
                 w_nb: Optional[float] = None,
                 w_bert: Optional[float] = None,
                 threshold: Optional[float] = None) -> None:
        self.nb = nb_model
        self.bert = bert_model
        self.w_nb = w_nb if w_nb is not None else CONFIG.ensemble.default_w_nb
        self.w_bert = w_bert if w_bert is not None else CONFIG.ensemble.default_w_bert
        self.threshold = threshold if threshold is not None else CONFIG.ensemble.base_threshold

    # -----------------------------------------------------------------------
    def _component_spam_proba(self, texts: List[str]):
        p_nb = self.nb.predict_proba(texts)[:, 1]
        p_bert = self.bert.predict_proba(texts)[:, 1]
        return p_nb, p_bert

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return [P(ham), P(spam)] per message from the weighted soft vote."""
        p_nb, p_bert = self._component_spam_proba(texts)
        spam = self.w_nb * p_nb + self.w_bert * p_bert
        spam = np.clip(spam, 0.0, 1.0)
        return np.column_stack([1.0 - spam, spam])

    def predict(self, texts: List[str]) -> np.ndarray:
        return (self.predict_proba(texts)[:, 1] > self.threshold).astype(int)

    # -----------------------------------------------------------------------
    def tune_weights_and_threshold(self, val_texts, val_labels) -> None:
        """
        Grid-search w_BERT on the validation split (Section 3.3.3), keep equal
        weighting unless a configuration strictly improves validation F1, then
        raise the threshold to enforce FPR <= 1% if needed.
        """
        from sklearn.metrics import f1_score

        p_nb, p_bert = self._component_spam_proba(val_texts)
        val_labels = np.asarray(val_labels)

        base_spam = 0.5 * p_nb + 0.5 * p_bert
        base_f1 = f1_score(val_labels, (base_spam > 0.5).astype(int))

        best_f1, best_w = base_f1, CONFIG.ensemble.default_w_bert
        for w_bert in CONFIG.ensemble.w_bert_grid:
            w_nb = 1.0 - w_bert
            spam = w_nb * p_nb + w_bert * p_bert
            f1 = f1_score(val_labels, (spam > 0.5).astype(int))
            logger.info("  ensemble w_BERT=%.1f -> val F1=%.4f", w_bert, f1)
            if f1 > best_f1 + 1e-6:
                best_f1, best_w = f1, w_bert

        # Retain equal weighting unless strictly better (Section 3.3.3).
        if best_f1 <= base_f1 + 1e-6:
            self.w_bert, self.w_nb = 0.5, 0.5
            logger.info("Equal weighting retained (no significant gain).")
        else:
            self.w_bert, self.w_nb = best_w, 1.0 - best_w
            logger.info("Selected w_BERT=%.1f, w_NB=%.1f", self.w_bert, self.w_nb)

        # --- FPR-aware threshold tuning ---
        spam = self.w_nb * p_nb + self.w_bert * p_bert
        self.threshold = self._threshold_for_fpr(spam, val_labels,
                                                 CONFIG.ensemble.max_fpr)
        logger.info("Selected decision threshold=%.4f (val FPR<=%.2f%%)",
                    self.threshold, 100 * CONFIG.ensemble.max_fpr)

    @staticmethod
    def _threshold_for_fpr(spam_scores, labels, max_fpr) -> float:
        """Smallest threshold >= 0.5 that keeps validation FPR <= max_fpr."""
        labels = np.asarray(labels)
        ham = spam_scores[labels == 0]
        if ham.size == 0:
            return 0.5
        base = 0.5
        fpr_at_base = float((ham > base).mean())
        if fpr_at_base <= max_fpr:
            return base
        # Raise threshold to the (1 - max_fpr) quantile of ham scores.
        thr = float(np.quantile(ham, 1.0 - max_fpr))
        return max(base, min(thr, 0.999))

    # -----------------------------------------------------------------------
    def save_config(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"w_nb": self.w_nb, "w_bert": self.w_bert,
                       "threshold": self.threshold}, f, indent=2)

    def load_config(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.w_nb = cfg["w_nb"]
        self.w_bert = cfg["w_bert"]
        self.threshold = cfg["threshold"]


# ---------------------------------------------------------------------------
# TextAttack adapter
# ---------------------------------------------------------------------------
class EnsembleModelWrapper:
    """
    Wraps :class:`HybridEnsemble` for TextAttack.

    TextAttack calls the wrapper with a list of strings and expects an
    (n, num_labels) array of scores. We return [P(ham), P(spam)] which lets an
    ``UntargetedClassification`` goal function flip spam(1) -> ham(0).
    """

    def __init__(self, ensemble: HybridEnsemble) -> None:
        self.ensemble = ensemble

    def __call__(self, text_input_list):
        if isinstance(text_input_list, str):
            text_input_list = [text_input_list]
        return self.ensemble.predict_proba(list(text_input_list))
