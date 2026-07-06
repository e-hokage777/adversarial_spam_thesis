"""
Statistical component of the hybrid ensemble (Section 3.3.1):
TF-IDF vectoriser -> MultinomialNB -> Platt-scaling calibration.

The vocabulary is fit on the training split only; validation/test messages are
transformed with training-set statistics. Alpha is selected by grid search on
the validation split, then the whole pipeline is wrapped in
``CalibratedClassifierCV`` (sigmoid / Platt) so its posteriors are usable in
the soft-vote ensemble.
"""

from __future__ import annotations

import os
import pickle
from typing import List

import numpy as np

from config import CONFIG
from src.utils.logging_utils import get_logger

logger = get_logger("models.naive_bayes")


class NaiveBayesPipeline:
    """TF-IDF + calibrated MultinomialNB wrapped for probability output."""

    def __init__(self) -> None:
        self.pipeline = None       # fitted, calibrated estimator
        self.best_alpha = None
        self._normalizer = None    # optional preprocessing hook (Defense B)

    # -- normalisation hook so Defense B can inject normalize_unicode --------
    def set_normalizer(self, fn) -> None:
        self._normalizer = fn

    def _prep(self, texts: List[str]) -> List[str]:
        if self._normalizer is None:
            return texts
        return [self._normalizer(t) for t in texts]

    # -----------------------------------------------------------------------
    def _build_pipeline(self, alpha: float):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline

        t = CONFIG.tfidf
        vectorizer = TfidfVectorizer(
            analyzer=t.analyzer,
            ngram_range=t.ngram_range,
            max_features=t.max_features,
            min_df=t.min_df,
            max_df=t.max_df,
            sublinear_tf=t.sublinear_tf,
            strip_accents=t.strip_accents,
            lowercase=t.lowercase,
        )
        clf = MultinomialNB(alpha=alpha)
        return Pipeline([("tfidf", vectorizer), ("nb", clf)])

    # -----------------------------------------------------------------------
    def fit(self, train_texts, train_labels, val_texts, val_labels) -> None:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.metrics import f1_score

        train_texts = self._prep(list(train_texts))
        val_texts = self._prep(list(val_texts))

        # --- alpha grid search on the validation split ---
        best_f1, best_alpha = -1.0, CONFIG.nb.alpha
        for alpha in CONFIG.nb.alpha_grid:
            pipe = self._build_pipeline(alpha)
            pipe.fit(train_texts, train_labels)
            preds = pipe.predict(val_texts)
            f1 = f1_score(val_labels, preds)
            logger.info("  NB alpha=%.3f -> val F1=%.4f", alpha, f1)
            if f1 > best_f1:
                best_f1, best_alpha = f1, alpha
        self.best_alpha = best_alpha
        logger.info("Selected NB alpha=%.3f (val F1=%.4f)", best_alpha, best_f1)

        # --- refit best alpha, then Platt-scale (sigmoid) calibration ---
        base = self._build_pipeline(best_alpha)
        calibrated = CalibratedClassifierCV(
            base,
            method=CONFIG.nb.calibration_method,
            cv=CONFIG.nb.calibration_cv,
        )
        calibrated.fit(train_texts, train_labels)
        self.pipeline = calibrated

    # -----------------------------------------------------------------------
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Return [P(ham), P(spam)] per message."""
        if self.pipeline is None:
            raise RuntimeError("NaiveBayesPipeline is not fitted.")
        texts = self._prep(list(texts))
        return self.pipeline.predict_proba(texts)

    def predict(self, texts: List[str], threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(texts)[:, 1]
        return (proba > threshold).astype(int)

    # -----------------------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"pipeline": self.pipeline, "best_alpha": self.best_alpha}, f)

    @classmethod
    def load(cls, path: str) -> "NaiveBayesPipeline":
        obj = cls()
        with open(path, "rb") as f:
            state = pickle.load(f)
        obj.pipeline = state["pipeline"]
        obj.best_alpha = state["best_alpha"]
        return obj
