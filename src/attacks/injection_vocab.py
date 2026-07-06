"""
Injection vocabulary construction for the Good Word attack (Section 3.4.5).

For every token in the TF-IDF vocabulary we estimate the log-likelihood ratio
log( P(w|ham) / P(w|spam) ) from the fitted MultinomialNB. Tokens with an LLR
above the threshold (strongly ham-associated) are ranked by that ratio and the
top-N form the injection vocabulary. Proper names / Enron-specific terms are
filtered out so injected tokens read as generic and natural.
"""

from __future__ import annotations

from typing import List

import numpy as np

from config import CONFIG

# A small stop/entity blocklist so injected 'good words' stay generic.
_BLOCKLIST = {
    "enron", "ect", "hou", "kaminski", "vince", "skilling", "lay",
    "houston", "texas", "ferc", "http", "www", "com", "www", "email",
}


def build_injection_vocabulary(nb_pipeline) -> List[str]:
    """
    Extract ham-associated good words from a fitted (calibrated) NB pipeline.

    The calibrated estimator wraps the base pipeline; we reach through to the
    underlying MultinomialNB and TfidfVectorizer to read feature log-probs.
    """
    vectorizer, nb = _unwrap(nb_pipeline)
    if vectorizer is None or nb is None:
        return []

    feature_names = np.asarray(vectorizer.get_feature_names_out())
    # feature_log_prob_ has shape (n_classes, n_features); class order [0, 1].
    log_prob = nb.feature_log_prob_
    # LLR = log P(w|ham) - log P(w|spam) = row0 - row1
    llr = log_prob[0] - log_prob[1]

    order = np.argsort(-llr)  # descending: most ham-associated first
    vocab: List[str] = []
    threshold = CONFIG.attack.injection_llr_threshold
    for idx in order:
        if llr[idx] < threshold:
            break
        tok = feature_names[idx]
        if " " in tok:               # skip bigrams for injection
            continue
        if tok in _BLOCKLIST or not tok.isalpha():
            continue
        vocab.append(tok)
        if len(vocab) >= CONFIG.attack.injection_vocab_size:
            break
    return vocab


def _unwrap(calibrated_or_pipeline):
    """Return (tfidf_vectorizer, multinomial_nb) from a fitted estimator."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline

    est = calibrated_or_pipeline
    # CalibratedClassifierCV -> one or more calibrated_classifiers_, each with
    # an ``estimator`` that is our Pipeline.
    if isinstance(est, CalibratedClassifierCV):
        try:
            base = est.calibrated_classifiers_[0].estimator
        except (AttributeError, IndexError):
            base = getattr(est, "estimator", None)
        est = base
    if isinstance(est, Pipeline):
        vectorizer = est.named_steps.get("tfidf")
        nb = est.named_steps.get("nb")
        return vectorizer, nb
    return None, None
