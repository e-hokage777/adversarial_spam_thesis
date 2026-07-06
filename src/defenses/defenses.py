"""
Defense construction (Section 3.5).

Defense B (normalisation) is a preprocessing hook injected ahead of both
component tokenisers via each model's ``set_normalizer``; it needs no training.

Defense A (adversarial training) requires an augmentation corpus built by
running low-budget (150-query) variants of the three attacks over training-set
spam plus high-confidence ham, then sampling 2,000 successful adversarial
examples per attack (6,000 total). These retain their *spam* labels.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import numpy as np

from config import CONFIG
from src.utils.logging_utils import get_logger
from src.utils.unicode_normalize import normalize_unicode

logger = get_logger("defenses")


# ---------------------------------------------------------------------------
# Defense B - normalisation hook
# ---------------------------------------------------------------------------
def apply_normalization_defense(nb_model, bert_model) -> None:
    """Attach normalize_unicode ahead of both component tokenisers (D2/D3)."""
    nb_model.set_normalizer(normalize_unicode)
    bert_model.set_normalizer(normalize_unicode)


def remove_normalization_defense(nb_model, bert_model) -> None:
    nb_model.set_normalizer(None)
    bert_model.set_normalizer(None)


# ---------------------------------------------------------------------------
# Defense A - augmentation corpus generation
# ---------------------------------------------------------------------------
def generate_augmentation_corpus(
    ensemble,
    model_wrapper,
    injection_vocab: List[str],
    train_texts: List[str],
    train_labels: np.ndarray,
    out_dir: str,
) -> Dict[str, List]:
    """
    Build the 6,000-sample adversarial augmentation corpus (Section 3.5.2).

    Runs each of the three isolated attacks at the reduced 150-query budget over
    a pool of training spam + highest-confidence ham, keeps successful
    adversarial examples (still labelled spam), and samples 2,000 per attack.
    """
    from src.attacks.recipes import build_recipe
    from src.attacks.runner import run_attack

    os.makedirs(out_dir, exist_ok=True)
    cache = os.path.join(out_dir, "augmentation_corpus.json")
    if os.path.exists(cache):
        logger.info("Loading cached augmentation corpus: %s", cache)
        with open(cache, "r", encoding="utf-8") as f:
            return json.load(f)

    train_labels = np.asarray(train_labels)
    spam_idx = np.where(train_labels == 1)[0].tolist()

    # Highest-confidence ham by ensemble ham-probability.
    ham_idx = np.where(train_labels == 0)[0]
    if ham_idx.size:
        ham_scores = ensemble.predict_proba([train_texts[i] for i in ham_idx])[:, 0]
        order = np.argsort(-ham_scores)[: CONFIG.defense.aug_pool_ham]
        ham_pool = [int(ham_idx[i]) for i in order]
    else:
        ham_pool = []

    pool_idx = spam_idx + ham_pool
    pool_texts = [train_texts[i] for i in pool_idx]

    # Temporarily lower the query budget for augmentation generation.
    original_budget = CONFIG.attack.query_budget
    CONFIG.attack.query_budget = CONFIG.defense.aug_query_budget

    aug_texts: List[str] = []
    aug_labels: List[int] = []
    try:
        for attack_type in ("char_level", "homoglyph", "word_injection"):
            recipe = build_recipe(attack_type, model_wrapper, injection_vocab)
            records = run_attack(
                recipe, attack_type, pool_texts,
                message_ids=pool_idx, ensemble=ensemble,
            )
            successes = [r["perturbed_text"] for r in records if r["attack_success"]]
            rng = np.random.RandomState(CONFIG.repro.seed)
            if len(successes) > CONFIG.defense.aug_per_attack:
                sel = rng.choice(len(successes),
                                size=CONFIG.defense.aug_per_attack, replace=False)
                successes = [successes[i] for i in sel]
            logger.info("[aug:%s] kept %d adversarial examples", attack_type, len(successes))
            aug_texts.extend(successes)
            aug_labels.extend([1] * len(successes))  # retain spam label
    finally:
        CONFIG.attack.query_budget = original_budget

    corpus = {"texts": aug_texts, "labels": aug_labels}
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False)
    logger.info("Augmentation corpus: %d adversarial samples", len(aug_texts))
    return corpus
