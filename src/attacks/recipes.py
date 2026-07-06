"""
Attack recipe assembly (Sections 3.4.2 - 3.4.6).

Every recipe shares the same goal function (UntargetedClassification @ 0.5) and
the same payload-preserving constraint layer (USE semantic similarity
theta_sem = 0.84 + MaxWordsPerturbed 20%). Recipes differ only in their
transformation, search method, and one attack-specific density constraint --
so any difference in evasion is attributable to the transformation, not to an
uneven perturbation budget.
"""

from __future__ import annotations

from typing import List

from config import CONFIG
from src.attacks.transformations import (
    CharacterLevelSwap,
    HomoglyphSwap,
    GoodWordInjection,
    MaxCharacterModification,
    HomoglyphDensity,
    MaxInjectedWords,
)


# ---------------------------------------------------------------------------
# Shared components
# ---------------------------------------------------------------------------
def _goal_function(model_wrapper):
    from textattack.goal_functions import UntargetedClassification
    return UntargetedClassification(
        model_wrapper, target_max_score=CONFIG.attack.goal_threshold
    )


def _payload_constraints() -> List:
    """USE semantic-similarity + MaxWordsPerturbed (shared layer)."""
    from textattack.constraints.semantics.sentence_encoders import (
        UniversalSentenceEncoder,
    )
    from textattack.constraints.pre_transformation import (
        RepeatModification,
        StopwordModification,
    )
    from textattack.constraints.overlap import MaxWordsPerturbed

    constraints = [
        RepeatModification(),
        StopwordModification(),
        MaxWordsPerturbed(max_percent=CONFIG.attack.max_words_perturbed_pct),
        UniversalSentenceEncoder(
            threshold=CONFIG.attack.use_semantic_threshold,
            metric="cosine",
            compare_against_original=True,
        ),
    ]
    return constraints


def _greedy_wir_search():
    from textattack.search_methods import GreedyWordSwapWIR
    return GreedyWordSwapWIR(wir_method="delete")


def _beam_search():
    from textattack.search_methods import BeamSearch
    return BeamSearch(beam_width=CONFIG.attack.beam_size)


def _build_attack(model_wrapper, transformation, constraints, search):
    from textattack import Attack
    return Attack(
        _goal_function(model_wrapper),
        constraints,
        transformation,
        search,
    )


# ---------------------------------------------------------------------------
# Recipe 1 - Character-level perturbation
# ---------------------------------------------------------------------------
def character_level_recipe(model_wrapper):
    constraints = _payload_constraints()
    constraints.append(MaxCharacterModification(CONFIG.attack.char_max_modification_pct))
    return _build_attack(
        model_wrapper,
        CharacterLevelSwap(),
        constraints,
        _greedy_wir_search(),
    )


# ---------------------------------------------------------------------------
# Recipe 2 - Visual homoglyph substitution
# ---------------------------------------------------------------------------
def homoglyph_recipe(model_wrapper):
    constraints = _payload_constraints()
    constraints.append(HomoglyphDensity(CONFIG.attack.homoglyph_density_pct))
    return _build_attack(
        model_wrapper,
        HomoglyphSwap(max_multi_sub=CONFIG.attack.homoglyph_max_multi_sub),
        constraints,
        _greedy_wir_search(),
    )


# ---------------------------------------------------------------------------
# Recipe 3 - Semantic word injection
# ---------------------------------------------------------------------------
def word_injection_recipe(model_wrapper, injection_vocab: List[str]):
    constraints = _payload_constraints()
    constraints.append(MaxInjectedWords(CONFIG.attack.injection_max_words))
    return _build_attack(
        model_wrapper,
        GoodWordInjection(injection_vocab, top_k=CONFIG.attack.injection_top_k),
        constraints,
        _beam_search(),
    )


# ---------------------------------------------------------------------------
# Recipe 4 - Composite (sequential homoglyph -> char -> injection)
# ---------------------------------------------------------------------------
def composite_recipe(model_wrapper, injection_vocab: List[str]):
    """
    Composite attack applied as a *pipeline* of transformations under a shared
    (tightened) budget. TextAttack's CompositeTransformation lets the search
    pick from all three operator families in one recipe (Section 3.4.6).
    """
    from textattack.transformations import CompositeTransformation

    constraints = _payload_constraints()
    constraints.append(MaxCharacterModification(CONFIG.attack.composite_char_budget_pct))
    constraints.append(HomoglyphDensity(CONFIG.attack.homoglyph_density_pct))
    constraints.append(MaxInjectedWords(CONFIG.attack.composite_max_injected))

    transformation = CompositeTransformation([
        HomoglyphSwap(max_multi_sub=CONFIG.attack.homoglyph_max_multi_sub),
        CharacterLevelSwap(),
        GoodWordInjection(injection_vocab, top_k=CONFIG.attack.injection_top_k),
    ])
    return _build_attack(
        model_wrapper,
        transformation,
        constraints,
        _greedy_wir_search(),
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def build_recipe(attack_type: str, model_wrapper, injection_vocab=None):
    if attack_type == "char_level":
        return character_level_recipe(model_wrapper)
    if attack_type == "homoglyph":
        return homoglyph_recipe(model_wrapper)
    if attack_type == "word_injection":
        return word_injection_recipe(model_wrapper, injection_vocab or [])
    if attack_type == "composite":
        return composite_recipe(model_wrapper, injection_vocab or [])
    raise ValueError(f"Unknown attack type: {attack_type}")
