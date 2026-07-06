"""
Custom TextAttack transformations and attack-specific constraints
(Sections 3.4.3 - 3.4.5).

The shared payload-preserving constraint layer (USE semantic similarity +
MaxWordsPerturbed) is assembled in ``recipes.py``; this module provides the
transformation operators and the per-attack density constraints.
"""

from __future__ import annotations

import random
from typing import List

from config import CONFIG
from src.utils.unicode_normalize import build_confusable_map

# TextAttack imports are done lazily inside functions/classes where possible so
# that importing this module for inspection does not require the full stack.
from textattack.transformations import Transformation
from textattack.constraints import Constraint


# ===========================================================================
# Attack 1 - Character-level perturbation (Section 3.4.3)
# ===========================================================================
# Visually-similar ASCII confusion set for substitution.
_ASCII_CONFUSABLES = {
    "l": ["1", "|"], "o": ["0"], "i": ["l", "1"], "e": ["c"],
    "a": ["@"], "s": ["5", "$"], "g": ["9"], "b": ["6"], "t": ["+"],
}
_ZERO_WIDTH = ["\u200b", "\u200c"]  # ZWSP, ZWNJ


class CharacterLevelSwap(Transformation):
    """
    Character substitution / insertion / deletion / transposition applied to
    the characters *inside* a chosen word token. Only perturbations that yield
    an out-of-vocabulary WordPiece are useful, but we generate candidates
    broadly and let the search + constraints prune.
    """

    def __init__(self, min_word_len: int = 3):
        self.min_word_len = min_word_len

    def _get_transformations(self, current_text, indices_to_modify):
        transformed = []
        words = current_text.words
        for idx in indices_to_modify:
            word = words[idx]
            if len(word) < self.min_word_len:
                continue
            candidates = set()
            candidates |= self._substitute(word)
            candidates |= self._insert(word)
            candidates |= self._delete(word)
            candidates |= self._transpose(word)
            for cand in candidates:
                if cand and cand != word:
                    transformed.append(current_text.replace_word_at_index(idx, cand))
        return transformed

    def _substitute(self, word: str):
        out = set()
        for i, ch in enumerate(word.lower()):
            for rep in _ASCII_CONFUSABLES.get(ch, []):
                out.add(word[:i] + rep + word[i + 1:])
        return out

    def _insert(self, word: str):
        out = set()
        for zw in _ZERO_WIDTH:
            pos = max(1, len(word) // 2)
            out.add(word[:pos] + zw + word[pos:])
        return out

    def _delete(self, word: str):
        out = set()
        if len(word) >= self.min_word_len + 1:
            for i in range(1, len(word) - 1):  # never first/last char
                out.add(word[:i] + word[i + 1:])
        return out

    def _transpose(self, word: str):
        out = set()
        for i in range(len(word) - 1):
            if word[i] != " " and word[i + 1] != " ":
                out.add(word[:i] + word[i + 1] + word[i] + word[i + 2:])
        return out


class MaxCharacterModification(Constraint):
    """Cap total character edits at floor(pct * L_char) over the message."""

    def __init__(self, pct: float):
        super().__init__(compare_against_original=True)
        self.pct = pct

    def _check_constraint(self, transformed_text, reference_text):
        orig = reference_text.text
        pert = transformed_text.text
        budget = int(self.pct * len(orig))
        # Levenshtein-free proxy: count differing characters up to min length
        # plus the length delta -- an upper bound on edit count.
        diffs = sum(1 for a, b in zip(orig, pert) if a != b) + abs(len(orig) - len(pert))
        return diffs <= budget


# ===========================================================================
# Attack 2 - Visual homoglyph substitution (Section 3.4.4)
# ===========================================================================
def _latin_to_homoglyph_table():
    """Invert the confusable map to Latin -> [non-Latin homoglyphs]."""
    conf = build_confusable_map()
    inv = {}
    for src, tgt in conf.items():
        if tgt.isalpha() and tgt.islower() and ord(tgt) <= 0x7F:
            inv.setdefault(tgt, [])
            if src not in inv[tgt]:
                inv[tgt].append(src)
    return inv


class HomoglyphSwap(Transformation):
    """Replace Latin characters in a token with Cyrillic/Greek homoglyphs."""

    def __init__(self, max_multi_sub: int = 3):
        self.table = _latin_to_homoglyph_table()
        self.max_multi_sub = max_multi_sub

    def _get_transformations(self, current_text, indices_to_modify):
        transformed = []
        words = current_text.words
        for idx in indices_to_modify:
            word = words[idx]
            positions = [i for i, ch in enumerate(word.lower()) if ch in self.table]
            if not positions:
                continue
            # single-char substitutions
            for i in positions:
                glyph = self.table[word[i].lower()][0]
                cand = word[:i] + glyph + word[i + 1:]
                transformed.append(current_text.replace_word_at_index(idx, cand))
            # multi-char substitutions up to max_multi_sub
            for count in range(2, min(self.max_multi_sub, len(positions)) + 1):
                cand_chars = list(word)
                for i in positions[:count]:
                    cand_chars[i] = self.table[word[i].lower()][0]
                cand = "".join(cand_chars)
                transformed.append(current_text.replace_word_at_index(idx, cand))
        return transformed


class HomoglyphDensity(Constraint):
    """Limit homoglyph-substituted characters to <= pct of chars per word."""

    def __init__(self, pct: float):
        super().__init__(compare_against_original=True)
        self.pct = pct

    def _check_constraint(self, transformed_text, reference_text):
        pert = transformed_text.text
        non_ascii = sum(1 for ch in pert if ord(ch) > 0x7F)
        total = max(len(pert), 1)
        return (non_ascii / total) <= self.pct


# ===========================================================================
# Attack 3 - Semantic word injection / Good Word attack (Section 3.4.5)
# ===========================================================================
class GoodWordInjection(Transformation):
    """
    Insert ham-associated 'good words' at inter-sentence boundaries. The
    candidate vocabulary (top-k by spam-probability reduction) is supplied at
    construction time from the injection vocabulary built off the NB model.
    """

    def __init__(self, injection_vocab: List[str], top_k: int = 50):
        self.vocab = injection_vocab[:CONFIG.attack.injection_vocab_size]
        self.top_k = top_k

    def _get_transformations(self, current_text, indices_to_modify):
        transformed = []
        words = current_text.words
        n = len(words)
        if n == 0:
            return transformed
        # Inject after sentence-terminating tokens where possible, else at end.
        insert_positions = [i for i, w in enumerate(words)
                            if w.endswith((".", "!", "?"))] or [n - 1]
        candidates = self.vocab[: self.top_k]
        for pos in insert_positions:
            for gw in candidates:
                try:
                    transformed.append(current_text.insert_text_after_word_index(pos, gw))
                except Exception:
                    continue
        return transformed


class MaxInjectedWords(Constraint):
    """Cap the number of injected tokens relative to the original length."""

    def __init__(self, max_words: int):
        super().__init__(compare_against_original=True)
        self.max_words = max_words

    def _check_constraint(self, transformed_text, reference_text):
        added = len(transformed_text.words) - len(reference_text.words)
        return added <= self.max_words
