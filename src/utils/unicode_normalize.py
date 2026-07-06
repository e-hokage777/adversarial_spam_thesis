"""
Character-level Unicode normalisation (Section 3.5.3, Defense B).

Implements ``normalize_unicode(text) -> str`` exactly as specified: a single
left-to-right pass over the string in which every character outside the Basic
Latin range (U+0000-U+007F) is either

  * replaced by its canonical Basic-Latin lookalike (Source 1: Unicode
    confusables; Source 2: NFKD decomposition), or
  * removed entirely (Source 3: zero-width / invisible / bidi controls), or
  * mapped to a single space (any remaining non-Latin, non-decomposable char).

The resulting table is deterministic, needs no trained components, and runs in
O(n) in the length of the input. The same confusables data underpins the
homoglyph *attack* (Section 3.4.4) so both live off one canonical mapping.
"""

from __future__ import annotations

import functools
import unicodedata
from typing import Dict

# ---------------------------------------------------------------------------
# Source 3: invisible / zero-width / bidirectional control characters.
# These are deleted (mapped to the empty string), not spaced.
# ---------------------------------------------------------------------------
INVISIBLE_CHARS = {
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\u2060",  # word joiner
    "\u00ad",  # soft hyphen
    "\u200e",  # left-to-right mark
    "\u200f",  # right-to-left mark
    "\u202a",  # LRE
    "\u202b",  # RLE
    "\u202c",  # PDF
    "\u202d",  # LRO
    "\u202e",  # RLO
    "\ufeff",  # zero-width no-break space / BOM
}
# Variation selectors U+FE00-U+FE0F.
INVISIBLE_CHARS |= {chr(cp) for cp in range(0xFE00, 0xFE10)}


def _basic_latin(ch: str) -> bool:
    return ord(ch) <= 0x7F


@functools.lru_cache(maxsize=1)
def build_confusable_map() -> Dict[str, str]:
    """
    Build the non-Latin -> single Basic-Latin confusable mapping.

    Preferred source is the Unicode Consortium ``confusables.txt`` (UTS #39)
    placed at ``data/raw/confusables.txt``. When that file is unavailable we
    fall back to a curated Cyrillic/Greek homoglyph table covering the letters
    the thesis enumerates (a c e i j o p s x y and friends) so the pipeline is
    still runnable offline. Only *single* Basic-Latin targets are kept, per the
    spec (multi-char targets such as eszett -> "ss" are skipped here).
    """
    mapping: Dict[str, str] = {}

    # --- Fallback curated table (Cyrillic + Greek single-char lookalikes) ---
    curated = {
        # Cyrillic -> Latin
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
        "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
        "\u0458": "j", "\u04bb": "h", "\u0501": "d", "\u051b": "q",
        "\u0455": "s", "\u0410": "A", "\u0412": "B", "\u0415": "E",
        "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O",
        "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X",
        # Greek -> Latin
        "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03c5": "u",
        "\u03bd": "v", "\u03c7": "x", "\u0391": "A", "\u0392": "B",
        "\u0395": "E", "\u0396": "Z", "\u0397": "H", "\u0399": "I",
        "\u039a": "K", "\u039c": "M", "\u039d": "N", "\u039f": "O",
        "\u03a1": "P", "\u03a4": "T", "\u03a7": "X", "\u03a5": "Y",
    }
    mapping.update(curated)

    # --- Preferred source: official confusables.txt if present ---
    import os

    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    confusables_path = os.path.join(here, "data", "raw", "confusables.txt")
    if os.path.exists(confusables_path):
        with open(confusables_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Format: <source> ; <target> ; <type> # comment
                parts = line.split(";")
                if len(parts) < 2:
                    continue
                try:
                    src_cp = parts[0].strip()
                    tgt_cps = parts[1].strip().split()
                    if len(src_cp.split()) != 1 or len(tgt_cps) != 1:
                        continue  # only single -> single
                    src = chr(int(src_cp, 16))
                    tgt = chr(int(tgt_cps[0], 16))
                    if _basic_latin(src):
                        continue  # source must be non-Latin
                    if _basic_latin(tgt):
                        mapping[src] = tgt
                except (ValueError, IndexError):
                    continue

    return mapping


def normalize_unicode(text: str) -> str:
    """
    Deterministic O(n) normalisation to a Basic-Latin canonical form.

    Order of resolution per character (Section 3.5.3):
      1. Basic Latin  -> kept as-is.
      2. Invisible    -> removed.
      3. Confusable   -> mapped to its single Latin lookalike (Source 1).
      4. NFKD-decomp. -> base Latin letter kept, diacritics dropped (Source 2).
      5. Otherwise    -> single space.
    """
    confusables = build_confusable_map()
    out_chars = []

    for ch in text:
        # 1. Basic Latin
        if _basic_latin(ch):
            out_chars.append(ch)
            continue
        # 2. Invisible / control -> delete
        if ch in INVISIBLE_CHARS:
            continue
        # 3. Confusable mapping
        mapped = confusables.get(ch)
        if mapped is not None:
            out_chars.append(mapped)
            continue
        # 4. NFKD decomposition: keep base letter, drop combining marks
        decomposed = unicodedata.normalize("NFKD", ch)
        base = "".join(c for c in decomposed if not unicodedata.combining(c))
        if base and all(_basic_latin(c) for c in base):
            out_chars.append(base)
            continue
        # 5. Fallback: single space
        out_chars.append(" ")

    return "".join(out_chars)
