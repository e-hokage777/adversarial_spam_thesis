"""
Deterministic seven-stage preprocessing pipeline (Section 3.2.2).

Each raw message string is turned into a clean plain-text body ready for
TF-IDF vectorisation and DistilBERT tokenisation. The stages run in the
prescribed order:

  1. Encoding normalisation      (chardet, confidence >= 0.85 else replace)
  2. Header stripping            (RFC 2822, split on first blank line)
  3. HTML parsing / tag removal  (stdlib html.parser + html.unescape)
  4. Whitespace normalisation
  5. Length filtering            (20 .. 10,000 chars)
  6. Deduplication               (SHA-256 exact + MinHash LSH near-dup)
  7. Class-label validation      (folder-name derived; labels untouched)
"""

from __future__ import annotations

import hashlib
import html
import re
from html.parser import HTMLParser
from typing import List, Optional, Tuple

import numpy as np

from config import CONFIG


# ---------------------------------------------------------------------------
# Stage 1 - Encoding normalisation
# ---------------------------------------------------------------------------
def normalize_encoding(raw_bytes: bytes) -> str:
    """Detect encoding with chardet, decode to str, re-encode as UTF-8."""
    import chardet

    detection = chardet.detect(raw_bytes)
    encoding = detection.get("encoding") or "utf-8"
    confidence = detection.get("confidence") or 0.0

    if confidence < CONFIG.data.chardet_confidence_threshold:
        # Low confidence -> replace undecodable bytes with U+FFFD.
        text = raw_bytes.decode(encoding, errors="replace")
    else:
        text = raw_bytes.decode(encoding, errors="strict") \
            if _safe_decodable(raw_bytes, encoding) \
            else raw_bytes.decode(encoding, errors="replace")

    # Round-trip through UTF-8 to normalise the internal representation.
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _safe_decodable(raw_bytes: bytes, encoding: str) -> bool:
    try:
        raw_bytes.decode(encoding, errors="strict")
        return True
    except (UnicodeDecodeError, LookupError):
        return False


# ---------------------------------------------------------------------------
# Stage 2 - Header stripping
# ---------------------------------------------------------------------------
_HEADER_SPLIT = re.compile(r"\r?\n\r?\n")


def strip_headers(text: str) -> str:
    """Drop everything up to and including the first blank-line delimiter."""
    parts = _HEADER_SPLIT.split(text, maxsplit=1)
    if len(parts) == 2:
        return parts[1]
    return text  # no header/body separator found -> treat whole thing as body


# ---------------------------------------------------------------------------
# Stage 3 - HTML parsing and tag removal
# ---------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    """Collects visible text, discarding <script>/<style> content and tags."""

    _SKIP = {"script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: List[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        return "".join(self._chunks)


_HTML_HINT = re.compile(r"<\s*(html|body|div|p|table|br|span|a|td|tr)\b", re.IGNORECASE)


def strip_html(text: str) -> str:
    """Remove HTML markup / CSS / JS, keep visible text, decode entities."""
    if not _HTML_HINT.search(text):
        # Still decode stray entities even in nominally-plain messages.
        return html.unescape(text)
    parser = _TextExtractor()
    try:
        parser.feed(text)
        parser.close()
        extracted = parser.get_text()
    except Exception:
        # Malformed HTML: fall back to a crude tag strip.
        extracted = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(extracted)


# ---------------------------------------------------------------------------
# Stage 4 - Whitespace normalisation
# ---------------------------------------------------------------------------
_WS = re.compile(r"\s{2,}")


def normalize_whitespace(text: str) -> str:
    text = text.replace("\t", " ")
    text = _WS.sub(" ", text.replace("\r", " ").replace("\n", " "))
    return text.strip()


# ---------------------------------------------------------------------------
# Stage 5 - Length filtering
# ---------------------------------------------------------------------------
def passes_length_filter(text: str) -> bool:
    n = len(text)
    return CONFIG.data.min_chars <= n <= CONFIG.data.max_chars


# ---------------------------------------------------------------------------
# Per-message driver for stages 1-5
# ---------------------------------------------------------------------------
def clean_message(raw: bytes | str) -> Optional[str]:
    """
    Apply stages 1-5 to a single raw message.

    Returns the cleaned body, or ``None`` if it fails the length filter.
    """
    if isinstance(raw, bytes):
        text = normalize_encoding(raw)          # Stage 1
    else:
        text = raw
    text = strip_headers(text)                  # Stage 2
    text = strip_html(text)                     # Stage 3
    text = normalize_whitespace(text)           # Stage 4
    if not passes_length_filter(text):          # Stage 5
        return None
    return text


# ---------------------------------------------------------------------------
# Stage 6 - Deduplication (exact SHA-256 + near-dup MinHash LSH)
# ---------------------------------------------------------------------------
def _shingles(text: str, k: int) -> set:
    text = text.lower()
    if len(text) < k:
        return {text}
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def deduplicate(
    texts: List[str],
    labels: List[int],
    timestamps: Optional[List[float]] = None,
) -> Tuple[List[str], List[int], int]:
    """
    Remove exact duplicates (SHA-256 of the cleaned body) and near-duplicates
    (character-trigram Jaccard > 0.95 via MinHash LSH). Within each near-dup
    cluster the earliest-timestamp message is retained.

    Returns (kept_texts, kept_labels, num_removed).
    """
    from datasketch import MinHash, MinHashLSH

    n = len(texts)
    if timestamps is None:
        timestamps = list(range(n))  # stable arrival order as a proxy

    # --- Exact duplicates ---
    seen_hashes = {}
    exact_keep = []
    for i, t in enumerate(texts):
        h = hashlib.sha256(t.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes[h] = i
            exact_keep.append(i)

    # --- Near duplicates over the exact-unique survivors ---
    num_perm = CONFIG.data.minhash_num_perm
    threshold = CONFIG.data.near_dup_jaccard_threshold
    k = CONFIG.data.shingle_size

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes = {}
    for i in exact_keep:
        m = MinHash(num_perm=num_perm)
        for sh in _shingles(texts[i], k):
            m.update(sh.encode("utf-8"))
        minhashes[i] = m
        lsh.insert(str(i), m)

    removed = set()
    for i in exact_keep:
        if i in removed:
            continue
        candidates = [int(c) for c in lsh.query(minhashes[i])]
        cluster = [c for c in candidates if c not in removed]
        if len(cluster) <= 1:
            continue
        # Keep earliest timestamp; drop the rest.
        keeper = min(cluster, key=lambda idx: timestamps[idx])
        for c in cluster:
            if c != keeper:
                removed.add(c)

    kept = [i for i in exact_keep if i not in removed]
    kept_texts = [texts[i] for i in kept]
    kept_labels = [labels[i] for i in kept]
    num_removed = n - len(kept_texts)
    return kept_texts, kept_labels, num_removed


# ---------------------------------------------------------------------------
# Stage 7 - Class-label validation
# ---------------------------------------------------------------------------
def validate_labels(labels: List[int]) -> np.ndarray:
    """
    Labels are taken as-is from the corpus folder naming (spam=1, ham=0).
    No relabelling is performed; this stage only asserts the domain {0, 1}.
    """
    arr = np.asarray(labels, dtype=int)
    bad = set(np.unique(arr).tolist()) - {0, 1}
    if bad:
        raise ValueError(f"Unexpected label values encountered: {bad}")
    return arr
