"""
Enron corpus loading, assembly, preprocessing orchestration, partitioning,
and adversarial-sample construction (Sections 3.2.1, 3.2.3-3.2.5).

Two ingestion routes are supported so the pipeline runs whatever the user has:

  A. Raw Enron1-6 sub-corpora folders under ``data/raw/enronN/{spam,ham}/``
     (Metsis et al. 2006 layout referenced by Klimt & Yang, 2004).
  B. A single CSV at ``data/raw/enron_spam.csv`` with ``text`` and ``label``
     columns (label in {spam, ham} or {1, 0}).

Both routes converge on the same seven-stage cleaning and the same
stratified 70/10/20 split with a fixed seed.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from config import CONFIG
from src.data import preprocessing as pp
from src.utils.logging_utils import get_logger

logger = get_logger("data.dataset")


@dataclass
class SplitData:
    train_texts: List[str]
    train_labels: np.ndarray
    val_texts: List[str]
    val_labels: np.ndarray
    test_texts: List[str]
    test_labels: np.ndarray

    def summary(self) -> dict:
        def stats(lbls):
            lbls = np.asarray(lbls)
            return {"n": int(lbls.size),
                    "spam": int((lbls == 1).sum()),
                    "ham": int((lbls == 0).sum())}
        return {"train": stats(self.train_labels),
                "val": stats(self.val_labels),
                "test": stats(self.test_labels)}


# ---------------------------------------------------------------------------
# Raw ingestion
# ---------------------------------------------------------------------------
def _load_from_folders(raw_dir: str) -> Tuple[List[bytes], List[int]]:
    """Route A: Enron1..Enron6 folders with spam/ and ham/ subdirectories."""
    raw_bytes: List[bytes] = []
    labels: List[int] = []
    pattern = os.path.join(raw_dir, "enron*", "*", "*.txt")
    files = glob.glob(pattern)
    for fp in files:
        parent = os.path.basename(os.path.dirname(fp)).lower()
        if parent in ("spam",):
            label = 1
        elif parent in ("ham", "easy_ham", "legitimate"):
            label = 0
        else:
            continue
        with open(fp, "rb") as fh:
            raw_bytes.append(fh.read())
        labels.append(label)
    return raw_bytes, labels


def _load_from_csv(csv_path: str) -> Tuple[List[str], List[int]]:
    """Route B: single CSV with text + label columns."""
    df = pd.read_csv(csv_path)
    text_col = next((c for c in df.columns if c.lower() in ("text", "message", "body")), None)
    label_col = next((c for c in df.columns if c.lower() in ("label", "class", "target")), None)
    if text_col is None or label_col is None:
        raise ValueError(
            "CSV must contain a text column (text/message/body) and a "
            "label column (label/class/target)."
        )
    df = df.dropna(subset=[text_col, label_col])

    def to_int(v):
        if isinstance(v, str):
            return 1 if v.strip().lower() in ("spam", "1", "true") else 0
        return int(v)

    texts = df[text_col].astype(str).tolist()
    labels = [to_int(v) for v in df[label_col].tolist()]
    return texts, labels


def load_raw_corpus() -> Tuple[List, List[int]]:
    """
    Assemble the unified Enron corpus from whatever raw source is available
    (Section 3.2.1 - combine Enron1..Enron6 before preprocessing).
    """
    raw_dir = CONFIG.paths.raw_data_dir
    folder_hits = [p for p in glob.glob(os.path.join(raw_dir, "enron*"))
                   if os.path.isdir(p)]
    csv_path = os.path.join(raw_dir, "enron_spam.csv")

    if folder_hits:
        logger.info("Loading raw Enron sub-corpora from folders under %s", raw_dir)
        return _load_from_folders(raw_dir)
    if os.path.exists(csv_path):
        logger.info("Loading Enron corpus from CSV: %s", csv_path)
        return _load_from_csv(csv_path)

    raise FileNotFoundError(
        "No Enron data found. Place either the Enron1-6 folders "
        f"(data/raw/enronN/{{spam,ham}}/*.txt) or a CSV at {csv_path}. "
        "See README.md > 'Getting the data'."
    )


# ---------------------------------------------------------------------------
# Full preprocessing driver (stages 1-7)
# ---------------------------------------------------------------------------
def preprocess_corpus() -> Tuple[List[str], np.ndarray]:
    raw_msgs, raw_labels = load_raw_corpus()
    logger.info("Raw messages loaded: %d", len(raw_msgs))

    # Stages 1-5 per message.
    cleaned_texts: List[str] = []
    cleaned_labels: List[int] = []
    for raw, label in zip(raw_msgs, raw_labels):
        body = pp.clean_message(raw)
        if body is not None:
            cleaned_texts.append(body)
            cleaned_labels.append(label)
    logger.info("After stages 1-5 (encoding/header/html/ws/length): %d", len(cleaned_texts))

    # Stage 6 - deduplication.
    cleaned_texts, cleaned_labels, removed = pp.deduplicate(cleaned_texts, cleaned_labels)
    logger.info("Stage 6 removed %d duplicate/near-duplicate messages", removed)

    # Stage 7 - label validation.
    labels = pp.validate_labels(cleaned_labels)
    logger.info("Final cleaned corpus: %d messages (spam=%d, ham=%d)",
                labels.size, int((labels == 1).sum()), int((labels == 0).sum()))
    return cleaned_texts, labels


# ---------------------------------------------------------------------------
# Stratified 70/10/20 partition (Section 3.2.4)
# ---------------------------------------------------------------------------
def stratified_split(texts: List[str], labels: np.ndarray) -> SplitData:
    from sklearn.model_selection import train_test_split

    seed = CONFIG.repro.seed
    d = CONFIG.data

    # First carve out the test set (20%), then split remainder into train/val.
    idx = np.arange(len(texts))
    train_val_idx, test_idx = train_test_split(
        idx, test_size=d.test_frac, random_state=seed, stratify=labels
    )
    rel_val = d.val_frac / (d.train_frac + d.val_frac)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=rel_val,
        random_state=seed,
        stratify=labels[train_val_idx],
    )

    def take(indices):
        return [texts[i] for i in indices], labels[indices]

    tr_t, tr_l = take(train_idx)
    va_t, va_l = take(val_idx)
    te_t, te_l = take(test_idx)
    return SplitData(tr_t, tr_l, va_t, va_l, te_t, te_l)


# ---------------------------------------------------------------------------
# Adversarial evaluation sample (Section 3.2.5)
# ---------------------------------------------------------------------------
def build_adversarial_sample(
    test_texts: List[str],
    test_labels: np.ndarray,
    correctly_classified_mask: np.ndarray,
) -> List[int]:
    """
    Select 500 spam messages from the test set that the Phase 1 ensemble
    classified correctly as spam. Returns indices *into the test set*. The
    sample is fixed (seeded) and reused across all attacks and phases.
    """
    rng = np.random.RandomState(CONFIG.repro.seed)
    eligible = np.where((test_labels == 1) & correctly_classified_mask)[0]
    size = min(CONFIG.data.adv_sample_size, eligible.size)
    if eligible.size < CONFIG.data.adv_sample_size:
        logger.warning(
            "Only %d eligible correctly-classified spam messages "
            "(< requested %d).", eligible.size, CONFIG.data.adv_sample_size
        )
    chosen = rng.choice(eligible, size=size, replace=False)
    return sorted(int(i) for i in chosen)


# ---------------------------------------------------------------------------
# Persistence helpers (Section 3.1.4 - resumable artefacts)
# ---------------------------------------------------------------------------
def save_split(split: SplitData, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name in ("train", "val", "test"):
        texts = getattr(split, f"{name}_texts")
        labels = getattr(split, f"{name}_labels")
        pd.DataFrame({"text": texts, "label": labels}).to_parquet(
            os.path.join(out_dir, f"{name}.parquet"), index=False
        )
    with open(os.path.join(out_dir, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump(split.summary(), f, indent=2)


def load_split(out_dir: str) -> SplitData:
    def read(name):
        df = pd.read_parquet(os.path.join(out_dir, f"{name}.parquet"))
        return df["text"].tolist(), df["label"].to_numpy()
    tr_t, tr_l = read("train")
    va_t, va_l = read("val")
    te_t, te_l = read("test")
    return SplitData(tr_t, tr_l, va_t, va_l, te_t, te_l)


def split_exists(out_dir: str) -> bool:
    return all(
        os.path.exists(os.path.join(out_dir, f"{n}.parquet"))
        for n in ("train", "val", "test")
    )
