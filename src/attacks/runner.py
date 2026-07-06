"""
Attack runner and structured logging (Section 3.4.7).

Iterates the fixed 500-message adversarial evaluation sample, applies a recipe
under the 500-query budget, and records for every message the full set of log
fields the thesis enumerates (message_id, attack_type, original/perturbed text,
attack_success, confidence_margin, num_queries, modifications, semantic
similarity, modification_rate, and failure reason).
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from config import CONFIG
from src.utils.logging_utils import get_logger

logger = get_logger("attacks.runner")


def _use_similarity(original: str, perturbed: str) -> float:
    """Cosine USE similarity, reused for the logged semantic_similarity field."""
    try:
        from sentence_transformers import SentenceTransformer, util
        global _USE_MODEL
        if "_USE_MODEL" not in globals():
            _USE_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        emb = _USE_MODEL.encode([original, perturbed], convert_to_tensor=True)
        return float(util.cos_sim(emb[0], emb[1]).item())
    except Exception:
        return float("nan")


def run_attack(
    attack,
    attack_type: str,
    texts: List[str],
    message_ids: List[int],
    ensemble,
) -> List[Dict]:
    """
    Apply ``attack`` to each message. Returns a list of per-message log records.
    """
    from textattack.attack_results import SuccessfulAttackResult

    records: List[Dict] = []
    for mid, text in zip(message_ids, texts):
        record = {
            "message_id": int(mid),
            "attack_type": attack_type,
            "original_text": text,
            "perturbed_text": text,
            "attack_success": False,
            "confidence_margin": None,
            "num_queries": 0,
            "modifications": [],
            "semantic_similarity": None,
            "modification_rate": 0.0,
            "attack_failure_reason": None,
        }
        try:
            result = attack.attack(text, 1)  # ground-truth label = spam(1)
            record["num_queries"] = int(getattr(result, "num_queries", 0))

            if isinstance(result, SuccessfulAttackResult):
                perturbed = result.perturbed_result.attacked_text.text
                record["perturbed_text"] = perturbed
                record["attack_success"] = True

                spam_after = float(ensemble.predict_proba([perturbed])[0, 1])
                record["confidence_margin"] = 0.5 - spam_after
                record["semantic_similarity"] = _use_similarity(text, perturbed)
                record["modification_rate"] = _modification_rate(text, perturbed)
                record["modifications"] = _diff_summary(text, perturbed)
            else:
                # distinguish budget vs. no-valid-perturbation vs. constraint
                reason = "no_valid_perturbation"
                if record["num_queries"] >= CONFIG.attack.query_budget:
                    reason = "query_budget_exceeded"
                record["attack_failure_reason"] = reason
        except Exception as exc:  # keep the sweep going; log the failure
            record["attack_failure_reason"] = f"exception:{type(exc).__name__}"
            logger.warning("Attack error on message %s: %s", mid, exc)
        records.append(record)
    return records


def _modification_rate(original: str, perturbed: str) -> float:
    o = original.split()
    p = perturbed.split()
    if not o:
        return 0.0
    changed = sum(1 for a, b in zip(o, p) if a != b) + abs(len(o) - len(p))
    return min(1.0, changed / len(o))


def _diff_summary(original: str, perturbed: str) -> List[Dict]:
    """Compact record of word-level changes (position/original/perturbed)."""
    o = original.split()
    p = perturbed.split()
    mods = []
    for i, (a, b) in enumerate(zip(o, p)):
        if a != b:
            mods.append({"position": i, "original": a, "perturbed": b, "op": "substitute"})
    if len(p) > len(o):
        for j in range(len(o), len(p)):
            mods.append({"position": j, "original": "", "perturbed": p[j], "op": "insert"})
    return mods[:200]  # cap to keep logs bounded


def save_attack_log(records: List[Dict], attack_type: str, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"attack_log_{attack_type}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    n_success = sum(r["attack_success"] for r in records)
    logger.info("[%s] %d/%d successful evasions -> %s",
                attack_type, n_success, len(records), path)
    return path


def load_attack_log(attack_type: str, out_dir: str) -> List[Dict]:
    path = os.path.join(out_dir, f"attack_log_{attack_type}.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def attack_log_exists(attack_type: str, out_dir: str) -> bool:
    return os.path.exists(os.path.join(out_dir, f"attack_log_{attack_type}.json"))


def build_adversarial_testset(records: List[Dict]) -> Dict[str, List]:
    """
    Turn a log into an adversarial test set: successful attacks contribute the
    perturbed text; failures retain the original (Section 3.2.5). All labels
    are spam(1) because only spam is attacked.
    """
    texts, labels, ids = [], [], []
    for r in records:
        texts.append(r["perturbed_text"] if r["attack_success"] else r["original_text"])
        labels.append(1)
        ids.append(r["message_id"])
    return {"texts": texts, "labels": labels, "message_ids": ids}
