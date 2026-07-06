"""
Phase 2 - Attack Framework (Section 3.4).

Loads the frozen Phase 1 ensemble and the fixed 500-message adversarial
evaluation sample, then runs all four attacks (character-level, homoglyph,
word injection, composite) under the shared payload-preserving constraint
layer. For each attack it logs per-message results, builds the adversarial test
set, and records the evasion rate (with a Wilson CI) and the degraded
adversarial F1 at ensemble and component level.
"""

from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np

from config import CONFIG
from src.data import dataset as ds
from src.models.naive_bayes import NaiveBayesPipeline
from src.models.distilbert import DistilBertClassifier
from src.models.ensemble import HybridEnsemble, EnsembleModelWrapper
from src.attacks.recipes import build_recipe
from src.attacks.injection_vocab import build_injection_vocabulary
from src.attacks import runner as attack_runner
from src.evaluation.metrics import (
    classification_metrics, evasion_rate, wilson_interval,
)
from src.utils.logging_utils import get_logger, banner
from src.utils.seeding import set_global_seed
from src.phases import phase1_baseline as p1

logger = get_logger("phase2", os.path.join(CONFIG.paths.results_dir, "phase2.log"))

REPORT_PATH = os.path.join(CONFIG.paths.results_dir, "phase2_report.json")


def _load_phase1():
    nb = NaiveBayesPipeline.load(p1.NB_PATH)
    bert = DistilBertClassifier.load(p1.BERT_PATH)
    ensemble = HybridEnsemble(nb, bert)
    ensemble.load_config(p1.ENS_CFG_PATH)
    with open(p1.ADV_SAMPLE_PATH, "r", encoding="utf-8") as f:
        adv_idx = json.load(f)["indices"]
    return nb, bert, ensemble, adv_idx


def run(force: bool = False) -> Dict:
    banner(logger, "PHASE 2 - ATTACK FRAMEWORK")
    set_global_seed(CONFIG.repro.seed)
    CONFIG.paths.ensure()

    if not (os.path.exists(p1.NB_PATH) and os.path.isdir(p1.BERT_PATH)):
        raise RuntimeError("Phase 1 artefacts not found. Run phase 1 first.")

    nb, bert, ensemble, adv_idx = _load_phase1()
    split = ds.load_split(p1.SPLIT_DIR)

    adv_texts = [split.test_texts[i] for i in adv_idx]
    model_wrapper = EnsembleModelWrapper(ensemble)
    injection_vocab = build_injection_vocabulary(nb.pipeline)
    logger.info("Injection vocabulary size: %d", len(injection_vocab))

    report: Dict[str, Dict] = {}
    for attack_type in CONFIG.attack.attack_types:
        banner(logger, f"Attack: {attack_type}")
        out_dir = CONFIG.paths.phase2_dir

        if attack_runner.attack_log_exists(attack_type, out_dir) and not force:
            logger.info("Loading cached attack log for %s", attack_type)
            records = attack_runner.load_attack_log(attack_type, out_dir)
        else:
            recipe = build_recipe(attack_type, model_wrapper, injection_vocab)
            records = attack_runner.run_attack(
                recipe, attack_type, adv_texts,
                message_ids=adv_idx, ensemble=ensemble,
            )
            attack_runner.save_attack_log(records, attack_type, out_dir)

        report[attack_type] = _score_attack(records, ensemble, nb, bert)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Phase 2 report -> %s", REPORT_PATH)
    return report


def _score_attack(records, ensemble, nb, bert) -> Dict:
    """Evasion rate (+Wilson CI) and adversarial F1 at all three levels."""
    adv = attack_runner.build_adversarial_testset(records)
    texts, labels = adv["texts"], np.asarray(adv["labels"])

    er = evasion_rate(records)
    n_success = sum(r["attack_success"] for r in records)
    ci_lo, ci_hi = wilson_interval(n_success, len(records))

    ens_pred = ensemble.predict(texts)
    nb_pred = nb.predict(texts, threshold=0.5)
    bert_pred = bert.predict(texts, threshold=0.5)

    return {
        "evasion_rate": round(er, 4),
        "evasion_rate_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "n_attacked": len(records),
        "n_evaded": int(n_success),
        "ensemble_adv": classification_metrics(labels, ens_pred).as_dict(),
        "naive_bayes_adv": classification_metrics(labels, nb_pred).as_dict(),
        "distilbert_adv": classification_metrics(labels, bert_pred).as_dict(),
    }


if __name__ == "__main__":
    run()
