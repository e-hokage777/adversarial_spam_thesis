"""
Phase 1 - Baseline Construction (Section 3.3).

Steps:
  1. Preprocess the Enron corpus and build the stratified 70/10/20 split
     (or load cached artefacts to resume).
  2. Fit the TF-IDF + calibrated NB pipeline.
  3. Fine-tune DistilBERT.
  4. Assemble the soft-vote ensemble; tune weights and threshold on validation.
  5. Evaluate NB / DistilBERT / ensemble on the clean test set (+ latency).
  6. Enforce the Phase 1 -> Phase 2 gate (F1 >= 0.95, FPR <= 2%).
  7. Persist all artefacts and the adversarial evaluation sample.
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
from src.models.ensemble import HybridEnsemble
from src.evaluation.metrics import classification_metrics, bootstrap_f1_ci
from src.evaluation.latency import measure_latency
from src.utils.logging_utils import get_logger, banner

logger = get_logger("phase1", os.path.join(CONFIG.paths.results_dir, "phase1.log"))

NB_PATH = os.path.join(CONFIG.paths.phase1_dir, "nb_pipeline.pkl")
BERT_PATH = os.path.join(CONFIG.paths.phase1_dir, "distilbert")
ENS_CFG_PATH = os.path.join(CONFIG.paths.phase1_dir, "ensemble_config.json")
SPLIT_DIR = os.path.join(CONFIG.paths.processed_dir, "split")
ADV_SAMPLE_PATH = os.path.join(CONFIG.paths.phase1_dir, "adversarial_sample.json")
REPORT_PATH = os.path.join(CONFIG.paths.results_dir, "phase1_report.json")


def _prepare_data() -> ds.SplitData:
    if ds.split_exists(SPLIT_DIR):
        logger.info("Loading cached split from %s", SPLIT_DIR)
        return ds.load_split(SPLIT_DIR)
    logger.info("Preprocessing corpus (seven-stage pipeline)...")
    texts, labels = ds.preprocess_corpus()
    split = ds.stratified_split(texts, labels)
    ds.save_split(split, SPLIT_DIR)
    logger.info("Split summary: %s", split.summary())
    return split


def run(force: bool = False) -> Dict:
    banner(logger, "PHASE 1 - BASELINE CONSTRUCTION")
    CONFIG.paths.ensure()

    split = _prepare_data()

    # --- 2. Naive Bayes ---
    if os.path.exists(NB_PATH) and not force:
        logger.info("Loading cached NB pipeline.")
        nb = NaiveBayesPipeline.load(NB_PATH)
    else:
        nb = NaiveBayesPipeline()
        logger.info("Fitting TF-IDF + calibrated MultinomialNB...")
        nb.fit(split.train_texts, split.train_labels,
               split.val_texts, split.val_labels)
        nb.save(NB_PATH)

    # --- 3. DistilBERT ---
    if os.path.isdir(BERT_PATH) and os.listdir(BERT_PATH) and not force:
        logger.info("Loading cached DistilBERT checkpoint.")
        bert = DistilBertClassifier.load(BERT_PATH)
    else:
        bert = DistilBertClassifier()
        bert.fit(split.train_texts, split.train_labels,
                 split.val_texts, split.val_labels,
                 output_dir=CONFIG.paths.phase1_dir)
        bert.save(BERT_PATH)

    # --- 4. Ensemble weight + threshold tuning ---
    ensemble = HybridEnsemble(nb, bert)
    if os.path.exists(ENS_CFG_PATH) and not force:
        ensemble.load_config(ENS_CFG_PATH)
        logger.info("Loaded ensemble config: w_nb=%.2f w_bert=%.2f thr=%.3f",
                    ensemble.w_nb, ensemble.w_bert, ensemble.threshold)
    else:
        logger.info("Tuning ensemble weights and threshold on validation...")
        ensemble.tune_weights_and_threshold(split.val_texts, split.val_labels)
        ensemble.save_config(ENS_CFG_PATH)

    # --- 5. Clean-test evaluation (component + ensemble) ---
    logger.info("Evaluating on the clean test set...")
    report = _evaluate_all(nb, bert, ensemble, split)

    # --- 6. Latency ---
    logger.info("Measuring baseline CPU latency (D0)...")
    latency = measure_latency(ensemble, split.test_texts, normalizer=None)
    report["latency"] = latency.as_dict()

    # --- 7. Gate check ---
    ens_f1 = report["ensemble"]["f1"]
    ens_fpr = report["ensemble"]["fpr"]
    gate_ok = (ens_f1 >= CONFIG.baseline_gate.min_f1 and
               ens_fpr <= CONFIG.baseline_gate.max_fpr)
    report["gate"] = {
        "min_f1": CONFIG.baseline_gate.min_f1,
        "max_fpr": CONFIG.baseline_gate.max_fpr,
        "passed": bool(gate_ok),
    }
    if gate_ok:
        logger.info("Baseline gate PASSED (F1=%.4f, FPR=%.4f).", ens_f1, ens_fpr)
    else:
        logger.warning("Baseline gate NOT met (F1=%.4f, FPR=%.4f). "
                       "See Section 3.3.5 for the retuning protocol.",
                       ens_f1, ens_fpr)

    # --- 8. Adversarial evaluation sample (fixed, reused downstream) ---
    ens_test_pred = ensemble.predict(split.test_texts)
    correct_mask = ens_test_pred == split.test_labels
    adv_indices = ds.build_adversarial_sample(
        split.test_texts, split.test_labels, correct_mask
    )
    with open(ADV_SAMPLE_PATH, "w", encoding="utf-8") as f:
        json.dump({"indices": adv_indices}, f)
    logger.info("Adversarial evaluation sample fixed at %d messages.", len(adv_indices))

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Phase 1 report -> %s", REPORT_PATH)
    return report


def _evaluate_all(nb, bert, ensemble, split) -> Dict:
    """Component-level and ensemble metrics on the clean test set."""
    y = split.test_labels

    nb_pred = nb.predict(split.test_texts, threshold=0.5)
    bert_pred = bert.predict(split.test_texts, threshold=0.5)
    ens_pred = ensemble.predict(split.test_texts)

    def block(pred):
        m = classification_metrics(y, pred)
        lo, hi = bootstrap_f1_ci(y, pred)
        d = m.as_dict()
        d["f1_ci95"] = [round(lo, 4), round(hi, 4)]
        return d

    return {
        "naive_bayes": block(nb_pred),
        "distilbert": block(bert_pred),
        "ensemble": block(ens_pred),
    }


if __name__ == "__main__":
    run()
