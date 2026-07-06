"""
Phase 3 - Defense Implementation and final synthesis (Sections 3.5 - 3.6).

Builds the four configurations:
  D0  undefended baseline
  D1  adversarial training (DistilBERT retrained on augmentation corpus)
  D2  character-level Unicode normalisation (preprocessing hook)
  D3  combined (normalisation + adversarial training)

Each configuration is evaluated on the three isolated adversarial test sets,
the composite set, and the clean test set. For every (config, attack) cell we
record post-defense F1, recovery rate, residual evasion rate, clean-accuracy
delta, latency delta, and McNemar significance vs. D0. Finally the
Accuracy-Robustness-Efficiency Pareto surface is computed and plotted.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from config import CONFIG
from src.data import dataset as ds
from src.models.naive_bayes import NaiveBayesPipeline
from src.models.distilbert import DistilBertClassifier
from src.models.ensemble import HybridEnsemble, EnsembleModelWrapper
from src.attacks.injection_vocab import build_injection_vocabulary
from src.attacks import runner as attack_runner
from src.defenses.defenses import (
    apply_normalization_defense, remove_normalization_defense,
    generate_augmentation_corpus,
)
from src.evaluation.metrics import (
    classification_metrics, recovery_rate, macro_f1,
)
from src.evaluation.statistical import mcnemar_test, cohens_h, effect_label
from src.evaluation.latency import measure_latency
from src.evaluation.pareto import pareto_frontier, plot_pareto_projections
from src.utils.logging_utils import get_logger, banner
from src.utils.seeding import set_global_seed
from src.utils.unicode_normalize import normalize_unicode
from src.phases import phase1_baseline as p1

logger = get_logger("phase3", os.path.join(CONFIG.paths.results_dir, "phase3.log"))

REPORT_PATH = os.path.join(CONFIG.paths.results_dir, "phase3_report.json")
PARETO_PATH = os.path.join(CONFIG.paths.results_dir, "pareto_surface.png")
ADV_BERT_PATH = os.path.join(CONFIG.paths.phase3_dir, "distilbert_adv")

ISOLATED = ["char_level", "homoglyph", "word_injection"]
ALL_ATTACKS = ISOLATED + ["composite"]


# ---------------------------------------------------------------------------
def _load_context():
    nb = NaiveBayesPipeline.load(p1.NB_PATH)
    bert = DistilBertClassifier.load(p1.BERT_PATH)
    ensemble = HybridEnsemble(nb, bert)
    ensemble.load_config(p1.ENS_CFG_PATH)
    split = ds.load_split(p1.SPLIT_DIR)
    # Adversarial test sets from Phase 2 logs.
    adv_sets = {}
    for atk in ALL_ATTACKS:
        records = attack_runner.load_attack_log(atk, CONFIG.paths.phase2_dir)
        adv_sets[atk] = attack_runner.build_adversarial_testset(records)
    return nb, bert, ensemble, split, adv_sets


def _train_adversarial_bert(nb, ensemble, split, force=False) -> DistilBertClassifier:
    """Defense A: produce the adversarially fine-tuned DistilBERT (D1)."""
    if os.path.isdir(ADV_BERT_PATH) and os.listdir(ADV_BERT_PATH) and not force:
        logger.info("Loading cached adversarially-trained DistilBERT.")
        return DistilBertClassifier.load(ADV_BERT_PATH)

    model_wrapper = EnsembleModelWrapper(ensemble)
    injection_vocab = build_injection_vocabulary(nb.pipeline)
    corpus = generate_augmentation_corpus(
        ensemble, model_wrapper, injection_vocab,
        split.train_texts, split.train_labels, CONFIG.paths.phase3_dir,
    )
    adv_bert = DistilBertClassifier()
    adv_bert.adversarial_finetune(
        clean_texts=split.train_texts, clean_labels=split.train_labels,
        adv_texts=corpus["texts"], adv_labels=corpus["labels"],
        val_texts=split.val_texts, val_labels=split.val_labels,
        phase1_checkpoint=p1.BERT_PATH, output_dir=CONFIG.paths.phase3_dir,
    )
    adv_bert.save(ADV_BERT_PATH)
    return adv_bert


# ---------------------------------------------------------------------------
def _build_configuration(name, nb, bert, adv_bert, ens_cfg_path) -> HybridEnsemble:
    """Assemble a defended ensemble for D0/D1/D2/D3."""
    use_adv = name in ("D1", "D3")
    use_norm = name in ("D2", "D3")

    active_bert = adv_bert if use_adv else bert
    ensemble = HybridEnsemble(nb, active_bert)
    ensemble.load_config(ens_cfg_path)

    if use_norm:
        apply_normalization_defense(nb, active_bert)
    else:
        remove_normalization_defense(nb, active_bert)
    return ensemble


# ---------------------------------------------------------------------------
def run(force: bool = False) -> Dict:
    banner(logger, "PHASE 3 - DEFENSE IMPLEMENTATION")
    set_global_seed(CONFIG.repro.seed)
    CONFIG.paths.ensure()

    nb, bert, ensemble0, split, adv_sets = _load_context()

    # Baseline clean + attacked F1 from D0 (needed for recovery-rate denom).
    remove_normalization_defense(nb, bert)
    clean_f1_baseline = classification_metrics(
        split.test_labels, ensemble0.predict(split.test_texts)
    ).f1

    # Defense A model (D1/D3 share it).
    adv_bert = _train_adversarial_bert(nb, ensemble0, split, force=force)

    report: Dict[str, Dict] = {"clean_f1_baseline": round(clean_f1_baseline, 4),
                               "configurations": {}}
    pareto_points: Dict[str, Dict[str, float]] = {}

    # Pre-compute D0 attacked F1 per attack (recovery-rate reference).
    d0_attacked_f1 = {}
    for atk in ALL_ATTACKS:
        s = adv_sets[atk]
        d0_attacked_f1[atk] = classification_metrics(
            np.asarray(s["labels"]), ensemble0.predict(s["texts"])
        ).f1

    for name in CONFIG.defense.configurations:
        banner(logger, f"Configuration {name}")
        ens = _build_configuration(name, nb, bert, adv_bert, p1.ENS_CFG_PATH)

        cfg_report = {"attacks": {}}

        # --- clean-test evaluation + clean-accuracy delta ---
        clean_pred = ens.predict(split.test_texts)
        clean_m = classification_metrics(split.test_labels, clean_pred)
        cfg_report["clean"] = clean_m.as_dict()
        cfg_report["clean_accuracy_delta"] = round(clean_m.f1 - clean_f1_baseline, 4)

        # --- per-attack evaluation ---
        f1_iso = {}
        for atk in ALL_ATTACKS:
            s = adv_sets[atk]
            labels = np.asarray(s["labels"])
            pred = ens.predict(s["texts"])
            m = classification_metrics(labels, pred)

            rr = recovery_rate(m.f1, d0_attacked_f1[atk], clean_f1_baseline)
            residual_evasion = float((pred == 0).mean())  # spam judged ham

            # McNemar vs D0 on the same adversarial set.
            d0_pred = ensemble0.predict(s["texts"])
            mc = mcnemar_test(labels, d0_pred, pred)
            h = cohens_h(
                classification_metrics(labels, d0_pred).f1, m.f1
            )

            cfg_report["attacks"][atk] = {
                **m.as_dict(),
                "recovery_rate_pct": (round(rr, 2) if rr == rr else None),
                "residual_evasion_rate": round(residual_evasion, 4),
                "mcnemar_p": round(mc.p_value, 6),
                "significant_vs_D0": bool(mc.significant),
                "cohens_h": round(h, 4),
                "effect_size": effect_label(h),
            }
            if atk in ISOLATED:
                f1_iso[atk] = m.f1

        # --- latency for this configuration ---
        normalizer = normalize_unicode if name in ("D2", "D3") else None
        lat = measure_latency(ens, split.test_texts, normalizer=normalizer)
        cfg_report["latency"] = lat.as_dict()
        cfg_report["latency_delta_ms"] = None  # filled after D0 known

        # --- macro robustness ---
        robustness = macro_f1(f1_iso["char_level"],
                              f1_iso["homoglyph"],
                              f1_iso["word_injection"])
        cfg_report["macro_robustness_f1"] = round(robustness, 4)

        report["configurations"][name] = cfg_report
        pareto_points[name] = {
            "clean": clean_m.f1,
            "robustness": robustness,
            "efficiency": lat.throughput_msg_per_s,
        }
        # tidy up normalisation hook between configs
        remove_normalization_defense(nb, adv_bert)
        remove_normalization_defense(nb, bert)

    # --- latency deltas relative to D0 ---
    d0_total = report["configurations"]["D0"]["latency"]["total_ms"]
    for name, cfg in report["configurations"].items():
        cfg["latency_delta_ms"] = round(cfg["latency"]["total_ms"] - d0_total, 4)

    # --- Pareto surface ---
    frontier = pareto_frontier(pareto_points)
    report["pareto"] = {
        "points": {k: {kk: round(vv, 4) for kk, vv in v.items()}
                   for k, v in pareto_points.items()},
        "frontier": frontier,
    }
    plot_pareto_projections(pareto_points, frontier, PARETO_PATH)
    logger.info("Pareto frontier: %s -> %s", frontier, PARETO_PATH)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Phase 3 report -> %s", REPORT_PATH)
    return report


if __name__ == "__main__":
    run()
