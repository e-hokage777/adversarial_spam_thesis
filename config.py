"""
Central configuration for the entire experiment.

Every hyperparameter, path, and threshold quoted in Chapter 3 of the thesis
lives here so that the three phases share a single, auditable source of truth
(Section 3.1.4 - Reproducibility Controls). Nothing downstream should hard-code
a magic number; it should read it from the ``CONFIG`` object below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any
import json

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Paths:
    project_root: str = PROJECT_ROOT
    raw_data_dir: str = os.path.join(PROJECT_ROOT, "data", "raw")
    processed_dir: str = os.path.join(PROJECT_ROOT, "data", "processed")
    artifacts_dir: str = os.path.join(PROJECT_ROOT, "artifacts")
    results_dir: str = os.path.join(PROJECT_ROOT, "results")

    # Per-phase artefact sub-directories (Section 3.1.4: artefacts persisted
    # so an interrupted run can resume).
    phase1_dir: str = os.path.join(PROJECT_ROOT, "artifacts", "phase1_baseline")
    phase2_dir: str = os.path.join(PROJECT_ROOT, "artifacts", "phase2_attacks")
    phase3_dir: str = os.path.join(PROJECT_ROOT, "artifacts", "phase3_defenses")

    def ensure(self) -> None:
        for d in (
            self.processed_dir,
            self.artifacts_dir,
            self.results_dir,
            self.phase1_dir,
            self.phase2_dir,
            self.phase3_dir,
        ):
            os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------------------
# Reproducibility (Section 3.1.4)
# ---------------------------------------------------------------------------
@dataclass
class Reproducibility:
    seed: int = 42  # conventional fixed global seed, Section 3.1.4


# ---------------------------------------------------------------------------
# Data preprocessing (Section 3.2)
# ---------------------------------------------------------------------------
@dataclass
class DataConfig:
    # Stage 1 - Encoding normalization
    chardet_confidence_threshold: float = 0.85

    # Stage 5 - Length filtering (characters, post HTML stripping)
    min_chars: int = 20
    max_chars: int = 10_000

    # Stage 6 - Deduplication
    near_dup_jaccard_threshold: float = 0.95
    minhash_num_perm: int = 128
    shingle_size: int = 3  # character trigrams

    # Partitioning (Section 3.2.4) - stratified 70 / 10 / 20
    train_frac: float = 0.70
    val_frac: float = 0.10
    test_frac: float = 0.20

    # Adversarial evaluation sample (Section 3.2.5)
    adv_sample_size: int = 500


# ---------------------------------------------------------------------------
# Phase 1 - Baseline (Section 3.3)
# ---------------------------------------------------------------------------
@dataclass
class TfidfConfig:
    analyzer: str = "word"
    ngram_range: tuple = (1, 2)
    max_features: int = 50_000
    min_df: int = 2
    max_df: float = 0.95
    sublinear_tf: bool = True
    strip_accents: str = "unicode"
    lowercase: bool = True


@dataclass
class NaiveBayesConfig:
    # Chosen alpha and the grid it was selected from (Section 3.3.1).
    alpha: float = 0.1
    alpha_grid: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.1, 0.5, 1.0])
    # Platt scaling calibration
    calibration_method: str = "sigmoid"
    calibration_cv: int = 5


@dataclass
class DistilBertConfig:
    checkpoint: str = "distilbert-base-uncased"
    max_length: int = 256
    num_labels: int = 2
    classifier_head_init_std: float = 0.02

    # Training configuration (Section 3.3.2)
    max_epochs: int = 5
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    warmup_ratio: float = 0.10
    per_device_batch_size: int = 32
    gradient_accumulation_steps: int = 2  # effective batch size 64

    # Early stopping
    early_stopping_patience: int = 2
    early_stopping_min_delta: float = 0.001

    use_class_weights: bool = True  # w_c = N / (2 * N_c)


@dataclass
class EnsembleConfig:
    # Soft-vote weights (Section 3.3.3)
    w_bert_grid: List[float] = field(default_factory=lambda: [0.3, 0.4, 0.5, 0.6, 0.7])
    default_w_bert: float = 0.5
    default_w_nb: float = 0.5
    base_threshold: float = 0.5
    # FPR operating constraint (Section 3.3.3 / 3.3.5)
    max_fpr: float = 0.01


@dataclass
class BaselineValidationConfig:
    # Gate to proceed from Phase 1 to Phase 2 (Section 3.3.5)
    min_f1: float = 0.95
    max_fpr: float = 0.02


# ---------------------------------------------------------------------------
# Phase 2 - Attacks (Section 3.4)
# ---------------------------------------------------------------------------
@dataclass
class AttackConfig:
    query_budget: int = 500                 # Section 3.4.1
    goal_threshold: float = 0.5             # UntargetedClassification, Section 3.4.2

    # Payload-preserving constraint layer (Section 3.4.2)
    use_semantic_threshold: float = 0.84    # theta_sem
    max_words_perturbed_pct: float = 0.20   # MaxWordsPerturbed max_percent

    # Character-level attack (Section 3.4.3)
    char_max_modification_pct: float = 0.10  # floor(0.1 * L_char)

    # Homoglyph attack (Section 3.4.4)
    homoglyph_density_pct: float = 0.10
    homoglyph_max_multi_sub: int = 3

    # Word injection attack (Section 3.4.5)
    injection_llr_threshold: float = 2.0    # log-likelihood ratio cutoff
    injection_vocab_size: int = 500
    injection_top_k: int = 50
    injection_max_words: int = 50
    beam_size: int = 8

    # Composite attack (Section 3.4.6)
    composite_char_budget_pct: float = 0.15
    composite_max_injected: int = 30

    attack_types: List[str] = field(
        default_factory=lambda: ["char_level", "homoglyph", "word_injection", "composite"]
    )

    # Quality verification (Section 3.4.7)
    qa_sample_per_attack: int = 50


# ---------------------------------------------------------------------------
# Phase 3 - Defenses (Section 3.5)
# ---------------------------------------------------------------------------
@dataclass
class DefenseConfig:
    # Adversarial training (Section 3.5.2)
    aug_pool_ham: int = 6_000
    aug_query_budget: int = 150
    aug_per_attack: int = 2_000            # -> 6,000 total augmentation samples
    adv_learning_rate: float = 5e-6        # one-fourth of Phase 1 lr
    adv_mixing_ratio: float = 0.25         # 25% adversarial per batch

    configurations: List[str] = field(
        default_factory=lambda: ["D0", "D1", "D2", "D3"]
    )


# ---------------------------------------------------------------------------
# Evaluation (Section 3.6)
# ---------------------------------------------------------------------------
@dataclass
class EvaluationConfig:
    significance_alpha: float = 0.05        # McNemar (Section 3.1.5)
    bootstrap_samples: int = 10_000         # bootstrap CIs (Section 3.6.2)
    decimal_places: int = 4

    # Latency protocol (Section 3.1.3 / 3.6.3)
    latency_num_queries: int = 1_000
    latency_warmup: int = 100
    latency_device: str = "cpu"            # CPU-only inference timing


# ---------------------------------------------------------------------------
# Master config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    repro: Reproducibility = field(default_factory=Reproducibility)
    data: DataConfig = field(default_factory=DataConfig)
    tfidf: TfidfConfig = field(default_factory=TfidfConfig)
    nb: NaiveBayesConfig = field(default_factory=NaiveBayesConfig)
    bert: DistilBertConfig = field(default_factory=DistilBertConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    baseline_gate: BaselineValidationConfig = field(default_factory=BaselineValidationConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    defense: DefenseConfig = field(default_factory=DefenseConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, default=str)


# Single importable instance used across the whole codebase.
CONFIG = Config()
