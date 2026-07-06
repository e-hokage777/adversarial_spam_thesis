"""
Inference-latency benchmarking with per-stage disaggregation
(Sections 3.1.3 and 3.6.3).

Latency is measured CPU-only over 1,000 messages with a 100-message warm-up,
and total per-message time is decomposed into the five pipeline stages:

  L1  Preprocessing (normalisation) -- non-zero only for D2/D3
  L2  TF-IDF vectorisation
  L3  Naive Bayes inference (+ Platt calibration)
  L4  DistilBERT tokenisation + forward pass
  L5  Ensemble aggregation

Throughput_max = 1000 / mean_total_latency_ms (single-threaded upper bound).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np

from config import CONFIG


@dataclass
class LatencyBreakdown:
    l1_preprocess_ms: float
    l2_tfidf_ms: float
    l3_nb_ms: float
    l4_bert_ms: float
    l5_ensemble_ms: float
    total_ms: float
    total_std_ms: float
    throughput_msg_per_s: float

    def as_dict(self, dp: int = 4) -> Dict:
        d = asdict(self)
        return {k: round(v, dp) for k, v in d.items()}


def _time_call(fn, *args) -> float:
    start = time.perf_counter()
    fn(*args)
    return (time.perf_counter() - start) * 1000.0  # ms


def measure_latency(
    ensemble,
    texts: List[str],
    normalizer=None,
    num_queries: Optional[int] = None,
    warmup: Optional[int] = None,
) -> LatencyBreakdown:
    """
    Time each pipeline stage independently on CPU. ``normalizer`` is supplied
    (non-None) only for the normalisation-bearing configurations D2/D3, giving
    a real L1 cost; for D0/D1 the L1 stage is zero by construction.
    """
    num_queries = num_queries or CONFIG.evaluation.latency_num_queries
    warmup = warmup or CONFIG.evaluation.latency_warmup

    rng = np.random.RandomState(CONFIG.repro.seed)
    idx = rng.randint(0, len(texts), size=num_queries + warmup)
    sample = [texts[i] for i in idx]

    nb = ensemble.nb
    bert = ensemble.bert

    l1, l2, l3, l4, l5, tot = [], [], [], [], [], []

    for k, msg in enumerate(sample):
        record = k >= warmup  # skip warm-up queries in the reported mean

        t_start = time.perf_counter()

        # -- L1 preprocessing / normalisation --
        if normalizer is not None:
            s1 = time.perf_counter()
            msg_proc = normalizer(msg)
            l1_ms = (time.perf_counter() - s1) * 1000.0
        else:
            msg_proc = msg
            l1_ms = 0.0

        # -- L2 TF-IDF vectorisation (+ L3 NB inference) --
        # We time the NB pipeline in two conceptual slices; the calibrated
        # sklearn pipeline runs vectorise+predict together, so we attribute the
        # transform to L2 and the probability step to L3 via a light split.
        s2 = time.perf_counter()
        _ = _nb_vectorize(nb, msg_proc)
        l2_ms = (time.perf_counter() - s2) * 1000.0

        s3 = time.perf_counter()
        p_nb = nb.predict_proba([msg_proc])[:, 1]
        l3_ms = (time.perf_counter() - s3) * 1000.0

        # -- L4 DistilBERT tokenisation + forward pass --
        s4 = time.perf_counter()
        p_bert = bert.predict_proba([msg_proc])[:, 1]
        l4_ms = (time.perf_counter() - s4) * 1000.0

        # -- L5 ensemble aggregation + threshold --
        s5 = time.perf_counter()
        _ = ensemble.w_nb * p_nb + ensemble.w_bert * p_bert
        l5_ms = (time.perf_counter() - s5) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0

        if record:
            l1.append(l1_ms); l2.append(l2_ms); l3.append(l3_ms)
            l4.append(l4_ms); l5.append(l5_ms); tot.append(total_ms)

    mean_total = float(np.mean(tot))
    return LatencyBreakdown(
        l1_preprocess_ms=float(np.mean(l1)),
        l2_tfidf_ms=float(np.mean(l2)),
        l3_nb_ms=float(np.mean(l3)),
        l4_bert_ms=float(np.mean(l4)),
        l5_ensemble_ms=float(np.mean(l5)),
        total_ms=mean_total,
        total_std_ms=float(np.std(tot)),
        throughput_msg_per_s=(1000.0 / mean_total if mean_total > 0 else float("inf")),
    )


def _nb_vectorize(nb_model, text: str):
    """Best-effort isolation of the TF-IDF transform for L2 timing."""
    try:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import Pipeline
        est = nb_model.pipeline
        if isinstance(est, CalibratedClassifierCV):
            est = est.calibrated_classifiers_[0].estimator
        if isinstance(est, Pipeline):
            return est.named_steps["tfidf"].transform([text])
    except Exception:
        pass
    return None
