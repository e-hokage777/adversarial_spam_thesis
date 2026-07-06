# Evaluating the Robustness of Hybrid Email Spam Filters Against Payload-Preserving Adversarial Text Attacks

Reference implementation of the three-phase experimental pipeline described in
Chapter 3 of the thesis. A hybrid ensemble (TF-IDF + Multinomial Naive Bayes
soft-voted with a fine-tuned DistilBERT) is built, attacked with three
payload-preserving adversarial strategies, and then defended with adversarial
training and character-level Unicode normalisation. The whole study runs from a
single entry point.

---

## 1. Pipeline at a glance

```
Phase 1  Baseline Construction   ->  Phase 2  Attack Framework  ->  Phase 3  Defense Implementation
  NB + DistilBERT + ensemble          char / homoglyph /               D0 / D1 / D2 / D3
  clean-test metrics + gate           injection / composite            recovery, McNemar, Pareto
```

Everything is driven by `run_experiment.py`, and every phase writes resumable
artefacts, so an interrupted run continues from where it stopped.

---

## 2. Installation

Python 3.10 is assumed (matching Section 3.1.2). Dependencies are managed
with [Poetry](https://python-poetry.org/) (`pyproject.toml` + `poetry.lock`);
the virtualenv is created in-project at `.venv/`.

```bash
# needs Poetry >= 2.0 and a Python 3.10 interpreter
# (e.g. pyenv install 3.10 — the repo's .python-version selects it)
poetry env use 3.10
poetry install
```

Run commands either via `poetry run python ...` or after
`source .venv/bin/activate`.

> **Version note.** Section 3.1.2 pins `textattack 0.3.4`, but that release
> requires `tqdm<4.50` while `datasets 2.14.7` requires `tqdm>=4.62.1`, so the
> quoted set is not co-installable. The environment uses `textattack 0.3.9`,
> the closest release compatible with the remaining pins.

A CUDA GPU is used automatically for DistilBERT training if available; latency
benchmarks are always measured on CPU by design (Section 3.1.3).

---

## 3. Getting the data

The experiment uses the **Enron Spam Dataset** (Klimt & Yang, 2004). Place the
raw data under `data/raw/` using **either** layout:

**Option A - the Enron1..Enron6 folders** (Metsis et al. layout):

```
data/raw/
  enron1/spam/*.txt   enron1/ham/*.txt
  enron2/spam/*.txt   enron2/ham/*.txt
  ...
  enron6/spam/*.txt   enron6/ham/*.txt
```

**Option B - a single CSV**:

```
data/raw/enron_spam.csv     # columns: text,label   (label in {spam,ham} or {1,0})
```

Optionally, drop the Unicode Consortium `confusables.txt` (UTS #39) at
`data/raw/confusables.txt` to use the official homoglyph/normalisation table.
If it is absent, a curated Cyrillic/Greek fallback table is used so the
pipeline still runs offline.

The seven-stage preprocessing pipeline (encoding normalisation, header
stripping, HTML removal, whitespace normalisation, length filtering,
deduplication, label validation) is applied automatically on first run and the
resulting 70/10/20 split is cached under `data/processed/split/`.

---

## 4. Running the experiment

```bash
# Full study, all three phases in order
poetry run python run_experiment.py

# One phase at a time (phase N needs phase N-1 artefacts)
poetry run python run_experiment.py --phase 1
poetry run python run_experiment.py --phase 2
poetry run python run_experiment.py --phase 3

# Recompute everything, ignoring caches
poetry run python run_experiment.py --force

# Inspect the resolved configuration only
poetry run python run_experiment.py --dump-config
```

---

## 5. Outputs

```
artifacts/
  phase1_baseline/   nb_pipeline.pkl, distilbert/, ensemble_config.json,
                     adversarial_sample.json
  phase2_attacks/    attack_log_{char_level,homoglyph,word_injection,composite}.json
  phase3_defenses/   distilbert_adv/, augmentation_corpus.json
results/
  phase1_report.json   component + ensemble clean metrics, latency, gate result
  phase2_report.json   evasion rates (+Wilson CI) and adversarial F1 per attack
  phase3_report.json   recovery rate, residual evasion, clean/latency deltas,
                       McNemar vs D0, macro robustness, Pareto frontier
  pareto_surface.png   Accuracy-Robustness-Efficiency 2-D projections
  *.log                per-phase run logs
```

The JSON reports populate the result tables in Chapter 4 directly
(Tables 3.1-3.4 templates), and `pareto_surface.png` is the figure referenced
in Section 3.6.4.

---

## 6. Configuration

Every hyperparameter, threshold, and path from the methodology lives in a
single dataclass in `config.py` (the `CONFIG` instance). Nothing downstream
hard-codes a magic number; change a value there and it propagates through all
three phases. The fixed global seed (42) is applied to Python, NumPy, and
PyTorch RNGs for end-to-end reproducibility (Section 3.1.4).

---

## 7. Code layout

```
adversarial_spam_thesis/
  run_experiment.py            single entry point
  config.py                    central configuration (all hyperparameters)
  pyproject.toml               dependencies (Poetry) + poetry.lock
  src/
    utils/     seeding.py, logging_utils.py, unicode_normalize.py
    data/      preprocessing.py (7 stages), dataset.py (load/split/adv-sample)
    models/    naive_bayes.py, distilbert.py, ensemble.py
    attacks/   transformations.py, injection_vocab.py, recipes.py, runner.py
    defenses/  defenses.py (normalisation hook + augmentation generation)
    evaluation/ metrics.py, statistical.py, latency.py, pareto.py
    phases/    phase1_baseline.py, phase2_attacks.py, phase3_defenses.py
```

---

## 8. Method-to-code map

| Methodology section | Where it lives |
|---|---|
| 3.2.2 Seven-stage preprocessing | `src/data/preprocessing.py` |
| 3.2.4-3.2.5 Split + adversarial sample | `src/data/dataset.py` |
| 3.3.1 TF-IDF + calibrated NB | `src/models/naive_bayes.py` |
| 3.3.2 DistilBERT fine-tuning | `src/models/distilbert.py` |
| 3.3.3 Soft-vote ensemble + threshold | `src/models/ensemble.py` |
| 3.4.3-3.4.6 Attacks + constraints | `src/attacks/` |
| 3.5.2 Adversarial training (Defense A) | `src/models/distilbert.py`, `src/defenses/defenses.py` |
| 3.5.3 Unicode normalisation (Defense B) | `src/utils/unicode_normalize.py` |
| 3.6.1-3.6.2 Metrics + CIs | `src/evaluation/metrics.py` |
| 3.1.5 McNemar + Cohen's h | `src/evaluation/statistical.py` |
| 3.6.3 Per-stage latency | `src/evaluation/latency.py` |
| 3.6.4 Pareto surface | `src/evaluation/pareto.py` |
