# CLAUDE.md — Project Context for Continuing Development

> This file is read automatically by Claude Code as working context. It
> describes what this project is, what has been built, what is verified vs.
> untested, what remains to do, and the conventions to follow. Keep it updated
> as the code evolves.

---

## 1. What this project is

Reference implementation of the experiment for the Master's thesis
**"Evaluating the Robustness of Hybrid Email Spam Filters Against
Payload-Preserving Adversarial Text Attacks."**

A hybrid ensemble spam filter is built, attacked, and defended in a strict
three-phase pipeline driven from a single entry point (`run_experiment.py`):

```
Phase 1  Baseline Construction   →  Phase 2  Attack Framework   →  Phase 3  Defense Implementation
  NB + DistilBERT + ensemble          char / homoglyph /               D0 / D1 / D2 / D3
  clean-test metrics + gate           injection / composite            recovery, McNemar, Pareto
```

- **Statistical component:** TF-IDF + calibrated MultinomialNB.
- **Neural component:** fine-tuned `distilbert-base-uncased`.
- **Ensemble:** weighted soft vote, `P_ens = w_NB·P_NB + w_BERT·P_BERT`.
- **Attacks:** character-level perturbation, visual homoglyph substitution,
  semantic word injection (Good Word attack), and a composite of all three.
- **Defenses:** adversarial training (Defense A / D1) and character-level
  Unicode normalisation (Defense B / D2), plus their combination (D3).
- **Dataset:** Enron Spam (Klimt & Yang, 2004).

The authoritative spec is **Chapter 3 of the thesis**. When in doubt about a
number or a behaviour, the methodology text wins. Every hyperparameter already
lives in `config.py`.

---

## 2. How to run

```bash
poetry env use 3.10   # needs a Python 3.10 interpreter (pyenv install 3.10)
poetry install        # in-project .venv (poetry.toml sets virtualenvs.in-project)
# put Enron data under data/raw/ (see README §3 "Getting the data")

poetry run python run_experiment.py             # all three phases, in order
poetry run python run_experiment.py --phase 1   # a single phase (needs earlier artefacts)
poetry run python run_experiment.py --force     # ignore caches, recompute
poetry run python run_experiment.py --dump-config   # print resolved config, no ML needed
```

Dependencies are managed by Poetry (`pyproject.toml` + `poetry.lock`,
`package-mode = false`). Note: the thesis pin `textattack==0.3.4` is not
co-installable with `datasets==2.14.7` (conflicting tqdm bounds), so the
environment uses `textattack==0.3.9`, the closest compatible release — §6's
TextAttack API cautions still apply.

Phases are resumable: each writes artefacts under `artifacts/phaseN_*/` and
skips work when a cache exists (unless `--force`).

---

## 3. Repository layout

```
run_experiment.py            single entry point (CLI: --phase, --force, --dump-config)
config.py                    ALL hyperparameters (the CONFIG dataclass instance)
pyproject.toml               pinned versions, Poetry (Python 3.10); poetry.lock = resolved tree
README.md                    user-facing setup + method-to-code map
CLAUDE.md                    this file
src/
  utils/
    seeding.py               set_global_seed(42) across random/numpy/torch
    logging_utils.py         get_logger, banner
    unicode_normalize.py     normalize_unicode() + confusable table (Defense B core)
  data/
    preprocessing.py         seven-stage cleaning (§3.2.2)
    dataset.py               ingest (folders OR csv), preprocess, split, adv-sample
  models/
    naive_bayes.py           TF-IDF+NB pipeline, alpha grid, Platt calibration
    distilbert.py            fine-tune + adversarial_finetune (Defense A)
    ensemble.py              HybridEnsemble + EnsembleModelWrapper (TextAttack adapter)
  attacks/
    transformations.py       CharacterLevelSwap, HomoglyphSwap, GoodWordInjection + constraints
    injection_vocab.py       build good-word vocab from NB log-likelihood ratios
    recipes.py               assemble the 4 TextAttack recipes (shared goal + constraints)
    runner.py                iterate sample, run attack, log JSON (§3.4.7), build adv testset
  defenses/
    defenses.py              normalisation hook + augmentation-corpus generation
  evaluation/
    metrics.py               P/R/F1/FPR, evasion, recovery, macro-F1, bootstrap + Wilson CIs
    statistical.py           McNemar, Cohen's h
    latency.py               per-stage L1–L5 CPU timing + throughput
    pareto.py                Pareto frontier + 2-D projection plots
  phases/
    phase1_baseline.py       orchestrates Phase 1, writes results/phase1_report.json
    phase2_attacks.py        orchestrates Phase 2, writes results/phase2_report.json
    phase3_defenses.py       orchestrates Phase 3, writes results/phase3_report.json + pareto.png
```

---

## 4. Verified vs. untested (READ BEFORE CHANGING THINGS)

The environment where this was written had **no GPU stack** (torch,
transformers, textattack were not installed), so coverage splits into two tiers.

### Verified — functionally tested and passing
- `config.py` — loads, values match the thesis.
- `src/utils/seeding.py` — runs.
- `src/utils/unicode_normalize.py` — homoglyph → Latin, zero-width removal,
  accent NFKD folding, non-Latin → space all confirmed.
- `src/data/preprocessing.py` — all 7 stages exercised (header split, HTML +
  `<script>` skip + entity decode, whitespace, length filter, SHA-256 + MinHash
  dedup).
- `src/data/dataset.py` — CSV ingest → preprocess → stratified 70/10/20 split
  → parquet round-trip, end to end on a synthetic corpus.
- `src/models/naive_bayes.py` — real sklearn fit, alpha grid search, Platt
  calibration, save/load.
- `src/attacks/injection_vocab.py` — `_unwrap` reaches through
  `CalibratedClassifierCV → Pipeline`; good-word extraction excludes spam terms.
- `src/evaluation/metrics.py`, `statistical.py`, `pareto.py` — unit-checked.
- `run_experiment.py --dump-config`.

### Untested — syntax-valid (compileall passes) but NOT executed
Everything that needs torch / transformers / textattack:
- `src/models/distilbert.py` (fit, adversarial_finetune, predict_proba, save/load)
- `src/models/ensemble.py` (predict paths are trivial; the TextAttack wrapper is not exercised)
- `src/attacks/transformations.py`, `recipes.py`, `runner.py`
- `src/defenses/defenses.py` (augmentation generation calls the attack stack)
- `src/phases/phase2_attacks.py`, `src/phases/phase3_defenses.py` end to end

**Implication:** the first real task in Claude Code is to install the full
stack and shake out the untested paths (see §5, item 1).

---

## 5. Pending work / TODO (roughly in priority order)

1. **Full-stack smoke run.** `poetry install`, drop a small Enron
   subset in `data/raw/`, and run all three phases. Fix whatever surfaces.
   Highest-risk area is the **TextAttack 0.3.4 API surface** (see §6).

2. **Add a `--smoke` / tiny-run mode.** A flag that caps the corpus to a few
   hundred messages, DistilBERT epochs to 1, and the adversarial sample to
   ~20, so the whole pipeline can be wired-tested in minutes before a full run.
   Wire it through `config.py` (e.g. a `SmokeConfig` or overrides) rather than
   hard-coding.

3. **DistilBERT training-curve figure (FIGURE 3.2).** `distilbert.py` logs
   per-epoch train/val loss + F1 via the HF callback, but nothing plots them
   yet. Add a small plotter (matplotlib) that reads the trainer log history and
   writes `results/phase1_training_curves.png`. Section 3.3.2 references it.

4. **Results-to-table exporter.** The three `results/phase*_report.json` files
   hold everything, but the thesis wants **Tables 3.1–3.4** shaped exactly.
   Add `src/evaluation/tables.py` that renders those JSONs into Markdown/CSV
   tables matching the templates (component × metric, and the 4×5 D0–D3 ×
   attack matrix). This is pure formatting, no re-computation.

5. **Test suite.** Convert the ad-hoc checks in the build log into `pytest`
   tests under `tests/`. Prioritise: preprocessing stages, split proportions,
   metric formulas, McNemar counts, Pareto dominance, unicode normalisation.

6. **Quality-verification hook (§3.4.7).** The human-in-the-loop transparency /
   payload checks are described but not implemented (they are manual by
   nature). Consider at least a stub that samples 50/attack and writes them to
   `results/qa_sample_*.json` for manual rating.

7. **Confusables ingestion.** `unicode_normalize.build_confusable_map()` reads
   `data/raw/confusables.txt` if present, else a curated fallback. Confirm the
   official UTS #39 format parser against a real file when available.

---

## 6. Known gotchas / risk areas

- **TextAttack 0.3.4 API.** The custom transformations subclass
  `textattack.transformations.Transformation` and constraints subclass
  `textattack.constraints.Constraint`. Watch for:
  - `AttackedText.insert_text_after_word_index(...)` — used by
    `GoodWordInjection`; confirm the method name/signature in 0.3.4.
  - `CompositeTransformation` behaviour with heterogeneous operators (used in
    the composite recipe).
  - `UntargetedClassification(model_wrapper, target_max_score=...)` — verify the
    goal is satisfied when spam prob drops below 0.5.
  - Constraint `_check_constraint(transformed, reference)` signature and the
    `compare_against_original` flag.
  If any of these differ, adjust in `src/attacks/` — the rest of the pipeline
  does not care how the perturbation was produced.

- **`MaxCharacterModification`** uses a cheap position-wise diff as an
  edit-count proxy, not true Levenshtein. Fine for a density cap; if exactness
  matters, swap in `python-Levenshtein` (`poetry add python-Levenshtein`).

- **Latency L2/L3 split.** sklearn runs vectorise+predict together, so the
  timer attributes the TF-IDF transform to L2 and the probability step to L3 via
  a light re-transform. It is a faithful *approximation* of the per-stage split,
  not a zero-overhead instrumentation.

- **Semantic-similarity model.** `runner._use_similarity` logs MiniLM cosine for
  the `semantic_similarity` field; the *constraint* during search uses
  TextAttack's `UniversalSentenceEncoder` (USE, θ=0.84) per the thesis. These
  are intentionally two different encoders serving two different roles (logging
  vs. enforcement). Keep them distinct.

- **Corpus counts are data-dependent.** The thesis quotes 30,617 cleaned
  messages, 70/10/20 = 21,432 / 3,062 / 6,123, etc. Those come from a specific
  Enron download. The code reports whatever the actual raw data yields; do not
  hard-code the thesis numbers.

---

## 7. Conventions (please keep these)

- **One source of truth:** every hyperparameter/threshold/path is in
  `config.py`. Never hard-code a magic number in a module — read it from
  `CONFIG`. If you add a knob, add it to the relevant dataclass there.
- **Reproducibility:** call `set_global_seed(CONFIG.repro.seed)` at the top of
  any new entry path; thread the seed into any new RNG.
- **Resumability:** any expensive new step should cache its artefact under the
  appropriate `artifacts/phaseN_*/` dir and skip when present unless `--force`.
- **Same model attacked as trained:** Phase 2 attacks the exact Phase 1
  ensemble via `EnsembleModelWrapper` — no surrogate. Preserve that.
- **Shared confusables:** Defense B normalisation and the homoglyph attack both
  derive from `build_confusable_map()`. Keep it a single canonical source.
- **Logging:** use `get_logger(name, logfile)`; avoid bare `print`.
- **Style:** type hints, module docstrings citing the relevant thesis section,
  small focused functions.

---

## 8. Method-to-code map (quick reference)

| Methodology section | File(s) |
|---|---|
| 3.1.4 Reproducibility / single entry point | `run_experiment.py`, `src/utils/seeding.py` |
| 3.2.2 Seven-stage preprocessing | `src/data/preprocessing.py` |
| 3.2.4–3.2.5 Split + adversarial sample | `src/data/dataset.py` |
| 3.3.1 TF-IDF + calibrated NB | `src/models/naive_bayes.py` |
| 3.3.2 DistilBERT fine-tuning | `src/models/distilbert.py` |
| 3.3.3 Soft-vote ensemble + threshold | `src/models/ensemble.py` |
| 3.4.2 Goal + payload constraints | `src/attacks/recipes.py` |
| 3.4.3–3.4.6 Attacks | `src/attacks/transformations.py`, `recipes.py` |
| 3.4.5 Injection vocabulary | `src/attacks/injection_vocab.py` |
| 3.4.7 Attack logging | `src/attacks/runner.py` |
| 3.5.2 Adversarial training (Defense A) | `src/models/distilbert.py`, `src/defenses/defenses.py` |
| 3.5.3 Unicode normalisation (Defense B) | `src/utils/unicode_normalize.py`, `src/defenses/defenses.py` |
| 3.6.1–3.6.2 Metrics + CIs | `src/evaluation/metrics.py` |
| 3.1.5 McNemar + Cohen's h | `src/evaluation/statistical.py` |
| 3.6.3 Per-stage latency | `src/evaluation/latency.py` |
| 3.6.4 Pareto surface | `src/evaluation/pareto.py` |

---

## 9. First session in Claude Code — suggested opening move

1. `poetry install` and confirm the imports resolve.
2. Add a tiny Enron subset (or a synthetic CSV) under `data/raw/`.
3. Implement the `--smoke` mode (TODO #2) so a full 3-phase pass is quick.
4. Run `python run_experiment.py --smoke` and fix the first real failures —
   they will almost certainly be in `src/attacks/` against the live TextAttack
   API (§6). Everything upstream of the attack stack is already exercised.
5. Once a smoke run is green, move to the figure/table exporters (TODOs #3–#4).
