"""
Neural component of the hybrid ensemble (Section 3.3.2):
fine-tuned ``distilbert-base-uncased`` sequence classifier.

Includes:
  * WordPiece tokenisation with max_length=256 and dynamic padding,
  * class-weighted cross-entropy (w_c = N / (2 * N_c)),
  * AdamW + linear warmup/decay, early stopping on validation F1,
  * a resumable ``adversarial_finetune`` entry point for Defense A
    (Section 3.5.2) that starts from the Phase 1 checkpoint, lowers the LR
    to 5e-6, and mixes 25% adversarial samples per batch.
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

from config import CONFIG
from src.utils.logging_utils import get_logger

logger = get_logger("models.distilbert")


class DistilBertClassifier:
    def __init__(self, checkpoint: Optional[str] = None) -> None:
        self.checkpoint = checkpoint or CONFIG.bert.checkpoint
        self.tokenizer = None
        self.model = None
        self.device = None
        self._normalizer = None

    # -- normalisation hook (Defense B) -------------------------------------
    def set_normalizer(self, fn) -> None:
        self._normalizer = fn

    def _prep(self, texts: List[str]) -> List[str]:
        if self._normalizer is None:
            return list(texts)
        return [self._normalizer(t) for t in texts]

    # -----------------------------------------------------------------------
    def _lazy_init(self, from_checkpoint: Optional[str] = None) -> None:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        source = from_checkpoint or self.checkpoint
        self.tokenizer = AutoTokenizer.from_pretrained(
            from_checkpoint if from_checkpoint else self.checkpoint
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=CONFIG.bert.num_labels
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    # -----------------------------------------------------------------------
    def _make_dataset(self, texts, labels):
        import torch
        from torch.utils.data import Dataset

        tok = self.tokenizer
        max_len = CONFIG.bert.max_length
        texts = self._prep(texts)

        class _DS(Dataset):
            def __init__(self, texts, labels):
                self.texts = texts
                self.labels = labels

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, i):
                enc = tok(
                    self.texts[i],
                    truncation=True,
                    max_length=max_len,
                    padding=False,
                )
                item = {k: torch.tensor(v) for k, v in enc.items()}
                item["labels"] = torch.tensor(int(self.labels[i]))
                return item

        return _DS(list(texts), list(labels))

    @staticmethod
    def _class_weights(labels) -> "np.ndarray":
        labels = np.asarray(labels)
        n = labels.size
        weights = []
        for c in (0, 1):
            n_c = max(int((labels == c).sum()), 1)
            weights.append(n / (2.0 * n_c))   # w_c = N / (2 * N_c)
        return np.asarray(weights, dtype=np.float32)

    # -----------------------------------------------------------------------
    def _build_trainer(self, train_ds, val_ds, class_weights,
                       learning_rate, output_dir, epochs, adv_mix_ds=None):
        import torch
        from torch import nn
        from transformers import (
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
            EarlyStoppingCallback,
        )
        from sklearn.metrics import f1_score, precision_score, recall_score

        b = CONFIG.bert
        cw = torch.tensor(class_weights, device=self.device)

        class WeightedTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits
                loss = nn.CrossEntropyLoss(weight=cw)(logits, labels)
                return (loss, outputs) if return_outputs else loss

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return {
                "f1": f1_score(labels, preds),
                "precision": precision_score(labels, preds, zero_division=0),
                "recall": recall_score(labels, preds, zero_division=0),
            }

        args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            learning_rate=learning_rate,
            per_device_train_batch_size=b.per_device_batch_size,
            per_device_eval_batch_size=b.per_device_batch_size,
            gradient_accumulation_steps=b.gradient_accumulation_steps,
            weight_decay=b.weight_decay,
            adam_beta1=b.adam_beta1,
            adam_beta2=b.adam_beta2,
            adam_epsilon=b.adam_epsilon,
            warmup_ratio=b.warmup_ratio,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            seed=CONFIG.repro.seed,
            data_seed=CONFIG.repro.seed,
            logging_strategy="epoch",
            report_to=[],
            disable_tqdm=False,
        )

        collator = DataCollatorWithPadding(self.tokenizer)
        trainer = WeightedTrainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(
                early_stopping_patience=b.early_stopping_patience,
                early_stopping_threshold=b.early_stopping_min_delta,
            )],
        )
        return trainer

    # -----------------------------------------------------------------------
    def fit(self, train_texts, train_labels, val_texts, val_labels,
            output_dir: str) -> dict:
        """Phase 1 fine-tuning from the pretrained checkpoint."""
        self._lazy_init()
        train_ds = self._make_dataset(train_texts, train_labels)
        val_ds = self._make_dataset(val_texts, val_labels)
        cw = self._class_weights(train_labels) if CONFIG.bert.use_class_weights \
            else np.array([1.0, 1.0], dtype=np.float32)

        trainer = self._build_trainer(
            train_ds, val_ds, cw,
            learning_rate=CONFIG.bert.learning_rate,
            output_dir=os.path.join(output_dir, "hf_trainer"),
            epochs=CONFIG.bert.max_epochs,
        )
        logger.info("Starting DistilBERT fine-tuning (Phase 1)...")
        trainer.train()
        metrics = trainer.evaluate()
        logger.info("DistilBERT validation metrics: %s", metrics)
        self.model = trainer.model
        return metrics

    # -----------------------------------------------------------------------
    def adversarial_finetune(self, clean_texts, clean_labels,
                             adv_texts, adv_labels,
                             val_texts, val_labels,
                             phase1_checkpoint: str,
                             output_dir: str) -> dict:
        """
        Defense A (Section 3.5.2): continue training the Phase 1 model on a
        75:25 clean:adversarial mixture, at one-fourth the Phase 1 LR.
        """
        self._lazy_init(from_checkpoint=phase1_checkpoint)

        # Build a stratified 75:25 clean/adversarial mixed training corpus by
        # replicating the intended per-batch ratio at the dataset level.
        mix = CONFIG.defense.adv_mixing_ratio  # 0.25
        n_adv = len(adv_texts)
        # number of clean samples so that adv proportion == mix
        n_clean_needed = int(round(n_adv * (1 - mix) / mix))
        rng = np.random.RandomState(CONFIG.repro.seed)
        clean_idx = rng.choice(len(clean_texts),
                               size=min(n_clean_needed, len(clean_texts)),
                               replace=False)
        mixed_texts = [clean_texts[i] for i in clean_idx] + list(adv_texts)
        mixed_labels = [int(clean_labels[i]) for i in clean_idx] + list(adv_labels)

        # shuffle deterministically
        order = rng.permutation(len(mixed_texts))
        mixed_texts = [mixed_texts[i] for i in order]
        mixed_labels = [mixed_labels[i] for i in order]

        train_ds = self._make_dataset(mixed_texts, mixed_labels)
        val_ds = self._make_dataset(val_texts, val_labels)
        cw = self._class_weights(mixed_labels)

        trainer = self._build_trainer(
            train_ds, val_ds, cw,
            learning_rate=CONFIG.defense.adv_learning_rate,
            output_dir=os.path.join(output_dir, "hf_trainer_adv"),
            epochs=CONFIG.bert.max_epochs,
        )
        logger.info("Starting adversarial fine-tuning (Defense A / D1)...")
        trainer.train()
        metrics = trainer.evaluate()
        logger.info("Adversarially-trained DistilBERT val metrics: %s", metrics)
        self.model = trainer.model
        return metrics

    # -----------------------------------------------------------------------
    def predict_proba(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("DistilBertClassifier is not fitted/loaded.")
        self.model.eval()
        texts = self._prep(texts)
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                enc = self.tokenizer(
                    batch, truncation=True, max_length=CONFIG.bert.max_length,
                    padding=True, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                p = torch.softmax(logits, dim=-1).cpu().numpy()
                probs.append(p)
        return np.vstack(probs)

    def predict(self, texts, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(texts)[:, 1] > threshold).astype(int)

    # -----------------------------------------------------------------------
    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    @classmethod
    def load(cls, path: str) -> "DistilBertClassifier":
        obj = cls(checkpoint=path)
        obj._lazy_init(from_checkpoint=path)
        return obj
