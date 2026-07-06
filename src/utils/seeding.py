"""
Global determinism controls (Section 3.1.4).

All stochastic processes -- dataset shuffling, train/val/test splitting,
classifier-head initialisation, adversarial-search initialisation, and training
dropout -- are seeded from a single fixed value so the whole pipeline is
reproducible end to end.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed every RNG the experiment can touch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Deterministic cuDNN. Slightly slower but reproducible, which is the
        # priority for an adversarial-robustness study.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        # torch not installed yet (e.g. during a dry docs build) -- fine.
        pass


def seed_worker(worker_id: int) -> None:
    """DataLoader worker seeding hook for fully deterministic batching."""
    worker_seed = (int(os.environ.get("PYTHONHASHSEED", "42")) + worker_id) % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
