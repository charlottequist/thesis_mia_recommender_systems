"""Reproducible randomness: one function to seed everything, one to derive seeds per component.

torch is imported inside set_seed only, so data preparation and the data/attack tests
also work on a machine where PyTorch cannot be loaded.
"""
import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # warn_only: some sparse operations have no deterministic version; warn instead of crashing
        torch.use_deterministic_algorithms(True, warn_only=True)


def derive_seed(base_seed: int, component: str, cfg: dict) -> int:
    """Seed for one component of the pipeline, e.g. derive_seed(0, 'target_model', cfg) -> 100."""
    return base_seed + cfg["experiment"]["seed_offsets"][component]


def make_rng(seed: int) -> np.random.Generator:
    """An independent NumPy random generator (used for splits and member sampling)."""
    return np.random.default_rng(seed)