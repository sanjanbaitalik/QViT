"""Reproducibility helpers – seed everything and enable deterministic mode."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set seeds for Python, NumPy, and PyTorch and optionally enable
    deterministic algorithms.

    Parameters
    ----------
    seed : int
        The seed value.
    deterministic : bool
        If *True*, enable ``torch.use_deterministic_algorithms`` and set
        the CUBLAS workspace config for full reproducibility (may reduce
        performance slightly).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass  # older PyTorch versions
