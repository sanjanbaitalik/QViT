"""Checkpoint save / load utilities."""

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    state: Dict[str, Any],
    path: str,
) -> None:
    """Save *state* dict to *path*, creating parent directories if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(p))


def load_checkpoint(
    path: str,
    map_location: Optional[str] = None,
) -> Dict[str, Any]:
    """Load and return a checkpoint dict from *path*.

    Parameters
    ----------
    path : str
        File path to the checkpoint.
    map_location : str or None
        Device mapping (e.g. ``'cpu'``).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return torch.load(str(p), map_location=map_location, weights_only=False)
