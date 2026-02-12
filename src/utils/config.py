"""YAML configuration loader with defaults and CLI override support."""

import yaml
import copy
from pathlib import Path
from typing import Any, Dict, Optional


_DEFAULTS = {
    "seed": 42,
    "device": "cuda",
    "dataset": "cifar100",
    "data_root": "./data",
    "model": "deit_tiny_patch16_224",
    "num_classes": 100,
    "img_size": 224,
    "batch_size": 128,
    "num_workers": 4,
    "epochs": 100,
    "lr": 1e-3,
    "weight_decay": 0.05,
    "warmup_epochs": 5,
    "output_dir": "./outputs",
    # quantization
    "num_bits": 4,
    "symmetric": True,
    "per_channel": False,
    "calibration_batches": 32,
    # xai
    "num_samples": 128,
    "target": "pred",
    "layers": "all",
    # faithfulness
    "k_list": [1, 2, 4, 8, 16, 32, 64],
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*."""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


class Config(dict):
    """A dict subclass that supports attribute-style access."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"Config has no key '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        del self[name]


def load_config(path: Optional[str] = None, overrides: Optional[Dict] = None) -> Config:
    """Load a YAML config, merge with defaults, and apply CLI overrides.

    Parameters
    ----------
    path : str or None
        Path to a YAML file.  If *None* only defaults are used.
    overrides : dict or None
        Key-value pairs from the command line that take highest priority.

    Returns
    -------
    Config
        A dict-like object with attribute access.
    """
    cfg = copy.deepcopy(_DEFAULTS)
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        with open(p, "r") as f:
            file_cfg = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, file_cfg)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return Config(cfg)
