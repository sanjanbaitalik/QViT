"""Perception drift – compare patch saliency between FP32 and quantised models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from scipy.stats import spearmanr

from ..xai.patch_saliency import gradient_patch_saliency


def compute_drift_metrics(
    fp_model: nn.Module,
    q_model: nn.Module,
    images: torch.Tensor,
    target: Optional[torch.Tensor] = None,
    patch_size: int = 16,
    img_size: int = 224,
    device: str = "cuda",
) -> dict:
    """Compute perception-drift metrics between an FP32 and a quantised model.

    Metrics
    -------
    - cosine_sim : mean cosine similarity of flattened patch-saliency maps.
    - spearman_r : mean Spearman rank correlation.

    Returns
    -------
    dict with ``'cosine_sim'``, ``'spearman_r'``, ``'per_sample'`` (list).
    """
    sal_fp = gradient_patch_saliency(fp_model, images, target, patch_size, img_size, device)
    sal_q = gradient_patch_saliency(q_model, images, target, patch_size, img_size, device)

    B = sal_fp.shape[0]
    flat_fp = sal_fp.reshape(B, -1)
    flat_q = sal_q.reshape(B, -1)

    # Cosine similarity
    cos = torch.nn.functional.cosine_similarity(flat_fp, flat_q, dim=-1)

    # Spearman rank correlation (per sample)
    sp_list = []
    for i in range(B):
        r, _ = spearmanr(flat_fp[i].cpu().numpy(), flat_q[i].cpu().numpy())
        sp_list.append(r)

    return {
        "cosine_sim": cos.mean().item(),
        "spearman_r": sum(sp_list) / len(sp_list),
        "per_sample": [
            {"cosine_sim": cos[i].item(), "spearman_r": sp_list[i]}
            for i in range(B)
        ],
    }


def save_drift_report(
    metrics: dict,
    output_dir: str = "./outputs/metrics",
) -> None:
    """Persist drift metrics as JSON."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "drift.json", "w") as f:
        json.dump(metrics, f, indent=2)
