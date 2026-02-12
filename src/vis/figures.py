"""Higher-level figure generation (patch saliency overlays, drift, etc.)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_patch_saliency(
    images: torch.Tensor,
    saliency: torch.Tensor,
    n_show: int = 4,
    patch_size: int = 16,
    output_path: str = "outputs/figures/patch_saliency.png",
    title: str = "Patch Saliency",
    mean: tuple = (0.5071, 0.4867, 0.4408),
    std: tuple = (0.2675, 0.2565, 0.2761),
) -> None:
    """Overlay patch-level saliency on the input images.

    Parameters
    ----------
    images : Tensor [B, C, H, W]  (normalised)
    saliency : Tensor [B, nph, npw]
    n_show : int  number of images to show
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    n = min(n_show, images.shape[0])
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i in range(n):
        # Denormalize
        img = images[i].cpu().clone()
        for c in range(3):
            img[c] = img[c] * std[c] + mean[c]
        img = img.clamp(0, 1).permute(1, 2, 0).numpy()

        sal = saliency[i].cpu().numpy()
        sal_up = np.kron(sal, np.ones((patch_size, patch_size)))
        sal_up = sal_up[:img.shape[0], :img.shape[1]]

        axes[0, i].imshow(img)
        axes[0, i].set_title("Input")
        axes[0, i].axis("off")

        axes[1, i].imshow(img, alpha=0.4)
        axes[1, i].imshow(sal_up, cmap="hot", alpha=0.6)
        axes[1, i].set_title("Saliency")
        axes[1, i].axis("off")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_drift_comparison(
    images: torch.Tensor,
    sal_fp: torch.Tensor,
    sal_q: torch.Tensor,
    n_show: int = 4,
    patch_size: int = 16,
    output_path: str = "outputs/figures/drift_comparison.png",
    title: str = "FP32 vs Quantised Patch Saliency",
    mean: tuple = (0.5071, 0.4867, 0.4408),
    std: tuple = (0.2675, 0.2565, 0.2761),
) -> None:
    """Side-by-side patch saliency comparison (FP32 vs quantised)."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    n = min(n_show, images.shape[0])
    fig, axes = plt.subplots(3, n, figsize=(4 * n, 12))
    if n == 1:
        axes = axes.reshape(3, 1)

    for i in range(n):
        img = images[i].cpu().clone()
        for c in range(3):
            img[c] = img[c] * std[c] + mean[c]
        img = img.clamp(0, 1).permute(1, 2, 0).numpy()

        for row, sal, label in [(0, sal_fp, "FP32"), (1, sal_q, "Quantised")]:
            s = sal[i].cpu().numpy()
            s_up = np.kron(s, np.ones((patch_size, patch_size)))
            s_up = s_up[:img.shape[0], :img.shape[1]]
            axes[row, i].imshow(img, alpha=0.4)
            axes[row, i].imshow(s_up, cmap="hot", alpha=0.6)
            axes[row, i].set_title(label)
            axes[row, i].axis("off")

        # Difference
        diff = (sal_fp[i] - sal_q[i]).abs().cpu().numpy()
        d_up = np.kron(diff, np.ones((patch_size, patch_size)))
        d_up = d_up[:img.shape[0], :img.shape[1]]
        axes[2, i].imshow(d_up, cmap="coolwarm")
        axes[2, i].set_title("|Δ saliency|")
        axes[2, i].axis("off")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
