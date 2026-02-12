"""Plotting utilities for bit-level saliency and faithfulness curves."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_bit_saliency_bar(
    agg: Dict[str, torch.Tensor],
    num_bits: int,
    output_path: str = "outputs/figures/bit_saliency_bar.png",
    title: str = "Bit-Plane Saliency per Layer",
) -> None:
    """Bar chart of aggregated bit-saliency for each layer.

    Parameters
    ----------
    agg : dict  layer_name → Tensor ``[num_bits]``
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    n_layers = len(agg)
    fig, axes = plt.subplots(
        1, min(n_layers, 6), figsize=(4 * min(n_layers, 6), 4), squeeze=False
    )
    axes = axes.flatten()

    for idx, (name, sal) in enumerate(agg.items()):
        if idx >= len(axes):
            break
        ax = axes[idx]
        vals = sal.numpy()
        ax.bar(range(num_bits), vals, color=plt.cm.viridis(np.linspace(0.2, 0.9, num_bits)))
        ax.set_xlabel("Bit index (0=LSB)")
        ax.set_ylabel("Saliency")
        short_name = name.split(".")[-1] if "." in name else name
        ax.set_title(short_name, fontsize=9)
        ax.set_xticks(range(num_bits))

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_bit_heatmap(
    matrix: torch.Tensor,
    layer_names: List[str],
    num_bits: int,
    output_path: str = "outputs/figures/bit_heatmap.png",
    title: str = "Layer × Bit Saliency Heatmap",
) -> None:
    """Heatmap: layers (y-axis) × bit index (x-axis).

    Parameters
    ----------
    matrix : Tensor ``[num_layers, num_bits]``
    layer_names : list[str]
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    data = matrix.numpy()
    fig, ax = plt.subplots(figsize=(max(6, num_bits * 1.2), max(6, len(layer_names) * 0.35)))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xticks(range(num_bits))
    ax.set_xticklabels([f"b{i}" for i in range(num_bits)])
    ax.set_xlabel("Bit index (0 = LSB)")

    # Shorten layer names for display
    short = [n.replace("model.", "").replace("blocks.", "B") for n in layer_names]
    ax.set_yticks(range(len(short)))
    ax.set_yticklabels(short, fontsize=7)
    ax.set_ylabel("Layer")

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_faithfulness_curves(
    results: Dict[str, List[dict]],
    output_path: str = "outputs/figures/faithfulness_curves.png",
    title: str = "Bit-Flip Faithfulness",
) -> None:
    """Plot delta-logit and class-change curves vs *k*.

    Parameters
    ----------
    results : dict
        Output of :func:`run_faithfulness_eval` or :func:`bitflip_topk`.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    metrics = ["delta_logit", "delta_conf", "class_changed_frac"]
    ylabels = ["Δ target logit", "Δ confidence", "Class-changed fraction"]
    colors = {"ours": "tab:red", "random": "tab:blue", "magnitude": "tab:green"}

    for ax, metric, ylabel in zip(axes, metrics, ylabels):
        for method, rows in results.items():
            ks = [r["k"] for r in rows]
            vals = [r[metric] for r in rows]
            ax.plot(ks, vals, marker="o", label=method, color=colors.get(method, None))
        ax.set_xlabel("k (bits flipped)")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
