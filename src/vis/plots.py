"""Plotting utilities for bit-level saliency, faithfulness curves,
accuracy-vs-bitwidth, and scaled faithfulness with mean±std bands."""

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


# ── Accuracy vs Average Bitwidth (Mixed Precision) ───────────────────

def plot_accuracy_vs_avgbits(
    rows: List[dict],
    output_path: str = "outputs/figures/acc_vs_avgbits.png",
    title: str = "Accuracy vs Average Bitwidth",
) -> None:
    """Scatter + line plot of top-1 accuracy vs parameter-weighted average
    bitwidth for mixed-precision policies.

    Parameters
    ----------
    rows : list of dict
        Each dict must have ``'avg_bitwidth'``, ``'top1'``, ``'policy'``.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Separate uniform baselines and mixed-precision points
    uniforms = [r for r in rows if r["policy"].startswith("uniform")]
    mixed = [r for r in rows if not r["policy"].startswith("uniform")]

    # Plot uniform baselines as stars
    for r in uniforms:
        ax.scatter(r["avg_bitwidth"], r["top1"], marker="*", s=200, zorder=5,
                   label=r["policy"])
        ax.annotate(r["policy"], (r["avg_bitwidth"], r["top1"]),
                    textcoords="offset points", xytext=(5, 8), fontsize=8)

    # Plot mixed-precision points
    if mixed:
        # v2 modes: downgrade_from_int4_K=*, upgrade_from_int2_K=*, budget_*
        # v1 modes: topk_*, budget_*
        downgrade = [r for r in mixed if "downgrade_from_int4" in r["policy"]]
        upgrade = [r for r in mixed if "upgrade_from_int2" in r["policy"]]
        topk = [r for r in mixed if r["policy"].startswith("topk")]
        budgeted = [r for r in mixed if r["policy"].startswith("budget")]

        def _plot_series(series, style, color, label):
            if not series:
                return
            series = sorted(series, key=lambda r: r["avg_bitwidth"])
            xs = [r["avg_bitwidth"] for r in series]
            ys = [r["top1"] for r in series]
            ax.plot(xs, ys, style, color=color, label=label, markersize=6)
            for r in series:
                short = r["policy"].split("_K=")[-1] if "_K=" in r["policy"] else r["policy"]
                ax.annotate(short,
                            (r["avg_bitwidth"], r["top1"]),
                            textcoords="offset points", xytext=(4, 5), fontsize=7)

        _plot_series(downgrade, "o-", "tab:red", "downgrade from INT4")
        _plot_series(upgrade, "^-", "tab:orange", "upgrade from INT2")
        _plot_series(topk, "o-", "tab:red", "top-K saliency")
        _plot_series(budgeted, "s--", "tab:blue", "budgeted")

    ax.set_xlabel("Average Bitwidth (parameter-weighted)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ── Scaled Faithfulness with mean ± std bands ────────────────────────

def plot_faithfulness_scaled(
    agg: Dict[str, List[dict]],
    output_path: str = "outputs/figures/faithfulness_scaled_int4.png",
    title: str = "Bit-Flip Faithfulness (scaled)",
) -> None:
    """Plot faithfulness curves with mean ± std shaded bands.

    Parameters
    ----------
    agg : dict
        Output of :func:`aggregate_seed_results`.  Keys are method names;
        values are lists of dicts with ``k``, ``mean_delta_logit``,
        ``std_delta_logit``, ``mean_class_changed``, ``std_class_changed``.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    metric_triples = [
        ("delta_logit", "Δ target logit"),
        ("delta_conf", "Δ confidence"),
        ("class_changed", "Class-changed fraction"),
    ]
    colors = {"ours": "tab:red", "random": "tab:blue", "magnitude": "tab:green"}

    for ax, (metric_key, ylabel) in zip(axes, metric_triples):
        for method, rows in agg.items():
            ks = np.array([r["k"] for r in rows])
            means = np.array([r[f"mean_{metric_key}"] for r in rows])
            stds = np.array([r[f"std_{metric_key}"] for r in rows])

            color = colors.get(method, None)
            ax.plot(ks, means, marker="o", label=method, color=color, markersize=4)
            ax.fill_between(ks, means - stds, means + stds, alpha=0.2, color=color)

        ax.set_xlabel("k (bits flipped)")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ── Bit-plane impact bar plot ────────────────────────────────────────

def plot_bitplane_impact(
    plane_results: Dict[int, dict],
    output_path: str = "outputs/figures/bitplane_impact.png",
    title: str = "Bit-Plane Impact (Real Flips)",
) -> None:
    """Bar plot showing mean Δlogit per bit-plane with error bars.

    Parameters
    ----------
    plane_results : dict
        ``{plane_index: {'mean_delta_logit': float, 'std_delta_logit': float, ...}}``
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    planes = sorted(plane_results.keys())
    means = [plane_results[p]["mean_delta_logit"] for p in planes]
    stds = [plane_results[p]["std_delta_logit"] for p in planes]

    fig, ax = plt.subplots(figsize=(6, 4))
    colours = plt.cm.viridis(np.linspace(0.2, 0.9, len(planes)))
    ax.bar(planes, means, yerr=stds, capsize=5, color=colours, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Bit-plane index (0 = LSB)")
    ax.set_ylabel("Mean Δ target logit")
    ax.set_title(title)
    ax.set_xticks(planes)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ── Module fragility bar plot ────────────────────────────────────────

def plot_fragility_bar(
    rows: List[dict],
    output_path: str = "outputs/figures/module_fragility_bar.png",
    title: str = "Single-Module Fragility",
    top_n: int = 20,
) -> None:
    """Horizontal bar chart showing the worst *top_n* modules by Δtop1.

    Parameters
    ----------
    rows : list of dict
        Each dict must have ``'module'`` and ``'delta_top1'``.
        Should be pre-sorted ascending (worst first).
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    display = rows[:top_n]
    names = [r["module"].replace("blocks.", "B").replace(".", "/")
             for r in display]
    deltas = [r["delta_top1"] for r in display]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(display))))
    colors = ["tab:red" if d < -1.0 else "tab:orange" if d < 0 else "tab:green"
              for d in deltas]
    ax.barh(range(len(names)), deltas, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Δ Top-1 Accuracy (%)")
    ax.set_title(title)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ── Saliency vs Fragility scatter ────────────────────────────────────

def plot_saliency_vs_fragility(
    rows: List[dict],
    output_path: str = "outputs/figures/saliency_vs_fragility.png",
    title: str = "Saliency vs Fragility",
) -> None:
    """Scatter plot with x = saliency, y = accuracy drop.

    Parameters
    ----------
    rows : list of dict
        Each dict must have ``'saliency'``, ``'delta_top1'``, ``'module'``.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    xs = [r["saliency"] for r in rows]
    ys = [r["delta_top1"] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(xs, ys, s=40, alpha=0.7, edgecolors="black", linewidth=0.3)

    # Annotate worst offenders
    worst = sorted(rows, key=lambda r: r["delta_top1"])[:5]
    for r in worst:
        short = r["module"].replace("blocks.", "B").replace(".", "/")
        ax.annotate(short, (r["saliency"], r["delta_top1"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=6,
                    arrowprops=dict(arrowstyle="-", lw=0.5))

    ax.set_xlabel("Saliency (INT4)")
    ax.set_ylabel("Δ Top-1 Accuracy (%) when module → low-bit")
    ax.set_title(title)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ── Bit-flip protection: accuracy vs BER ─────────────────────────────

def plot_protection_acc_vs_ber(
    agg_rows: List[dict],
    output_path: str = "outputs/figures/bitflip_protection_acc_vs_ber.png",
    title: str = "Bit-Flip Protection: Accuracy vs BER",
) -> None:
    """Line plot showing accuracy vs BER for saliency/random/no protection.

    Uses the highest protect_frac available for the main comparison curves.

    Parameters
    ----------
    agg_rows : list of dict
        Aggregated rows with ``ber``, ``protect_frac``, ``mean_sal``,
        ``mean_rand``, ``mean_no_prot``, ``clean_top1``.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Pick the largest non-zero protect_frac for main comparison
    fracs = sorted(set(r["protect_frac"] for r in agg_rows if r["protect_frac"] > 0))
    if not fracs:
        return
    main_frac = fracs[-1]

    main = sorted([r for r in agg_rows if r["protect_frac"] == main_frac],
                  key=lambda r: r["ber"])
    no_prot = sorted([r for r in agg_rows if r["protect_frac"] == 0.0],
                     key=lambda r: r["ber"])

    fig, ax = plt.subplots(figsize=(8, 5))

    if main:
        ax.axhline(main[0]["clean_top1"], color="gray", linestyle="--",
                    label="Clean INT4", linewidth=1)

    if no_prot:
        ax.plot([r["ber"] for r in no_prot],
                [r["mean_no_prot"] for r in no_prot],
                "x-", color="black", label="No protection", markersize=6)

    ax.plot([r["ber"] for r in main],
            [r["mean_rand"] for r in main],
            "s--", color="tab:blue",
            label=f"Random prot ({main_frac*100:.1f}%)", markersize=5)
    ax.plot([r["ber"] for r in main],
            [r["mean_sal"] for r in main],
            "o-", color="tab:red",
            label=f"Saliency prot ({main_frac*100:.1f}%)", markersize=6)

    ax.set_xscale("log")
    ax.set_xlabel("Bit Error Rate (BER)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ── Bit-flip protection: gain heatmap ────────────────────────────────

def plot_protection_heatmap(
    agg_rows: List[dict],
    output_path: str = "outputs/figures/bitflip_protection_gain_heatmap.png",
    title: str = "Protection Gain: Saliency − Random (% accuracy)",
) -> None:
    """Heatmap with BER (y) × protect_frac (x), colour = gain.

    Parameters
    ----------
    agg_rows : list of dict
        Each with ``ber``, ``protect_frac``, ``mean_gain``.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    bers = sorted(set(r["ber"] for r in agg_rows))
    fracs = sorted(set(r["protect_frac"] for r in agg_rows))

    gain_map = {(r["ber"], r["protect_frac"]): r["mean_gain"] for r in agg_rows}
    matrix = np.zeros((len(bers), len(fracs)))
    for i, b in enumerate(bers):
        for j, f in enumerate(fracs):
            matrix[i, j] = gain_map.get((b, f), 0.0)

    fig, ax = plt.subplots(figsize=(max(6, len(fracs) * 1.2),
                                     max(4, len(bers) * 0.8)))
    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", interpolation="nearest")

    ax.set_xticks(range(len(fracs)))
    ax.set_xticklabels([f"{f*100:.1f}%" for f in fracs], fontsize=8)
    ax.set_xlabel("Protection Fraction")

    ax.set_yticks(range(len(bers)))
    ax.set_yticklabels([f"{b:.0e}" for b in bers], fontsize=8)
    ax.set_ylabel("BER")

    for i in range(len(bers)):
        for j in range(len(fracs)):
            val = matrix[i, j]
            color = "white" if abs(val) > np.max(np.abs(matrix)) * 0.6 else "black"
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center",
                    fontsize=7, color=color)

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label="Gain (%)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
