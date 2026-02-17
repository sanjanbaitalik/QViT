#!/usr/bin/env python
"""Bit-flip protection experiment: protect top-salient bits under
stochastic bit-error-rate noise and compare against random protection.

Demonstrates that explainability is actionable for edge reliability:
protecting saliency-ranked bits preserves accuracy better than random.
"""

import argparse
import copy
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import setup_logger
from src.utils.io import load_checkpoint
from src.data.cifar import get_cifar100_loaders
from src.models.vit import create_vit
from src.eval.metrics import evaluate
from src.quant.uniform_affine import quantize_tensor
from src.quant.bitpack import int_to_bits, bits_to_int
from src.quant.mixed_precision import (
    get_module_param_counts,
    get_quant_modules,
    load_saliency,
    rank_modules,
)
from src.vis.plots import plot_protection_acc_vs_ber, plot_protection_heatmap


# ═══════════════════════════════════════════════════════════════════════
#  Core: build quantised model with q_int stored for BER injection
# ═══════════════════════════════════════════════════════════════════════

def _build_quant_model(
    model_fp32: nn.Module,
    num_bits: int = 4,
    symmetric: bool = True,
    per_channel: bool = False,
) -> Tuple[nn.Module, Dict[str, dict]]:
    """Quantise all nn.Linear layers and return (model, quant_meta)."""
    model = copy.deepcopy(model_fp32).cpu()
    model.eval()
    meta: Dict[str, dict] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        w = mod.weight.data
        q_int, scale, zp, w_dq = quantize_tensor(
            w, num_bits=num_bits, symmetric=symmetric, per_channel=per_channel)
        mod.weight.data.copy_(w_dq)
        meta[name] = {
            "q_int": q_int, "scale": scale, "zero_point": zp,
            "num_bits": num_bits, "symmetric": symmetric,
            "per_channel": per_channel,
        }
    return model, meta


# ═══════════════════════════════════════════════════════════════════════
#  Build global bit-level protection mask
# ═══════════════════════════════════════════════════════════════════════

def _build_saliency_protection_mask(
    quant_meta: Dict[str, dict],
    saliency: Dict[str, float],
    protect_frac: float,
    scope: str,
    num_bits: int,
) -> Dict[str, torch.Tensor]:
    """Return per-layer boolean mask (True = protected) for the
    top *protect_frac* fraction of total bits, ranked by saliency.

    scope options:
      * ``'module'`` – protect ALL bits of top-salient modules.
      * ``'bitplane'`` – protect MSB plane of top-salient modules.
      * ``'global_bits'`` – rank individual bit positions globally
        (module saliency spread uniformly to all bits in that layer).
    """
    # Count total bits across all layers
    total_bits = 0
    layer_info: List[Tuple[str, int]] = []  # (name, n_bits_in_layer)
    for name, meta in quant_meta.items():
        n = meta["q_int"].numel() * num_bits
        total_bits += n
        layer_info.append((name, n))

    protect_count = int(total_bits * protect_frac)
    if protect_count == 0:
        return {name: torch.zeros_like(meta["q_int"].unsqueeze(-1).expand(
            *meta["q_int"].shape, num_bits), dtype=torch.bool)
            for name, meta in quant_meta.items()}

    masks: Dict[str, torch.Tensor] = {}

    if scope == "module":
        # Rank modules by saliency, protect ALL bits of top modules
        ranked = rank_modules(saliency)
        protected_budget = protect_count
        for name, _score in ranked:
            if protected_budget <= 0:
                break
            if name not in quant_meta:
                continue
            n = quant_meta[name]["q_int"].numel() * num_bits
            masks[name] = torch.ones(
                *quant_meta[name]["q_int"].shape, num_bits, dtype=torch.bool)
            protected_budget -= n
        # Fill remaining layers with False
        for name in quant_meta:
            if name not in masks:
                masks[name] = torch.zeros(
                    *quant_meta[name]["q_int"].shape, num_bits, dtype=torch.bool)

    elif scope == "bitplane":
        # Protect MSB plane (index num_bits-1) of top-salient modules
        ranked = rank_modules(saliency)
        protected_budget = protect_count
        for name, _score in ranked:
            if protected_budget <= 0:
                break
            if name not in quant_meta:
                continue
            mask = torch.zeros(
                *quant_meta[name]["q_int"].shape, num_bits, dtype=torch.bool)
            mask[..., num_bits - 1] = True  # MSB
            masks[name] = mask
            protected_budget -= quant_meta[name]["q_int"].numel()
        for name in quant_meta:
            if name not in masks:
                masks[name] = torch.zeros(
                    *quant_meta[name]["q_int"].shape, num_bits, dtype=torch.bool)

    elif scope == "global_bits":
        # Spread module saliency uniformly to all bits, rank globally
        # Assign each bit position a score = module_saliency / n_bits_in_layer
        scored_positions: List[Tuple[float, str, int]] = []  # (score, name, flat_bit_idx)
        for name, meta in quant_meta.items():
            sal = saliency.get(name, 0.0)
            n_total = meta["q_int"].numel() * num_bits
            per_bit_score = sal / max(n_total, 1)
            scored_positions.append((per_bit_score, name, n_total))

        # Sort by per-bit score descending
        scored_positions.sort(key=lambda x: x[0], reverse=True)

        budget = protect_count
        protected_layers: Dict[str, int] = {}  # name → how many bits to protect
        for per_bit_score, name, n_total in scored_positions:
            if budget <= 0:
                break
            take = min(n_total, budget)
            protected_layers[name] = take
            budget -= take

        for name, meta in quant_meta.items():
            shape = (*meta["q_int"].shape, num_bits)
            mask = torch.zeros(shape, dtype=torch.bool)
            if name in protected_layers:
                # Protect the top bits (MSB first within the layer)
                flat = mask.view(-1)
                n_protect = protected_layers[name]
                # Protect from MSB side: last bits in the flattened expansion
                total = flat.numel()
                flat[total - n_protect:] = True
                mask = flat.view(shape)
            masks[name] = mask

    else:
        raise ValueError(f"Unknown scope: {scope}")

    return masks


def _build_random_protection_mask(
    quant_meta: Dict[str, dict],
    protect_frac: float,
    num_bits: int,
    rng: torch.Generator,
) -> Dict[str, torch.Tensor]:
    """Random protection mask with the same total budget as saliency-based."""
    total_bits = sum(m["q_int"].numel() * num_bits for m in quant_meta.values())
    protect_count = int(total_bits * protect_frac)

    # Flatten all positions and randomly select
    flat_sizes = []
    names_ordered = sorted(quant_meta.keys())
    for name in names_ordered:
        flat_sizes.append(quant_meta[name]["q_int"].numel() * num_bits)

    total = sum(flat_sizes)
    perm = torch.randperm(total, generator=rng)
    protected_set = set(perm[:protect_count].tolist())

    masks: Dict[str, torch.Tensor] = {}
    offset = 0
    for name in names_ordered:
        sz = flat_sizes[names_ordered.index(name)]
        shape = (*quant_meta[name]["q_int"].shape, num_bits)
        flat_mask = torch.zeros(sz, dtype=torch.bool)
        for i in range(sz):
            if (offset + i) in protected_set:
                flat_mask[i] = True
        masks[name] = flat_mask.view(shape)
        offset += sz

    return masks


# ═══════════════════════════════════════════════════════════════════════
#  Apply BER noise to quantised model
# ═══════════════════════════════════════════════════════════════════════

def _apply_ber_noise(
    model_fp32: nn.Module,
    quant_meta: Dict[str, dict],
    ber: float,
    protection_mask: Dict[str, torch.Tensor],
    num_bits: int,
    rng: torch.Generator,
) -> nn.Module:
    """Deep-copy the FP32 model, quantise, inject BER noise (respecting
    protection mask), and dequantise. Returns the noisy model."""
    model = copy.deepcopy(model_fp32).cpu()
    model.eval()

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or name not in quant_meta:
            continue

        meta = quant_meta[name]
        q_int = meta["q_int"].clone()
        scale = meta["scale"]
        zp = meta["zero_point"]
        symmetric = meta["symmetric"]
        per_channel = meta["per_channel"]

        # Expand to bit representation
        bits = int_to_bits(q_int, num_bits, signed=True)  # [..., num_bits]

        # Sample flip mask from Bernoulli(ber)
        flip_probs = torch.full(bits.shape, ber)
        flip_mask = torch.bernoulli(flip_probs, generator=rng).bool()

        # Zero out flips on protected positions
        prot = protection_mask.get(name)
        if prot is not None:
            flip_mask = flip_mask & ~prot

        # Apply flips
        bits_noisy = bits.clone()
        bits_noisy[flip_mask] = 1 - bits_noisy[flip_mask]

        # Convert back
        q_noisy = bits_to_int(bits_noisy, num_bits, signed=True)

        # Dequantise
        if symmetric:
            w_dq = q_noisy.float() * scale
        else:
            w_dq = (q_noisy.float() - zp.float()) * scale

        mod.weight.data.copy_(w_dq)

    return model


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Bit-flip protection experiment")
    p.add_argument("--config", type=str,
                   default="configs/cifar100_deit_tiny_ptq_int4.yaml")
    p.add_argument("--fp32_ckpt", type=str,
                   default="outputs/checkpoints/deit_tiny_fp32.pth")
    p.add_argument("--saliency_json", type=str,
                   default="outputs/metrics/bit_saliency_int4.json")
    p.add_argument("--num_images", type=int, default=1024)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--ber_list", type=float, nargs="+",
                   default=[1e-7, 1e-6, 1e-5, 1e-4])
    p.add_argument("--protect_frac_list", type=float, nargs="+",
                   default=[0.0, 0.001, 0.005, 0.01, 0.02, 0.05])
    p.add_argument("--protection_scope", type=str, default="module",
                   choices=["module", "bitplane", "global_bits"])
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)

    logger = setup_logger("bitflip_prot", log_file=cfg.get("log_file"))
    logger.info(f"Bit-flip protection | scope={args.protection_scope}")
    logger.info(f"  BER list: {args.ber_list}")
    logger.info(f"  protect_frac list: {args.protect_frac_list}")
    logger.info(f"  seeds: {args.seeds}")

    device = cfg.device if torch.cuda.is_available() else "cpu"
    num_bits = cfg.get("num_bits", 4)

    # ── Data ──────────────────────────────────────────────────────
    _, test_loader = get_cifar100_loaders(
        data_root=cfg.data_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        img_size=cfg.img_size,
    )

    # ── FP32 model ────────────────────────────────────────────────
    model_fp32 = create_vit(
        model_name=cfg.model, num_classes=cfg.num_classes,
        pretrained=False, img_size=cfg.img_size,
    )
    ckpt = load_checkpoint(args.fp32_ckpt, map_location="cpu")
    model_fp32.load_state_dict(ckpt["state_dict"])
    logger.info(f"Loaded FP32 checkpoint: {args.fp32_ckpt}")

    # ── Build quantised model + meta ──────────────────────────────
    _, quant_meta = _build_quant_model(
        model_fp32, num_bits=num_bits,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
    )

    # ── Clean INT4 baseline ───────────────────────────────────────
    clean_model, _ = _build_quant_model(
        model_fp32, num_bits=num_bits,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
    )
    clean_metrics = evaluate(clean_model, test_loader, device=device)
    clean_top1 = clean_metrics["top1"]
    logger.info(f"Clean INT{num_bits} baseline: top1={clean_top1:.2f}%")

    # ── Saliency ──────────────────────────────────────────────────
    saliency = load_saliency(args.saliency_json)

    # ── Experiment loop ───────────────────────────────────────────
    all_rows = []

    for ber in args.ber_list:
        for protect_frac in args.protect_frac_list:
            for seed in args.seeds:
                set_seed(seed)
                rng = torch.Generator().manual_seed(seed)

                conditions = {}

                # 1) No protection
                no_prot_mask = {name: torch.zeros(
                    *quant_meta[name]["q_int"].shape, num_bits, dtype=torch.bool)
                    for name in quant_meta}
                noised_model = _apply_ber_noise(
                    model_fp32, quant_meta, ber, no_prot_mask, num_bits, rng)
                m = evaluate(noised_model, test_loader, device=device)
                conditions["no_protection"] = m["top1"]

                # 2) Saliency protection
                rng = torch.Generator().manual_seed(seed)
                sal_mask = _build_saliency_protection_mask(
                    quant_meta, saliency, protect_frac,
                    scope=args.protection_scope, num_bits=num_bits)
                noised_model = _apply_ber_noise(
                    model_fp32, quant_meta, ber, sal_mask, num_bits, rng)
                m = evaluate(noised_model, test_loader, device=device)
                conditions["saliency_protection"] = m["top1"]

                # 3) Random protection (same budget)
                rng = torch.Generator().manual_seed(seed)
                rng_rand = torch.Generator().manual_seed(seed + 10000)
                rand_mask = _build_random_protection_mask(
                    quant_meta, protect_frac, num_bits, rng_rand)
                noised_model = _apply_ber_noise(
                    model_fp32, quant_meta, ber, rand_mask, num_bits, rng)
                m = evaluate(noised_model, test_loader, device=device)
                conditions["random_protection"] = m["top1"]

                gain = conditions["saliency_protection"] - conditions["random_protection"]

                logger.info(
                    f"BER={ber:.0e} prot={protect_frac:.3f} seed={seed}  "
                    f"none={conditions['no_protection']:.2f}%  "
                    f"sal={conditions['saliency_protection']:.2f}%  "
                    f"rand={conditions['random_protection']:.2f}%  "
                    f"gain={gain:+.2f}%"
                )

                all_rows.append({
                    "ber": ber,
                    "protect_frac": protect_frac,
                    "seed": seed,
                    "scope": args.protection_scope,
                    "clean_top1": round(clean_top1, 2),
                    "no_protection_top1": round(conditions["no_protection"], 2),
                    "saliency_top1": round(conditions["saliency_protection"], 2),
                    "random_top1": round(conditions["random_protection"], 2),
                    "gain_over_random": round(gain, 2),
                })

    # ── Aggregate across seeds ────────────────────────────────────
    agg_key = lambda r: (r["ber"], r["protect_frac"])
    agg_rows = []
    from itertools import groupby
    sorted_rows = sorted(all_rows, key=agg_key)
    for key, group in groupby(sorted_rows, key=agg_key):
        items = list(group)
        ber, pf = key
        agg_rows.append({
            "ber": ber,
            "protect_frac": pf,
            "scope": args.protection_scope,
            "mean_no_prot": round(np.mean([r["no_protection_top1"] for r in items]), 2),
            "mean_sal": round(np.mean([r["saliency_top1"] for r in items]), 2),
            "mean_rand": round(np.mean([r["random_top1"] for r in items]), 2),
            "std_sal": round(np.std([r["saliency_top1"] for r in items]), 2),
            "std_rand": round(np.std([r["random_top1"] for r in items]), 2),
            "mean_gain": round(np.mean([r["gain_over_random"] for r in items]), 2),
            "clean_top1": round(clean_top1, 2),
        })

    # ── Save ──────────────────────────────────────────────────────
    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # Raw CSV
    csv_path = out_metrics / "bitflip_protection.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    logger.info(f"Raw CSV: {csv_path}")

    # Aggregated CSV
    agg_csv_path = out_metrics / "bitflip_protection_agg.csv"
    with open(agg_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=agg_rows[0].keys())
        writer.writeheader()
        writer.writerows(agg_rows)
    logger.info(f"Agg CSV: {agg_csv_path}")

    # Acc vs BER plot
    fig_path = str(out_figures / "bitflip_protection_acc_vs_ber.png")
    plot_protection_acc_vs_ber(agg_rows, output_path=fig_path)
    logger.info(f"Plot: {fig_path}")

    # Gain heatmap
    hm_path = str(out_figures / "bitflip_protection_gain_heatmap.png")
    plot_protection_heatmap(agg_rows, output_path=hm_path)
    logger.info(f"Heatmap: {hm_path}")

    # Runmeta
    runmeta = {
        "script": "eval_bitflip_protection.py",
        "fp32_ckpt": args.fp32_ckpt,
        "saliency_json": args.saliency_json,
        "num_images": args.num_images,
        "seeds": args.seeds,
        "ber_list": args.ber_list,
        "protect_frac_list": args.protect_frac_list,
        "protection_scope": args.protection_scope,
        "num_bits": num_bits,
        "clean_top1": clean_top1,
        "timestamp": datetime.now().isoformat(),
    }
    with open(out_metrics / "bitflip_protection_runmeta.json", "w") as f:
        json.dump(runmeta, f, indent=2)
    logger.info(f"Runmeta saved.")

    # Summary
    logger.info("=" * 60)
    logger.info("Aggregated results:")
    for r in agg_rows:
        logger.info(
            f"  BER={r['ber']:.0e} prot={r['protect_frac']:.3f}  "
            f"sal={r['mean_sal']:.2f}±{r['std_sal']:.2f}  "
            f"rand={r['mean_rand']:.2f}±{r['std_rand']:.2f}  "
            f"gain={r['mean_gain']:+.2f}%"
        )

    logger.info("Bit-flip protection experiment complete.")


if __name__ == "__main__":
    main()
