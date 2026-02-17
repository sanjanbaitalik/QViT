#!/usr/bin/env python
"""Bit-plane impact analysis via REAL forward-pass flips.

For each bit-plane b ∈ {0, …, num_bits−1}, flip K randomly-chosen bits
restricted to that plane and measure Δlogit / class-change.  Repeat
across multiple seeds and report mean ± std per plane.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import setup_logger
from src.utils.io import load_checkpoint
from src.data.cifar import get_cifar100_loaders
from src.models.vit import create_vit
from src.xai.bitflip import bitflip_plane
from src.xai.bitgrad import compute_bitgrad
from src.eval.faithfulness import select_indices, _collect_images
from src.vis.plots import plot_bitplane_impact


def parse_args():
    parser = argparse.ArgumentParser(description="Bit-plane impact via real flips")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model_ckpt", type=str, default=None)
    parser.add_argument("--num_images", type=int, default=512)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--k", type=int, default=64,
                        help="Number of bits to flip per plane")
    parser.add_argument("--mode", type=str, default="random",
                        choices=["random", "saliency"],
                        help="Flip selection mode within each plane")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)

    logger = setup_logger("bitplane", log_file=cfg.get("log_file"))
    logger.info(f"Bit-plane impact | k={args.k} mode={args.mode} "
                f"num_images={args.num_images} seeds={args.seeds}")

    device = cfg.device if torch.cuda.is_available() else "cpu"
    num_bits = cfg.get("num_bits", 4)

    # ── Data ──────────────────────────────────────────────────────
    _, test_loader = get_cifar100_loaders(
        data_root=cfg.data_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        img_size=cfg.img_size,
    )

    # ── Model ─────────────────────────────────────────────────────
    model = create_vit(
        model_name=cfg.model, num_classes=cfg.num_classes,
        pretrained=False, img_size=cfg.img_size,
    )
    ckpt_path = args.model_ckpt or cfg.get("checkpoint_path")
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    quant_meta = ckpt.get("quant_meta", None)
    logger.info(f"Loaded checkpoint from {ckpt_path}")

    # ── Collect per-plane, per-seed results ───────────────────────
    # plane -> list of result dicts (one per seed)
    plane_seed_results: Dict[int, list] = defaultdict(list)

    for seed in args.seeds:
        logger.info(f"{'='*60}")
        logger.info(f"Seed {seed}")
        set_seed(seed)

        indices = select_indices(len(test_loader.dataset), args.num_images, seed)
        images, labels = _collect_images(test_loader, indices)

        # Optionally compute saliency for saliency-guided mode
        saliency_dict = None
        if args.mode == "saliency":
            logger.info("  Computing BitGrad saliency for plane ranking...")
            saliency_dict = compute_bitgrad(
                model=model,
                batch=images[:min(128, len(images))],
                target="pred",
                layers=cfg.get("layers", "all"),
                num_bits=num_bits,
                signed=True,
                symmetric=cfg.get("symmetric", True),
                per_channel=cfg.get("per_channel", False),
                device=device,
                quant_meta=quant_meta,
            )

        for plane in range(num_bits):
            result = bitflip_plane(
                model=model,
                batch=images,
                labels=labels,
                k=args.k,
                target_plane=plane,
                num_bits=num_bits,
                signed=True,
                symmetric=cfg.get("symmetric", True),
                per_channel=cfg.get("per_channel", False),
                layers=cfg.get("layers", "all"),
                device=device,
                quant_meta=quant_meta,
                mode=args.mode,
                saliency_dict=saliency_dict,
            )
            plane_seed_results[plane].append(result)
            logger.info(f"  plane={plane}  Δlogit={result['delta_logit']:.4f}  "
                        f"changed={result['class_changed_frac']:.4f}")

    # ── Aggregate ─────────────────────────────────────────────────
    plane_agg = {}
    for plane in range(num_bits):
        dls = [r["delta_logit"] for r in plane_seed_results[plane]]
        dcs = [r["delta_conf"] for r in plane_seed_results[plane]]
        ccs = [r["class_changed_frac"] for r in plane_seed_results[plane]]
        plane_agg[plane] = {
            "mean_delta_logit": float(np.mean(dls)),
            "std_delta_logit": float(np.std(dls)),
            "mean_delta_conf": float(np.mean(dcs)),
            "std_delta_conf": float(np.std(dcs)),
            "mean_class_changed": float(np.mean(ccs)),
            "std_class_changed": float(np.std(ccs)),
        }

    # ── Save ──────────────────────────────────────────────────────
    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_metrics / "bitplane_impact.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["plane", "seed", "k", "mode",
                         "delta_logit", "delta_conf", "class_changed_frac"])
        for plane in range(num_bits):
            for seed_idx, seed in enumerate(args.seeds):
                r = plane_seed_results[plane][seed_idx]
                writer.writerow([plane, seed, r["k"], r["mode"],
                                 r["delta_logit"], r["delta_conf"],
                                 r["class_changed_frac"]])
    logger.info(f"Saved CSV: {csv_path}")

    # JSON summary
    json_path = out_metrics / "bitplane_impact_summary.json"
    with open(json_path, "w") as f:
        json.dump({str(k): v for k, v in plane_agg.items()}, f, indent=2)
    logger.info(f"Saved JSON: {json_path}")

    # Run metadata
    runmeta = {
        "model_ckpt": str(ckpt_path),
        "num_images": args.num_images,
        "seeds": args.seeds,
        "k": args.k,
        "mode": args.mode,
        "num_bits": num_bits,
        "timestamp": datetime.now().isoformat(),
    }
    runmeta_path = out_metrics / "bitplane_impact_runmeta.json"
    with open(runmeta_path, "w") as f:
        json.dump(runmeta, f, indent=2)
    logger.info(f"Saved runmeta: {runmeta_path}")

    # Plot
    fig_path = str(out_figures / f"bitplane_impact_int{num_bits}.png")
    plot_bitplane_impact(
        plane_agg,
        output_path=fig_path,
        title=f"Bit-Plane Impact (INT{num_bits}, k={args.k}, {args.mode}, "
              f"{len(args.seeds)} seeds)",
    )
    logger.info(f"Saved plot: {fig_path}")

    # ── Summary ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Bit-plane impact summary:")
    for plane in range(num_bits):
        a = plane_agg[plane]
        logger.info(f"  plane {plane}: Δlogit={a['mean_delta_logit']:.4f}±{a['std_delta_logit']:.4f}  "
                    f"changed={a['mean_class_changed']:.4f}±{a['std_class_changed']:.4f}")

    logger.info("Bit-plane impact analysis complete.")


if __name__ == "__main__":
    main()
