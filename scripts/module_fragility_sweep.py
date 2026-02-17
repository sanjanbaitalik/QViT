#!/usr/bin/env python
"""Single-module fragility sweep: quantise ONE module to 2-bit (or 3-bit)
while keeping the rest at 4-bit.  Measures per-module accuracy impact.

Outputs:
  - module_fragility_int2.csv  (and optionally _int3.csv)
  - module_fragility_bar_int2.png
  - saliency_vs_fragility_scatter.png
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import setup_logger
from src.utils.io import load_checkpoint
from src.data.cifar import get_cifar100_loaders
from src.models.vit import create_vit
from src.eval.metrics import evaluate
from src.quant.mixed_precision import (
    apply_mixed_precision_from_fp32,
    compute_avg_bitwidth,
    get_module_param_counts,
    get_quant_modules,
    load_saliency,
    uniform_bitwidth_map,
)
from src.vis.plots import plot_fragility_bar, plot_saliency_vs_fragility


def parse_args():
    p = argparse.ArgumentParser(description="Single-module fragility sweep")
    p.add_argument("--config", type=str,
                   default="configs/cifar100_deit_tiny_ptq_int4.yaml")
    p.add_argument("--fp32_ckpt", type=str,
                   default="outputs/checkpoints/deit_tiny_fp32.pth")
    p.add_argument("--saliency_json", type=str,
                   default="outputs/metrics/bit_saliency_int4.json")
    p.add_argument("--num_eval_images", type=int, default=0,
                   help="0 = full test set")
    p.add_argument("--sweep_bits", type=int, nargs="+", default=[2, 3],
                   help="Bitwidths to sweep (default: 2 and 3)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)
    set_seed(args.seed)

    logger = setup_logger("fragility", log_file=cfg.get("log_file"))
    logger.info(f"Fragility sweep | sweep_bits={args.sweep_bits} seed={args.seed}")

    device = cfg.device if torch.cuda.is_available() else "cpu"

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

    quant_modules = get_quant_modules(model_fp32)
    param_counts = get_module_param_counts(model_fp32)
    logger.info(f"Quantisable modules: {len(quant_modules)}")

    # ── Saliency (for scatter plot) ───────────────────────────────
    saliency = load_saliency(args.saliency_json)

    # ── Uniform INT4 baseline ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Evaluating uniform INT4 baseline...")
    bw4 = uniform_bitwidth_map(quant_modules, 4)
    model_int4, _ = apply_mixed_precision_from_fp32(
        model_fp32, bw4,
        per_channel=cfg.get("per_channel", False),
        symmetric=cfg.get("symmetric", True),
    )
    baseline = evaluate(model_int4, test_loader, device=device)
    baseline_top1 = baseline["top1"]
    logger.info(f"Uniform INT4 baseline: top1={baseline_top1:.2f}%")

    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    for sweep_b in args.sweep_bits:
        logger.info("=" * 60)
        logger.info(f"Sweeping single-module → {sweep_b}-bit  (rest 4-bit)")
        sweep_rows = []

        for idx, mod_name in enumerate(quant_modules):
            # Build map: everything 4-bit except this module
            bw = {n: 4 for n in quant_modules}
            bw[mod_name] = sweep_b

            avg_bits = compute_avg_bitwidth(bw, param_counts)

            model_q, _ = apply_mixed_precision_from_fp32(
                model_fp32, bw,
                per_channel=cfg.get("per_channel", False),
                symmetric=cfg.get("symmetric", True),
            )
            metrics = evaluate(model_q, test_loader, device=device)
            top1 = metrics["top1"]
            delta = top1 - baseline_top1

            sal_val = saliency.get(mod_name, 0.0)
            n_params = param_counts.get(mod_name, 0)

            logger.info(
                f"  [{idx+1}/{len(quant_modules)}] {mod_name:40s}  "
                f"top1={top1:6.2f}%  Δ={delta:+6.2f}%  "
                f"sal={sal_val:.4f}  params={n_params}"
            )

            sweep_rows.append({
                "module": mod_name,
                "sweep_bits": sweep_b,
                "top1": round(top1, 2),
                "top5": round(metrics["top5"], 2),
                "delta_top1": round(delta, 2),
                "avg_bitwidth": round(avg_bits, 4),
                "saliency": round(sal_val, 6),
                "num_params": n_params,
            })

        # Sort by delta (worst first)
        sweep_rows.sort(key=lambda r: r["delta_top1"])

        # CSV
        csv_path = out_metrics / f"module_fragility_int{sweep_b}.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sweep_rows[0].keys())
            writer.writeheader()
            writer.writerows(sweep_rows)
        logger.info(f"Saved CSV: {csv_path}")

        # Bar plot (top-20 worst)
        fig_path = str(out_figures / f"module_fragility_bar_int{sweep_b}.png")
        plot_fragility_bar(
            sweep_rows, output_path=fig_path,
            title=f"Single-Module Fragility (→ {sweep_b}-bit, rest 4-bit)",
            top_n=20,
        )
        logger.info(f"Saved bar plot: {fig_path}")

        # Scatter: saliency vs fragility
        scatter_path = str(out_figures / f"saliency_vs_fragility_int{sweep_b}.png")
        plot_saliency_vs_fragility(
            sweep_rows, output_path=scatter_path,
            title=f"Saliency vs Fragility ({sweep_b}-bit single-module)",
        )
        logger.info(f"Saved scatter plot: {scatter_path}")

        # Summary log
        logger.info(f"Top-5 most fragile modules ({sweep_b}-bit):")
        for r in sweep_rows[:5]:
            logger.info(f"  {r['module']:40s}  Δ={r['delta_top1']:+.2f}%  sal={r['saliency']:.4f}")

    # ── Runmeta ───────────────────────────────────────────────────
    runmeta = {
        "script": "module_fragility_sweep.py",
        "fp32_ckpt": args.fp32_ckpt,
        "saliency_json": args.saliency_json,
        "sweep_bits": args.sweep_bits,
        "baseline_top1": baseline_top1,
        "num_modules": len(quant_modules),
        "seed": args.seed,
        "num_eval_images": args.num_eval_images,
        "timestamp": datetime.now().isoformat(),
    }
    with open(out_metrics / "module_fragility_runmeta.json", "w") as f:
        json.dump(runmeta, f, indent=2)

    logger.info("Module fragility sweep complete.")


if __name__ == "__main__":
    main()
