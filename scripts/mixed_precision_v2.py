#!/usr/bin/env python
"""Mixed-precision v2 experiment: saliency-guided bitwidth allocation.

Modes:
  * downgrade_from_int4 – start all 4-bit, downgrade bottom-K (least-salient)
    modules to 2-bit.  Recommended because uniform INT4 works well.
  * upgrade_from_int2   – start all 2-bit, upgrade top-K (most-salient)
    modules to 4-bit.
  * budget_downgrade    – start all 4-bit, greedily downgrade least-salient
    modules until avg_bitwidth ≤ target.

All quantisation is performed from **FP32 weights** per-module.
"""

import argparse
import csv
import json
import sys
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
    make_bitwidth_map_from_saliency,
    model_size_proxy,
    rank_modules,
    uniform_bitwidth_map,
    validate_bitwidth_map,
)
from src.vis.plots import plot_accuracy_vs_avgbits


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mixed-precision v2 (quantise from FP32)")
    parser.add_argument("--config", type=str,
                        default="configs/cifar100_deit_tiny_ptq_int4.yaml")
    parser.add_argument("--fp32_ckpt", type=str,
                        default="outputs/checkpoints/deit_tiny_fp32.pth")
    parser.add_argument("--saliency_json", type=str,
                        default="outputs/metrics/bit_saliency_int4.json")
    parser.add_argument("--mode", type=str, default="downgrade_from_int4",
                        choices=["downgrade_from_int4", "upgrade_from_int2",
                                 "budget_downgrade"])
    parser.add_argument("--K_list", type=int, nargs="+",
                        default=[0, 5, 10, 20, 30, 40])
    parser.add_argument("--target_avg_bits_list", type=float, nargs="+",
                        default=[3.75, 3.5, 3.0, 2.75, 2.5, 2.25])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_eval_images", type=int, default=0,
                        help="0 = full test set; else use first N images")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)
    set_seed(args.seed)

    logger = setup_logger("mp_v2", log_file=cfg.get("log_file"))
    logger.info(f"Mixed-precision v2 | mode={args.mode} seed={args.seed}")
    logger.info(f"Saliency: {args.saliency_json}")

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

    # ── Saliency ──────────────────────────────────────────────────
    saliency = load_saliency(args.saliency_json)
    ranked = rank_modules(saliency)
    logger.info("Saliency ranking (top-10):")
    for name, score in ranked[:10]:
        logger.info(f"  {name}: {score:.4f}")

    # ── Helper to evaluate a single setting ───────────────────────
    rows = []

    def _eval(policy_name: str, bw_map: dict, extra: dict = None):
        validate_bitwidth_map(bw_map, quant_modules)
        avg_bits = compute_avg_bitwidth(bw_map, param_counts)
        size_kb = model_size_proxy(bw_map, param_counts)

        model_q, _ = apply_mixed_precision_from_fp32(
            model_fp32, bw_map,
            per_channel=cfg.get("per_channel", False),
            symmetric=cfg.get("symmetric", True),
        )
        metrics = evaluate(model_q, test_loader, device=device)
        top1, top5 = metrics["top1"], metrics["top5"]

        # Count changed modules
        if args.mode == "downgrade_from_int4":
            changed = [n for n, b in bw_map.items() if b < 4]
            label = "downgraded"
        elif args.mode == "upgrade_from_int2":
            changed = [n for n, b in bw_map.items() if b > 2]
            label = "upgraded"
        else:
            changed = [n for n, b in bw_map.items() if b < 4]
            label = "downgraded"

        logger.info(
            f"[{policy_name}] avg_bits={avg_bits:.3f}  top1={top1:.2f}%  "
            f"top5={top5:.2f}%  size={size_kb:.1f}kb  "
            f"{label}={len(changed)} modules"
        )
        if changed:
            logger.info(f"  {label} modules: {changed}")

        row = {
            "policy": policy_name,
            "mode": args.mode,
            "avg_bitwidth": round(avg_bits, 4),
            "top1": round(top1, 2),
            "top5": round(top5, 2),
            "model_size_kb": round(size_kb, 1),
            "num_changed": len(changed),
            "changed_modules": ";".join(changed),
        }
        if extra:
            row.update(extra)
        rows.append(row)

    # ══════════════════════════════════════════════════════════════
    #  Always include uniform baselines
    # ══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("Baseline: uniform INT4")
    bw4 = uniform_bitwidth_map(quant_modules, 4)
    _eval("uniform_int4", bw4)

    logger.info("=" * 60)
    logger.info("Baseline: uniform INT2")
    bw2 = uniform_bitwidth_map(quant_modules, 2)
    _eval("uniform_int2", bw2)

    # ══════════════════════════════════════════════════════════════
    #  Mode-specific sweeps
    # ══════════════════════════════════════════════════════════════
    if args.mode in ("downgrade_from_int4", "upgrade_from_int2"):
        default_bits = 4 if args.mode == "downgrade_from_int4" else 2
        alt_bits = 2 if args.mode == "downgrade_from_int4" else 4

        for k in args.K_list:
            logger.info("=" * 60)
            logger.info(f"Mode={args.mode}  K={k}")
            bw = make_bitwidth_map_from_saliency(
                saliency, quant_modules, mode=args.mode,
                K_or_budget=k,
                default_bits=default_bits, alt_bits=alt_bits,
                param_counts=param_counts,
            )
            _eval(f"{args.mode}_K={k}", bw, extra={"K": k})

    elif args.mode == "budget_downgrade":
        for target in args.target_avg_bits_list:
            logger.info("=" * 60)
            logger.info(f"Mode=budget_downgrade  target_avg={target}")
            bw = make_bitwidth_map_from_saliency(
                saliency, quant_modules, mode="budget_downgrade",
                K_or_budget=target,
                default_bits=4, alt_bits=2,
                param_counts=param_counts,
            )
            _eval(f"budget_{target:.2f}", bw, extra={"target_avg_bits": target})

    # ── Save outputs ──────────────────────────────────────────────
    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_metrics / "mixed_precision_v2_results.csv"
    all_keys = sorted({k for r in rows for k in r.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    logger.info(f"CSV: {csv_path}")

    # JSON
    json_path = out_metrics / "mixed_precision_v2_summary.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    logger.info(f"JSON: {json_path}")

    # Plot
    fig_path = str(out_figures / "acc_vs_avgbits_v2.png")
    plot_accuracy_vs_avgbits(
        rows, output_path=fig_path,
        title=f"Accuracy vs Avg Bitwidth ({args.mode})",
    )
    logger.info(f"Plot: {fig_path}")

    # ── Sanity log ────────────────────────────────────────────────
    logger.info("=" * 60)
    int4_row = next((r for r in rows if r["policy"] == "uniform_int4"), None)
    int2_row = next((r for r in rows if r["policy"] == "uniform_int2"), None)
    if int4_row and int2_row:
        logger.info(f"Endpoints: INT4={int4_row['top1']}%  INT2={int2_row['top1']}%")

    logger.info("Mixed-precision v2 experiment complete.")


if __name__ == "__main__":
    main()
