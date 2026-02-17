#!/usr/bin/env python
"""Mixed-precision experiment: demonstrate saliency-guided bitwidth
allocation recovers accuracy at lower average bitwidth than uniform INT4.

Policies evaluated:
  1. uniform_int2   – all modules at 2-bit
  2. uniform_int4   – all modules at 4-bit
  3. topk_modules   – top-K salient modules upgraded to 4-bit, rest 2-bit
  4. budgeted_avg   – upgrade modules until avg bitwidth <= target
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
    apply_mixed_precision_ptq,
    budgeted_bitwidth_map,
    compute_avg_bitwidth,
    load_saliency,
    model_size_proxy,
    rank_modules,
    topk_bitwidth_map,
    uniform_bitwidth_map,
)
from src.vis.plots import plot_accuracy_vs_avgbits


def parse_args():
    parser = argparse.ArgumentParser(description="Mixed-precision saliency experiment")
    parser.add_argument("--config", type=str, default="configs/cifar100_deit_tiny_ptq_int2.yaml")
    parser.add_argument("--fp32_ckpt", type=str, default="outputs/checkpoints/deit_tiny_fp32.pth")
    parser.add_argument("--saliency_json", type=str, default="outputs/metrics/bit_saliency_int2.json")
    parser.add_argument("--calib_size", type=int, default=512)
    parser.add_argument("--topk_list", type=int, nargs="+", default=[0, 1, 2, 5, 10, 20])
    parser.add_argument("--target_avg_bits_list", type=float, nargs="+", default=[2.25, 2.5, 3.0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _module_param_count(model):
    """Return param counts for all nn.Linear modules."""
    return {n: m.weight.numel() for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)
    set_seed(args.seed)

    logger = setup_logger("mixed_prec", log_file=cfg.get("log_file"))
    logger.info(f"Mixed-precision experiment | seed={args.seed}")
    logger.info(f"Saliency source: {args.saliency_json}")

    device = cfg.device if torch.cuda.is_available() else "cpu"

    # ── Data ──────────────────────────────────────────────────────
    train_loader, test_loader = get_cifar100_loaders(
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
    logger.info(f"Loaded FP32 checkpoint from {args.fp32_ckpt}")

    param_counts = _module_param_count(model_fp32)

    # ── Saliency ──────────────────────────────────────────────────
    saliency = load_saliency(args.saliency_json)
    ranked = rank_modules(saliency)
    logger.info("Module saliency ranking (top-10):")
    for name, score in ranked[:10]:
        logger.info(f"  {name}: {score:.6f}")

    # ── Collect results ───────────────────────────────────────────
    rows = []  # list of dicts for CSV

    def _eval_policy(policy_name: str, bw_map: dict, extra: dict = None):
        """Quantise, evaluate, record."""
        avg_bits = compute_avg_bitwidth(bw_map, param_counts)
        size_kb = model_size_proxy(bw_map, param_counts)

        model_q, _meta = apply_mixed_precision_ptq(
            model_fp32,
            calib_loader=train_loader,
            bitwidth_map=bw_map,
            per_channel=cfg.get("per_channel", False),
            symmetric=cfg.get("symmetric", True),
            calib_batches=cfg.get("calibration_batches", 32),
            device=device,
        )

        metrics = evaluate(model_q, test_loader, device=device)
        top1 = metrics["top1"]
        top5 = metrics["top5"]

        upgraded = [n for n, b in bw_map.items() if b > 2]
        logger.info(f"[{policy_name}] avg_bits={avg_bits:.3f}  top1={top1:.2f}%  "
                     f"top5={top5:.2f}%  size={size_kb:.1f}kb  "
                     f"upgraded={len(upgraded)} modules")

        row = {
            "policy": policy_name,
            "avg_bitwidth": round(avg_bits, 4),
            "top1": round(top1, 2),
            "top5": round(top5, 2),
            "model_size_kb": round(size_kb, 1),
            "num_upgraded": len(upgraded),
            "upgraded_modules": ";".join(upgraded) if upgraded else "",
        }
        if extra:
            row.update(extra)
        rows.append(row)
        return row

    # 1) Uniform INT2
    logger.info("=" * 60)
    logger.info("Policy: uniform_int2")
    bw2 = uniform_bitwidth_map(model_fp32, bits=2)
    _eval_policy("uniform_int2", bw2)

    # 2) Uniform INT4
    logger.info("=" * 60)
    logger.info("Policy: uniform_int4")
    bw4 = uniform_bitwidth_map(model_fp32, bits=4)
    _eval_policy("uniform_int4", bw4)

    # 3) Top-K upgrades
    for k in args.topk_list:
        logger.info("=" * 60)
        logger.info(f"Policy: topk_modules  K={k}")
        bw = topk_bitwidth_map(model_fp32, saliency, k=k, default_bits=2, upgrade_bits=4)
        _eval_policy(f"topk_K={k}", bw, extra={"K": k})

    # 4) Budgeted average bits
    for target in args.target_avg_bits_list:
        logger.info("=" * 60)
        logger.info(f"Policy: budgeted_avg_bits  target={target}")
        bw = budgeted_bitwidth_map(model_fp32, saliency, target_avg_bits=target,
                                    default_bits=2, upgrade_bits=4)
        _eval_policy(f"budget_{target:.2f}", bw, extra={"target_avg_bits": target})

    # ── Save outputs ──────────────────────────────────────────────
    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_metrics / "mixed_precision_results.csv"
    fieldnames = list(rows[0].keys())
    # Ensure all rows have same keys
    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())
    fieldnames = sorted(all_keys)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    logger.info(f"Saved CSV: {csv_path}")

    # JSON summary
    json_path = out_metrics / "mixed_precision_summary.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    logger.info(f"Saved JSON: {json_path}")

    # Plot: accuracy vs avg bitwidth
    plot_accuracy_vs_avgbits(
        rows,
        output_path=str(out_figures / "acc_vs_avgbits.png"),
        title="Accuracy vs Average Bitwidth (Mixed Precision)",
    )
    logger.info(f"Saved plot: {out_figures / 'acc_vs_avgbits.png'}")

    # ── Sanity checks ─────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Sanity checks:")
    int2_row = next((r for r in rows if r["policy"] == "uniform_int2"), None)
    k0_row = next((r for r in rows if r["policy"] == "topk_K=0"), None)
    if int2_row and k0_row:
        logger.info(f"  uniform_int2 top1={int2_row['top1']}  topk_K=0 top1={k0_row['top1']}  "
                     f"(should match)")
    int4_row = next((r for r in rows if r["policy"] == "uniform_int4"), None)
    max_k_row = max((r for r in rows if r["policy"].startswith("topk_K=")),
                    key=lambda r: r.get("K", 0), default=None)
    if int4_row and max_k_row:
        logger.info(f"  uniform_int4 top1={int4_row['top1']}  topk_K={max_k_row.get('K')} "
                     f"top1={max_k_row['top1']}  (should approach INT4)")

    logger.info("Mixed-precision experiment complete.")


if __name__ == "__main__":
    main()
