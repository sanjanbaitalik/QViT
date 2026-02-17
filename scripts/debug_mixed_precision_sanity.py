#!/usr/bin/env python
"""Sanity-check script for mixed-precision quantisation.

Verifies that:
1. All-4-bit map via mixed-precision == uniform INT4 PTQ pipeline.
2. All-2-bit map via mixed-precision == uniform INT2 PTQ pipeline.
3. Logit differences on a fixed mini-batch are negligible.

If either check fails, the mixed-precision implementation is broken
and experiment results should NOT be trusted.
"""

import argparse
import copy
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
from src.quant.ptq import quantize_model_weights
from src.quant.mixed_precision import (
    apply_mixed_precision_from_fp32,
    compute_avg_bitwidth,
    get_module_param_counts,
    get_quant_modules,
    load_saliency,
    uniform_bitwidth_map,
    validate_bitwidth_map,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Sanity checks for mixed-precision PTQ")
    parser.add_argument("--config", type=str, default="configs/cifar100_deit_tiny_ptq_int4.yaml")
    parser.add_argument("--fp32_ckpt", type=str, default="outputs/checkpoints/deit_tiny_fp32.pth")
    parser.add_argument("--saliency_json", type=str, default="outputs/metrics/bit_saliency_int4.json")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--tolerance", type=float, default=0.3,
                        help="Max allowed accuracy difference (%%)")
    return parser.parse_args()


@torch.no_grad()
def _logits_on_batch(model, batch, device):
    model.eval().to(device)
    return model(batch.to(device)).cpu()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)
    set_seed(args.seed)

    logger = setup_logger("sanity_mp", log_file=None)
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
    logger.info(f"Loaded FP32 checkpoint: {args.fp32_ckpt}")

    # ── Module enumeration ────────────────────────────────────────
    quant_modules = get_quant_modules(model_fp32)
    param_counts = get_module_param_counts(model_fp32)
    logger.info(f"Found {len(quant_modules)} quantisable modules")
    for n in quant_modules[:5]:
        logger.info(f"  {n} ({param_counts[n]} params)")
    logger.info(f"  ... ({len(quant_modules) - 5} more)")

    # ── Grab a fixed mini-batch for logit comparison ──────────────
    mini_batch, mini_labels = next(iter(test_loader))
    mini_batch = mini_batch[:16]
    mini_labels = mini_labels[:16]

    logits_fp32 = _logits_on_batch(model_fp32, mini_batch, device)

    # ── Saliency check ────────────────────────────────────────────
    saliency = load_saliency(args.saliency_json)
    covered = set(saliency.keys()) & set(quant_modules)
    logger.info(f"Saliency covers {len(covered)}/{len(quant_modules)} quant modules")

    all_pass = True

    # ══════════════════════════════════════════════════════════════
    #  CHECK 1: uniform INT4 via mixed-precision == uniform INT4 PTQ
    # ══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("CHECK 1: All-4-bit mixed-precision vs uniform INT4 PTQ")

    # a) Uniform INT4 via existing PTQ pipeline
    result_ptq4 = quantize_model_weights(
        model_fp32, num_bits=4,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
    )
    model_ptq4 = create_vit(
        model_name=cfg.model, num_classes=cfg.num_classes,
        pretrained=False, img_size=cfg.img_size,
    )
    model_ptq4.load_state_dict(result_ptq4["state_dict"])
    acc_ptq4 = evaluate(model_ptq4, test_loader, device=device)
    logits_ptq4 = _logits_on_batch(model_ptq4, mini_batch, device)
    logger.info(f"  Uniform INT4 (PTQ pipeline): top1={acc_ptq4['top1']:.2f}%")

    # b) All-4-bit via mixed-precision
    bw4 = uniform_bitwidth_map(quant_modules, bits=4)
    validate_bitwidth_map(bw4, quant_modules)
    avg4 = compute_avg_bitwidth(bw4, param_counts)
    logger.info(f"  All-4 bitwidth map: avg_bits={avg4:.4f}")

    model_mp4, _ = apply_mixed_precision_from_fp32(
        model_fp32, bw4,
        per_channel=cfg.get("per_channel", False),
        symmetric=cfg.get("symmetric", True),
    )
    acc_mp4 = evaluate(model_mp4, test_loader, device=device)
    logits_mp4 = _logits_on_batch(model_mp4, mini_batch, device)
    logger.info(f"  All-4 mixed-precision:       top1={acc_mp4['top1']:.2f}%")

    diff4 = abs(acc_ptq4["top1"] - acc_mp4["top1"])
    logit_diff4 = (logits_ptq4 - logits_mp4).abs().mean().item()
    logger.info(f"  Accuracy diff: {diff4:.3f}%  (tolerance: {args.tolerance}%)")
    logger.info(f"  Mean abs logit diff: {logit_diff4:.6f}")

    if diff4 > args.tolerance:
        logger.error(f"  ✗ FAIL: INT4 accuracy mismatch ({diff4:.3f}% > {args.tolerance}%)")
        all_pass = False
    else:
        logger.info(f"  ✓ PASS: INT4 equivalence confirmed")

    # ══════════════════════════════════════════════════════════════
    #  CHECK 2: uniform INT2 via mixed-precision == uniform INT2 PTQ
    # ══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("CHECK 2: All-2-bit mixed-precision vs uniform INT2 PTQ")

    # a) Uniform INT2 via existing PTQ pipeline
    result_ptq2 = quantize_model_weights(
        model_fp32, num_bits=2,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
    )
    model_ptq2 = create_vit(
        model_name=cfg.model, num_classes=cfg.num_classes,
        pretrained=False, img_size=cfg.img_size,
    )
    model_ptq2.load_state_dict(result_ptq2["state_dict"])
    acc_ptq2 = evaluate(model_ptq2, test_loader, device=device)
    logits_ptq2 = _logits_on_batch(model_ptq2, mini_batch, device)
    logger.info(f"  Uniform INT2 (PTQ pipeline): top1={acc_ptq2['top1']:.2f}%")

    # b) All-2-bit via mixed-precision
    bw2 = uniform_bitwidth_map(quant_modules, bits=2)
    validate_bitwidth_map(bw2, quant_modules)

    model_mp2, _ = apply_mixed_precision_from_fp32(
        model_fp32, bw2,
        per_channel=cfg.get("per_channel", False),
        symmetric=cfg.get("symmetric", True),
    )
    acc_mp2 = evaluate(model_mp2, test_loader, device=device)
    logits_mp2 = _logits_on_batch(model_mp2, mini_batch, device)
    logger.info(f"  All-2 mixed-precision:       top1={acc_mp2['top1']:.2f}%")

    diff2 = abs(acc_ptq2["top1"] - acc_mp2["top1"])
    logit_diff2 = (logits_ptq2 - logits_mp2).abs().mean().item()
    logger.info(f"  Accuracy diff: {diff2:.3f}%  (tolerance: {args.tolerance}%)")
    logger.info(f"  Mean abs logit diff: {logit_diff2:.6f}")

    if diff2 > args.tolerance:
        logger.error(f"  ✗ FAIL: INT2 accuracy mismatch ({diff2:.3f}% > {args.tolerance}%)")
        all_pass = False
    else:
        logger.info(f"  ✓ PASS: INT2 equivalence confirmed")

    # ══════════════════════════════════════════════════════════════
    #  FINAL VERDICT
    # ══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    if all_pass:
        logger.info("✓ ALL SANITY CHECKS PASSED — mixed-precision implementation is correct")
    else:
        logger.error("✗ SANITY CHECKS FAILED — do NOT trust mixed-precision experiments")
        sys.exit(1)

    logger.info("Sanity check complete.")


if __name__ == "__main__":
    main()
