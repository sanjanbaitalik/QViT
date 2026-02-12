#!/usr/bin/env python
"""Post-Training Quantisation: load FP32 checkpoint, calibrate, quantise weights,
evaluate, and save the quantised checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import setup_logger
from src.utils.io import load_checkpoint, save_checkpoint
from src.data.cifar import get_cifar100_loaders
from src.models.vit import create_vit
from src.quant.ptq import calibrate, quantize_model_weights
from src.eval.metrics import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Post-Training Quantisation")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    cfg = load_config(args.config, overrides)
    set_seed(cfg.seed)

    logger = setup_logger("ptq", log_file=cfg.get("log_file"))
    logger.info(f"Config: {dict(cfg)}")

    device = cfg.device if torch.cuda.is_available() else "cpu"

    # Data
    _, test_loader = get_cifar100_loaders(
        data_root=cfg.data_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        img_size=cfg.img_size,
    )
    # Calibration loader (reuse train set)
    from src.data.cifar import get_cifar100_loaders as _get
    cal_loader, _ = _get(
        data_root=cfg.data_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        img_size=cfg.img_size,
    )

    # Model
    model = create_vit(
        model_name=cfg.model, num_classes=cfg.num_classes,
        pretrained=False, img_size=cfg.img_size,
    )

    # Load FP32 checkpoint
    fp32_path = cfg.get("fp32_checkpoint", cfg.get("checkpoint_path"))
    ckpt = load_checkpoint(fp32_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    logger.info(f"Loaded FP32 checkpoint from {fp32_path}")

    # Evaluate FP32
    fp32_metrics = evaluate(model, test_loader, device=device)
    logger.info(f"FP32 → top1={fp32_metrics['top1']:.2f}%  top5={fp32_metrics['top5']:.2f}%")

    # Calibrate (optional for weight-only quant, but kept for BN stats)
    calibrate(model, cal_loader, num_batches=cfg.get("calibration_batches", 32), device=device)

    # Quantise weights
    num_bits = cfg.get("num_bits", 4)
    result = quantize_model_weights(
        model,
        num_bits=num_bits,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
        layers=cfg.get("layers", "all"),
    )
    logger.info(f"Quantised {len(result['quant_meta'])} layers to INT{num_bits}")

    # Load quantised state dict into model and evaluate
    model.load_state_dict(result["state_dict"])
    q_metrics = evaluate(model, test_loader, device=device)
    logger.info(f"INT{num_bits} → top1={q_metrics['top1']:.2f}%  top5={q_metrics['top5']:.2f}%")

    # Save
    save_checkpoint(
        {
            "state_dict": result["state_dict"],
            "quant_meta": result["quant_meta"],
            "config": result["config"],
            "fp32_metrics": fp32_metrics,
            "quant_metrics": q_metrics,
        },
        cfg.checkpoint_path,
    )
    logger.info(f"Saved quantised checkpoint to {cfg.checkpoint_path}")

    # Summary
    summary_dir = Path(cfg.output_dir) / "metrics"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "num_bits": num_bits,
        "fp32_top1": fp32_metrics["top1"],
        "quant_top1": q_metrics["top1"],
        "delta_top1": fp32_metrics["top1"] - q_metrics["top1"],
    }
    with open(summary_dir / f"ptq_int{num_bits}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
