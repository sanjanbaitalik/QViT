#!/usr/bin/env python
"""Quantisation-Aware Training (QAT): fine-tune a model with fake-quantised weights."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import setup_logger
from src.utils.io import load_checkpoint, save_checkpoint
from src.data.cifar import get_cifar100_loaders
from src.models.vit import create_vit
from src.quant.fake_quant import FakeQuantModule
from src.eval.metrics import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Quantisation-Aware Training")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    cfg = load_config(args.config, overrides)
    set_seed(cfg.seed)

    logger = setup_logger("qat", log_file=cfg.get("log_file"))
    logger.info(f"Config: {dict(cfg)}")

    device = cfg.device if torch.cuda.is_available() else "cpu"

    # Data
    train_loader, test_loader = get_cifar100_loaders(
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
    fp32_path = cfg.get("fp32_checkpoint")
    if fp32_path and Path(fp32_path).exists():
        ckpt = load_checkpoint(fp32_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        logger.info(f"Loaded FP32 checkpoint from {fp32_path}")

    # Wrap with fake quant
    num_bits = cfg.get("num_bits", 4)
    fq_model = FakeQuantModule(
        model,
        num_bits=num_bits,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
    ).to(device)

    # Optimizer + scheduler
    optimizer = AdamW(fq_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()
    warmup_epochs = cfg.get("warmup_epochs", 2)

    best_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        fq_model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        if epoch <= warmup_epochs:
            lr_scale = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = cfg.lr * lr_scale

        t0 = time.time()
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = fq_model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += logits.argmax(1).eq(targets).sum().item()
            total += images.size(0)

        if epoch > warmup_epochs:
            scheduler.step()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total
        elapsed = time.time() - t0

        val_metrics = evaluate(fq_model, test_loader, device=device)

        logger.info(
            f"Epoch {epoch}/{cfg.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"val_top1={val_metrics['top1']:.2f}%  time={elapsed:.1f}s"
        )

        if val_metrics["top1"] > best_acc:
            best_acc = val_metrics["top1"]
            # Save inner model state dict
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": fq_model.module.state_dict(),
                    "best_acc": best_acc,
                    "config": dict(cfg),
                },
                cfg.checkpoint_path,
            )
            logger.info(f"  ✓ Saved best QAT checkpoint (top1={best_acc:.2f}%)")

    logger.info(f"QAT complete. Best val top-1: {best_acc:.2f}%")

    summary_dir = Path(cfg.output_dir) / "metrics"
    summary_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_dir / f"qat_int{num_bits}_summary.json", "w") as f:
        json.dump({"best_top1": best_acc, "epochs": cfg.epochs, "num_bits": num_bits}, f, indent=2)


if __name__ == "__main__":
    main()
