#!/usr/bin/env python
"""Train a DeiT-Tiny (or any timm ViT) on CIFAR-100 in FP32."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ── project imports ──────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import setup_logger
from src.utils.io import save_checkpoint
from src.data.cifar import get_cifar100_loaders
from src.models.vit import create_vit
from src.eval.metrics import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Train FP32 ViT on CIFAR-100")
    parser.add_argument("--config", type=str, default="configs/cifar100_deit_tiny_fp32.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # Build overrides from CLI
    overrides = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    cfg = load_config(args.config, overrides)
    set_seed(cfg.seed)

    logger = setup_logger("train_fp32", log_file=cfg.get("log_file"))
    logger.info(f"Config: {dict(cfg)}")

    device = cfg.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # Data
    train_loader, test_loader = get_cifar100_loaders(
        data_root=cfg.data_root,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        img_size=cfg.img_size,
    )
    logger.info(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    # Model
    model = create_vit(
        model_name=cfg.model,
        num_classes=cfg.num_classes,
        pretrained=cfg.get("pretrained", True),
        img_size=cfg.img_size,
    ).to(device)

    # Optimizer + scheduler
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    # Warmup (linear)
    warmup_epochs = cfg.get("warmup_epochs", 5)

    best_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        # Simple linear warmup
        if epoch <= warmup_epochs:
            lr_scale = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = cfg.lr * lr_scale

        t0 = time.time()
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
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

        # Evaluate
        val_metrics = evaluate(model, test_loader, device=device)

        logger.info(
            f"Epoch {epoch}/{cfg.epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.2f}%  "
            f"val_loss={val_metrics['loss']:.4f}  val_top1={val_metrics['top1']:.2f}%  "
            f"val_top5={val_metrics['top5']:.2f}%  "
            f"time={elapsed:.1f}s"
        )

        # Save best
        if val_metrics["top1"] > best_acc:
            best_acc = val_metrics["top1"]
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "best_acc": best_acc,
                    "config": dict(cfg),
                },
                cfg.checkpoint_path,
            )
            logger.info(f"  ✓ Saved best checkpoint (top1={best_acc:.2f}%)")

    logger.info(f"Training complete. Best val top-1: {best_acc:.2f}%")

    # Save final summary
    summary_dir = Path(cfg.output_dir) / "metrics"
    summary_dir.mkdir(parents=True, exist_ok=True)
    with open(summary_dir / "train_fp32_summary.json", "w") as f:
        json.dump({"best_top1": best_acc, "epochs": cfg.epochs, "seed": cfg.seed}, f, indent=2)


if __name__ == "__main__":
    main()
