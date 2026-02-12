#!/usr/bin/env python
"""Evaluate bit-flip faithfulness: flip top-k bits and measure impact."""

import argparse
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
from src.xai.bitgrad import compute_bitgrad
from src.eval.faithfulness import run_faithfulness_eval
from src.vis.plots import plot_faithfulness_curves


def parse_args():
    parser = argparse.ArgumentParser(description="Bit-flip faithfulness evaluation")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--k_list", type=int, nargs="+", default=None)
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    if args.k_list:
        overrides["k_list"] = args.k_list
    cfg = load_config(args.config, overrides)
    set_seed(cfg.seed)

    logger = setup_logger("eval_bitfaith", log_file=cfg.get("log_file"))
    logger.info(f"Config: {dict(cfg)}")

    device = cfg.device if torch.cuda.is_available() else "cpu"
    num_bits = cfg.get("num_bits", 4)
    k_list = cfg.get("k_list", [1, 2, 4, 8, 16, 32, 64])

    # Data
    _, test_loader = get_cifar100_loaders(
        data_root=cfg.data_root,
        batch_size=min(args.num_samples, cfg.batch_size),
        num_workers=cfg.num_workers,
        img_size=cfg.img_size,
    )

    # Model
    model = create_vit(
        model_name=cfg.model, num_classes=cfg.num_classes,
        pretrained=False, img_size=cfg.img_size,
    )

    ckpt_path = args.checkpoint or cfg.get("checkpoint_path")
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    quant_meta = ckpt.get("quant_meta", None)
    logger.info(f"Loaded checkpoint from {ckpt_path}")

    # Gather samples
    images_list, targets_list = [], []
    count = 0
    for imgs, tgts in test_loader:
        images_list.append(imgs)
        targets_list.append(tgts)
        count += imgs.size(0)
        if count >= args.num_samples:
            break
    batch = torch.cat(images_list, dim=0)[:args.num_samples]
    targets = torch.cat(targets_list, dim=0)[:args.num_samples]

    logger.info(f"Computing BitGrad on {batch.shape[0]} samples...")
    saliency_dict = compute_bitgrad(
        model=model,
        batch=batch,
        target="pred",
        layers=cfg.get("layers", "all"),
        num_bits=num_bits,
        signed=True,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
        device=device,
        quant_meta=quant_meta,
    )

    logger.info(f"Running faithfulness evaluation with k_list={k_list}")
    out_dir = str(Path(cfg.output_dir) / "metrics")
    results = run_faithfulness_eval(
        model=model,
        batch=batch,
        labels=targets,
        saliency_dict=saliency_dict,
        k_list=k_list,
        num_bits=num_bits,
        signed=True,
        symmetric=cfg.get("symmetric", True),
        per_channel=cfg.get("per_channel", False),
        layers=cfg.get("layers", "all"),
        device=device,
        quant_meta=quant_meta,
        output_dir=out_dir,
    )

    # Plot
    fig_dir = Path(cfg.output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_faithfulness_curves(
        results,
        output_path=str(fig_dir / f"faithfulness_int{num_bits}.png"),
        title=f"Bit-Flip Faithfulness (INT{num_bits})",
    )
    logger.info(f"Saved faithfulness curves to {fig_dir}/faithfulness_int{num_bits}.png")

    # Print summary
    for method, rows in results.items():
        logger.info(f"  {method}:")
        for r in rows:
            logger.info(f"    k={r['k']:4d}  Δlogit={r['delta_logit']:.4f}  "
                        f"Δconf={r['delta_conf']:.4f}  class_changed={r['class_changed_frac']:.4f}")

    logger.info("Done.")


if __name__ == "__main__":
    main()
