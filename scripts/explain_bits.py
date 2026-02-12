#!/usr/bin/env python
"""Run BitGrad explainability on a quantised model and produce bit-level
saliency maps (heatmaps, JSON, bar charts)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.utils.seed import set_seed
from src.utils.logging import setup_logger
from src.utils.io import load_checkpoint
from src.data.cifar import get_cifar100_loaders
from src.models.vit import create_vit
from src.xai.bitgrad import compute_bitgrad
from src.xai.aggregation import aggregate_bit_saliency, heatmap_matrix
from src.vis.plots import plot_bit_saliency_bar, plot_bit_heatmap


def parse_args():
    parser = argparse.ArgumentParser(description="Bit-level explainability (BitGrad)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Override checkpoint path from config")
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
    cfg = load_config(args.config, overrides)
    set_seed(cfg.seed)

    logger = setup_logger("explain_bits", log_file=cfg.get("log_file"))
    logger.info(f"Config: {dict(cfg)}")

    device = cfg.device if torch.cuda.is_available() else "cpu"
    num_bits = cfg.get("num_bits", 4)

    # Data (test set)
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

    # Load checkpoint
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

    logger.info(f"Running BitGrad on {batch.shape[0]} samples, {num_bits}-bit")

    # Compute BitGrad
    result = compute_bitgrad(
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

    logger.info(f"BitGrad computed for {len(result)} layers")

    # Aggregate
    agg = aggregate_bit_saliency(result, num_bits)
    matrix, layer_names = heatmap_matrix(result, num_bits)

    # ── Save outputs ─────────────────────────────────────────────
    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # JSON summary
    json_out = {}
    for name, sal in agg.items():
        json_out[name] = sal.tolist()
    with open(out_metrics / f"bit_saliency_int{num_bits}.json", "w") as f:
        json.dump(json_out, f, indent=2)
    logger.info(f"Saved bit saliency JSON to {out_metrics / f'bit_saliency_int{num_bits}.json'}")

    # Heatmap
    plot_bit_heatmap(
        matrix, layer_names, num_bits,
        output_path=str(out_figures / f"bit_heatmap_int{num_bits}.png"),
        title=f"Layer × Bit Saliency (INT{num_bits})",
    )
    logger.info(f"Saved heatmap to {out_figures / f'bit_heatmap_int{num_bits}.png'}")

    # Bar chart (first 6 layers)
    plot_bit_saliency_bar(
        agg, num_bits,
        output_path=str(out_figures / f"bit_saliency_bar_int{num_bits}.png"),
        title=f"Bit-Plane Saliency (INT{num_bits})",
    )
    logger.info(f"Saved bar chart to {out_figures / f'bit_saliency_bar_int{num_bits}.png'}")

    # Save raw numpy arrays
    np.savez(
        str(out_metrics / f"bit_saliency_int{num_bits}.npz"),
        matrix=matrix.numpy(),
        layer_names=np.array(layer_names),
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()
