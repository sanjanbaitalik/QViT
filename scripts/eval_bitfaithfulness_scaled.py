#!/usr/bin/env python
"""Scaled faithfulness evaluation: >=1024 images, 3 seeds,
mean ± std curves for Ours / Random / Magnitude baselines."""

import argparse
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
from src.xai.bitgrad import compute_bitgrad
from src.eval.faithfulness import (
    aggregate_seed_results,
    run_faithfulness_scaled,
    save_scaled_results,
    select_indices,
)
from src.vis.plots import plot_faithfulness_scaled


def parse_args():
    parser = argparse.ArgumentParser(description="Scaled faithfulness evaluation")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model_ckpt", type=str, default=None,
                        help="Quantised checkpoint (INT4 PTQ or QAT)")
    parser.add_argument("--num_images", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--k_list", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Mini-batch size for BitGrad computation")
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)

    logger = setup_logger("faith_scaled", log_file=cfg.get("log_file"))
    logger.info(f"Scaled faithfulness | num_images={args.num_images} seeds={args.seeds}")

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

    # ── Run per-seed ──────────────────────────────────────────────
    all_seed_results = {}
    indices_record = {}

    for seed in args.seeds:
        logger.info(f"{'='*60}")
        logger.info(f"Seed {seed}")
        set_seed(seed)

        # Record selected indices for reproducibility
        indices = select_indices(len(test_loader.dataset), args.num_images, seed)
        indices_record[seed] = indices
        logger.info(f"  Selected {len(indices)} test indices (first 5: {indices[:5]})")

        results = run_faithfulness_scaled(
            model=model,
            test_loader=test_loader,
            explainer_fn=compute_bitgrad,
            k_list=args.k_list,
            num_images=args.num_images,
            seed=seed,
            num_bits=num_bits,
            signed=True,
            symmetric=cfg.get("symmetric", True),
            per_channel=cfg.get("per_channel", False),
            layers=cfg.get("layers", "all"),
            device=device,
            quant_meta=quant_meta,
            batch_size=args.batch_size,
        )

        all_seed_results[seed] = results

        # Log per-seed summary
        for method, rows in results.items():
            last = rows[-1]
            logger.info(f"  {method}: k={last['k']}  Δlogit={last['delta_logit']:.4f}  "
                        f"changed={last['class_changed_frac']:.4f}")

    # ── Aggregate ─────────────────────────────────────────────────
    agg = aggregate_seed_results(all_seed_results)

    # ── Save ──────────────────────────────────────────────────────
    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    raw_csv, agg_csv = save_scaled_results(
        all_seed_results, agg,
        output_dir=str(out_metrics),
        prefix="faithfulness_scaled",
    )
    logger.info(f"Saved raw CSV: {raw_csv}")
    logger.info(f"Saved agg CSV: {agg_csv}")

    # Save indices for reproducibility
    indices_path = out_metrics / "faithfulness_scaled_indices.json"
    with open(indices_path, "w") as f:
        json.dump({str(k): v for k, v in indices_record.items()}, f)
    logger.info(f"Saved indices: {indices_path}")

    # Save run metadata
    runmeta = {
        "model_ckpt": str(ckpt_path),
        "num_images": args.num_images,
        "seeds": args.seeds,
        "k_list": args.k_list,
        "num_bits": num_bits,
        "timestamp": datetime.now().isoformat(),
    }
    runmeta_path = out_metrics / "faithfulness_scaled_runmeta.json"
    with open(runmeta_path, "w") as f:
        json.dump(runmeta, f, indent=2)
    logger.info(f"Saved runmeta: {runmeta_path}")

    # ── Plot ──────────────────────────────────────────────────────
    fig_path = str(out_figures / f"faithfulness_scaled_int{num_bits}.png")
    plot_faithfulness_scaled(
        agg,
        output_path=fig_path,
        title=f"Bit-Flip Faithfulness (INT{num_bits}, N={args.num_images}, "
              f"{len(args.seeds)} seeds)",
    )
    logger.info(f"Saved plot: {fig_path}")

    # ── Final summary ─────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Seed-aggregated summary:")
    for method, rows in agg.items():
        logger.info(f"  {method}:")
        for r in rows:
            logger.info(f"    k={r['k']:4d}  Δlogit={r['mean_delta_logit']:.4f}±{r['std_delta_logit']:.4f}  "
                        f"changed={r['mean_class_changed']:.4f}±{r['std_class_changed']:.4f}")

    logger.info("Scaled faithfulness evaluation complete.")


if __name__ == "__main__":
    main()
