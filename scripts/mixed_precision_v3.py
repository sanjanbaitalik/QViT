#!/usr/bin/env python
"""Mixed-precision v3: candidate-filtered, 4↔3 (and 4↔3↔2) policies.

Modes:
  * budget_downgrade_4to3     – downgrade candidates from 4→3-bit
  * budget_multilevel_4to3to2 – 4→3 then safe subset 3→2
  * downgrade_from_int4       – downgrade bottom-K candidates to alt_bits

Protected modules (default: head) are never downgraded.
Include / exclude regex filters control which modules are candidates.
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
    filter_modules,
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
    p = argparse.ArgumentParser(description="Mixed-precision v3 (filtered, 3-bit)")
    p.add_argument("--config", type=str,
                   default="configs/cifar100_deit_tiny_ptq_int4.yaml")
    p.add_argument("--fp32_ckpt", type=str,
                   default="outputs/checkpoints/deit_tiny_fp32.pth")
    p.add_argument("--saliency_json", type=str,
                   default="outputs/metrics/bit_saliency_int4.json")
    p.add_argument("--mode", type=str, default="budget_downgrade_4to3",
                   choices=["budget_downgrade_4to3",
                            "budget_multilevel_4to3to2",
                            "downgrade_from_int4"])
    p.add_argument("--K_list", type=int, nargs="+",
                   default=[0, 5, 10, 20, 30, 40])
    p.add_argument("--target_avg_bits_list", type=float, nargs="+",
                   default=[3.9, 3.75, 3.5, 3.25, 3.0])
    p.add_argument("--include_regex", type=str,
                   default=r"attn\.proj$|mlp\.fc1$|mlp\.fc2$")
    p.add_argument("--exclude_regex", type=str,
                   default=r"attn\.qkv$")
    p.add_argument("--protected_modules", type=str, nargs="+",
                   default=["head"])
    p.add_argument("--alt_bits", type=int, default=2,
                   help="Target bitwidth for downgrade_from_int4 mode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_eval_images", type=int, default=0,
                   help="0 = full test set")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.device:
        overrides["device"] = args.device
    cfg = load_config(args.config, overrides)
    set_seed(args.seed)

    logger = setup_logger("mp_v3", log_file=cfg.get("log_file"))
    logger.info(f"Mixed-precision v3 | mode={args.mode} seed={args.seed}")
    logger.info(f"  include_regex={args.include_regex}")
    logger.info(f"  exclude_regex={args.exclude_regex}")
    logger.info(f"  protected={args.protected_modules}")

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

    candidates = filter_modules(
        quant_modules,
        include_regex=args.include_regex,
        exclude_regex=args.exclude_regex,
        protected=args.protected_modules,
    )
    logger.info(f"Quantisable modules: {len(quant_modules)}")
    logger.info(f"Downgrade candidates ({len(candidates)}): {candidates}")

    # ── Saliency ──────────────────────────────────────────────────
    saliency = load_saliency(args.saliency_json)
    ranked = rank_modules(saliency)
    logger.info("Saliency ranking (top-10):")
    for name, score in ranked[:10]:
        logger.info(f"  {name}: {score:.4f}")

    # ── Helper ────────────────────────────────────────────────────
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

        changed = {n: b for n, b in bw_map.items() if b < 4}
        bits_used = sorted(set(bw_map.values()))

        logger.info(
            f"[{policy_name}] avg={avg_bits:.3f}  top1={top1:.2f}%  "
            f"top5={top5:.2f}%  size={size_kb:.1f}kb  "
            f"bits_used={bits_used}  downgraded={len(changed)}"
        )
        if changed:
            for n, b in sorted(changed.items()):
                logger.info(f"    {n} → {b}-bit")

        row = {
            "policy": policy_name,
            "mode": args.mode,
            "avg_bitwidth": round(avg_bits, 4),
            "top1": round(top1, 2),
            "top5": round(top5, 2),
            "model_size_kb": round(size_kb, 1),
            "num_downgraded": len(changed),
            "bits_used": str(bits_used),
            "downgraded_modules": ";".join(f"{n}={b}" for n, b in sorted(changed.items())),
        }
        if extra:
            row.update(extra)
        rows.append(row)

    # ══════════════════════════════════════════════════════════════
    #  Baselines
    # ══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("Baseline: uniform INT4")
    _eval("uniform_int4", uniform_bitwidth_map(quant_modules, 4))

    logger.info("=" * 60)
    logger.info("Baseline: uniform INT3")
    _eval("uniform_int3", uniform_bitwidth_map(quant_modules, 3))

    logger.info("=" * 60)
    logger.info("Baseline: uniform INT2")
    _eval("uniform_int2", uniform_bitwidth_map(quant_modules, 2))

    # ══════════════════════════════════════════════════════════════
    #  Mode-specific sweeps
    # ══════════════════════════════════════════════════════════════
    if args.mode == "downgrade_from_int4":
        for k in args.K_list:
            logger.info("=" * 60)
            bw = make_bitwidth_map_from_saliency(
                saliency, quant_modules, mode="downgrade_from_int4",
                K_or_budget=k,
                default_bits=4, alt_bits=args.alt_bits,
                param_counts=param_counts,
                include_regex=args.include_regex,
                exclude_regex=args.exclude_regex,
                protected_modules=args.protected_modules,
            )
            _eval(f"downgrade_K={k}", bw, extra={"K": k})

    else:  # budget modes
        for target in args.target_avg_bits_list:
            logger.info("=" * 60)
            bw = make_bitwidth_map_from_saliency(
                saliency, quant_modules, mode=args.mode,
                K_or_budget=target,
                default_bits=4, alt_bits=args.alt_bits,
                param_counts=param_counts,
                include_regex=args.include_regex,
                exclude_regex=args.exclude_regex,
                protected_modules=args.protected_modules,
            )
            _eval(f"{args.mode}_{target:.2f}", bw, extra={"target_avg_bits": target})

    # ── Save ──────────────────────────────────────────────────────
    out_metrics = Path(cfg.output_dir) / "metrics"
    out_figures = Path(cfg.output_dir) / "figures"
    out_metrics.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_metrics / "mixed_precision_v3_results.csv"
    all_keys = sorted({k for r in rows for k in r.keys()})
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    logger.info(f"CSV: {csv_path}")

    # JSON
    json_path = out_metrics / "mixed_precision_v3_summary.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    logger.info(f"JSON: {json_path}")

    # Plot
    fig_path = str(out_figures / "acc_vs_avgbits_v3.png")
    plot_accuracy_vs_avgbits(
        rows, output_path=fig_path,
        title=f"Accuracy vs Avg Bitwidth ({args.mode})",
    )
    logger.info(f"Plot: {fig_path}")

    # Runmeta
    runmeta = {
        "script": "mixed_precision_v3.py",
        "mode": args.mode,
        "fp32_ckpt": args.fp32_ckpt,
        "saliency_json": args.saliency_json,
        "include_regex": args.include_regex,
        "exclude_regex": args.exclude_regex,
        "protected_modules": args.protected_modules,
        "seed": args.seed,
        "num_eval_images": args.num_eval_images,
        "timestamp": datetime.now().isoformat(),
    }
    runmeta_path = out_metrics / "mixed_precision_v3_runmeta.json"
    with open(runmeta_path, "w") as f:
        json.dump(runmeta, f, indent=2)
    logger.info(f"Runmeta: {runmeta_path}")

    logger.info("Mixed-precision v3 experiment complete.")


if __name__ == "__main__":
    main()
