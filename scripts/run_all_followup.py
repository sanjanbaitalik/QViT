#!/usr/bin/env python
"""Run all follow-up experiments (v3):
  0. Sanity check: mixed-precision equivalence
  1. Mixed-precision v3 (budget_downgrade_4to3)
  2. Module fragility sweep (INT2 + INT3)
  3. Bit-flip protection experiment
  4. Scaled faithfulness evaluation (>=1024 images, 3 seeds)
  5. (Optional) Bit-plane impact via real flips
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def run_cmd(cmd: list, description: str) -> int:
    """Run a subprocess and stream output."""
    print(f"\n{'='*60}")
    print(f"▶ {description}")
    print(f"  cmd: {' '.join(cmd)}")
    print(f"{'='*60}")

    t0 = time.time()
    result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent.parent))
    elapsed = time.time() - t0
    status = "✓" if result.returncode == 0 else "✗"
    print(f"{status} {description} finished in {elapsed:.1f}s (exit code {result.returncode})")
    return result.returncode


def parse_args():
    parser = argparse.ArgumentParser(description="Run all follow-up experiments (v3)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip_sanity", action="store_true",
                        help="Skip mixed-precision sanity check")
    parser.add_argument("--skip_mixed_precision", action="store_true")
    parser.add_argument("--skip_fragility", action="store_true",
                        help="Skip module fragility sweep")
    parser.add_argument("--skip_protection", action="store_true",
                        help="Skip bit-flip protection experiment")
    parser.add_argument("--skip_faithfulness", action="store_true")
    parser.add_argument("--skip_bitplane", action="store_true",
                        help="Skip optional bit-plane impact analysis")
    parser.add_argument("--num_images_faith", type=int, default=1024)
    parser.add_argument("--num_images_bitplane", type=int, default=512)
    parser.add_argument("--num_images_protection", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return parser.parse_args()


def main():
    args = parse_args()
    py = sys.executable
    summary = {}
    seeds_str = [str(s) for s in args.seeds]

    # ── 0. Sanity Check ───────────────────────────────────────────
    if not args.skip_sanity:
        rc = run_cmd(
            [py, "scripts/debug_mixed_precision_sanity.py",
             "--fp32_ckpt", "outputs/checkpoints/deit_tiny_fp32.pth",
             "--saliency_json", "outputs/metrics/bit_saliency_int4.json",
             "--seed", "0",
             "--device", args.device],
            "Step 0: Mixed-precision sanity check (all-4/all-2 equivalence)",
        )
        summary["sanity_check"] = "ok" if rc == 0 else f"FAILED (rc={rc})"
        if rc != 0:
            print("\n⚠ Sanity check failed! Skipping mixed precision experiments.")
            args.skip_mixed_precision = True
    else:
        summary["sanity_check"] = "skipped"

    # ── 1. Mixed Precision v3 (budget_downgrade_4to3) ─────────────
    if not args.skip_mixed_precision:
        rc = run_cmd(
            [py, "scripts/mixed_precision_v3.py",
             "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
             "--fp32_ckpt", "outputs/checkpoints/deit_tiny_fp32.pth",
             "--saliency_json", "outputs/metrics/bit_saliency_int4.json",
             "--mode", "budget_downgrade_4to3",
             "--target_avg_bits_list", "3.9", "3.75", "3.5", "3.25", "3.0",
             "--include_regex", r"attn\.proj$|mlp\.fc1$|mlp\.fc2$",
             "--exclude_regex", r"attn\.qkv$",
             "--protected_modules", "head",
             "--seed", "0",
             "--device", args.device],
            "Step 1: Mixed-precision v3 (budget_downgrade_4to3)",
        )
        summary["mixed_precision_v3_4to3"] = "ok" if rc == 0 else f"failed (rc={rc})"
    else:
        summary["mixed_precision_v3_4to3"] = "skipped"

    # ── 2. Module Fragility Sweep ─────────────────────────────────
    if not args.skip_fragility:
        rc = run_cmd(
            [py, "scripts/module_fragility_sweep.py",
             "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
             "--fp32_ckpt", "outputs/checkpoints/deit_tiny_fp32.pth",
             "--saliency_json", "outputs/metrics/bit_saliency_int4.json",
             "--sweep_bits", "2", "3",
             "--seed", "0",
             "--device", args.device],
            "Step 2: Module fragility sweep (INT2 + INT3)",
        )
        summary["fragility_sweep"] = "ok" if rc == 0 else f"failed (rc={rc})"
    else:
        summary["fragility_sweep"] = "skipped"

    # ── 3. Bit-flip Protection ────────────────────────────────────
    if not args.skip_protection:
        rc = run_cmd(
            [py, "scripts/eval_bitflip_protection.py",
             "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
             "--fp32_ckpt", "outputs/checkpoints/deit_tiny_fp32.pth",
             "--saliency_json", "outputs/metrics/bit_saliency_int4.json",
             "--num_images", str(args.num_images_protection),
             "--seeds"] + seeds_str + [
             "--ber_list", "1e-7", "1e-6", "1e-5", "1e-4",
             "--protect_frac_list", "0.0", "0.001", "0.005", "0.01", "0.02", "0.05",
             "--protection_scope", "module",
             "--device", args.device],
            "Step 3: Bit-flip protection (saliency vs random)",
        )
        summary["bitflip_protection"] = "ok" if rc == 0 else f"failed (rc={rc})"
    else:
        summary["bitflip_protection"] = "skipped"

    # ── 4. Faithfulness Scaled ────────────────────────────────────
    if not args.skip_faithfulness:
        rc = run_cmd(
            [py, "scripts/eval_bitfaithfulness_scaled.py",
             "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
             "--model_ckpt", "outputs/checkpoints/deit_tiny_ptq_int4.pth",
             "--num_images", str(args.num_images_faith),
             "--seeds"] + seeds_str + [
             "--k_list", "1", "2", "4", "8", "16", "32", "64", "128",
             "--device", args.device],
            f"Step 4: Faithfulness scaled (N={args.num_images_faith}, "
            f"{len(args.seeds)} seeds)",
        )
        summary["faithfulness_scaled"] = "ok" if rc == 0 else f"failed (rc={rc})"
    else:
        summary["faithfulness_scaled"] = "skipped"

    # ── 5. Bit-plane Impact (optional) ────────────────────────────
    if not args.skip_bitplane:
        rc = run_cmd(
            [py, "scripts/bitplane_flip_impact.py",
             "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
             "--model_ckpt", "outputs/checkpoints/deit_tiny_ptq_int4.pth",
             "--num_images", str(args.num_images_bitplane),
             "--seeds"] + seeds_str + [
             "--k", "64",
             "--device", args.device],
            f"Step 5 (optional): Bit-plane impact "
            f"(N={args.num_images_bitplane})",
        )
        summary["bitplane_impact"] = "ok" if rc == 0 else f"failed (rc={rc})"
    else:
        summary["bitplane_impact"] = "skipped"

    # ── Summary ───────────────────────────────────────────────────
    summary_path = Path("outputs/metrics/followup_v3_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("Follow-up v3 Experiment Summary")
    print(f"{'='*60}")
    for step, status in summary.items():
        print(f"  {step}: {status}")
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
