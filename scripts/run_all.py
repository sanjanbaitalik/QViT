#!/usr/bin/env python
"""Orchestrate the full pipeline: FP32 → PTQ → Explain → Evaluate."""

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
    parser = argparse.ArgumentParser(description="Run full pipeline")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs_fp32", type=int, default=50)
    parser.add_argument("--num_samples", type=int, default=128)
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip FP32 training if checkpoint exists")
    parser.add_argument("--skip_qat", action="store_true",
                        help="Skip QAT (optional step)")
    return parser.parse_args()


def main():
    args = parse_args()
    py = sys.executable
    summary = {}

    # ── 1. Train FP32 ────────────────────────────────────────────
    fp32_ckpt = Path("outputs/checkpoints/deit_tiny_fp32.pth")
    if args.skip_train and fp32_ckpt.exists():
        print(f"Skipping FP32 training – checkpoint exists: {fp32_ckpt}")
        summary["train_fp32"] = "skipped"
    else:
        rc = run_cmd(
            [py, "scripts/train_fp32.py",
             "--config", "configs/cifar100_deit_tiny_fp32.yaml",
             "--device", args.device,
             "--epochs", str(args.epochs_fp32)],
            "Step 1: Train FP32 baseline",
        )
        summary["train_fp32"] = "ok" if rc == 0 else f"failed (rc={rc})"
        if rc != 0:
            print("FP32 training failed. Aborting.")
            sys.exit(1)

    # ── 2. PTQ INT4 ──────────────────────────────────────────────
    rc = run_cmd(
        [py, "scripts/quantize_ptq.py",
         "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
         "--device", args.device],
        "Step 2a: PTQ → INT4",
    )
    summary["ptq_int4"] = "ok" if rc == 0 else f"failed (rc={rc})"

    # ── 3. PTQ INT2 ──────────────────────────────────────────────
    rc = run_cmd(
        [py, "scripts/quantize_ptq.py",
         "--config", "configs/cifar100_deit_tiny_ptq_int2.yaml",
         "--device", args.device],
        "Step 2b: PTQ → INT2",
    )
    summary["ptq_int2"] = "ok" if rc == 0 else f"failed (rc={rc})"

    # ── 4. Explain INT4 ─────────────────────────────────────────
    rc = run_cmd(
        [py, "scripts/explain_bits.py",
         "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
         "--num_samples", str(args.num_samples),
         "--device", args.device],
        "Step 3a: BitGrad explain (INT4)",
    )
    summary["explain_int4"] = "ok" if rc == 0 else f"failed (rc={rc})"

    # ── 5. Explain INT2 ─────────────────────────────────────────
    rc = run_cmd(
        [py, "scripts/explain_bits.py",
         "--config", "configs/cifar100_deit_tiny_ptq_int2.yaml",
         "--num_samples", str(args.num_samples),
         "--device", args.device],
        "Step 3b: BitGrad explain (INT2)",
    )
    summary["explain_int2"] = "ok" if rc == 0 else f"failed (rc={rc})"

    # ── 6. Faithfulness INT4 ─────────────────────────────────────
    rc = run_cmd(
        [py, "scripts/eval_bitfaithfulness.py",
         "--config", "configs/cifar100_deit_tiny_ptq_int4.yaml",
         "--num_samples", str(min(args.num_samples, 64)),
         "--device", args.device,
         "--k_list", "1", "2", "4", "8", "16", "32", "64"],
        "Step 4: Faithfulness evaluation (INT4)",
    )
    summary["faithfulness_int4"] = "ok" if rc == 0 else f"failed (rc={rc})"

    # ── 7. (Optional) QAT ────────────────────────────────────────
    if not args.skip_qat:
        rc = run_cmd(
            [py, "scripts/train_qat.py",
             "--config", "configs/cifar100_deit_tiny_qat_int4.yaml",
             "--device", args.device],
            "Step 5 (optional): QAT INT4",
        )
        summary["qat_int4"] = "ok" if rc == 0 else f"failed (rc={rc})"
    else:
        summary["qat_int4"] = "skipped"

    # ── Summary ──────────────────────────────────────────────────
    summary_path = Path("outputs/metrics/summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("Pipeline Summary")
    print(f"{'='*60}")
    for step, status in summary.items():
        print(f"  {step}: {status}")
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
