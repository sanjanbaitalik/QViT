# Q-ViT: Bit-Level Explainability for Quantized Vision Transformers

Research prototype for **"Bit-Level Explainability in Quantized Vision Transformers"** — quantify and visualise decision saliency of *individual bit-planes* of quantised weights (INT4 / INT2), evaluate faithfulness via bit-flip tests, and optionally use saliency to drive mixed-precision allocation.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Full pipeline (FP32 → PTQ → Explain → Evaluate)

```bash
python scripts/run_all.py --device cuda --epochs_fp32 50 --num_samples 128
```

Or run each step individually:

### 3. Individual commands

**Train FP32 baseline:**
```bash
python scripts/train_fp32.py --config configs/cifar100_deit_tiny_fp32.yaml
```

**Post-Training Quantisation (PTQ) — INT4:**
```bash
python scripts/quantize_ptq.py --config configs/cifar100_deit_tiny_ptq_int4.yaml
```

**Post-Training Quantisation (PTQ) — INT2:**
```bash
python scripts/quantize_ptq.py --config configs/cifar100_deit_tiny_ptq_int2.yaml
```

**BitGrad explainability:**
```bash
python scripts/explain_bits.py --config configs/cifar100_deit_tiny_ptq_int4.yaml --num_samples 128
```

**Bit-flip faithfulness evaluation:**
```bash
python scripts/eval_bitfaithfulness.py --config configs/cifar100_deit_tiny_ptq_int4.yaml --k_list 1 2 4 8 16 32 64
```

**QAT fine-tuning (optional):**
```bash
python scripts/train_qat.py --config configs/cifar100_deit_tiny_qat_int4.yaml
```

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── configs/                          # YAML configuration files
│   ├── cifar100_deit_tiny_fp32.yaml
│   ├── cifar100_deit_tiny_ptq_int4.yaml
│   ├── cifar100_deit_tiny_ptq_int2.yaml
│   ├── cifar100_deit_tiny_qat_int4.yaml
│   └── cifar100_deit_tiny_qat_int2.yaml
├── scripts/                          # Runnable entry points
│   ├── train_fp32.py                 # Train FP32 baseline
│   ├── quantize_ptq.py              # Post-Training Quantisation
│   ├── train_qat.py                 # Quantisation-Aware Training
│   ├── explain_bits.py              # BitGrad bit-level explainability
│   ├── eval_bitfaithfulness.py      # Faithfulness evaluation
│   └── run_all.py                   # Full pipeline orchestrator
├── src/
│   ├── utils/
│   │   ├── seed.py                  # Reproducibility (torch, numpy, random)
│   │   ├── io.py                    # Checkpoint save/load
│   │   ├── config.py                # YAML config loader
│   │   └── logging.py               # Console + file logger
│   ├── data/
│   │   ├── cifar.py                 # CIFAR-100 data loaders
│   │   └── transforms.py           # Train/test augmentation pipelines
│   ├── models/
│   │   ├── vit.py                   # ViT/DeiT creation via timm
│   │   └── wrappers.py             # Introspection wrapper (hooks, named modules)
│   ├── quant/
│   │   ├── observers.py             # Min/max observers for calibration
│   │   ├── uniform_affine.py        # Uniform affine quantisation primitives
│   │   ├── fake_quant.py            # FakeQuant modules for QAT (STE)
│   │   ├── bitpack.py              # int↔bits conversion, bit flipping
│   │   └── ptq.py                   # PTQ calibration + weight quantisation flow
│   ├── xai/
│   │   ├── bitgrad.py               # BitGrad: per-bit gradient saliency
│   │   ├── bitflip.py               # BitFlip: top-k bit perturbation
│   │   ├── aggregation.py           # Saliency aggregation (per-layer, global, heatmap)
│   │   └── patch_saliency.py        # Patch-level saliency (gradient + rollout)
│   ├── eval/
│   │   ├── faithfulness.py          # Faithfulness evaluation pipeline
│   │   ├── drift.py                 # Perception drift (FP32 vs quantised)
│   │   └── metrics.py              # Standard eval (top-1, top-5, loss)
│   └── vis/
│       ├── plots.py                 # Bit saliency bars, heatmaps, faithfulness curves
│       └── figures.py               # Patch saliency overlays, drift comparison
└── outputs/                         # Generated artifacts
    ├── checkpoints/                 # Model checkpoints (.pth)
    ├── logs/                        # Training/eval logs
    ├── metrics/                     # JSON/CSV/NPZ results
    └── figures/                     # PNG plots and heatmaps
```

## Output Artifacts

| File | Description |
|------|-------------|
| `outputs/checkpoints/deit_tiny_fp32.pth` | FP32 trained checkpoint |
| `outputs/checkpoints/deit_tiny_ptq_int4.pth` | PTQ INT4 checkpoint (with `quant_meta`) |
| `outputs/checkpoints/deit_tiny_ptq_int2.pth` | PTQ INT2 checkpoint |
| `outputs/metrics/bit_saliency_int4.json` | Per-layer bit saliency (INT4) |
| `outputs/metrics/bit_saliency_int4.npz` | Raw saliency arrays |
| `outputs/metrics/faithfulness.csv` | Bit-flip impact table |
| `outputs/metrics/faithfulness.json` | Structured faithfulness results |
| `outputs/metrics/summary.json` | Pipeline run summary |
| `outputs/figures/bit_heatmap_int4.png` | Layer × bit saliency heatmap |
| `outputs/figures/bit_saliency_bar_int4.png` | Bit-plane saliency bar chart |
| `outputs/figures/faithfulness_int4.png` | Faithfulness curves (ours vs baselines) |

## Method Overview

### BitGrad
For each quantised `nn.Linear` layer, weights are decomposed into bit-plane proxies:

$$\hat{w} = s \cdot \sum_{b=0}^{B-1} 2^b \cdot \beta_b$$

(with two's-complement sign handling on the MSB). The gradient of the target logit w.r.t. each $\beta_b$ gives a per-weight, per-bit saliency score. Aggregated over all weights in a layer, this produces a bit-plane importance ranking.

### Faithfulness
We validate saliency by flipping the top-$k$ most salient bits and measuring:
- **Δ target logit** (larger = more faithful)
- **Δ confidence** in the predicted class
- **Fraction of class changes**

Compared against **random** and **magnitude** baselines.

## Configuration

All configs use YAML format. Defaults are defined in `src/utils/config.py` and can be overridden by config files or CLI arguments (CLI takes highest priority).

Key parameters:
- `num_bits`: 4 or 2
- `symmetric`: symmetric quantisation (default: true)
- `per_channel`: per-output-channel scales (default: false)
- `layers`: `"all"` or comma-separated layer name prefixes

## Reproducibility

All scripts use a fixed seed (default: 42) via `src/utils/seed.py`. CUDA deterministic mode is enabled. Results are reproducible within reasonable floating-point noise.

## Hardware

Designed for a single GPU (tested on RTX 3070 8 GB). CPU fallback is automatic when CUDA is unavailable. For large-scale runs, reduce `--num_samples` or `--batch_size` as needed.
