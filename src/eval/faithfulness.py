"""Faithfulness evaluation utilities – wraps bitflip experiments into
a structured evaluation pipeline with CSV output.

Extended for multi-seed, large-scale evaluation with mean ± std aggregation.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from ..xai.bitflip import bitflip_topk


def run_faithfulness_eval(
    model: nn.Module,
    batch: torch.Tensor,
    labels: torch.Tensor,
    saliency_dict: Dict[str, Dict[str, torch.Tensor]],
    k_list: List[int],
    num_bits: int = 4,
    signed: bool = True,
    symmetric: bool = True,
    per_channel: bool = False,
    layers: str = "all",
    device: str = "cuda",
    quant_meta: Optional[dict] = None,
    output_dir: str = "./outputs/metrics",
) -> Dict[str, List[dict]]:
    """Run bit-flip faithfulness evaluation and save results.

    Parameters
    ----------
    (see :func:`bitflip_topk` for most parameters)
    output_dir : str
        Directory for CSV / JSON outputs.

    Returns
    -------
    results : dict  with keys ``'ours'``, ``'random'``, ``'magnitude'``.
    """
    results = bitflip_topk(
        model=model,
        batch=batch,
        labels=labels,
        saliency_dict=saliency_dict,
        k_list=k_list,
        num_bits=num_bits,
        signed=signed,
        symmetric=symmetric,
        per_channel=per_channel,
        layers=layers,
        device=device,
        quant_meta=quant_meta,
        baselines=True,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── CSV ───────────────────────────────────────────────────────
    csv_path = out / "faithfulness.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "k", "delta_logit", "delta_conf", "class_changed_frac"])
        for method, rows in results.items():
            for r in rows:
                writer.writerow([method, r["k"], r["delta_logit"], r["delta_conf"], r["class_changed_frac"]])

    # ── JSON ──────────────────────────────────────────────────────
    json_path = out / "faithfulness.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


# ── Scaled faithfulness (multi-seed, large-N) ────────────────────────

def select_indices(dataset_size: int, num_images: int, seed: int) -> List[int]:
    """Deterministically sample *num_images* indices from a dataset.

    Parameters
    ----------
    dataset_size : int
        Total number of samples in the dataset.
    num_images : int
        Number of samples to select.
    seed : int
        Random seed for reproducible sampling.

    Returns
    -------
    list of int
        Sorted list of selected indices.
    """
    rng = random.Random(seed)
    indices = rng.sample(range(dataset_size), min(num_images, dataset_size))
    return sorted(indices)


def _collect_images(
    test_loader: DataLoader,
    indices: List[int],
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collect images and labels at specific indices from a loader's dataset."""
    dataset = test_loader.dataset
    imgs, labs = [], []
    for idx in indices:
        img, lab = dataset[idx]
        imgs.append(img)
        labs.append(lab)
    return torch.stack(imgs), torch.tensor(labs, dtype=torch.long)


def run_faithfulness_scaled(
    model: nn.Module,
    test_loader: DataLoader,
    explainer_fn,
    k_list: List[int],
    num_images: int = 1024,
    seed: int = 0,
    num_bits: int = 4,
    signed: bool = True,
    symmetric: bool = True,
    per_channel: bool = False,
    layers: str = "all",
    device: str = "cuda",
    quant_meta: Optional[dict] = None,
    batch_size: int = 64,
) -> Dict[str, List[dict]]:
    """Run faithfulness evaluation on *num_images* test samples.

    To avoid OOM the images are processed in mini-batches for the
    explainer (BitGrad).  Bitflip evaluation is done on the full
    selected set.

    Parameters
    ----------
    model : nn.Module
    test_loader : DataLoader
    explainer_fn : callable
        ``(model, batch, **kw) -> saliency_dict``  e.g. ``compute_bitgrad``.
    k_list : list of int
    num_images : int
    seed : int
    batch_size : int
        Mini-batch size for the explainer pass.

    Returns
    -------
    results : dict  keys ``'ours'``, ``'random'``, ``'magnitude'``
    """
    dataset = test_loader.dataset
    indices = select_indices(len(dataset), num_images, seed)

    # Collect data
    images, labels = _collect_images(test_loader, indices, device="cpu")

    # Compute saliency in mini-batches and merge
    merged_saliency: Dict[str, Dict[str, torch.Tensor]] = {}
    n = images.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = images[start:end]
        sal = explainer_fn(
            model=model,
            batch=batch,
            target="pred",
            layers=layers,
            num_bits=num_bits,
            signed=signed,
            symmetric=symmetric,
            per_channel=per_channel,
            device=device,
            quant_meta=quant_meta,
        )
        if not merged_saliency:
            merged_saliency = {k: {sk: sv.clone() for sk, sv in v.items()} for k, v in sal.items()}
        else:
            for layer, d in sal.items():
                for sk, sv in d.items():
                    if layer in merged_saliency and sk in merged_saliency[layer]:
                        merged_saliency[layer][sk] = merged_saliency[layer][sk] + sv
                    else:
                        if layer not in merged_saliency:
                            merged_saliency[layer] = {}
                        merged_saliency[layer][sk] = sv.clone()

    # Run bitflip faithfulness on the full set
    results = bitflip_topk(
        model=model,
        batch=images,
        labels=labels,
        saliency_dict=merged_saliency,
        k_list=k_list,
        num_bits=num_bits,
        signed=signed,
        symmetric=symmetric,
        per_channel=per_channel,
        layers=layers,
        device=device,
        quant_meta=quant_meta,
        baselines=True,
    )

    return results


def aggregate_seed_results(
    all_seed_results: Dict[int, Dict[str, List[dict]]],
) -> Dict[str, List[dict]]:
    """Aggregate faithfulness results across seeds.

    Parameters
    ----------
    all_seed_results : dict
        ``{seed: {method: [row_per_k, ...]}}``

    Returns
    -------
    agg : dict
        ``{method: [{k, mean_delta_logit, std_delta_logit,
                      mean_delta_conf, std_delta_conf,
                      mean_class_changed, std_class_changed}, ...]}``
    """
    seeds = sorted(all_seed_results.keys())
    methods = list(next(iter(all_seed_results.values())).keys())

    agg: Dict[str, List[dict]] = {}

    for method in methods:
        # Gather per-k arrays across seeds
        k_vals = [r["k"] for r in all_seed_results[seeds[0]][method]]
        rows_out = []
        for ki, k in enumerate(k_vals):
            dl = [all_seed_results[s][method][ki]["delta_logit"] for s in seeds]
            dc = [all_seed_results[s][method][ki]["delta_conf"] for s in seeds]
            cc = [all_seed_results[s][method][ki]["class_changed_frac"] for s in seeds]

            rows_out.append({
                "k": k,
                "mean_delta_logit": float(np.mean(dl)),
                "std_delta_logit": float(np.std(dl)),
                "mean_delta_conf": float(np.mean(dc)),
                "std_delta_conf": float(np.std(dc)),
                "mean_class_changed": float(np.mean(cc)),
                "std_class_changed": float(np.std(cc)),
            })
        agg[method] = rows_out

    return agg


def save_scaled_results(
    all_seed_results: Dict[int, Dict[str, List[dict]]],
    agg: Dict[str, List[dict]],
    output_dir: str,
    prefix: str = "faithfulness_scaled",
) -> Tuple[str, str]:
    """Save raw per-seed and seed-aggregated CSVs.

    Returns
    -------
    (raw_csv_path, agg_csv_path)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Raw CSV
    raw_path = out / f"{prefix}_raw.csv"
    with open(raw_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "method", "k", "delta_logit", "delta_conf", "class_changed_frac"])
        for seed, results in sorted(all_seed_results.items()):
            for method, rows in results.items():
                for r in rows:
                    writer.writerow([
                        seed, method, r["k"],
                        r["delta_logit"], r["delta_conf"], r["class_changed_frac"],
                    ])

    # Aggregated CSV
    agg_path = out / f"{prefix}_seed_agg.csv"
    with open(agg_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "method", "k",
            "mean_delta_logit", "std_delta_logit",
            "mean_delta_conf", "std_delta_conf",
            "mean_class_changed", "std_class_changed",
        ])
        for method, rows in agg.items():
            for r in rows:
                writer.writerow([
                    method, r["k"],
                    r["mean_delta_logit"], r["std_delta_logit"],
                    r["mean_delta_conf"], r["std_delta_conf"],
                    r["mean_class_changed"], r["std_class_changed"],
                ])

    return str(raw_path), str(agg_path)
