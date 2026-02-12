"""Faithfulness evaluation utilities – wraps bitflip experiments into
a structured evaluation pipeline with CSV output."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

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
