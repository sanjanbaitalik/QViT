"""Aggregation utilities for bit-level saliency maps."""

from __future__ import annotations

from typing import Dict

import torch


def aggregate_bit_saliency(
    result: Dict[str, Dict[str, torch.Tensor]],
    num_bits: int,
) -> Dict[str, torch.Tensor]:
    """Reduce per-layer full saliency to a single ``[num_bits]`` vector
    per layer (sum of absolute values over all weight positions).

    Parameters
    ----------
    result : dict
        Output of :func:`compute_bitgrad`.
    num_bits : int

    Returns
    -------
    agg : dict  mapping layer_name → Tensor ``[num_bits]``.
    """
    agg: Dict[str, torch.Tensor] = {}
    for name, d in result.items():
        if "bit_saliency" in d:
            agg[name] = d["bit_saliency"]
        elif "bit_saliency_full" in d:
            full = d["bit_saliency_full"]
            dims = list(range(full.ndim - 1))
            agg[name] = full.abs().sum(dim=dims)
    return agg


def global_bit_saliency(
    result: Dict[str, Dict[str, torch.Tensor]],
    num_bits: int,
) -> torch.Tensor:
    """Aggregate across *all* layers → single ``[num_bits]`` vector."""
    agg = aggregate_bit_saliency(result, num_bits)
    stacked = torch.stack(list(agg.values()), dim=0)
    return stacked.sum(dim=0)


def heatmap_matrix(
    result: Dict[str, Dict[str, torch.Tensor]],
    num_bits: int,
) -> tuple:
    """Return a 2-D matrix suitable for a *layers × bits* heatmap.

    Returns
    -------
    matrix : Tensor ``[num_layers, num_bits]``
    layer_names : list[str]
    """
    agg = aggregate_bit_saliency(result, num_bits)
    layer_names = list(agg.keys())
    matrix = torch.stack([agg[n] for n in layer_names], dim=0)
    return matrix, layer_names
