"""BitFlip experiments – measure the effect of flipping top-k salient bits.

Extended with plane-restricted flip utilities for bit-plane impact analysis.
"""

from __future__ import annotations

import copy
import random as stdlib_random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..quant.uniform_affine import quantize_tensor
from ..quant.bitpack import int_to_bits, bits_to_int


def _get_quant_info(
    model: nn.Module,
    num_bits: int,
    symmetric: bool,
    per_channel: bool,
    layers: str,
    device: str,
    quant_meta: Optional[dict] = None,
) -> Dict[str, dict]:
    """Quantise (or re-use) weights and return per-layer metadata."""
    info: Dict[str, dict] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if layers != "all" and not any(name.startswith(p.strip()) for p in layers.split(",")):
            continue
        if quant_meta is not None and name in quant_meta:
            q_int = quant_meta[name]["q_int"].to(device)
            scale = quant_meta[name]["scale"].to(device)
        else:
            q_int, scale, _, _ = quantize_tensor(
                mod.weight.data, num_bits, symmetric, per_channel
            )
            q_int = q_int.to(device)
            scale = scale.to(device)
        info[name] = {"q_int": q_int, "scale": scale, "module": mod}
    return info


def _dequantize(q_int: torch.Tensor, scale: torch.Tensor, num_bits: int, signed: bool) -> torch.Tensor:
    bits = int_to_bits(q_int, num_bits, signed=signed)
    powers = (2.0 ** torch.arange(num_bits, device=q_int.device, dtype=torch.float32))
    if signed:
        powers[-1] = -powers[-1]
    return (bits.float() * powers).sum(-1) * scale


def _build_global_ranking(
    saliency_dict: Dict[str, Dict[str, torch.Tensor]],
    quant_info: Dict[str, dict],
    num_bits: int,
) -> List[Tuple[str, int, int, float]]:
    """Build a globally sorted list of (layer_name, flat_idx, bit_idx, score)
    in *descending* saliency order.
    """
    entries: List[Tuple[str, int, int, float]] = []
    for layer_name, sal in saliency_dict.items():
        full = sal["bit_saliency_full"]  # [*w_shape, num_bits]
        flat = full.reshape(-1, num_bits)
        for wi in range(flat.shape[0]):
            for bi in range(num_bits):
                entries.append((layer_name, wi, bi, flat[wi, bi].item()))
    entries.sort(key=lambda t: t[3], reverse=True)
    return entries


def _build_random_ranking(
    quant_info: Dict[str, dict],
    num_bits: int,
) -> List[Tuple[str, int, int, float]]:
    """Random baseline ranking."""
    import random
    entries: List[Tuple[str, int, int, float]] = []
    for layer_name, meta in quant_info.items():
        n_elems = meta["q_int"].numel()
        for wi in range(n_elems):
            for bi in range(num_bits):
                entries.append((layer_name, wi, bi, random.random()))
    random.shuffle(entries)
    return entries


def _build_magnitude_ranking(
    quant_info: Dict[str, dict],
    num_bits: int,
) -> List[Tuple[str, int, int, float]]:
    """Magnitude heuristic: bits of the largest |w| weights first, MSB first."""
    entries: List[Tuple[str, int, int, float]] = []
    for layer_name, meta in quant_info.items():
        w_abs = meta["q_int"].abs().float().view(-1)
        for wi in range(w_abs.shape[0]):
            for bi in range(num_bits - 1, -1, -1):  # MSB first
                score = w_abs[wi].item() * (2.0 ** bi)
                entries.append((layer_name, wi, bi, score))
    entries.sort(key=lambda t: t[3], reverse=True)
    return entries


@torch.no_grad()
def bitflip_topk(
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
    baselines: bool = True,
) -> Dict[str, List[dict]]:
    """Flip top-k bits ranked by *saliency_dict* and measure impact.

    Returns
    -------
    results : dict
        ``results['ours']``, ``results['random']``, ``results['magnitude']``
        each a list of dicts (one per k) with keys:
        ``k``, ``delta_logit``, ``delta_conf``, ``class_changed_frac``.
    """
    model = copy.deepcopy(model).to(device).eval()
    batch = batch.to(device)
    labels = labels.to(device)

    quant_info = _get_quant_info(model, num_bits, symmetric, per_channel, layers, device, quant_meta)

    # Baseline forward
    logits_orig = model(batch)
    conf_orig = torch.softmax(logits_orig, dim=-1)
    pred_orig = logits_orig.argmax(dim=-1)
    target_logit_orig = logits_orig.gather(1, pred_orig.unsqueeze(1)).squeeze(1)
    target_conf_orig = conf_orig.gather(1, pred_orig.unsqueeze(1)).squeeze(1)

    rankings = {"ours": _build_global_ranking(saliency_dict, quant_info, num_bits)}
    if baselines:
        rankings["random"] = _build_random_ranking(quant_info, num_bits)
        rankings["magnitude"] = _build_magnitude_ranking(quant_info, num_bits)

    results: Dict[str, List[dict]] = {}

    for method_name, ranking in rankings.items():
        method_results: List[dict] = []
        for k in k_list:
            # Deep-copy quant_info for this k
            flipped_info = {}
            for ln, meta in quant_info.items():
                flipped_info[ln] = {"q_int": meta["q_int"].clone(), "scale": meta["scale"], "module": meta["module"]}

            # Flip top-k bits
            actual_k = min(k, len(ranking))
            for i in range(actual_k):
                ln, wi, bi, _ = ranking[i]
                if ln not in flipped_info:
                    continue
                q = flipped_info[ln]["q_int"]
                q_flat = q.view(-1)
                elem = q_flat[wi].unsqueeze(0)
                bits = int_to_bits(elem, num_bits, signed=signed)
                bits[..., bi] = 1 - bits[..., bi]
                q_flat[wi] = bits_to_int(bits, num_bits, signed=signed).squeeze(0)

            # Rebuild model with flipped weights
            m_flip = copy.deepcopy(model).to(device).eval()
            for ln, fi in flipped_info.items():
                parts = ln.split(".")
                parent = m_flip
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                linear = getattr(parent, parts[-1])
                w_new = _dequantize(fi["q_int"], fi["scale"], num_bits, signed)
                linear.weight.data.copy_(w_new)

            logits_flip = m_flip(batch)
            conf_flip = torch.softmax(logits_flip, dim=-1)
            pred_flip = logits_flip.argmax(dim=-1)
            target_logit_flip = logits_flip.gather(1, pred_orig.unsqueeze(1)).squeeze(1)
            target_conf_flip = conf_flip.gather(1, pred_orig.unsqueeze(1)).squeeze(1)

            delta_logit = (target_logit_orig - target_logit_flip).mean().item()
            delta_conf = (target_conf_orig - target_conf_flip).mean().item()
            class_changed = (pred_flip != pred_orig).float().mean().item()

            method_results.append({
                "k": k,
                "delta_logit": delta_logit,
                "delta_conf": delta_conf,
                "class_changed_frac": class_changed,
            })

        results[method_name] = method_results

    return results


# ── Plane-restricted bitflip utilities ───────────────────────────────

def _build_plane_ranking(
    quant_info: Dict[str, dict],
    num_bits: int,
    target_plane: int,
    mode: str = "random",
    saliency_dict: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
) -> List[Tuple[str, int, int, float]]:
    """Build a ranking of bit positions restricted to a single bit-plane.

    Parameters
    ----------
    target_plane : int
        Only positions with ``bit_index == target_plane`` are included.
    mode : str
        ``'random'`` – random order within the plane.
        ``'saliency'`` – descending saliency within the plane (requires
        *saliency_dict*).

    Returns
    -------
    List of (layer_name, flat_idx, bit_idx, score)
    """
    entries: List[Tuple[str, int, int, float]] = []

    if mode == "saliency" and saliency_dict is not None:
        for layer_name, sal in saliency_dict.items():
            full = sal["bit_saliency_full"]  # [*w_shape, num_bits]
            flat = full.reshape(-1, num_bits)
            for wi in range(flat.shape[0]):
                entries.append((layer_name, wi, target_plane,
                                flat[wi, target_plane].item()))
        entries.sort(key=lambda t: t[3], reverse=True)
    else:
        for layer_name, meta in quant_info.items():
            n_elems = meta["q_int"].numel()
            for wi in range(n_elems):
                entries.append((layer_name, wi, target_plane,
                                stdlib_random.random()))
        stdlib_random.shuffle(entries)

    return entries


@torch.no_grad()
def bitflip_plane(
    model: nn.Module,
    batch: torch.Tensor,
    labels: torch.Tensor,
    k: int,
    target_plane: int,
    num_bits: int = 4,
    signed: bool = True,
    symmetric: bool = True,
    per_channel: bool = False,
    layers: str = "all",
    device: str = "cuda",
    quant_meta: Optional[dict] = None,
    mode: str = "random",
    saliency_dict: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
) -> dict:
    """Flip *k* bits restricted to *target_plane* and measure impact.

    Parameters
    ----------
    target_plane : int
        The bit-plane index (0 = LSB, num_bits-1 = MSB).
    mode : str
        ``'random'`` or ``'saliency'``.
    saliency_dict : dict or None
        Required when ``mode='saliency'``.

    Returns
    -------
    dict  with ``delta_logit``, ``delta_conf``, ``class_changed_frac``.
    """
    model = copy.deepcopy(model).to(device).eval()
    batch = batch.to(device)
    labels = labels.to(device)

    quant_info = _get_quant_info(model, num_bits, symmetric, per_channel,
                                  layers, device, quant_meta)

    # Baseline
    logits_orig = model(batch)
    conf_orig = torch.softmax(logits_orig, dim=-1)
    pred_orig = logits_orig.argmax(dim=-1)
    target_logit_orig = logits_orig.gather(1, pred_orig.unsqueeze(1)).squeeze(1)
    target_conf_orig = conf_orig.gather(1, pred_orig.unsqueeze(1)).squeeze(1)

    ranking = _build_plane_ranking(quant_info, num_bits, target_plane,
                                    mode=mode, saliency_dict=saliency_dict)

    # Clone quant info
    flipped_info = {}
    for ln, meta in quant_info.items():
        flipped_info[ln] = {"q_int": meta["q_int"].clone(),
                            "scale": meta["scale"], "module": meta["module"]}

    actual_k = min(k, len(ranking))
    for i in range(actual_k):
        ln, wi, bi, _ = ranking[i]
        if ln not in flipped_info:
            continue
        q = flipped_info[ln]["q_int"]
        q_flat = q.view(-1)
        elem = q_flat[wi].unsqueeze(0)
        bits = int_to_bits(elem, num_bits, signed=signed)
        bits[..., bi] = 1 - bits[..., bi]
        q_flat[wi] = bits_to_int(bits, num_bits, signed=signed).squeeze(0)

    # Rebuild model
    m_flip = copy.deepcopy(model).to(device).eval()
    for ln, fi in flipped_info.items():
        parts = ln.split(".")
        parent = m_flip
        for p in parts[:-1]:
            parent = getattr(parent, p)
        linear = getattr(parent, parts[-1])
        w_new = _dequantize(fi["q_int"], fi["scale"], num_bits, signed)
        linear.weight.data.copy_(w_new)

    logits_flip = m_flip(batch)
    conf_flip = torch.softmax(logits_flip, dim=-1)
    pred_flip = logits_flip.argmax(dim=-1)
    target_logit_flip = logits_flip.gather(1, pred_orig.unsqueeze(1)).squeeze(1)
    target_conf_flip = conf_flip.gather(1, pred_orig.unsqueeze(1)).squeeze(1)

    return {
        "delta_logit": (target_logit_orig - target_logit_flip).mean().item(),
        "delta_conf": (target_conf_orig - target_conf_flip).mean().item(),
        "class_changed_frac": (pred_flip != pred_orig).float().mean().item(),
        "plane": target_plane,
        "k": actual_k,
        "mode": mode,
    }
