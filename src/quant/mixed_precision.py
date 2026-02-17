"""Mixed-precision quantisation guided by bit-level saliency (v3).

**Key design rule**: always quantise from FP32 weights per-module.  Never
reuse scales / zero-points from a prior uniform checkpoint.

Provides utilities to:
1. Enumerate the ground-truth list of quantisable modules.
2. Parse saliency JSON into per-module scores.
3. Filter / protect modules for controlled downgrade policies.
4. Build bitwidth maps (uniform, top-K, budget, 4→3, multilevel 4→3→2).
5. Apply mixed-precision PTQ directly from FP32 weights.
6. Compute parameter-weighted average bitwidth.
7. Validate bitwidth maps.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .uniform_affine import quantize_tensor


# ═══════════════════════════════════════════════════════════════════════
#  A) Ground-truth quantisable module list
# ═══════════════════════════════════════════════════════════════════════

def get_quant_modules(model: nn.Module) -> List[str]:
    """Return the canonical list of quantisable module names.

    For DeiT / ViT this covers every ``nn.Linear`` inside the
    transformer blocks (attn.qkv, attn.proj, mlp.fc1, mlp.fc2) and
    the classification head.
    """
    names: List[str] = []
    for n, m in model.named_modules():
        if isinstance(m, nn.Linear):
            names.append(n)
    return sorted(names)


def get_module_param_counts(model: nn.Module) -> Dict[str, int]:
    """Return ``{module_name: num_weight_params}`` for every ``nn.Linear``."""
    return {
        n: m.weight.numel()
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear)
    }


# ═══════════════════════════════════════════════════════════════════════
#  B) Saliency parsing
# ═══════════════════════════════════════════════════════════════════════

def load_saliency(path: str) -> Dict[str, float]:
    """Load saliency JSON and return ``{module_name: scalar_saliency}``.

    Supports two formats:
    * **module-level**: ``{name: [s0, s1, ...]}``  →  sum of |values|.
    * **scalar**: ``{name: float}``  →  used directly.
    """
    with open(path, "r") as f:
        raw: dict = json.load(f)

    saliency: Dict[str, float] = {}
    for name, val in raw.items():
        if isinstance(val, list):
            saliency[name] = float(sum(abs(v) for v in val))
        elif isinstance(val, (int, float)):
            saliency[name] = float(abs(val))
        else:
            raise ValueError(f"Unexpected saliency value for {name}: {type(val)}")
    return saliency


def rank_modules(saliency: Dict[str, float]) -> List[Tuple[str, float]]:
    """Return modules sorted by saliency in **descending** order."""
    return sorted(saliency.items(), key=lambda kv: kv[1], reverse=True)


# ═══════════════════════════════════════════════════════════════════════
#  C) Module filtering
# ═══════════════════════════════════════════════════════════════════════

def filter_modules(
    mod_names: List[str],
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
    protected: Optional[List[str]] = None,
) -> List[str]:
    """Return the subset of *mod_names* that pass include/exclude/protected filters.

    Parameters
    ----------
    mod_names : list[str]
        Full set of module names.
    include_regex : str or None
        If given, only keep modules whose name matches this pattern.
    exclude_regex : str or None
        If given, drop modules whose name matches this pattern.
    protected : list[str] or None
        Exact module names that must never be included (e.g. ``["head"]``).

    Returns
    -------
    list[str]  filtered candidate module names (sorted).
    """
    result = list(mod_names)

    if include_regex is not None:
        pat = re.compile(include_regex)
        result = [n for n in result if pat.search(n)]

    if exclude_regex is not None:
        pat = re.compile(exclude_regex)
        result = [n for n in result if not pat.search(n)]

    if protected:
        prot_set = set(protected)
        result = [n for n in result if n not in prot_set]

    return sorted(result)


# ═══════════════════════════════════════════════════════════════════════
#  D) Bitwidth-map builders
# ═══════════════════════════════════════════════════════════════════════

def uniform_bitwidth_map(quant_modules: List[str], bits: int) -> Dict[str, int]:
    """All quantisable modules at a fixed bitwidth."""
    return {n: bits for n in quant_modules}


def make_bitwidth_map_from_saliency(
    saliency: Dict[str, float],
    quant_modules: List[str],
    mode: str,
    K_or_budget: float,
    default_bits: int = 4,
    alt_bits: int = 2,
    param_counts: Optional[Dict[str, int]] = None,
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
    protected_modules: Optional[List[str]] = None,
    allow_bits: Optional[List[int]] = None,
) -> Dict[str, int]:
    """Build a bitwidth map guided by saliency.

    Parameters
    ----------
    saliency : dict
        Module-level saliency scores.
    quant_modules : list[str]
        Ground-truth list of quantisable module names.
    mode : str
        One of:
        * ``'upgrade_from_int2'`` – default 2-bit, upgrade top-K most
          salient to 4-bit.
        * ``'downgrade_from_int4'`` – default 4-bit, downgrade bottom-K
          *least* salient to 2-bit.
        * ``'budget_downgrade'`` – start at 4-bit, greedily downgrade
          least-salient modules until avg_bitwidth ≤ target.
        * ``'budget_downgrade_4to3'`` – start all at 4-bit, downgrade
          candidates to 3-bit until avg_bitwidth ≤ target.
        * ``'budget_multilevel_4to3to2'`` – start all at 4-bit, first
          downgrade candidates to 3-bit, then continue to 2-bit for
          safe candidates only.
    K_or_budget : float
        For upgrade/downgrade modes this is **K** (number of modules to
        change, cast to ``int``).  For budget modes this is the target
        average bitwidth.
    default_bits, alt_bits : int
        The "base" and "changed-to" bitwidths.
    param_counts : dict or None
        Required for budget modes.
    include_regex, exclude_regex : str or None
        Regex filters for candidate modules (downgrade/budget modes).
    protected_modules : list[str] or None
        Modules that can never be downgraded (default ``['head']`` is
        applied at caller level if desired; here ``None`` means no
        protection).
    allow_bits : list[int] or None
        Accepted bitwidths (unused for simple modes; informational).

    Returns
    -------
    dict   module_name → num_bits
    """
    bw: Dict[str, int] = {}

    ranked = rank_modules(saliency)  # descending
    quant_set = set(quant_modules)

    # Build candidate set for downgrade/budget modes
    candidates = filter_modules(
        quant_modules,
        include_regex=include_regex,
        exclude_regex=exclude_regex,
        protected=protected_modules,
    )
    cand_set = set(candidates)

    if mode == "upgrade_from_int2":
        bw = {n: default_bits for n in quant_modules}
        k = int(K_or_budget)
        upgraded = 0
        for name, _score in ranked:
            if upgraded >= k:
                break
            if name in quant_set:
                bw[name] = alt_bits
                upgraded += 1

    elif mode == "downgrade_from_int4":
        bw = {n: default_bits for n in quant_modules}
        k = int(K_or_budget)
        ascending = list(reversed(ranked))
        downgraded = 0
        for name, _score in ascending:
            if downgraded >= k:
                break
            if name in quant_set and name in cand_set:
                bw[name] = alt_bits
                downgraded += 1

    elif mode == "budget_downgrade":
        assert param_counts is not None, "param_counts required for budget_downgrade"
        target = float(K_or_budget)
        bw = {n: default_bits for n in quant_modules}
        ascending = list(reversed(ranked))
        for name, _score in ascending:
            if name not in quant_set or name not in cand_set:
                continue
            bw[name] = alt_bits
            if compute_avg_bitwidth(bw, param_counts) <= target:
                break

    elif mode == "budget_downgrade_4to3":
        assert param_counts is not None, "param_counts required for budget_downgrade_4to3"
        target = float(K_or_budget)
        bw = {n: 4 for n in quant_modules}
        ascending = list(reversed(ranked))
        for name, _score in ascending:
            if name not in quant_set or name not in cand_set:
                continue
            bw[name] = 3
            if compute_avg_bitwidth(bw, param_counts) <= target:
                break

    elif mode == "budget_multilevel_4to3to2":
        assert param_counts is not None, "param_counts required for budget_multilevel_4to3to2"
        target = float(K_or_budget)
        bw = {n: 4 for n in quant_modules}
        ascending = list(reversed(ranked))

        # Phase 1: 4 → 3 for candidates
        for name, _score in ascending:
            if name not in quant_set or name not in cand_set:
                continue
            bw[name] = 3
            if compute_avg_bitwidth(bw, param_counts) <= target:
                break

        # Phase 2: if still above target, 3 → 2 for safe subset
        # Safe subset: modules matching include_regex and NOT qkv/head
        if compute_avg_bitwidth(bw, param_counts) > target:
            safe_2bit = filter_modules(
                quant_modules,
                include_regex=r"attn\.proj$",
                exclude_regex=r"attn\.qkv$",
                protected=protected_modules,
            )
            safe_set = set(safe_2bit)
            for name, _score in ascending:
                if name not in quant_set or name not in safe_set:
                    continue
                if bw.get(name, 4) > 2:
                    bw[name] = 2
                    if compute_avg_bitwidth(bw, param_counts) <= target:
                        break

    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    return bw


# ═══════════════════════════════════════════════════════════════════════
#  E) Average bitwidth / model-size proxy
# ═══════════════════════════════════════════════════════════════════════

def compute_avg_bitwidth(
    bitwidth_map: Dict[str, int],
    param_counts: Dict[str, int],
) -> float:
    """Parameter-weighted average bitwidth."""
    total_bits = 0
    total_params = 0
    for name, bits in bitwidth_map.items():
        n = param_counts.get(name, 0)
        total_bits += bits * n
        total_params += n
    if total_params == 0:
        return 0.0
    return total_bits / total_params


def model_size_proxy(
    bitwidth_map: Dict[str, int],
    param_counts: Dict[str, int],
) -> float:
    """Model size proxy in kilobits."""
    total = sum(bitwidth_map.get(n, 0) * param_counts.get(n, 0) for n in bitwidth_map)
    return total / 1024.0


# ═══════════════════════════════════════════════════════════════════════
#  F) Validate bitwidth map
# ═══════════════════════════════════════════════════════════════════════

def validate_bitwidth_map(
    bitwidth_map: Dict[str, int],
    quant_modules: List[str],
) -> None:
    """Assert the bitwidth map is consistent with the ground-truth module list.

    Raises ``ValueError`` on:
    - unknown module names in the map
    - missing modules (not in the map)
    """
    quant_set = set(quant_modules)
    bw_set = set(bitwidth_map.keys())

    unknown = bw_set - quant_set
    if unknown:
        raise ValueError(f"Bitwidth map contains unknown modules: {unknown}")

    missing = quant_set - bw_set
    if missing:
        raise ValueError(f"Bitwidth map is missing modules: {missing}")


# ═══════════════════════════════════════════════════════════════════════
#  G) Apply mixed-precision PTQ **from FP32 weights** (correct approach)
# ═══════════════════════════════════════════════════════════════════════

def apply_mixed_precision_from_fp32(
    model_fp32: nn.Module,
    bitwidth_map: Dict[str, int],
    per_channel: bool = False,
    symmetric: bool = True,
) -> Tuple[nn.Module, dict]:
    """Quantise-then-dequantise each ``nn.Linear`` from FP32 weights.

    **Critical**: every module's scale / zero-point is computed
    independently from its own FP32 weight tensor and its own bitwidth.
    No calibration data or prior quantisation state is used.

    Parameters
    ----------
    model_fp32 : nn.Module
        The floating-point model (will be deep-copied).
    bitwidth_map : dict
        ``{module_name: num_bits}``.
    per_channel, symmetric : bool
        Quantisation mode (applied identically per module).

    Returns
    -------
    model_quant : nn.Module
        Model with dequantised weights in-place.
    quant_meta : dict
        Per-layer metadata (q_int, scale, zero_point, num_bits, …).
    """
    model = copy.deepcopy(model_fp32).cpu()
    model.eval()

    quant_meta: Dict[str, dict] = {}

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name not in bitwidth_map:
            continue

        num_bits = bitwidth_map[name]
        w = module.weight.data  # FP32 weight from the deep-copied model

        q_int, scale, zero_point, w_dequant = quantize_tensor(
            w, num_bits=num_bits, symmetric=symmetric, per_channel=per_channel
        )
        module.weight.data.copy_(w_dequant)

        quant_meta[name] = {
            "q_int": q_int,
            "scale": scale,
            "zero_point": zero_point,
            "num_bits": num_bits,
            "symmetric": symmetric,
            "per_channel": per_channel,
        }

    return model, quant_meta


# ── Legacy wrapper (kept for backward compat with v1 script) ─────────

def apply_mixed_precision_ptq(
    model_fp32: nn.Module,
    calib_loader: DataLoader,
    bitwidth_map: Dict[str, int],
    per_channel: bool = True,
    symmetric: bool = True,
    calib_batches: int = 32,
    device: str = "cuda",
) -> Tuple[nn.Module, dict]:
    """Legacy v1 wrapper – delegates to :func:`apply_mixed_precision_from_fp32`."""
    return apply_mixed_precision_from_fp32(
        model_fp32, bitwidth_map,
        per_channel=per_channel, symmetric=symmetric,
    )
