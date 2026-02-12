"""BitGrad – bit-level gradient-based explainability for quantised ViTs.

Core idea
---------
For each quantised ``nn.Linear`` layer, we represent the de-quantised weight
as a differentiable function of the *bit-planes*:

    w_hat = scale * sum_{b=0}^{B-1} 2^b * beta_b   (unsigned part)

For signed two's-complement the MSB contributes ``-2^{B-1}``.

We create a float proxy ``beta_float`` with ``requires_grad=True``, rebuild
``w_hat`` from it, and compute the gradient of the target logit w.r.t.
``beta_float``.  This gives a per-weight, per-bit saliency score.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from contextlib import contextmanager
from typing import Dict, List, Literal, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quant.uniform_affine import quantize_tensor
from ..quant.bitpack import int_to_bits


# ── helpers ──────────────────────────────────────────────────────────

def _reconstruct_w_hat(
    beta_float: torch.Tensor,
    scale: torch.Tensor,
    num_bits: int,
    signed: bool = True,
) -> torch.Tensor:
    """Rebuild de-quantised w_hat from differentiable bit-planes.

    Parameters
    ----------
    beta_float : Tensor  shape ``[..., num_bits]``  values ≈ 0 or 1
    scale : Tensor  broadcastable
    """
    device = beta_float.device
    powers = (2.0 ** torch.arange(num_bits, device=device, dtype=torch.float32))

    if signed:
        # MSB (highest index) has weight −2^{B-1} in two's-complement
        powers[-1] = -powers[-1]

    # w_hat = scale * sum_b( 2^b * beta_b )
    w_hat = (beta_float * powers).sum(dim=-1) * scale.to(device)
    return w_hat


# ── Monkey-patch context manager ─────────────────────────────────────

@contextmanager
def _override_linears(
    model: nn.Module,
    layer_names: List[str],
    beta_dict: Dict[str, torch.Tensor],
    meta_dict: Dict[str, dict],
    signed: bool = True,
):
    """Temporarily replace the ``forward`` of selected ``nn.Linear``
    layers with a version that uses ``beta_float`` → ``w_hat`` so that
    gradients flow through the bit-plane proxy.
    """
    originals = {}

    for name in layer_names:
        # Navigate to the module
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        linear: nn.Linear = getattr(parent, parts[-1])

        beta = beta_dict[name]
        meta = meta_dict[name]
        scale = meta["scale"]
        num_bits = meta["num_bits"]

        original_forward = linear.forward

        # Create closure-safe variables
        def _make_new_forward(_beta, _scale, _num_bits, _linear, _signed):
            def _fwd(x):
                w_hat = _reconstruct_w_hat(_beta, _scale, _num_bits, signed=_signed)
                return F.linear(x, w_hat, _linear.bias)
            return _fwd

        originals[name] = (linear, original_forward)
        linear.forward = _make_new_forward(beta, scale, num_bits, linear, signed)

    try:
        yield
    finally:
        for name, (linear, orig_fwd) in originals.items():
            linear.forward = orig_fwd


# ── Main API ─────────────────────────────────────────────────────────

def compute_bitgrad(
    model: nn.Module,
    batch: torch.Tensor,
    target: Union[Literal["pred"], torch.Tensor] = "pred",
    layers: str = "all",
    num_bits: int = 4,
    signed: bool = True,
    symmetric: bool = True,
    per_channel: bool = False,
    device: str = "cuda",
    quant_meta: Optional[dict] = None,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Compute per-bit saliency for every quantised ``nn.Linear``.

    Parameters
    ----------
    model : nn.Module
        A (possibly already weight-quantised) model.
    batch : Tensor  ``[B, C, H, W]``
        Input image batch.
    target : ``'pred'`` or Tensor ``[B]``
        Which logit to differentiate.  ``'pred'`` uses argmax of model
        output.
    layers : str
        ``'all'`` or comma-separated layer-name prefixes.
    num_bits : int
        Bit-width used during quantisation.
    signed, symmetric, per_channel : bool
        Quantisation mode.
    device : str
    quant_meta : dict or None
        Pre-computed quantisation metadata (from ``quantize_model_weights``).
        If *None*, weights are quantised on-the-fly.

    Returns
    -------
    result : dict
        ``result[layer_name]`` is a dict with:
        - ``'bit_saliency'`` : Tensor ``[num_bits]``  (aggregated absolute
          gradient summed over all weights)
        - ``'bit_saliency_full'`` : Tensor ``[*weight_shape, num_bits]``
          (raw per-weight-per-bit gradient magnitude)
    """
    model = copy.deepcopy(model).to(device).eval()
    batch = batch.to(device)

    # 1. Find target linear layers
    linear_layers: Dict[str, nn.Linear] = {}
    for n, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        if layers != "all" and not any(n.startswith(p.strip()) for p in layers.split(",")):
            continue
        linear_layers[n] = m

    # 2. Build beta proxies
    beta_dict: Dict[str, torch.Tensor] = {}
    meta_dict: Dict[str, dict] = {}

    for name, linear in linear_layers.items():
        w = linear.weight.data
        if quant_meta is not None and name in quant_meta:
            q_int = quant_meta[name]["q_int"].to(device)
            scale = quant_meta[name]["scale"].to(device)
        else:
            q_int, scale, _, _ = quantize_tensor(
                w, num_bits=num_bits, symmetric=symmetric, per_channel=per_channel
            )
            q_int = q_int.to(device)
            scale = scale.to(device)

        bits = int_to_bits(q_int, num_bits, signed=signed)  # [..., num_bits]
        beta_float = bits.float().detach().clone().requires_grad_(True)
        beta_dict[name] = beta_float
        meta_dict[name] = {"scale": scale, "num_bits": num_bits}

    # 3. Forward with overridden linears
    with _override_linears(model, list(linear_layers.keys()), beta_dict, meta_dict, signed=signed):
        logits = model(batch)

    # 4. Choose target logit
    if isinstance(target, str) and target == "pred":
        target_idx = logits.argmax(dim=-1)  # [B]
    else:
        target_idx = target.to(device)

    # Gather target logits → scalar
    target_logits = logits.gather(1, target_idx.unsqueeze(1)).sum()

    # 5. Backward
    target_logits.backward()

    # 6. Collect results
    result: Dict[str, Dict[str, torch.Tensor]] = OrderedDict()
    for name in linear_layers:
        grad = beta_dict[name].grad  # same shape as beta_float: [*w_shape, num_bits]
        if grad is None:
            # Layer not on computation path – skip
            continue
        abs_grad = grad.abs()
        # Aggregate over all weight elements → [num_bits]
        dims = list(range(abs_grad.ndim - 1))
        bit_saliency = abs_grad.sum(dim=dims)

        result[name] = {
            "bit_saliency": bit_saliency.detach().cpu(),
            "bit_saliency_full": abs_grad.detach().cpu(),
        }

    return result
