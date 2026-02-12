"""Uniform affine quantization primitives (weight-only, symmetric or asymmetric)."""

from typing import Tuple

import torch


def _clamp_to_range(x: torch.Tensor, qmin: int, qmax: int) -> torch.Tensor:
    return x.clamp(qmin, qmax)


def quantize_tensor(
    w: torch.Tensor,
    num_bits: int,
    symmetric: bool = True,
    per_channel: bool = False,
    ch_axis: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniform affine quantisation of a weight tensor.

    Parameters
    ----------
    w : Tensor
        Floating-point weight tensor.
    num_bits : int
        Bit-width (e.g. 4 or 2).
    symmetric : bool
        If *True*, zero-point is forced to 0.
    per_channel : bool
        Compute scale / zp per output channel (along *ch_axis*).
    ch_axis : int
        Channel axis for per-channel quantisation.

    Returns
    -------
    q_int : Tensor (int32)
        Integer representation.
    scale : Tensor (float)
        Scale factor(s).
    zero_point : Tensor (int32)
        Zero-point(s).
    w_dequant : Tensor (float)
        De-quantised (reconstructed) weight tensor.
    """
    if symmetric:
        qmin = -(1 << (num_bits - 1))
        qmax = (1 << (num_bits - 1)) - 1
    else:
        qmin = 0
        qmax = (1 << num_bits) - 1

    if per_channel:
        # Move ch_axis to dim-0, flatten the rest
        dims = list(range(w.ndim))
        dims.remove(ch_axis)
        reduce_dims = dims
        w_max = w.abs().amax(dim=reduce_dims, keepdim=True) if symmetric else w.amax(dim=reduce_dims, keepdim=True)
        w_min = -w_max if symmetric else w.amin(dim=reduce_dims, keepdim=True)
    else:
        w_max = w.abs().max() if symmetric else w.max()
        w_min = -w_max if symmetric else w.min()

    if symmetric:
        scale = w_max / ((qmax - qmin) / 2)
        scale = scale.clamp(min=1e-8)
        zero_point = torch.zeros_like(scale, dtype=torch.int32)
    else:
        scale = (w_max - w_min) / (qmax - qmin)
        scale = scale.clamp(min=1e-8)
        zero_point = (qmin - w_min / scale).round().to(torch.int32)

    q_float = (w / scale).round()
    if not symmetric:
        q_float = q_float + zero_point.float()
    q_int = _clamp_to_range(q_float, qmin, qmax).to(torch.int32)

    # De-quantize
    if symmetric:
        w_dequant = q_int.float() * scale
    else:
        w_dequant = (q_int.float() - zero_point.float()) * scale

    return q_int, scale, zero_point, w_dequant
