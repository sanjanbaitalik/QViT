"""Post-Training Quantisation (PTQ) flow: calibrate → quantise weights → save."""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .uniform_affine import quantize_tensor


@torch.no_grad()
def calibrate(
    model: nn.Module,
    loader: DataLoader,
    num_batches: int = 32,
    device: str = "cuda",
) -> None:
    """Run *num_batches* through *model* in eval mode so that batch-norm
    (if any) and observer statistics settle.  This is a no-op for
    weight-only quantisation but is kept for completeness."""
    model.eval()
    model.to(device)
    for i, (images, _) in enumerate(loader):
        if i >= num_batches:
            break
        images = images.to(device)
        model(images)


def quantize_model_weights(
    model: nn.Module,
    num_bits: int = 4,
    symmetric: bool = True,
    per_channel: bool = False,
    layers: str = "all",
) -> dict:
    """Quantise the weights of every ``nn.Linear`` in *model* and return
    a state dict that includes both the integer tensors and the
    de-quantised floating-point tensors (so the model can still run on
    GPU with float math but using quantised weight values).

    Parameters
    ----------
    model : nn.Module
        The model whose weights should be quantised.
    num_bits : int
        Target bit-width.
    symmetric : bool
        Use symmetric quantisation.
    per_channel : bool
        Per-output-channel scale.
    layers : str
        ``'all'`` to quantise every ``nn.Linear``; otherwise a
        comma-separated list of name prefixes.

    Returns
    -------
    dict
        Contains ``'state_dict'``, ``'quant_meta'`` (scales, zp, q_int
        per layer), and ``'config'`` (bit-width etc.).
    """
    model = copy.deepcopy(model).cpu()
    model.eval()

    quant_meta = {}

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if layers != "all" and not any(name.startswith(p.strip()) for p in layers.split(",")):
            continue

        w = module.weight.data
        q_int, scale, zero_point, w_dequant = quantize_tensor(
            w, num_bits=num_bits, symmetric=symmetric, per_channel=per_channel
        )
        # Replace weight with de-quantised version
        module.weight.data.copy_(w_dequant)

        quant_meta[name] = {
            "q_int": q_int,
            "scale": scale,
            "zero_point": zero_point,
            "num_bits": num_bits,
            "symmetric": symmetric,
            "per_channel": per_channel,
        }

    return {
        "state_dict": model.state_dict(),
        "quant_meta": quant_meta,
        "config": {
            "num_bits": num_bits,
            "symmetric": symmetric,
            "per_channel": per_channel,
        },
    }
