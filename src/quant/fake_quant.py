"""Fake-quantisation modules for QAT (Quantisation-Aware Training)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .uniform_affine import quantize_tensor


class _STERound(torch.autograd.Function):
    """Straight-Through Estimator for rounding."""

    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # pass-through


def _fake_quantize(w: torch.Tensor, num_bits: int, symmetric: bool = True,
                   per_channel: bool = False, ch_axis: int = 0) -> torch.Tensor:
    """Fake-quantise *w* in a differentiable way using STE."""
    if symmetric:
        qmin = -(1 << (num_bits - 1))
        qmax = (1 << (num_bits - 1)) - 1
    else:
        qmin = 0
        qmax = (1 << num_bits) - 1

    if per_channel:
        dims = list(range(w.ndim))
        dims.remove(ch_axis)
        w_max = w.detach().abs().amax(dim=dims, keepdim=True)
    else:
        w_max = w.detach().abs().max()

    scale = w_max / ((qmax - qmin) / 2)
    scale = scale.clamp(min=1e-8)

    q = w / scale
    q = _STERound.apply(q)
    q = q.clamp(qmin, qmax)
    w_hat = q * scale
    return w_hat


class FakeQuantLinear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` with fake-quantised weights.

    Parameters
    ----------
    linear : nn.Linear
        The original linear layer to wrap.
    num_bits : int
        Quantisation bit-width.
    symmetric : bool
        Symmetric quantisation flag.
    per_channel : bool
        Per-channel quantisation flag.
    """

    def __init__(
        self,
        linear: nn.Linear,
        num_bits: int = 4,
        symmetric: bool = True,
        per_channel: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.num_bits = num_bits
        self.symmetric = symmetric
        self.per_channel = per_channel

        self.weight = nn.Parameter(linear.weight.data.clone())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_hat = _fake_quantize(
            self.weight,
            num_bits=self.num_bits,
            symmetric=self.symmetric,
            per_channel=self.per_channel,
        )
        return F.linear(x, w_hat, self.bias)


class FakeQuantModule(nn.Module):
    """Generic wrapper that fake-quantises all ``nn.Linear`` layers inside
    a given module tree.

    Parameters
    ----------
    module : nn.Module
        Root module to wrap.
    num_bits : int
        Quantisation bit-width.
    symmetric : bool
        Symmetric quantisation flag.
    per_channel : bool
        Per-channel quantisation flag.
    """

    def __init__(
        self,
        module: nn.Module,
        num_bits: int = 4,
        symmetric: bool = True,
        per_channel: bool = False,
    ) -> None:
        super().__init__()
        self.module = module
        self._replace_linears(self.module, num_bits, symmetric, per_channel)

    @staticmethod
    def _replace_linears(
        root: nn.Module,
        num_bits: int,
        symmetric: bool,
        per_channel: bool,
    ) -> None:
        for name, child in root.named_children():
            if isinstance(child, nn.Linear):
                setattr(root, name, FakeQuantLinear(child, num_bits, symmetric, per_channel))
            else:
                FakeQuantModule._replace_linears(child, num_bits, symmetric, per_channel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(x)
