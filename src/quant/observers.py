"""Min / max observers for calibrating quantisation parameters."""

from __future__ import annotations

import torch
import torch.nn as nn


class MinMaxObserver(nn.Module):
    """Track running min / max of a tensor (per-tensor or per-channel).

    Parameters
    ----------
    per_channel : bool
        If *True*, track statistics along the channel axis.
    ch_axis : int
        Axis treated as the channel dimension.
    """

    def __init__(self, per_channel: bool = False, ch_axis: int = 0) -> None:
        super().__init__()
        self.per_channel = per_channel
        self.ch_axis = ch_axis
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))
        self._initialised = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.per_channel:
            dims = list(range(x.ndim))
            dims.remove(self.ch_axis)
            cur_min = x.amin(dim=dims)
            cur_max = x.amax(dim=dims)
        else:
            cur_min = x.min()
            cur_max = x.max()

        if not self._initialised:
            self.min_val = cur_min.clone()
            self.max_val = cur_max.clone()
            self._initialised = True
        else:
            self.min_val = torch.min(self.min_val, cur_min)
            self.max_val = torch.max(self.max_val, cur_max)

        return x  # pass-through

    def reset(self) -> None:
        self.min_val.fill_(float("inf"))
        self.max_val.fill_(float("-inf"))
        self._initialised = False
