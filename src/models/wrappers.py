"""Model wrappers for introspection (hooks, named sub-module access)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn


class ViTWrapper(nn.Module):
    """Thin wrapper around a timm ViT that exposes blocks / attention /
    MLP sub-modules by name and can register forward hooks for
    visualisation or analysis.

    Parameters
    ----------
    model : nn.Module
        A timm ViT model (e.g. ``deit_tiny_patch16_224``).
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._activations: Dict[str, torch.Tensor] = OrderedDict()

    # ------------------------------------------------------------------
    # Forwarding
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    # ------------------------------------------------------------------
    # Sub-module queries
    # ------------------------------------------------------------------
    def get_blocks(self) -> nn.ModuleList:
        """Return the transformer blocks (``model.blocks``)."""
        return self.model.blocks

    def get_attention_modules(self) -> List[nn.Module]:
        """Return the ``Attention`` sub-modules of each block."""
        return [blk.attn for blk in self.model.blocks]

    def get_mlp_modules(self) -> List[nn.Module]:
        """Return the ``Mlp`` sub-modules of each block."""
        return [blk.mlp for blk in self.model.blocks]

    def named_linear_layers(self) -> Dict[str, nn.Linear]:
        """Return every ``nn.Linear`` with its fully-qualified name."""
        return {n: m for n, m in self.model.named_modules() if isinstance(m, nn.Linear)}

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------
    def register_activation_hook(
        self,
        name: str,
        module: nn.Module,
        hook_fn: Optional[Callable] = None,
    ) -> None:
        """Register a forward hook that stores the output activation."""

        def _default_hook(_mod, _inp, out):
            if isinstance(out, tuple):
                out = out[0]
            self._activations[name] = out.detach()

        fn = hook_fn or _default_hook
        handle = module.register_forward_hook(fn)
        self._hooks.append(handle)

    def clear_hooks(self) -> None:
        """Remove all registered hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._activations.clear()

    @property
    def activations(self) -> Dict[str, torch.Tensor]:
        return self._activations
