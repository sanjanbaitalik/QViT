"""Patch-level saliency for ViTs (gradient-based + optional attention rollout)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


@torch.enable_grad()
def gradient_patch_saliency(
    model: nn.Module,
    images: torch.Tensor,
    target: Optional[torch.Tensor] = None,
    patch_size: int = 16,
    img_size: int = 224,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute patch saliency via gradient of the target logit w.r.t. input.

    Parameters
    ----------
    model : nn.Module
    images : Tensor ``[B, C, H, W]``
    target : Tensor ``[B]`` or None (uses argmax)
    patch_size : int
    img_size : int
    device : str

    Returns
    -------
    patch_sal : Tensor ``[B, num_patches_h, num_patches_w]``
    """
    model = model.to(device).eval()
    images = images.to(device).requires_grad_(True)

    logits = model(images)
    if target is None:
        target = logits.argmax(dim=-1)
    target = target.to(device)

    target_logits = logits.gather(1, target.unsqueeze(1)).sum()
    target_logits.backward()

    grad = images.grad.detach()  # [B, C, H, W]
    sal = grad.abs().sum(dim=1)  # [B, H, W]

    # Aggregate into patch grid
    nph = img_size // patch_size
    npw = img_size // patch_size
    sal = sal[:, :nph * patch_size, :npw * patch_size]
    sal = sal.reshape(sal.shape[0], nph, patch_size, npw, patch_size)
    patch_sal = sal.sum(dim=(2, 4))  # [B, nph, npw]

    return patch_sal


@torch.no_grad()
def attention_rollout(
    model: nn.Module,
    images: torch.Tensor,
    device: str = "cuda",
) -> torch.Tensor:
    """Compute attention rollout saliency (Abnar & Zuidema, 2020).

    Note: requires the model to be a timm ViT with ``model.blocks`` and
    each block having ``block.attn.attn_drop`` and using the standard
    scaled dot-product attention.

    Parameters
    ----------
    model : nn.Module
    images : Tensor [B, C, H, W]
    device : str

    Returns
    -------
    rollout : Tensor [B, num_patches] (excluding CLS)
    """
    model = model.to(device).eval()
    images = images.to(device)

    attentions = []

    def _make_hook(storage):
        def _hook(module, inp, out):
            # timm Attention forward returns x; we need to re-compute attn weights
            # Instead, we register on the qkv projection and compute ourselves
            pass
        return _hook

    # For simplicity, use model.forward and capture via re-implementation
    # We'll extract attn weights by running block by block
    x = model.patch_embed(images)
    cls_token = model.cls_token.expand(x.shape[0], -1, -1)
    x = torch.cat([cls_token, x], dim=1)
    x = x + model.pos_embed
    x = model.pos_drop(x) if hasattr(model, 'pos_drop') else x

    for blk in model.blocks:
        # Manually compute attention for rollout
        B, N, C = x.shape
        attn_mod = blk.attn
        qkv = attn_mod.qkv(blk.norm1(x) if hasattr(blk, 'norm1') else x)
        qkv = qkv.reshape(B, N, 3, attn_mod.num_heads, C // attn_mod.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scale = (C // attn_mod.num_heads) ** -0.5
        attn_w = (q @ k.transpose(-2, -1)) * scale
        attn_w = attn_w.softmax(dim=-1)
        attentions.append(attn_w)  # [B, heads, N, N]

        # Run the full block forward for the next iteration
        x = blk(x)

    # Rollout
    result = torch.eye(attentions[0].shape[-1], device=device).unsqueeze(0).unsqueeze(0)
    result = result.expand(attentions[0].shape[0], attentions[0].shape[1], -1, -1)

    for attn_w in attentions:
        # Average over heads
        attn_avg = attn_w  # keep per-head then average at end
        I = torch.eye(attn_avg.shape[-1], device=device).unsqueeze(0).unsqueeze(0)
        attn_aug = attn_avg + I
        attn_aug = attn_aug / attn_aug.sum(dim=-1, keepdim=True)
        result = attn_aug @ result

    # Average over heads, take CLS row, drop CLS column
    result = result.mean(dim=1)  # [B, N, N]
    rollout = result[:, 0, 1:]  # [B, num_patches]

    return rollout
