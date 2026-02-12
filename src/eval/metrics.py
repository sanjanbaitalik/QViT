"""Standard evaluation metrics (accuracy, top-5, loss)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cuda",
    topk: Tuple[int, ...] = (1, 5),
) -> dict:
    """Evaluate *model* on *loader* and return accuracy / loss.

    Returns
    -------
    dict  with ``'loss'``, ``'top1'``, ``'top5'`` (percentages).
    """
    model.eval().to(device)
    criterion = nn.CrossEntropyLoss()
    total = 0
    correct = {k: 0 for k in topk}
    running_loss = 0.0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        running_loss += loss.item() * images.size(0)
        total += images.size(0)

        _, pred = logits.topk(max(topk), dim=1, largest=True, sorted=True)
        for k in topk:
            correct[k] += pred[:, :k].eq(targets.unsqueeze(1)).any(dim=1).sum().item()

    return {
        "loss": running_loss / total,
        **{f"top{k}": 100.0 * correct[k] / total for k in topk},
    }
