"""ViT / DeiT model creation via timm with head adaptation."""

import timm
import torch.nn as nn


def create_vit(
    model_name: str = "deit_tiny_patch16_224",
    num_classes: int = 100,
    pretrained: bool = True,
    img_size: int = 224,
) -> nn.Module:
    """Create a Vision Transformer and adapt the classification head.

    Parameters
    ----------
    model_name : str
        timm model identifier.
    num_classes : int
        Number of output classes (e.g. 100 for CIFAR-100).
    pretrained : bool
        Load ImageNet-pretrained weights.
    img_size : int
        Expected input image size.

    Returns
    -------
    nn.Module
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        img_size=img_size,
    )
    return model
