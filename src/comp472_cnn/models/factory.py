"""Model factory: resnet18, mobilenet_v3_small, shufflenet_v2_x0_5 only."""

import torch
import torch.nn as nn
from torchvision import models

SUPPORTED_MODELS = ("resnet18", "mobilenet_v3_small", "shufflenet_v2_x0_5")


def create_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    Create a torchvision model. Only resnet18, mobilenet_v3_small, shufflenet_v2_x0_5
    are supported in the initial implementation.
    """
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {name}. Supported: {SUPPORTED_MODELS}")

    weights = "DEFAULT" if pretrained else None
    if name == "resnet18":
        model = models.resnet18(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        if freeze_backbone:
            model.fc.requires_grad_(True)
        return model

    if name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        if freeze_backbone:
            model.classifier[-1].requires_grad_(True)
        return model

    if name == "shufflenet_v2_x0_5":
        model = models.shufflenet_v2_x0_5(weights=weights)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        if freeze_backbone:
            model.fc.requires_grad_(True)
        return model

    raise ValueError(f"Unsupported model: {name}")
