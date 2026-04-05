"""Map architecture name to the convolutional module used for Grad-CAM."""

from __future__ import annotations

import torch.nn as nn


def _last_conv2d(container: nn.Module) -> nn.Conv2d:
    """Return the last nn.Conv2d in depth-first module order under ``container``."""
    convs = [m for m in container.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError(f"No Conv2d found under {type(container).__name__}")
    return convs[-1]


def get_gradcam_target(model: nn.Module, architecture_name: str) -> nn.Module:
    """
    Select the feature layer for Grad-CAM.

    - resnet18: final residual stage (spatial maps before global pool).
    - vgg16 / mobilenet_v2: last Conv2d inside ``features`` (no hardcoded indices).
    """
    name = architecture_name.strip().lower().replace("-", "_")
    if name == "resnet18":
        return model.layer4
    if name in ("vgg16", "mobilenet_v2"):
        if not hasattr(model, "features"):
            raise ValueError(f"Model {architecture_name!r} has no .features attribute")
        return _last_conv2d(model.features)
    raise ValueError(f"Grad-CAM target not defined for architecture: {architecture_name!r}")
