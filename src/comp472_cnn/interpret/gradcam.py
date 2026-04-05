"""Grad-CAM via forward / full backward hooks (pure PyTorch)."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """Compute Grad-CAM for a single target layer on one forward + backward pass."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._fh = target_layer.register_forward_hook(self._forward_hook)
        self._bh = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(
        self,
        module: torch.nn.Module,
        inp: Tuple[torch.Tensor, ...],
        out: torch.Tensor,
    ) -> None:
        self.activations = out

    def _backward_hook(
        self,
        module: torch.nn.Module,
        grad_input: Tuple[torch.Tensor, ...],
        grad_output: Tuple[torch.Tensor, ...],
    ) -> None:
        if grad_output[0] is not None:
            self.gradients = grad_output[0]

    def remove(self) -> None:
        self._fh.remove()
        self._bh.remove()

    def compute(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Returns:
            cam_2d: float32 numpy array [H_in, W_in], values in [0, 1]
            logits: detached logits [1, num_classes]
        """
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        logits = self.model(input_tensor)
        if logits.dim() != 2 or logits.size(0) != 1:
            raise ValueError("GradCAM expects input_tensor batch size 1")

        score = logits[0, target_class]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture gradients or activations")

        grads = self.gradients
        acts = self.activations
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze()

        cam_min = cam.min()
        cam_max = cam.max()
        cam = cam - cam_min
        denom = cam_max - cam_min
        cam = cam / (denom + 1e-8)

        _b, _c, h_in, w_in = input_tensor.shape
        cam_np = cam.detach().float().cpu().numpy()
        cam_resized = cv2.resize(cam_np, (w_in, h_in), interpolation=cv2.INTER_LINEAR)

        return cam_resized.astype(np.float32), logits.detach()


def tensor_to_display_bgr(
    image_chw: torch.Tensor,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> np.ndarray:
    """Denormalize CHW tensor to uint8 BGR for OpenCV."""
    t = image_chw.detach().cpu().float().squeeze(0).numpy()
    m = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
    s = np.array(std, dtype=np.float32).reshape(3, 1, 1)
    t = t * s + m
    t = np.clip(t * 255.0, 0, 255).astype(np.uint8)
    rgb = np.transpose(t, (1, 2, 0))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cam_to_heatmap_bgr(cam_01: np.ndarray) -> np.ndarray:
    """uint8 color heatmap (JET) from CAM in [0, 1], shape [H, W]."""
    u8 = np.clip(cam_01 * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET)


def overlay_heatmap(base_bgr: np.ndarray, heatmap_bgr: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend base image with heatmap."""
    return cv2.addWeighted(base_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0)
