"""CLI: Grad-CAM visualizations for a trained checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd
import torch
from PIL import Image

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.data.isic2017 import CLASS_NAMES as ISIC_CLASS_NAMES
from comp472_cnn.data.ham10000 import CLASS_NAMES as HAM_CLASS_NAMES
from comp472_cnn.data.transforms import IMAGENET_MEAN, IMAGENET_STD, get_val_transforms
from comp472_cnn.interpret.gradcam import GradCAM, cam_to_heatmap_bgr, overlay_heatmap, tensor_to_display_bgr
from comp472_cnn.interpret.target_layers import get_gradcam_target
from comp472_cnn.models.factory import create_model
from comp472_cnn.utils.io import load_config, save_json


def _default_device() -> torch.device:
    return (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps")
        if torch.mps.is_available()
        else torch.device("cpu")
    )


def _resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return _default_device()
    return torch.device(arg)


def _get_submodule(model: torch.nn.Module, dotted_path: str) -> torch.nn.Module:
    obj: torch.nn.Module = model
    for part in dotted_path.split("."):
        if not part:
            raise ValueError(f"Invalid --target-layer path: {dotted_path!r}")
        obj = getattr(obj, part)
    if not isinstance(obj, torch.nn.Module):
        raise ValueError(f"--target-layer {dotted_path!r} is not an nn.Module")
    return obj


def _class_names_for_dataset(cfg: dict) -> list[str]:
    dataset_name = cfg.get("dataset", "isic2017")
    if dataset_name == "isic2017":
        return list(ISIC_CLASS_NAMES)
    if dataset_name == "derm12345":
        repo_root = Path(cfg.get("repo_root", ".")).resolve()
        processed_dir = Path(cfg["processed_dir"])
        if not processed_dir.is_absolute():
            processed_dir = repo_root / processed_dir
        manifest = pd.read_csv(processed_dir / "manifest_train.csv")
        return sorted(manifest["label_name"].unique().tolist())
    if dataset_name == "ham10000":
        return list(HAM_CLASS_NAMES)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM for a trained checkpoint.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--images", nargs="+", required=True, help="One or more image paths")
    parser.add_argument(
        "--output-dir",
        default="gradcam_outputs",
        help="Directory for heatmap, overlay, and JSON files (default: ./gradcam_outputs)",
    )
    parser.add_argument(
        "--target-class",
        type=int,
        default=None,
        help="Class index for CAM (default: predicted argmax)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help='Device: auto | cpu | cuda | mps (default: auto = cuda > mps > cpu)',
    )
    parser.add_argument(
        "--target-layer",
        default=None,
        help="Optional dotted path to override Grad-CAM layer (e.g. layer4)",
    )
    args = parser.parse_args()

    cfg = merge_config(get_default_config(), load_config(args.config))
    ckpt_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(args.device)

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    if "config" in ckpt:
        cfg = ckpt["config"]

    class_names = _class_names_for_dataset(cfg)
    num_classes = cfg["model"].get("num_classes", len(class_names))
    arch = cfg["model"]["name"]

    model = create_model(
        name=arch,
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    if args.target_layer:
        target = _get_submodule(model, args.target_layer)
    else:
        target = get_gradcam_target(model, arch)

    tfm = get_val_transforms(cfg)
    mean_t = tuple(float(x) for x in IMAGENET_MEAN)
    std_t = tuple(float(x) for x in IMAGENET_STD)

    for image_path in args.images:
        path = Path(image_path)
        stem = path.stem
        pil = Image.open(path).convert("RGB")
        input_tensor = tfm(pil).unsqueeze(0).to(device)

        with torch.no_grad():
            logits_preview = model(input_tensor)
        if args.target_class is not None:
            target_cls = int(args.target_class)
        else:
            target_cls = int(logits_preview.argmax(dim=1).item())

        grad_cam = GradCAM(model, target)
        try:
            try:
                cam, logits = grad_cam.compute(input_tensor, target_cls)
            except RuntimeError as e:
                if device.type == "mps" or "mps" in str(e).lower():
                    print(
                        "Grad-CAM failed on the current device (often MPS + hooks/backward). "
                        "Try again with: --device cpu",
                        file=sys.stderr,
                    )
                raise
        finally:
            grad_cam.remove()

        probs = torch.softmax(logits, dim=1).squeeze(0)
        pred_cls = int(logits.argmax(dim=1).item())
        pred_prob = float(probs[pred_cls].item())

        heatmap_bgr = cam_to_heatmap_bgr(cam)
        base_bgr = tensor_to_display_bgr(input_tensor, mean_t, std_t)
        overlay_bgr = overlay_heatmap(base_bgr, heatmap_bgr)

        cv2.imwrite(str(output_dir / f"{stem}_heatmap.png"), heatmap_bgr)
        cv2.imwrite(str(output_dir / f"{stem}_overlay.png"), overlay_bgr)

        meta = {
            "predicted_class": pred_cls,
            "predicted_prob": pred_prob,
            "target_class": target_cls,
            "architecture": arch,
            "checkpoint": str(ckpt_path.resolve()),
            "image_path": str(path.resolve()),
        }
        save_json(meta, str(output_dir / f"{stem}_gradcam.json"))

        cam_max = float(cam.max())
        if cam_max <= 1e-6:
            print(f"Warning: CAM is nearly zero for {path.name}", file=sys.stderr)

    print(f"Grad-CAM outputs written to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
