"""CLI: evaluate a trained checkpoint on the configured validation set."""

import argparse
from pathlib import Path

import torch

from sklearn.metrics import classification_report

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.eval.metrics import compute_confusion_matrix, compute_metrics
from comp472_cnn.eval.plots import plot_confusion_matrix
from comp472_cnn.models.factory import create_model
from comp472_cnn.utils.io import load_config, save_json


def get_dataset_components(dataset_name: str):
    """Return dataloaders builder and class names for the configured dataset."""
    if dataset_name == "isic2017":
        from comp472_cnn.data.isic2017 import CLASS_NAMES, get_isic2017_dataloaders

        return CLASS_NAMES, get_isic2017_dataloaders

    if dataset_name == "ham10000":
        from comp472_cnn.data.ham10000 import CLASS_NAMES, get_ham10000_dataloaders

        return CLASS_NAMES, get_ham10000_dataloaders

    raise ValueError(f"Unsupported dataset: {dataset_name}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on ISIC 2017 val set.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--output-dir", default=None, help="Where to save metrics/plots (default: same as checkpoint dir)")
    args = parser.parse_args()
    cfg = merge_config(get_default_config(), load_config(args.config))
    ckpt_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    # Config comes from --config; legacy checkpoints may have "config" inside
    if "config" in ckpt:
        cfg = ckpt["config"]

    class_names, dataloader_builder = get_dataset_components(cfg["dataset"])
    loaders = dataloader_builder(cfg)
    model = create_model(
        name=cfg["model"]["name"],
        num_classes=cfg["model"].get("num_classes", len(class_names)),
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loaders["val"]:
            images = images.to(device)
            pred = model(images).argmax(dim=1).cpu().numpy()
            all_preds.extend(pred)
            all_labels.extend(labels.numpy())
    y_pred = all_preds
    y_true = all_labels

    metrics = compute_metrics(y_true, y_pred, class_names)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_serializable = {k: v for k, v in metrics.items() if k != "classification_report"}
    save_json(metrics_serializable, str(output_dir / "metrics.json"))
    cm, _ = compute_confusion_matrix(y_true, y_pred, class_names)
    plot_confusion_matrix(cm, class_names, str(output_dir / "confusion_matrix.png"))

    report_str = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    with open(output_dir / "classification_report.txt", "w") as f:
        f.write(report_str)
        f.write(f"\nAccuracy: {metrics['accuracy']}\n")
        f.write(f"F1 macro: {metrics['f1_macro']}\n")
    print(f"Metrics and plots saved to {output_dir}")


if __name__ == "__main__":
    main()
