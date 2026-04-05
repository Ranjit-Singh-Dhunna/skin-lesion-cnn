"""CLI: evaluate a trained checkpoint on validation set."""

import argparse
from pathlib import Path

import torch
import pandas as pd

from sklearn.metrics import classification_report

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.data.isic2017 import CLASS_NAMES as ISIC_CLASS_NAMES, get_isic2017_dataloaders
from comp472_cnn.data.derm12345 import get_derm12345_dataloaders
from comp472_cnn.data.ham10000 import CLASS_NAMES as HAM_CLASS_NAMES, get_ham10000_dataloaders
from comp472_cnn.eval.metrics import compute_confusion_matrix, compute_metrics
from comp472_cnn.eval.plots import plot_confusion_matrix
from comp472_cnn.models.factory import create_model
from comp472_cnn.utils.io import load_config, save_json


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on the configured validation set.")    
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    parser.add_argument("--output-dir", default=None, help="Where to save metrics/plots (default: same as checkpoint dir)")
    args = parser.parse_args()
    cfg = merge_config(get_default_config(), load_config(args.config))
    ckpt_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.mps.is_available() else torch.device("cpu") # prefer MPS over CPU

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    # Config comes from --config; legacy checkpoints may have "config" inside
    if "config" in ckpt:
        cfg = ckpt["config"]

    dataset_name = cfg.get("dataset", "isic2017")

    if dataset_name == "isic2017":
        loaders = get_isic2017_dataloaders(cfg)
        class_names = ISIC_CLASS_NAMES
    elif dataset_name == "derm12345":
        loaders = get_derm12345_dataloaders(cfg)

        repo_root = Path(cfg.get("repo_root", ".")).resolve()
        processed_dir = Path(cfg["processed_dir"])
        if not processed_dir.is_absolute():
            processed_dir = repo_root / processed_dir

        manifest = pd.read_csv(processed_dir / "manifest_train.csv")
        class_names = sorted(manifest["label_name"].unique().tolist())
    elif dataset_name == "ham10000":
        loaders = get_ham10000_dataloaders(cfg)
        class_names = HAM_CLASS_NAMES
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    num_classes = cfg["model"].get("num_classes", len(class_names))

    model = create_model(
        name=cfg["model"]["name"],
        num_classes=num_classes,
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
