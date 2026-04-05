"""CLI: train model on supported datasets."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.data.isic2017 import CLASS_NAMES as ISIC_CLASS_NAMES, get_isic2017_dataloaders
from comp472_cnn.data.derm12345 import get_derm12345_dataloaders
from comp472_cnn.data.ham10000 import CLASS_NAMES as HAM_CLASS_NAMES, get_ham10000_dataloaders
from comp472_cnn.models.factory import create_model
from comp472_cnn.train.trainer import Trainer
from comp472_cnn.utils.io import load_config
from comp472_cnn.utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser(description="Train CNN on a configured dataset.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    cfg = merge_config(get_default_config(), load_config(args.config))
    set_seed(cfg.get("seed", 42))

    dataset_name = cfg.get("dataset", "isic2017")

    repo_root = Path(cfg.get("repo_root", ".")).resolve()
    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = repo_root / processed_dir

    if dataset_name == "isic2017":
        loaders = get_isic2017_dataloaders(cfg)
        class_names = ISIC_CLASS_NAMES
    elif dataset_name == "derm12345":
        loaders = get_derm12345_dataloaders(cfg)
        manifest = pd.read_csv(processed_dir / "manifest_train.csv")
        class_names = sorted(manifest["label_name"].unique().tolist())
    elif dataset_name == "ham10000":
        loaders = get_ham10000_dataloaders(cfg)
        class_names = HAM_CLASS_NAMES
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    num_classes = cfg.get("model", {}).get("num_classes", len(class_names))

    model = create_model(
        name=cfg["model"]["name"],
        num_classes=num_classes,
        pretrained=cfg["model"].get("pretrained", True),
        freeze_backbone=cfg["model"].get("freeze_backbone", False),
    )

    # Class weights for weighted CE loss (default on). Always length num_classes;
    # missing classes get default weight 1.0 so the loss is well-defined.
    class_weights = None
    if cfg.get("training", {}).get("use_weighted_loss", True):
        manifest = pd.read_csv(processed_dir / "manifest_train.csv")
        counts = manifest["label"].value_counts()
        default_weight = 1.0
        class_weights = []
        for c in range(num_classes):
            if c in counts.index:
                class_weights.append(1.0 / counts[c])
            else:
                class_weights.append(default_weight)

    trainer = Trainer(
        model,
        loaders["train"],
        loaders["val"],
        cfg,
        class_weights=class_weights,
        class_names=class_names,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
