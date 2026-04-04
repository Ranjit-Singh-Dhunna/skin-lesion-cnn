"""CLI: train a configured model on the selected dataset."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.models.factory import create_model
from comp472_cnn.train.trainer import Trainer
from comp472_cnn.utils.io import load_config
from comp472_cnn.utils.seed import set_seed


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
    parser = argparse.ArgumentParser(description="Train CNN on ISIC 2017.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    cfg = merge_config(get_default_config(), load_config(args.config))
    set_seed(cfg.get("seed", 42))

    class_names, dataloader_builder = get_dataset_components(cfg["dataset"])
    loaders = dataloader_builder(cfg)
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
        repo_root = Path(cfg.get("repo_root", ".")).resolve()
        processed_dir = Path(cfg["processed_dir"])
        if not processed_dir.is_absolute():
            processed_dir = repo_root / processed_dir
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
