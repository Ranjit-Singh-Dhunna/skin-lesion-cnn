"""CLI: train model on supported datasets, optimized for Apple Silicon (MPS)."""

import argparse
from pathlib import Path
import pandas as pd
import torch

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.data.isic2019_mps import get_isic2019_dataloaders
from comp472_cnn.data.derm12345_mps import get_derm12345_dataloaders
from comp472_cnn.data.ham10000_mps import get_ham10000_dataloaders
from comp472_cnn.models.factory import create_model
from comp472_cnn.train.trainer_mps import TrainerMPS
from comp472_cnn.utils.io import load_config
from comp472_cnn.utils.seed import set_seed

def main():
    parser = argparse.ArgumentParser(description="Train CNN on MPS-optimized datasets.")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    
    cfg = merge_config(get_default_config(), load_config(args.config))
    set_seed(cfg.get("seed", 42))

    dataset_name = cfg.get("dataset", "isic2019")
    repo_root = Path(cfg.get("repo_root", ".")).resolve()
    
    # Processed dir still used for manifest caching
    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = repo_root / processed_dir

    if dataset_name == "isic2019":
        loaders_dict = get_isic2019_dataloaders(cfg)
    elif dataset_name == "derm12345":
        loaders_dict = get_derm12345_dataloaders(cfg)
    elif dataset_name == "ham10000":
        loaders_dict = get_ham10000_dataloaders(cfg)
    else:
        raise ValueError(f"Unsupported dataset for MPS training: {dataset_name}")

    loaders = {"train": loaders_dict["train"], "val": loaders_dict["val"]}
    class_names = loaders_dict["class_names"]

    num_classes = cfg.get("model", {}).get("num_classes", len(class_names))

    model = create_model(
        name=cfg["model"]["name"],
        num_classes=num_classes,
        pretrained=cfg["model"].get("pretrained", True),
        freeze_backbone=cfg["model"].get("freeze_backbone", False),
    )

    # Calculate class weights if needed
    class_weights = None
    if cfg.get("training", {}).get("use_weighted_loss", True):
        # For ISIC 2019, we calculate weights from the training manifest directly
        if dataset_name == "isic2019":
            train_df = loaders_dict["train"].dataset.manifest
            counts = train_df["label"].value_counts().to_dict()
            class_weights = [1.0 / counts[i] if i in counts else 1.0 for i in range(num_classes)]
        else:
            # Fallback for others using the processed manifest
            if (processed_dir / "manifest_train.csv").exists():
                manifest = pd.read_csv(processed_dir / "manifest_train.csv")
                counts = manifest["label"].value_counts()
                class_weights = [1.0 / counts[c] if c in counts.index else 1.0 for c in range(num_classes)]

    trainer = TrainerMPS(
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
