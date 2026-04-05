"""ISIC 2019: data preparation and dataloaders for class-folder structure."""

import os
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

# ISIC 2019 Classes
CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]

class ISIC2019Dataset(Dataset):
    """Dataset for ISIC 2019 organized by class-folders."""
    def __init__(self, manifest, root_dir, transform=None):
        self.manifest = manifest
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        # Image is in a folder named after its label_name
        img_path = self.root_dir / row["label_name"] / f"{row['image']}.jpg"
        image = Image.open(img_path).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label

def get_isic2019_dataloaders(cfg):
    """Build optimized DataLoaders for ISIC 2019 on MPS."""
    from comp472_cnn.data.transforms import get_train_transforms, get_val_transforms

    raw_dir = Path(cfg["raw_dir"])
    ground_truth_path = raw_dir / "ISIC_2019_Training_GroundTruth.csv"
    df = pd.read_csv(ground_truth_path)

    # Convert one-hot to single label index
    # We take the column index (starting from 1) with the value 1.0
    label_cols = CLASS_NAMES
    df["label"] = df[label_cols].idxmax(axis=1).apply(lambda x: label_cols.index(x))
    df["label_name"] = df["label"].apply(lambda x: CLASS_NAMES[x])

    # Train/Val split (stratified)
    seed = cfg.get("seed", 42)
    train_df, val_df = train_test_split(
        df, test_size=0.15, stratify=df["label"], random_state=seed
    )

    train_tf = get_train_transforms(cfg)
    val_tf = get_val_transforms(cfg)

    train_ds = ISIC2019Dataset(train_df, raw_dir, transform=train_tf)
    val_ds = ISIC2019Dataset(val_df, raw_dir, transform=val_tf)

    batch_size = cfg.get("training", {}).get("batch_size", 64)
    num_workers = cfg.get("num_workers", 8)
    
    # MPS Optimization: persistent_workers and pin_memory logic
    is_mps = torch.backends.mps.is_available()
    
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(not is_mps), # pin_memory can sometimes hurt MPS performance or cause warnings
        persistent_workers=(num_workers > 0)
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(not is_mps),
        persistent_workers=(num_workers > 0)
    )

    return {"train": train_loader, "val": val_loader, "class_names": CLASS_NAMES}
