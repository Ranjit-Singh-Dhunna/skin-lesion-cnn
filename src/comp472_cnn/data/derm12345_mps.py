"""Derm12345: Optimized binary classification (Benign/Malignant) loaders."""

from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["Benign", "Malignant"]
LABEL_MAP = {"Benign": 0, "Malignant": 1}

class DermDataset(Dataset):
    def __init__(self, manifest, root_dir, transform=None):
        self.manifest = manifest
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        image_id = row["isic_id"]
        # In this dataset, images are usually in images/ folder
        path = self.root_dir / "images" / f"{image_id}.jpg"
        if not path.exists():
            raise FileNotFoundError(f"Image {image_id} not found at {path}")
            
        image = Image.open(path).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label

def get_derm12345_dataloaders(cfg):
    from comp472_cnn.data.transforms import get_train_transforms, get_val_transforms
    
    raw_dir = Path(cfg["raw_dir"])
    metadata_path = raw_dir / "metadata.csv"
    df = pd.read_csv(metadata_path)
    
    # Filter for Benign/Malignant
    df = df[df["diagnosis_1"].isin(["Benign", "Malignant"])]
    df["label"] = df["diagnosis_1"].map(LABEL_MAP)
    
    seed = cfg.get("seed", 42)
    train_df, val_df = train_test_split(
        df, test_size=0.15, stratify=df["label"], random_state=seed
    )
    
    train_tf = get_train_transforms(cfg)
    val_tf = get_val_transforms(cfg)
    
    train_ds = DermDataset(train_df, raw_dir, transform=train_tf)
    val_ds = DermDataset(val_df, raw_dir, transform=val_tf)
    
    batch_size = cfg.get("training", {}).get("batch_size", 64)
    num_workers = cfg.get("num_workers", 8)
    is_mps = torch.backends.mps.is_available()
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, persistent_workers=(num_workers > 0),
        pin_memory=(not is_mps)
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, persistent_workers=(num_workers > 0),
        pin_memory=(not is_mps)
    )
    
    return {"train": train_loader, "val": val_loader, "class_names": CLASS_NAMES}
