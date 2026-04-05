"""HAM10000: Optimized data loaders for local datasets on MPS."""

from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

class HAM10000Dataset(Dataset):
    def __init__(self, manifest, root_dir, transform=None):
        self.manifest = manifest
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, idx):
        row = self.manifest.iloc[idx]
        image_id = row["image_id"]
        
        # Resolve path across multiple parts
        for subdir in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
            path = self.root_dir / subdir / f"{image_id}.jpg"
            if path.exists():
                image = Image.open(path).convert("RGB")
                break
        else:
            raise FileNotFoundError(f"Image {image_id} not found in {self.root_dir}")
            
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label

def get_ham10000_dataloaders(cfg):
    from comp472_cnn.data.transforms import get_train_transforms, get_val_transforms
    
    raw_dir = Path(cfg["raw_dir"])
    metadata_path = raw_dir / "HAM10000_metadata.csv"
    df = pd.read_csv(metadata_path)
    
    # Filter and encode
    df["label"] = df["dx"].map(LABEL_MAP)
    df = df.dropna(subset=["label"])
    
    seed = cfg.get("seed", 42)
    train_df, val_df = train_test_split(
        df, test_size=0.15, stratify=df["label"], random_state=seed
    )
    
    train_tf = get_train_transforms(cfg)
    val_tf = get_val_transforms(cfg)
    
    train_ds = HAM10000Dataset(train_df, raw_dir, transform=train_tf)
    val_ds = HAM10000Dataset(val_df, raw_dir, transform=val_tf)
    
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
