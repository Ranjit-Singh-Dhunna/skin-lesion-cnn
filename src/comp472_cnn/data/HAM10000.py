"""HAM10000: data preparation, dataset, and dataloaders."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from comp472_cnn.utils.io import ensure_dir, save_json

# HAM10000 standard 7 classes based on the 'dx' column
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

def _resolve_image_path(
    image_id: str,
    raw_dir: Path,
    raw_dir_rel: str,
    repo_root: Path,
) -> str:
    """
    Resolve repo-relative path for a HAM10000 image. 
    Tries a flattened 'images' folder first, then typical subfolders like HAM10000_images_part_1.
    """
    possible_subdirs = ["processed_images_dataset/processed_images", "images", "HAM10000_images_part_1", "HAM10000_images_part_2", ""]
    
    for subdir in possible_subdirs:
        rel_path = f"{raw_dir_rel}/{subdir}/{image_id}.jpg".replace("//", "/")
        abs_path = repo_root / rel_path
        if abs_path.exists():
            return rel_path
            
    raise FileNotFoundError(
        f"Image not found for {image_id} in {raw_dir_rel}"
    )

def prepare_ham10000(cfg: dict) -> None:
    """
    Read raw HAM10000 metadata CSV, map labels, perform 80/20 train/val split, 
    validate image paths, write manifests and summaries.
    """
    repo_root = Path(cfg.get("repo_root", ".")).resolve()
    raw_dir = Path(cfg["raw_dir"])
    if not raw_dir.is_absolute():
        raw_dir = repo_root / raw_dir
    raw_dir_rel = cfg["raw_dir"].rstrip("/")
    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = repo_root / processed_dir
    max_samples = cfg.get("max_samples")
    seed = cfg.get("seed", 42)

    metadata_csv = raw_dir / "HAM10000_metadata.csv"
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found at {metadata_csv}")

    df = pd.read_csv(metadata_csv)
    
    rows = []
    for _, row in df.iterrows():
        image_id = row["image_id"]
        dx = row["dx"]
        
        # Skip unknown classes if any anomalies exist
        if dx not in LABEL_MAP:
            continue
            
        label = LABEL_MAP[dx]
        try:
            image_path_rel = _resolve_image_path(image_id, raw_dir, raw_dir_rel, repo_root)
            rows.append({
                "image_id": image_id,
                "image_path": image_path_rel,
                "label": label,
                "label_name": dx,
            })
        except FileNotFoundError:
            continue # Skip images missing from disk

    manifest = pd.DataFrame(rows)

    # HAM10000 is typically a single CSV, so we must split it into train/val
    train_manifest, val_manifest = train_test_split(
        manifest, test_size=0.2, stratify=manifest["label"], random_state=seed
    )

    def apply_max_samples(manifest_df: pd.DataFrame) -> pd.DataFrame:
        if max_samples is not None:
            n = min(max_samples, len(manifest_df))
            num_classes = len(CLASS_NAMES)
            if n >= num_classes and manifest_df["label"].nunique() >= num_classes:
                try:
                    manifest_df, _ = train_test_split(
                        manifest_df, train_size=n, stratify=manifest_df["label"], random_state=seed
                    )
                except ValueError:
                    manifest_df = manifest_df.sample(n=n, random_state=seed)
            else:
                manifest_df = manifest_df.sample(n=min(n, len(manifest_df)), random_state=seed)
        return manifest_df

    train_manifest = apply_max_samples(train_manifest)
    val_manifest = apply_max_samples(val_manifest)

    ensure_dir(processed_dir)
    train_manifest.to_csv(processed_dir / "manifest_train.csv", index=False)
    val_manifest.to_csv(processed_dir / "manifest_val.csv", index=False)

    def class_counts(manifest_df: pd.DataFrame) -> dict:
        return manifest_df["label_name"].value_counts().to_dict()

    train_counts = class_counts(train_manifest)
    val_counts = class_counts(val_manifest)
    class_distribution = {"train": train_counts, "val": val_counts}
    save_json(class_distribution, str(processed_dir / "class_distribution.json"))

    split_summary = {
        "train_total": len(train_manifest),
        "val_total": len(val_manifest),
        "class_names": CLASS_NAMES,
        "label_map": {i: CLASS_NAMES[i] for i in range(len(CLASS_NAMES))},
    }
    save_json(split_summary, str(processed_dir / "split_summary.json"))

    print(f"HAM10000 preparation done. Processed dir: {processed_dir}")
    print(f"  Train: {len(train_manifest)} samples — {train_counts}")
    print(f"  Val:   {len(val_manifest)} samples — {val_counts}")

class HAM10000Dataset(Dataset):
    """Dataset that reads from manifest CSV; image_path in manifest is repo-relative."""

    def __init__(self, manifest_path: str, transform=None, root_dir: str = "."):
        self.manifest = pd.read_csv(manifest_path)
        self.transform = transform
        self.root_dir = Path(root_dir).resolve()

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]
        image_path = self.root_dir / row["image_path"]
        image = Image.open(image_path).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label

def get_ham10000_dataloaders(cfg: dict):
    """
    Build train and val DataLoaders. Uses weighted loss by default; optional
    use_weighted_sampler for oversampling minority classes in the train loader.
    """
    import torch

    from comp472_cnn.data.transforms import get_train_transforms, get_val_transforms

    repo_root = str(Path(cfg.get("repo_root", ".")).resolve())
    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = Path(repo_root) / processed_dir

    train_tf = get_train_transforms(cfg)
    val_tf = get_val_transforms(cfg)

    train_ds = HAM10000Dataset(
        str(processed_dir / "manifest_train.csv"),
        transform=train_tf,
        root_dir=repo_root,
    )
    val_ds = HAM10000Dataset(
        str(processed_dir / "manifest_val.csv"),
        transform=val_tf,
        root_dir=repo_root,
    )

    batch_size = cfg.get("training", {}).get("batch_size", 32)
    num_workers = cfg.get("num_workers", 0)
    use_weighted_sampler = cfg.get("training", {}).get("use_weighted_sampler", False)
    
    # Apple Silicon MPS: pin_memory=False to avoid MPS warnings
    pin_memory = not (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    )

    train_sampler = None
    if use_weighted_sampler:
        labels = train_ds.manifest["label"].values
        num_classes = len(CLASS_NAMES)
        class_counts = pd.Series(labels).value_counts()
        weight_by_class = {}
        for c in range(num_classes):
            weight_by_class[c] = 1.0 / class_counts[c] if c in class_counts.index else 1.0
        sample_weights = torch.tensor(
            [weight_by_class[l] for l in labels], dtype=torch.float
        )
        train_sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return {"train": train_loader, "val": val_loader}