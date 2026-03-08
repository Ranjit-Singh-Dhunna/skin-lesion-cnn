"""ISIC 2017 Task 3: data preparation, dataset, and dataloaders."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from comp472_cnn.utils.io import ensure_dir, save_json

# Task 3 label mapping: (melanoma, seborrheic_keratosis) -> int
# (1,0)=melanoma=0, (0,1)=seborrheic_keratosis=1, (0,0)=nevus=2
CLASS_NAMES = ["melanoma", "seborrheic_keratosis", "nevus"]


def _label_from_row(row: pd.Series) -> int:
    mel, sk = float(row["melanoma"]), float(row["seborrheic_keratosis"])
    if mel >= 0.5:
        return 0
    if sk >= 0.5:
        return 1
    return 2


def _resolve_image_path(
    image_id: str,
    split: str,
    raw_dir: Path,
    raw_dir_rel: str,
    repo_root: Path,
) -> str:
    """
    Resolve repo-relative path for an image. Tries flattened layout first, then nested.
    Only .jpg is considered; _superpixels.png and other non-.jpg files are ignored.
    Returns repo-relative path string. Raises FileNotFoundError if not found.
    """
    # Flattened: images/train/*.jpg or images/val/*.jpg
    flat_rel = f"{raw_dir_rel}/images/{split}/{image_id}.jpg"
    flat_abs = repo_root / flat_rel
    if flat_abs.exists():
        return flat_rel
    # Nested: images/train/ISIC-2017_Training_Data/*.jpg or images/val/ISIC-2017_Validation_Data/*.jpg
    subdir = "ISIC-2017_Training_Data" if split == "train" else "ISIC-2017_Validation_Data"
    nested_rel = f"{raw_dir_rel}/images/{split}/{subdir}/{image_id}.jpg"
    nested_abs = raw_dir / "images" / split / subdir / f"{image_id}.jpg"
    if nested_abs.exists():
        return nested_rel
    raise FileNotFoundError(
        f"Image not found for {image_id} (tried flattened and nested under {raw_dir}/images/{split}/)"
    )


def prepare_isic2017(cfg: dict) -> None:
    """
    Read raw ISIC 2017 Task 3 CSVs, validate image paths, write manifests and summaries.
    Manifest paths are repo-relative. Supports both flattened (images/train/*.jpg) and
    nested (images/train/ISIC-2017_Training_Data/*.jpg) layouts; only .jpg files are used.
    Optional max_samples caps each split for smoke tests.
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

    labels_dir = raw_dir / "labels"
    train_csv = labels_dir / "ISIC-2017_Training_Part3_GroundTruth.csv"
    val_csv = labels_dir / "ISIC-2017_Validation_Part3_GroundTruth.csv"

    def build_manifest(csv_path: Path, split: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        rows = []
        for _, row in df.iterrows():
            image_id = row["image_id"]
            label = _label_from_row(row)
            label_name = CLASS_NAMES[label]
            image_path_rel = _resolve_image_path(
                image_id, split, raw_dir, raw_dir_rel, repo_root
            )
            rows.append({
                "image_id": image_id,
                "image_path": image_path_rel,
                "label": label,
                "label_name": label_name,
            })
        manifest = pd.DataFrame(rows)
        if max_samples is not None:
            n = min(max_samples, len(manifest))
            num_classes = len(CLASS_NAMES)
            seed = cfg.get("seed", 42)
            if n >= num_classes and manifest["label"].nunique() >= num_classes:
                try:
                    from sklearn.model_selection import train_test_split
                    manifest, _ = train_test_split(
                        manifest, train_size=n, stratify=manifest["label"], random_state=seed
                    )
                except ValueError:
                    manifest = manifest.sample(n=n, random_state=seed)
            else:
                manifest = manifest.sample(n=min(n, len(manifest)), random_state=seed)
        return manifest

    ensure_dir(processed_dir)
    manifest_train = build_manifest(train_csv, "train")
    manifest_val = build_manifest(val_csv, "val")

    manifest_train.to_csv(processed_dir / "manifest_train.csv", index=False)
    manifest_val.to_csv(processed_dir / "manifest_val.csv", index=False)

    def class_counts(manifest: pd.DataFrame) -> dict:
        return manifest["label_name"].value_counts().to_dict()

    train_counts = class_counts(manifest_train)
    val_counts = class_counts(manifest_val)
    class_distribution = {"train": train_counts, "val": val_counts}
    save_json(class_distribution, str(processed_dir / "class_distribution.json"))

    split_summary = {
        "train_total": len(manifest_train),
        "val_total": len(manifest_val),
        "class_names": CLASS_NAMES,
        "label_map": {i: CLASS_NAMES[i] for i in range(len(CLASS_NAMES))},
    }
    save_json(split_summary, str(processed_dir / "split_summary.json"))

    print(f"ISIC 2017 preparation done. Processed dir: {processed_dir}")
    print(f"  Train: {len(manifest_train)} samples — {train_counts}")
    print(f"  Val:   {len(manifest_val)} samples — {val_counts}")


class ISIC2017Dataset(Dataset):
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


def get_isic2017_dataloaders(cfg: dict):
    """
    Build train and val DataLoaders. Uses weighted loss by default; optional
    use_weighted_sampler for oversampling minority classes in the train loader.
    """
    import torch  # avoid circular import at top

    from comp472_cnn.data.transforms import get_train_transforms, get_val_transforms

    repo_root = str(Path(cfg.get("repo_root", ".")).resolve())
    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = Path(repo_root) / processed_dir

    train_tf = get_train_transforms(cfg)
    val_tf = get_val_transforms(cfg)

    train_ds = ISIC2017Dataset(
        str(processed_dir / "manifest_train.csv"),
        transform=train_tf,
        root_dir=repo_root,
    )
    val_ds = ISIC2017Dataset(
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
