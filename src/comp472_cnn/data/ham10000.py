"""HAM10000: data preparation, dataset, and dataloaders."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler

from comp472_cnn.utils.io import ensure_dir, save_json

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}


def _resolve_image_path(
    image_id: str,
    raw_dir_rel: str,
    repo_root: Path,
) -> str:
    """
    Resolve repo-relative path for a HAM10000 image.
    Supports either the original folders or a resized/processed image folder.
    """
    possible_subdirs = [
        "processed_images_dataset/processed_images",
        "images",
        "HAM10000_images_part_1",
        "HAM10000_images_part_2",
        "",
    ]

    for subdir in possible_subdirs:
        rel_path = f"{raw_dir_rel}/{subdir}/{image_id}.jpg".replace("//", "/")
        if (repo_root / rel_path).exists():
            return rel_path

    raise FileNotFoundError(f"Image not found for {image_id} in {raw_dir_rel}")


def prepare_ham10000(cfg: dict) -> None:
    """
    Read HAM10000 metadata, validate image paths, and write train/val manifests.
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

    metadata_candidates = [
        raw_dir / "HAM10000_metadata.csv",
        raw_dir / "HAM10000_metadata.tab",
        raw_dir / "HAM10000_metadata",
    ]
    metadata_csv = next((path for path in metadata_candidates if path.exists()), None)
    if metadata_csv is None:
        raise FileNotFoundError(
            "Metadata file not found. Tried: "
            + ", ".join(str(path) for path in metadata_candidates)
        )

    df = pd.read_csv(metadata_csv)
    rows = []
    for _, row in df.iterrows():
        image_id = row["image_id"]
        dx = row["dx"]
        if dx not in LABEL_MAP:
            continue

        try:
            image_path_rel = _resolve_image_path(image_id, raw_dir_rel, repo_root)
        except FileNotFoundError:
            continue

        rows.append(
            {
                "image_id": image_id,
                "image_path": image_path_rel,
                "label": LABEL_MAP[dx],
                "label_name": dx,
            }
        )

    manifest = pd.DataFrame(rows)
    train_manifest, val_manifest = train_test_split(
        manifest,
        test_size=0.2,
        stratify=manifest["label"],
        random_state=seed,
    )

    def apply_max_samples(manifest_df: pd.DataFrame) -> pd.DataFrame:
        if max_samples is None:
            return manifest_df

        n = min(max_samples, len(manifest_df))
        num_classes = len(CLASS_NAMES)
        if n >= num_classes and manifest_df["label"].nunique() >= num_classes:
            try:
                manifest_df, _ = train_test_split(
                    manifest_df,
                    train_size=n,
                    stratify=manifest_df["label"],
                    random_state=seed,
                )
            except ValueError:
                manifest_df = manifest_df.sample(n=n, random_state=seed)
        else:
            manifest_df = manifest_df.sample(n=n, random_state=seed)
        return manifest_df

    train_manifest = apply_max_samples(train_manifest)
    val_manifest = apply_max_samples(val_manifest)

    ensure_dir(processed_dir)
    train_manifest.to_csv(processed_dir / "manifest_train.csv", index=False)
    val_manifest.to_csv(processed_dir / "manifest_val.csv", index=False)

    train_counts = train_manifest["label_name"].value_counts().to_dict()
    val_counts = val_manifest["label_name"].value_counts().to_dict()
    save_json(
        {"train": train_counts, "val": val_counts},
        str(processed_dir / "class_distribution.json"),
    )
    save_json(
        {
            "train_total": len(train_manifest),
            "val_total": len(val_manifest),
            "class_names": CLASS_NAMES,
            "label_map": {i: CLASS_NAMES[i] for i in range(len(CLASS_NAMES))},
        },
        str(processed_dir / "split_summary.json"),
    )

    print(f"HAM10000 preparation done. Processed dir: {processed_dir}")
    print(f"  Train: {len(train_manifest)} samples — {train_counts}")
    print(f"  Val:   {len(val_manifest)} samples — {val_counts}")


class HAM10000Dataset(Dataset):
    """Dataset that reads HAM10000 images from a manifest CSV."""

    def __init__(self, manifest_path: str, transform=None, root_dir: str = "."):
        self.manifest = pd.read_csv(manifest_path)
        self.transform = transform
        self.root_dir = Path(root_dir).resolve()

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]
        image = Image.open(self.root_dir / row["image_path"]).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label


def get_ham10000_dataloaders(cfg: dict):
    """Build train and val dataloaders for HAM10000."""
    from comp472_cnn.data.transforms import get_train_transforms, get_val_transforms

    repo_root = Path(cfg.get("repo_root", ".")).resolve()
    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = repo_root / processed_dir

    train_ds = HAM10000Dataset(
        str(processed_dir / "manifest_train.csv"),
        transform=get_train_transforms(cfg),
        root_dir=str(repo_root),
    )
    val_ds = HAM10000Dataset(
        str(processed_dir / "manifest_val.csv"),
        transform=get_val_transforms(cfg),
        root_dir=str(repo_root),
    )

    batch_size = cfg.get("training", {}).get("batch_size", 32)
    num_workers = cfg.get("num_workers", 0)
    use_weighted_sampler = cfg.get("training", {}).get("use_weighted_sampler", False)
    pin_memory = not (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    )

    train_sampler = None
    if use_weighted_sampler:
        labels = train_ds.manifest["label"].values
        class_counts = pd.Series(labels).value_counts()
        weight_by_class = {
            c: 1.0 / class_counts[c] if c in class_counts.index else 1.0
            for c in range(len(CLASS_NAMES))
        }
        sample_weights = torch.tensor(
            [weight_by_class[label] for label in labels], dtype=torch.float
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
