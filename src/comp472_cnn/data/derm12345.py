"""DERM12345: data preparation, dataset, and dataloaders."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from comp472_cnn.utils.io import ensure_dir, save_json


def prepare_derm12345(cfg: dict) -> None:
    """
    Prepare DERM12345 manifests using derm12345_supplemental.csv.

    Expected raw_dir structure:
        raw_dir/
            images/
                ISIC_XXXXXXX.jpg
                ...
            derm12345_supplemental.csv

    Uses the provided split column:
        - train rows -> split into train/val
        - test rows  -> kept as test

    Writes:
        manifest_train.csv
        manifest_val.csv
        manifest_test.csv
        class_distribution.json
        split_summary.json
        label_map.json
    """
    repo_root = Path(cfg.get("repo_root", ".")).resolve()

    raw_dir = Path(cfg["raw_dir"])
    if not raw_dir.is_absolute():
        raw_dir = repo_root / raw_dir
    raw_dir_rel = cfg["raw_dir"].rstrip("/")

    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = repo_root / processed_dir

    csv_name = cfg.get("metadata_file", "derm12345_supplemental.csv")
    csv_path = raw_dir / csv_name

    val_size = cfg.get("val_size", 0.15)
    seed = cfg.get("seed", 42)
    label_col = cfg.get("label_column", "label")
    image_id_col = cfg.get("image_id_column", "isic_id")
    split_col = cfg.get("split_column", "split")
    max_samples = cfg.get("max_samples")

    df = pd.read_csv(csv_path)

    required_cols = [image_id_col, label_col, split_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_name}: {missing}")

    # Keep only rows whose image file exists
    def build_image_path_rel(image_id: str) -> str:
        return f"{raw_dir_rel}/images/{image_id}.jpg"

    rows = []
    missing_images = 0

    for _, row in df.iterrows():
        image_id = str(row[image_id_col]).strip()
        label_name = str(row[label_col]).strip()
        split_name = str(row[split_col]).strip().lower()

        image_path_rel = build_image_path_rel(image_id)
        image_path_abs = repo_root / image_path_rel

        if not image_path_abs.exists():
            missing_images += 1
            continue

        rows.append({
            "image_id": image_id,
            "image_path": image_path_rel,
            "label_name": label_name,
            "original_split": split_name,
        })

    df_clean = pd.DataFrame(rows)

    if df_clean.empty:
        raise ValueError("No valid rows found after checking image paths.")

    # Build label mapping from all available classes
    class_names = sorted(df_clean["label_name"].unique())
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    idx_to_label = {i: name for name, i in label_to_idx.items()}

    df_clean["label"] = df_clean["label_name"].map(label_to_idx)

    # Separate provided train / test
    df_train_full = df_clean[df_clean["original_split"] == "train"].copy()
    df_test = df_clean[df_clean["original_split"] == "test"].copy()

    if df_train_full.empty:
        raise ValueError("No training rows found in supplemental CSV.")
    if df_test.empty:
        print("Warning: no test rows found in supplemental CSV.")

    # Create validation split from training only
    from sklearn.model_selection import train_test_split

    train_df, val_df = train_test_split(
        df_train_full,
        test_size=val_size,
        stratify=df_train_full["label"],
        random_state=seed,
    )

    # Optional smoke-test cap
    def maybe_cap(df_split: pd.DataFrame) -> pd.DataFrame:
        if max_samples is None:
            return df_split
        n = min(max_samples, len(df_split))
        if n <= 0:
            return df_split.iloc[:0].copy()
        try:
            sampled, _ = train_test_split(
                df_split,
                train_size=n,
                stratify=df_split["label"],
                random_state=seed,
            )
            return sampled.copy()
        except ValueError:
            return df_split.sample(n=n, random_state=seed).copy()

    train_df = maybe_cap(train_df)
    val_df = maybe_cap(val_df)
    df_test = maybe_cap(df_test)

    # Save manifests
    ensure_dir(processed_dir)

    manifest_cols = ["image_id", "image_path", "label", "label_name"]
    train_df[manifest_cols].to_csv(processed_dir / "manifest_train.csv", index=False)
    val_df[manifest_cols].to_csv(processed_dir / "manifest_val.csv", index=False)
    df_test[manifest_cols].to_csv(processed_dir / "manifest_test.csv", index=False)

    # Save summaries
    def class_counts(df_split: pd.DataFrame) -> dict:
        return df_split["label_name"].value_counts().sort_index().to_dict()

    class_distribution = {
        "train": class_counts(train_df),
        "val": class_counts(val_df),
        "test": class_counts(df_test),
    }
    save_json(class_distribution, str(processed_dir / "class_distribution.json"))

    split_summary = {
        "train_total": len(train_df),
        "val_total": len(val_df),
        "test_total": len(df_test),
        "num_classes": len(class_names),
        "class_names": class_names,
        "missing_images_skipped": missing_images,
        "label_column": label_col,
        "image_id_column": image_id_col,
        "split_column": split_col,
        "val_size": val_size,
    }
    save_json(split_summary, str(processed_dir / "split_summary.json"))
    save_json(
        {
            "label_to_idx": label_to_idx,
            "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
        },
        str(processed_dir / "label_map.json"),
    )

    print(f"DERM12345 preparation done. Processed dir: {processed_dir}")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Val:   {len(val_df)} samples")
    print(f"  Test:  {len(df_test)} samples")
    print(f"  Classes: {len(class_names)}")
    if missing_images > 0:
        print(f"  Skipped {missing_images} rows due to missing image files.")


class DERM12345Dataset(Dataset):
    """Dataset that reads from manifest CSV; image_path is repo-relative."""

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


def get_derm12345_dataloaders(cfg: dict):
    """
    Build train/val/test DataLoaders.
    Supports optional weighted sampler on the training loader.
    """
    from comp472_cnn.data.transforms import get_train_transforms, get_val_transforms

    repo_root = str(Path(cfg.get("repo_root", ".")).resolve())
    processed_dir = Path(cfg["processed_dir"])
    if not processed_dir.is_absolute():
        processed_dir = Path(repo_root) / processed_dir

    train_tf = get_train_transforms(cfg)
    eval_tf = get_val_transforms(cfg)

    train_ds = DERM12345Dataset(
        str(processed_dir / "manifest_train.csv"),
        transform=train_tf,
        root_dir=repo_root,
    )
    val_ds = DERM12345Dataset(
        str(processed_dir / "manifest_val.csv"),
        transform=eval_tf,
        root_dir=repo_root,
    )
    test_ds = DERM12345Dataset(
        str(processed_dir / "manifest_test.csv"),
        transform=eval_tf,
        root_dir=repo_root,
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
        num_classes = train_ds.manifest["label"].nunique()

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
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }