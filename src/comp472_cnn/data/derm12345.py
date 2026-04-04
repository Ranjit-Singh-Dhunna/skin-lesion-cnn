"""DERM12345: data preparation, dataset, and dataloaders."""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler

from comp472_cnn.utils.io import ensure_dir, save_json


def _resolve_image_path(
    image_id: str,
    split: str,
    raw_dir: Path,
    raw_dir_rel: str,
    repo_root: Path,
) -> str | None:
    """
    Resolve repo-relative path for a DERM12345 image.
    Tries split-based layout first (images/{split}/*.jpg), then flat (images/*.jpg).
    Returns repo-relative path string, or None if not found.
    """
    # Split-based: images/train/*.jpg or images/test/*.jpg
    split_rel = f"{raw_dir_rel}/images/{split}/{image_id}.jpg"
    if (repo_root / split_rel).exists():
        return split_rel
    # Flat: images/*.jpg
    flat_rel = f"{raw_dir_rel}/images/{image_id}.jpg"
    if (repo_root / flat_rel).exists():
        return flat_rel
    return None


def _extract_archives(raw_dir: Path) -> None:
    """
    Extract DERM12345 zip archives into images/train/ and images/test/, flattening
    the per-class subdirectory (e.g. ha/DERM_xxx.jpg -> images/train/DERM_xxx.jpg).
    Skips a target directory that already contains .jpg files (idempotent).
    """
    import zipfile

    archives_dir = raw_dir / "archives"
    train_dir = raw_dir / "images" / "train"
    test_dir = raw_dir / "images" / "test"

    def _extract_to(zip_paths: list, target_dir: Path) -> None:
        if target_dir.exists() and next(target_dir.glob("*.jpg"), None) is not None:
            print(f"  Skipping extraction: {target_dir} already contains images.")
            return
        target_dir.mkdir(parents=True, exist_ok=True)
        for zip_path in zip_paths:
            zip_path = Path(zip_path)
            if not zip_path.exists():
                raise FileNotFoundError(f"Archive not found: {zip_path}")
            print(f"  Extracting {zip_path.name} -> {target_dir} ...")
            with zipfile.ZipFile(zip_path) as z:
                for member in z.infolist():
                    if not member.filename.endswith(".jpg"):
                        continue
                    fname = Path(member.filename).name
                    with z.open(member) as src, open(target_dir / fname, "wb") as dst:
                        dst.write(src.read())

    _extract_to(
        [archives_dir / "derm12345_train_part_1.zip", archives_dir / "derm12345_train_part_2.zip"],
        train_dir,
    )
    _extract_to([archives_dir / "derm12345_test.zip"], test_dir)


def prepare_derm12345(cfg: dict) -> None:
    """
    Read raw DERM12345 CSVs, validate image paths, write manifests and summaries.
    Extracts zip archives into images/train/ and images/test/ if not already done.
    Manifest paths are repo-relative. Tries split-based (images/{split}/*.jpg) and
    flat (images/*.jpg) layouts; only .jpg files are used.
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
    val_size = cfg.get("val_size", 0.15)
    seed = cfg.get("seed", 42)
    max_samples = cfg.get("max_samples")

    _extract_archives(raw_dir)

    labels_dir = raw_dir / "labels"
    train_csv = labels_dir / "derm12345_metadata_train.csv"
    test_csv = labels_dir / "derm12345_metadata_test.csv"

    def build_manifest(csv_path: Path, split: str):
        df = pd.read_csv(csv_path)
        rows = []
        skipped = 0
        for _, row in df.iterrows():
            image_id = str(row["image_id"]).strip()
            label_name = str(row["label"]).strip()
            image_path_rel = _resolve_image_path(
                image_id, split, raw_dir, raw_dir_rel, repo_root
            )
            if image_path_rel is None:
                skipped += 1
                continue
            rows.append({
                "image_id": image_id,
                "image_path": image_path_rel,
                "label_name": label_name,
            })
        return pd.DataFrame(rows), skipped

    ensure_dir(processed_dir)
    manifest_train_full, skip_train = build_manifest(train_csv, "train")
    manifest_test, skip_test = build_manifest(test_csv, "test")
    missing_images = skip_train + skip_test

    if manifest_train_full.empty:
        raise ValueError("No valid training rows found after checking image paths.")
    if manifest_test.empty:
        print("Warning: no test rows found in metadata CSVs.")

    # Build label mapping from all available classes
    all_label_names = pd.concat(
        [manifest_train_full["label_name"], manifest_test["label_name"]]
    ).unique()
    class_names = sorted(all_label_names)
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    idx_to_label = {i: name for name, i in label_to_idx.items()}

    manifest_train_full["label"] = manifest_train_full["label_name"].map(label_to_idx)
    manifest_test["label"] = manifest_test["label_name"].map(label_to_idx)

    # Create validation split from training only
    from sklearn.model_selection import train_test_split

    train_df, val_df = train_test_split(
        manifest_train_full,
        test_size=val_size,
        stratify=manifest_train_full["label"],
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
    df_test = maybe_cap(manifest_test)

    manifest_cols = ["image_id", "image_path", "label", "label_name"]
    train_df[manifest_cols].to_csv(processed_dir / "manifest_train.csv", index=False)
    val_df[manifest_cols].to_csv(processed_dir / "manifest_val.csv", index=False)
    df_test[manifest_cols].to_csv(processed_dir / "manifest_test.csv", index=False)

    def class_counts(manifest: pd.DataFrame) -> dict:
        return manifest["label_name"].value_counts().sort_index().to_dict()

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


def get_derm12345_dataloaders(cfg: dict):
    """
    Build train/val/test DataLoaders. Uses weighted loss by default; optional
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

    train_ds = DERM12345Dataset(
        str(processed_dir / "manifest_train.csv"),
        transform=train_tf,
        root_dir=repo_root,
    )
    val_ds = DERM12345Dataset(
        str(processed_dir / "manifest_val.csv"),
        transform=val_tf,
        root_dir=repo_root,
    )
    test_ds = DERM12345Dataset(
        str(processed_dir / "manifest_test.csv"),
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
        num_classes = train_ds.manifest["label"].nunique()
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
