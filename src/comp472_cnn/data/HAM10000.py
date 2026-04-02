"""HAM10000: data preparation, dataset, and dataloaders."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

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
    possible_subdirs = ["images", "HAM10000_images_part_1", "HAM10000_images_part_2", ""]
    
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
            continue

    manifest = pd.DataFrame(rows)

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