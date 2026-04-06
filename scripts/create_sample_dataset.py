"""Create a small reproducible sample dataset for quick pipeline smoke testing."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from comp472_cnn.data.ham10000 import CLASS_NAMES as HAM_CLASS_NAMES
from comp472_cnn.data.isic2017 import CLASS_NAMES as ISIC_CLASS_NAMES
from comp472_cnn.utils.io import ensure_dir, load_json, save_json, save_yaml

OUTPUT_DIR = REPO_ROOT / "data" / "sample_test_100"
CONFIG_PATH = REPO_ROOT / "configs" / "sample_test_100.yaml"

_STATIC_CLASS_NAMES = {
    "ham10000": HAM_CLASS_NAMES,
    "isic2017": ISIC_CLASS_NAMES,
}


def _load_class_names(dataset: str, processed_dir: Path) -> list[str]:
    """Return ordered class names for a dataset."""
    names = _STATIC_CLASS_NAMES.get(dataset)
    if names is not None:
        return names
    label_map_path = processed_dir / "label_map.json"
    if label_map_path.exists():
        lm = load_json(str(label_map_path))
        return [lm[str(i)] for i in range(len(lm))]
    return None


def _write_config(dataset: str, num_classes: int, seed: int) -> None:
    """Generate configs/sample_test_100.yaml matching the selected dataset."""
    cfg = {
        "dataset": dataset,
        "repo_root": ".",
        "processed_dir": "data/sample_test_100",
        "output_dir": "outputs",
        "model": {
            "name": "resnet18",
            "num_classes": num_classes,
            "pretrained": True,
            "freeze_backbone": True,
        },
        "training": {
            "epochs": 2,
            "batch_size": 8,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "scheduler_patience": 1,
            "early_stopping_patience": 3,
            "use_weighted_loss": True,
            "use_weighted_sampler": False,
            "val_metric": "accuracy",
        },
        "image_size": 224,
        "seed": seed,
        "run_name": "sample_test_100",
        "num_workers": 0,
    }
    save_yaml(cfg, str(CONFIG_PATH))


def create_sample(dataset: str, seed: int, total: int) -> None:
    processed_dir = REPO_ROOT / "data" / "processed" / dataset
    train_path = processed_dir / "manifest_train.csv"
    val_path = processed_dir / "manifest_val.csv"

    if not train_path.exists() or not val_path.exists():
        sys.exit(
            f"Error: manifests not found in {processed_dir}.\n"
            f"Run the prepare step first (e.g. python -m comp472_cnn.cli.prepare_{dataset} "
            f"--config configs/{dataset}_prepare.yaml)."
        )

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    pool = pd.concat([df_train, df_val], ignore_index=True)

    if len(pool) < total:
        sys.exit(
            f"Error: source pool has only {len(pool)} images, "
            f"but {total} were requested."
        )

    # --- Stratified sample of `total` from the full pool ---
    try:
        sample, _ = train_test_split(
            pool,
            train_size=total,
            stratify=pool["label"],
            random_state=seed,
        )
    except ValueError:
        print("Warning: strict stratification failed, falling back to random sample.")
        sample = pool.sample(n=total, random_state=seed)

    # --- Split sample into 80 train / 20 val (stratified) ---
    n_val = total // 5  # 20 %
    n_train = total - n_val
    try:
        s_train, s_val = train_test_split(
            sample,
            train_size=n_train,
            test_size=n_val,
            stratify=sample["label"],
            random_state=seed,
        )
    except ValueError:
        print("Warning: stratified train/val split failed, falling back to random.")
        s_train = sample.iloc[:n_train]
        s_val = sample.iloc[n_train:]

    s_train = s_train.reset_index(drop=True)
    s_val = s_val.reset_index(drop=True)

    # --- Write outputs ---
    ensure_dir(str(OUTPUT_DIR))
    s_train.to_csv(OUTPUT_DIR / "manifest_train.csv", index=False)
    s_val.to_csv(OUTPUT_DIR / "manifest_val.csv", index=False)

    train_counts = s_train["label_name"].value_counts().to_dict()
    val_counts = s_val["label_name"].value_counts().to_dict()

    save_json(
        {"train": train_counts, "val": val_counts},
        str(OUTPUT_DIR / "class_distribution.json"),
    )

    class_names = _load_class_names(dataset, processed_dir)
    num_classes = sample["label"].nunique()
    if class_names is None:
        class_names = sorted(sample["label_name"].unique().tolist())

    save_json(
        {
            "source_dataset": dataset,
            "train_total": len(s_train),
            "val_total": len(s_val),
            "class_names": class_names,
            "label_map": {i: class_names[i] for i in range(len(class_names))},
            "seed": seed,
        },
        str(OUTPUT_DIR / "split_summary.json"),
    )

    # --- Generate matching training config ---
    _write_config(dataset, num_classes, seed)

    # --- Print summary ---
    all_counts = sample["label_name"].value_counts().sort_index()
    print(f"\nSample dataset created: {OUTPUT_DIR}")
    print(f"  Config written:       {CONFIG_PATH}")
    print(f"  Source:  {dataset}")
    print(f"  Seed:    {seed}")
    print(f"  Total:   {total}  (train={len(s_train)}, val={len(s_val)})")
    print(f"  Classes: {num_classes}")
    print(f"  Per-class counts:")
    for name, count in all_counts.items():
        print(f"    {name}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a small sample dataset for smoke testing."
    )
    parser.add_argument(
        "--dataset",
        choices=["ham10000", "isic2017", "derm12345"],
        default="ham10000",
        help="Source dataset to sample from (default: ham10000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--total", type=int, default=100, help="Total images to sample (default: 100)"
    )
    args = parser.parse_args()
    create_sample(args.dataset, args.seed, args.total)


if __name__ == "__main__":
    main()
