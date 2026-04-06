"""Create a submission-ready ZIP of sampled images for pretrained-model testing."""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from comp472_cnn.data.ham10000 import CLASS_NAMES as HAM_CLASS_NAMES
from comp472_cnn.data.isic2017 import CLASS_NAMES as ISIC_CLASS_NAMES
from comp472_cnn.utils.io import ensure_dir, load_json, save_json

_STATIC_CLASS_NAMES = {
    "ham10000": HAM_CLASS_NAMES,
    "isic2017": ISIC_CLASS_NAMES,
}


def _load_class_names(dataset: str, processed_dir: Path) -> list[str]:
    names = _STATIC_CLASS_NAMES.get(dataset)
    if names is not None:
        return names
    label_map_path = processed_dir / "label_map.json"
    if label_map_path.exists():
        lm = load_json(str(label_map_path))
        return [lm[str(i)] for i in range(len(lm))]
    return None


def create_submission_set(
    dataset: str, seed: int, total: int, out_dir: Path
) -> None:
    processed_dir = REPO_ROOT / "data" / "processed" / dataset
    train_path = processed_dir / "manifest_train.csv"
    val_path = processed_dir / "manifest_val.csv"

    if not train_path.exists() or not val_path.exists():
        sys.exit(
            f"Error: manifests not found in {processed_dir}.\n"
            f"Run the prepare step first, e.g.:\n"
            f"  PYTHONPATH=src python -m comp472_cnn.cli.prepare_{dataset} "
            f"--config configs/{dataset}_prepare.yaml"
        )

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    pool = pd.concat([df_train, df_val], ignore_index=True)

    if len(pool) < total:
        sys.exit(
            f"Error: source pool has only {len(pool)} images, "
            f"but {total} were requested."
        )

    # --- Stratified sample ---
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

    sample = sample.reset_index(drop=True)

    # --- Prepare output dirs ---
    images_dir = out_dir / "images"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    ensure_dir(str(images_dir))

    # --- Copy images and build manifest rows ---
    manifest_rows = []
    missing = 0
    for _, row in sample.iterrows():
        src = REPO_ROOT / row["image_path"]
        if not src.exists():
            missing += 1
            continue
        dest = images_dir / src.name
        shutil.copy2(src, dest)
        manifest_rows.append(
            {
                "filename": src.name,
                "label": int(row["label"]),
                "label_name": row["label_name"],
                "source_dataset": dataset,
            }
        )

    if missing:
        print(f"Warning: {missing} source image(s) not found and skipped.")

    if not manifest_rows:
        sys.exit("Error: no images could be copied. Check that raw data exists.")

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)

    # --- Summary metadata ---
    class_names = _load_class_names(dataset, processed_dir)
    num_classes = manifest["label"].nunique()
    if class_names is None:
        class_names = sorted(manifest["label_name"].unique().tolist())

    per_class = manifest["label_name"].value_counts().sort_index().to_dict()

    summary = {
        "source_dataset": dataset,
        "total_images": len(manifest),
        "num_classes": num_classes,
        "class_names": class_names,
        "per_class_counts": per_class,
        "seed": seed,
    }
    save_json(summary, str(out_dir / "summary.json"))

    # --- Create ZIP ---
    artifacts_dir = REPO_ROOT / "artifacts"
    ensure_dir(str(artifacts_dir))
    zip_name = f"sample_test_{total}_{dataset}.zip"
    zip_path = artifacts_dir / zip_name

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(images_dir.iterdir()):
            zf.write(f, f"images/{f.name}")
        zf.write(out_dir / "manifest.csv", "manifest.csv")
        zf.write(out_dir / "summary.json", "summary.json")

    summary["zip_path"] = str(zip_path.relative_to(REPO_ROOT))
    save_json(summary, str(out_dir / "summary.json"))

    # --- Print summary ---
    print(f"\nSubmission sample set created")
    print(f"  Output folder: {out_dir.relative_to(REPO_ROOT)}")
    print(f"  ZIP file:      {zip_path.relative_to(REPO_ROOT)}")
    print(f"  Source:        {dataset}")
    print(f"  Seed:          {seed}")
    print(f"  Total images:  {len(manifest)}")
    print(f"  Classes:       {num_classes}")
    print(f"  Per-class counts:")
    for name, count in sorted(per_class.items()):
        print(f"    {name}: {count}")
    print(f"\nTo reproduce:")
    print(
        f"  PYTHONPATH=src python scripts/create_sample_submission_set.py "
        f"--dataset {dataset} --total {total} --seed {seed}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a submission-ready ZIP of sampled images."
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
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (default: data/sample_submission_<dataset>)",
    )
    args = parser.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir
    else:
        out_dir = REPO_ROOT / "data" / f"sample_submission_{args.dataset}"

    create_submission_set(args.dataset, args.seed, args.total, out_dir)


if __name__ == "__main__":
    main()
