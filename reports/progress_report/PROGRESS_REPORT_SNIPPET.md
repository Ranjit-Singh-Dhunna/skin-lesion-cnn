# Progress Report Snippet

## Work completed so far

- End-to-end ISIC 2017 Task 3 classification pipeline in PyTorch: data preparation, training, validation, and evaluation with reportable metrics.
- Support for three standard architectures (ResNet-18, MobileNet V3 Small, ShuffleNet V2 x0.5) in both from-scratch and transfer-learning modes.
- Config-driven CLI: prepare data, train, and evaluate from YAML configs; weighted cross-entropy (default) and optional weighted sampler for class imbalance; deterministic seeding; checkpointing and early stopping.
- Explicit smoke-test config for fast runs (small data cap, 2 epochs) to produce preliminary outputs for the progress report.

## ISIC 2017 preprocessing pipeline

- Raw data remains under `data/raw/isic2017` (images in `images/train/` and `images/val/`, Task 3 labels in `labels/`).
- Preparation reads the Task 3 CSVs (`melanoma`, `seborrheic_keratosis`), maps (1,0)→melanoma, (0,1)→seborrheic keratosis, (0,0)→nevus, and validates that each image exists.
- Outputs under `data/processed/isic2017/`: manifest CSVs with **repo-relative** image paths, `class_distribution.json`, and `split_summary.json`. No copying of raw images.
- Optional `max_samples` cap per split for smoke tests.

## Experimental setup

- **Models:** ResNet-18, MobileNet V3 Small, ShuffleNet V2 x0.5 (torchvision). Transfer learning: ImageNet-pretrained backbone, optional frozen backbone with replaced classifier head.
- **Training:** Adam, ReduceLROnPlateau, weighted cross-entropy by default; optional weighted random sampler; configurable early stopping and validation metric (accuracy or F1 macro).
- **Data:** Resize to 224×224, ImageNet normalization; light augmentation (flips, rotation, color jitter) for training only.
- **Reproducibility:** Fixed seed via config; manifests and outputs under `data/processed/` and `outputs/<run_name>/`.

## Preliminary results

- After running prepare and train (or smoke test), outputs include: `metrics.json` (accuracy, precision, recall, F1 macro/weighted), `confusion_matrix.png`, `training_curves.png`, `best_model.pt`, `config_snapshot.yaml`, and `training_log.json`.
- Fill in actual numbers and short commentary once you have run at least one full or smoke-training run (e.g., ResNet-18 transfer or MobileNet scratch).

## Challenges encountered

- Class imbalance (e.g. nevus ~69%, melanoma ~19%, seborrheic keratosis ~13% in training): addressed with weighted cross-entropy and optional weighted sampler.
- Ensuring image paths in manifests are repo-relative so manifests are portable and version-control friendly.
- Aligning ISIC 2017 Task 3 CSV format (two binary columns) with a single integer label and correct train/val image paths (nested folder structure).

## Next steps

- Run full training for ResNet-18 (transfer), MobileNet V3 Small (scratch), and ShuffleNet V2 x0.5 (scratch); compare metrics and training curves.
- Add HAM10000 and DERM12345 dataset adapters (separate prepare + dataset modules) and configs; reuse existing trainer, eval, and model factory.
- Optional: add more architectures (e.g. VGG11, ResNet-50) in the model factory for the final report.
- Optional: integrate explainability (e.g. Grad-CAM) using the existing `explain/` package placeholder.
