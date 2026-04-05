"""Hyperparameter tuning helpers: default trial config paths for the trusted training CLI."""

from __future__ import annotations

# HAM10000 + ResNet-18 from scratch: learning-rate sweep (only `lr` and `run_name` differ vs baseline).
HAM10000_RESNET18_SCRATCH_LR_TUNING_CONFIGS: tuple[str, ...] = (
    "configs/ham10000_resnet18_scratch_tune_lr5e4.yaml",
    "configs/ham10000_resnet18_scratch_tune_lr1e3.yaml",
    "configs/ham10000_resnet18_scratch_tune_lr2e3.yaml",
    "configs/ham10000_resnet18_scratch_tune_lr5e3.yaml",
)


def default_lr_tuning_configs() -> list[str]:
    """Return repo-relative paths for the default tuning study."""
    return list(HAM10000_RESNET18_SCRATCH_LR_TUNING_CONFIGS)
