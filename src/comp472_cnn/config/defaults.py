"""Default configuration and deep-merge for YAML overrides."""

import copy


def get_default_config() -> dict:
    """Return full default config (paths, model, training, etc.)."""
    return {
        "dataset": "isic2017",
        "repo_root": ".",
        "raw_dir": "data/raw/isic2017",
        "processed_dir": "data/processed/isic2017",
        "output_dir": "outputs",

        #for derm12345 dataset
        "metadata_file": None,
        "image_id_column": None,
        "label_column": None,
        "split_column": None,
        "val_size": 0.15,

        "model": {
            "name": "resnet18",
            "num_classes": 3,
            "pretrained": True,
            "freeze_backbone": True,
        },
        "training": {
            "epochs": 25,
            "batch_size": 32,
            "lr": 0.001,
            "weight_decay": 0.0001,
            "scheduler_patience": 5,
            "early_stopping_patience": 10,
            "use_weighted_loss": True,
            "use_weighted_sampler": False,
            "val_metric": "accuracy",
            "use_amp": False,
        },
        "image_size": 224,
        "seed": 42,
        "run_name": "run",
        "max_samples": None,
        "num_workers": 0,
    }


def merge_config(base: dict, override: dict) -> dict:
    """Deep-merge override into a copy of base. Returns merged dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    return result
