"""Config and JSON I/O helpers."""

import json
from pathlib import Path

import yaml


def load_config(path: str) -> dict:
    """Load YAML config file and return as dict."""
    with open(path) as f:
        return yaml.safe_load(f)


def save_json(data: dict, path: str) -> None:
    """Write dict to JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict:
    """Read JSON file into dict."""
    with open(path) as f:
        return json.load(f)


def save_yaml(data: dict, path: str) -> None:
    """Write dict to YAML file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)


def ensure_dir(path: str) -> Path:
    """Create directory and parents if needed. Returns Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
