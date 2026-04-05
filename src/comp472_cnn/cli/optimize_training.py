"""CLI: orchestrate hyperparameter tuning by running the trusted train entrypoint per config."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from comp472_cnn.optimization import default_lr_tuning_configs
from comp472_cnn.utils.io import load_config


def _output_checkpoint_path(repo_root: Path, config_path: Path) -> Path:
    cfg = load_config(str(config_path.resolve()))
    out = Path(cfg.get("output_dir", "outputs"))
    if not out.is_absolute():
        out = repo_root / out
    run_name = cfg.get("run_name", config_path.stem)
    return out / run_name / "best_model.pt"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run tuning trials via python -m comp472_cnn.cli.train for each YAML config.",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="Config paths relative to repo root (default: HAM10000 ResNet-18 scratch LR sweep).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root (defaults to current working directory).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a trial if its best_model.pt already exists under output_dir/run_name.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to use (default: current interpreter).",
    )
    args = parser.parse_args()

    repo_root = (args.repo_root or Path.cwd()).resolve()
    rel_configs = args.configs if args.configs is not None else default_lr_tuning_configs()

    env = os.environ.copy()
    env["PYTHONPATH"] = "src"

    for rel in rel_configs:
        p = Path(rel)
        cfg_path = p.resolve() if p.is_absolute() else (repo_root / rel).resolve()
        if not cfg_path.is_file():
            print(f"Skipping missing config: {rel}")
            continue

        ckpt = _output_checkpoint_path(repo_root, cfg_path)
        if args.skip_existing and ckpt.is_file():
            print(f"Skip existing: {rel} -> {ckpt}")
            continue

        try:
            cfg_arg = str(cfg_path.relative_to(repo_root))
        except ValueError:
            cfg_arg = str(cfg_path)
        cmd = [
            args.python,
            "-m",
            "comp472_cnn.cli.train",
            "--config",
            cfg_arg,
        ]
        print(f"\n{'=' * 50}\nRunning: {' '.join(cmd)} (cwd={repo_root})\n{'=' * 50}")
        subprocess.run(cmd, cwd=str(repo_root), env=env, check=True)


if __name__ == "__main__":
    main()
