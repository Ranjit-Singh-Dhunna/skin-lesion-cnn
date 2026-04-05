"""Run hyperparameter tuning configs sequentially via the trusted training CLI."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    cmd = [
        sys.executable,
        "-m",
        "comp472_cnn.cli.optimize_training",
        "--repo-root",
        str(REPO_ROOT),
        "--skip-existing",
    ]
    print("Launching:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
