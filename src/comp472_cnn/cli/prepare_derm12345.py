"""CLI: prepare DERM12345 manifests and summaries."""

import argparse

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.data.derm12345 import prepare_derm12345
from comp472_cnn.utils.io import load_config


def main():
    parser = argparse.ArgumentParser(description="Prepare DERM12345 data (manifests, summaries).")
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/derm12345_prepare.yaml)")
    args = parser.parse_args()
    cfg = merge_config(get_default_config(), load_config(args.config))
    prepare_derm12345(cfg)


if __name__ == "__main__":
    main()