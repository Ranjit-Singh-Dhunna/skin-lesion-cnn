"""CLI: prepare ISIC 2017 manifests and summaries."""

import argparse

from comp472_cnn.config.defaults import get_default_config, merge_config
from comp472_cnn.data.isic2017 import prepare_isic2017
from comp472_cnn.utils.io import load_config


def main():
    parser = argparse.ArgumentParser(description="Prepare ISIC 2017 Task 3 data (manifests, summaries).")
    parser.add_argument("--config", required=True, help="Path to YAML config (e.g. configs/isic2017_prepare.yaml)")
    args = parser.parse_args()
    cfg = merge_config(get_default_config(), load_config(args.config))
    prepare_isic2017(cfg)


if __name__ == "__main__":
    main()
