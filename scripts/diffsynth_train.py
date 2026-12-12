"""DTS worker for the fixed MOSS-Image and Krea 2 Standard pages."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mikazuki.diffsynth_standard import TRAIN_TYPES, standard_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="Check dependencies without reading any weights.")
    checks.add_argument("--check-json", action="store_true", help="Print the same diagnostic as JSON.")
    parser.add_argument("--train_type", choices=TRAIN_TYPES)
    parser.add_argument("--config_file", type=Path)
    args = parser.parse_args()
    os.environ.update(DIFFSYNTH_SKIP_DOWNLOAD="True", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    if args.check or args.check_json:
        from mikazuki.diffsynth_environment import check_worker
        raise SystemExit(check_worker(as_json=args.check_json))

    import tomllib

    if not args.config_file:
        parser.error("--config_file required")
    with args.config_file.open("rb") as stream:
        raw = tomllib.load(stream)
    config = standard_config(raw, args.train_type or raw.get("model_train_type"))

    from mikazuki.diffsynth_engine import train

    train(config)


if __name__ == "__main__":
    main()
