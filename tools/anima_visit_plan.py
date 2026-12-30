"""Run the pinned Anima Visit Plan trainer, including under Accelerate.

    python -m tools.anima_visit_plan --visit_plan_config plan.json --debug_dataset
    accelerate launch --module tools.anima_visit_plan --config_file train.toml
"""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

from mikazuki.anima_conditioning.contract import validate_legacy_config
from mikazuki.anima_runtime import materialize_anima_runtime_tree, requested_runtime_features


def runtime_features(argv: list[str]) -> tuple[str, ...]:
    # Route only staging switches. The staged upstream parser owns all trainer
    # options, CLI-over-TOML precedence, validation and admission checks.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config_file")
    parser.add_argument("--output_config", action="store_true")
    parser.add_argument("--train_qwen3_text_encoder", action="store_true")
    parser.add_argument("--parameter_policy_config")
    parser.add_argument("--condition_type", "--condition-type")
    args, _ = parser.parse_known_args(argv)
    config = {}
    if getattr(args, "config_file", None) and not getattr(args, "output_config", False):
        import toml

        path = args.config_file
        raw = toml.load(path if path.endswith(".toml") else path + ".toml")
        validate_legacy_config(raw)
        for key, value in raw.items():
            if isinstance(value, dict):
                validate_legacy_config(value)
                config.update(value)
            else:
                config[key] = value
    config.update(vars(args))
    config["visit_plan_config"] = True  # this entry point always requires a plan
    return requested_runtime_features(SimpleNamespace(train_type="anima-finetune", config=config))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tree = materialize_anima_runtime_tree(
        runtime_features(sys.argv[1:]),
        source_dir=root / "sd-scripts",
        cache_root=root / "config/autosave/trainer-cache",
    )
    sys.path.insert(0, str(tree))
    runpy.run_path(str(tree / "anima_train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
