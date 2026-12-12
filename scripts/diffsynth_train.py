"""DTS worker for the fixed MOSS-Image and Krea 2 Standard pages."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mikazuki.diffsynth_standard import TRAIN_TYPES, standard_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="Check dependencies without reading any weights.")
    parser.add_argument("--train_type", choices=TRAIN_TYPES)
    parser.add_argument("--config_file", type=Path)
    args = parser.parse_args()
    if not args.check:
        if not args.config_file:
            parser.error("--config_file required")
        with args.config_file.open("rb") as stream:
            raw = tomllib.load(stream)
        config = standard_config(raw, args.train_type or raw.get("model_train_type"))

    os.environ.update(DIFFSYNTH_SKIP_DOWNLOAD="True", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
    from mikazuki.diffsynth_engine import train

    if args.check:
        import peft
        import torch
        from transformers import Qwen3VLForConditionalGeneration, Qwen3_5TextModel

        print(f"DiffSynth ready. torch={torch.__version__}, peft={peft.__version__}, "
              f"CUDA BF16={torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)}")
        return
    train(config)


if __name__ == "__main__":
    main()
