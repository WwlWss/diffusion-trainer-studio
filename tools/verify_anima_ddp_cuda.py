"""Explicit, offline Linux two-CUDA acceptance on a tiny random Anima model.

    CUDA_VISIBLE_DEVICES=0,1 python -m tools.verify_anima_ddp_cuda --run --output /tmp/dts-anima-nccl

Use a fresh output directory. The command keeps rank logs and entry.json.
Throughput includes diagnostics and checkpoint I/O. This is a correctness
probe, not a full-size GPU benchmark or an estimate of production memory.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", action="store_true", required=True,
                        help="Run a synthetic mixed BF16 training and restart on two local GPUs")
    parser.add_argument("--output", type=Path, required=True, help="New directory for JSON and rank logs")
    args = parser.parse_args()
    devices = [s.strip() for s in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    if sys.platform != "linux" or len(set(devices)) != 2 or len(devices) != 2 or not all(devices):
        parser.error("Select exactly two distinct CUDA_VISIBLE_DEVICES on Linux before launch.")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("This probe requires Python assertions enabled.")
    if "RANK" in os.environ or "WORLD_SIZE" in os.environ:
        parser.error("Launch directly, outside torchrun or accelerate. The probe starts both ranks.")

    import torch

    if not torch.distributed.is_nccl_available() or torch.cuda.device_count() != 2:
        parser.error("A CUDA build with NCCL and two visible GPUs is required.")
    for index in range(2):
        with torch.cuda.device(index):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                parser.error(f"Logical device {index} does not support native BF16.")
    from tests.test_anima_ddp_entry import exercise

    if args.output.exists():
        parser.error("Choose a new output directory to keep previous reports intact.")
    args.output.mkdir(parents=True, exist_ok=False)
    scratch = Path(__file__).resolve().parents[1] / "config" / "autosave"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        exercise(Path(tmp), args.output.resolve(), cuda=True)
    print(f"Two-rank NCCL synthetic verification passed. See {args.output / 'entry.json'}")


if __name__ == "__main__":
    main()
