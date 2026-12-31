"""Offline Stage 0B velocity comparison. No trainer launch, optimizer or downloads."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mikazuki.anima_conditioning import artifacts, zero_b
from mikazuki.anima_conditioning.features import FeatureStore, check_output, publish, read_split, write_json
from mikazuki.anima_conditioning.local import check_device, check_native, environment, single_process
from mikazuki.anima_conditioning.qwen_loader import DTYPES
from mikazuki.anima_conditioning.runtime import attach_native, image_model, staged_trainer
from mikazuki.anima_conditioning.teacher import check_teacher


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _options(argv):
    parser = Parser(description=__doc__, allow_abbrev=False)
    for name in ("base", "split", "native", "teacher", "adapter"):
        parser.add_argument("--" + name, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--self-test", action="store_true", help="CPU synthetic model and features")
    source.add_argument("--latents", type=Path, help="approved Anima latent safetensors")
    source.add_argument("--synthetic-latent", type=int, nargs=2, metavar=("H", "W"))
    parser.add_argument("--latents-sha256")
    parser.add_argument("--partition", choices=("dev", "test"))
    parser.add_argument("--allow-unaligned", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp32")
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args(argv)
    single_process()
    if not 0 <= a.seed < (1 << 63):
        raise ValueError("seed outside range")
    if (a.latents is None) != (a.latents_sha256 is None):
        raise ValueError("provide --latents and --latents-sha256 together")
    if a.synthetic_latent and any(v % 2 or not 2 <= v <= 512 for v in a.synthetic_latent):
        raise ValueError("expected even latent height and width between 2 and 512")
    inputs = (a.base, a.split, a.native, a.teacher, a.adapter, a.partition)
    if a.self_test:
        if any(inputs) or a.allow_unaligned or a.device != "cpu" or a.dtype != "fp32":
            raise ValueError("self-test accepts only --seed and --out")
    elif not all(inputs):
        raise ValueError("provide --base --split --native --teacher --adapter --partition")
    target = check_output(a.out)
    for name in ("split", "native", "teacher", "adapter", "base", "latents"):
        path = getattr(a, name)
        if path is not None:
            path = path.resolve(strict=True)
            if name not in {"base", "latents"} and target.is_relative_to(path if path.is_dir() else path.parent):
                raise ValueError("do not write inside an input archive")
    return a


def _real(a, tmp, device):
    split = read_split(a.split)
    approved = zero_b.cases(split, a.partition)
    info = artifacts.read_manifest(a.adapter)
    if info["provenance"].get("split_id", split.id) != split.id:
        raise ValueError("adapter and held-out split identities disagree")
    if info["stage"] in {"initialized", "source_calibrated"} and not a.allow_unaligned:
        raise ValueError("unaligned comparison requires explicit --allow-unaligned")
    base_id = info["base_id"]
    native = FeatureStore(a.native, "native", split)
    check_native(native.identity)
    teacher = FeatureStore(a.teacher, "teacher", split)
    check_teacher(teacher.identity, base_id=base_id)
    if (native.encoder_id != info["encoder_id"]
            or info["provenance"].get("teacher_id", teacher.encoder_id) != teacher.encoder_id):
        raise ValueError("adapter and feature identities disagree")
    if a.latents:
        latents = zero_b.read_latents(a.latents, checksum=a.latents_sha256, split_id=split.id,
                                      base_id=base_id, approved=approved)
    else:
        latents = zero_b.synthetic_latents(approved, a.seed, *a.synthetic_latent)
    trainer = staged_trainer(cache_root=tmp)
    am, dtype = trainer.anima_models, DTYPES[a.dtype]
    student, loaded = artifacts.load_adapter(am, a.adapter, base_id=base_id, encoder_id=native.encoder_id,
                                             device=device, dtype=dtype, allow_unaligned=a.allow_unaligned)
    if loaded != info:
        raise ValueError("adapter manifest changed during validation")
    image = image_model(am, a.base, base_id=base_id, device=device, dtype=dtype)
    model = attach_native(image, student)
    result = zero_b.evaluate(trainer, model, native, teacher, approved, latents, seed=a.seed)
    return dict(**result, mode="approved_latents" if a.latents else "synthetic_latents",
                partition=a.partition, split_id=split.id, latent_id=a.latents_sha256, base_id=base_id,
                native_id=native.id, teacher_id=teacher.id, adapter_id=loaded["sha256"], stage=loaded["stage"])


def run(argv):
    a = _options(argv)
    device = check_device(a.device)
    if a.self_test:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    with tempfile.TemporaryDirectory() as tmp:
        if a.self_test:
            trainer = staged_trainer(cache_root=tmp)
            result = dict(**zero_b.self_test(trainer, a.seed), mode="synthetic_cpu_self_test")
        else:
            result = _real(a, tmp, device)
    result.update(environment=environment(device), schema="q35.zero_b.v1")
    with publish(a.out) as directory:
        write_json(directory / "result.json", result)
    return dict(mode=result["mode"], comparisons=len(result["scores"]), updates=result["updates"])


def main(argv=None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        with redirect_stdout(sys.stderr):
            info = run(argv)
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=type(exc).__name__, message=str(exc)), ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(dict(ok=True, **info)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
