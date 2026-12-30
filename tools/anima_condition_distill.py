"""Offline Anima native conditioning. Never launch the image trainer or download resources."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mikazuki.anima_conditioning import artifacts
from mikazuki.anima_conditioning.features import (
    FeatureStore, check_output, import_split, read_split,
)
from mikazuki.anima_conditioning.local import anima, check_device, check_native, environment, single_process


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        raise ValueError(message)


def parser():
    root = Parser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)

    def command(name, *paths, out=True, device=False, seed=False):
        p = commands.add_parser(name)
        for arg in paths:
            p.add_argument("--" + arg, type=Path, required=True)
        if out:
            p.add_argument("--out", type=Path, required=True)
        if device:
            p.add_argument("--device", default="cpu")
        if seed:
            p.add_argument("--seed", type=int, default=20261230)
        return p

    p = command("split", "selection")
    p.add_argument("--selection-sha256", required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--plan-sha256")
    p = command("doctor", out=False, device=True)
    for name in ("base", "split", "native", "adapter"):
        p.add_argument("--" + name, type=Path)
    p = command("convert", "base", "split", "native", seed=True)
    p.add_argument("--base-id", required=True)
    p = command("forward", "split", "native", "adapter", out=False, device=True)
    p.add_argument("--base-id", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--allow-unaligned", action="store_true")
    return root


def summary(info):
    return {k: info[k] for k in ("stage", "sha256", "base_id", "encoder_id", "interface", "depth")}


def run(argv):
    a = parser().parse_args(argv)
    single_process()
    if hasattr(a, "out"):
        dst = check_output(a.out)
        for k, value in vars(a).items():
            if k != "out" and isinstance(value, Path):
                src = value.resolve(strict=True)
                if dst.is_relative_to(src if src.is_dir() else src.parent if src.name == "manifest.json" else src):
                    raise ValueError("do not write into an input archive")
    device = check_device(getattr(a, "device", "cpu"))
    if not 0 <= getattr(a, "seed", 0) < 1 << 63:
        raise ValueError("seed outside range")
    if a.command == "split":
        return import_split(a.selection, a.out, selection_sha256=a.selection_sha256,
                            plan=a.plan, plan_sha256=a.plan_sha256)
    if a.command == "doctor":
        info = dict(environment=environment(device), mode="offline", interface="q35_native_v1",
                    depth=40, projections=5242880, student_parameters=107007488)
        if a.native and not a.split or a.adapter and not (a.native and a.base):
            raise ValueError("native requires split, adapter requires native and base")
        if a.split:
            info["split_id"] = read_split(a.split).id
        if a.native:
            native = FeatureStore(a.native, "native", read_split(a.split))
            check_native(native.identity)
            info.update(encoder=native.identity, encoder_id=native.encoder_id, unique=native.info["unique"],
                        lengths=native.info["lengths"], truncated=native.info["truncated"])
        am = anima()
        if a.base:
            info["base"] = artifacts.inspect_base(am, a.base)
        if a.adapter:
            _, manifest = artifacts.load_adapter(am, a.adapter, base_id=info["base"]["sha256"],
                                                 encoder_id=native.encoder_id, allow_unaligned=True)
            info["adapter"] = summary(manifest)
        info["resources_checked"] = [k for k in ("base", "split", "native", "adapter") if getattr(a, k)]
        return info
    split = read_split(a.split)
    native = FeatureStore(a.native, "native", split)
    check_native(native.identity)
    if a.command == "convert":
        return summary(artifacts.convert(anima(), a.base, a.out, base_id=a.base_id,
                                         encoder_id=native.encoder_id, seed=a.seed))
    if a.command == "forward":
        row = native[a.key]
        model, manifest = artifacts.load_adapter(anima(), a.adapter, base_id=a.base_id, encoder_id=native.encoder_id,
                                                 allow_unaligned=a.allow_unaligned, device=device)
        with torch.no_grad():
            mask = torch.ones((1, len(row["ids"])), device=device, dtype=torch.bool)
            c = model(row["e"][None].to(device), row["h"][None].to(device), mask)
        return dict(**summary(manifest), shape=list(c.shape), length=mask.size(1), truncated=row["truncated"],
                    rms=c.float().square().mean().sqrt().item())
    raise ValueError("unknown command")


def main(argv=None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        result = json.dumps(dict(ok=True, **run(argv)), allow_nan=False, ensure_ascii=False)
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=type(exc).__name__, message=str(exc)), ensure_ascii=False), file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
