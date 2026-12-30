"""Offline Anima native conditioning. Never launch the image trainer or download resources."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from mikazuki.anima_conditioning import artifacts
from mikazuki.anima_conditioning.features import (
    FeatureStore, check_output, fingerprint, import_split, read_json, read_split, publish, write_json,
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
    for name in ("base", "split", "native", "adapter", "teacher", "probes"):
        p.add_argument("--" + name, type=Path)
    p = command("convert", "base", "split", "native", seed=True)
    p.add_argument("--base-id", required=True)
    p = command("forward", "split", "native", "adapter", out=False, device=True)
    p.add_argument("--base-id", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--allow-unaligned", action="store_true")
    p = command("export-teacher", "base", "qwen", "split", device=True)
    p.add_argument("--base-id", required=True)
    p.add_argument("--qwen-id", required=True)
    p.add_argument("--t5-path", type=Path)
    p.add_argument("--keep-hidden", type=int, default=4)
    p.add_argument("--shard-size", type=int, default=64)
    p = command("export-probes", "base", "split", "teacher", device=True, seed=True)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--per-partition", type=int, default=1)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic-latent", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
    source.add_argument("--latents", type=Path)
    p.add_argument("--latents-sha256")
    for name in ("fit-source", "init-query", "fit-native", "evaluate"):
        p = command(name, "split", "native", "teacher", "adapter", device=True, seed=True)
        if name == "init-query":
            p.add_argument("--disable-ridge", action="store_true")
            p.add_argument("--alpha", type=float, default=1e-3)
            continue
        p.add_argument("--micro", type=int, default=2)
        if name != "fit-source":
            if name == "evaluate":
                mode = p.add_mutually_exclusive_group(required=True)
                mode.add_argument("--probes", type=Path)
                mode.add_argument("--source-bridge", action="store_true")
            else:
                p.add_argument("--probes", required=True, type=Path)
            p.add_argument("--pair-weight", type=float, default=.5)
            p.add_argument("--no-blank-pairs", action="store_true")
        if name == "evaluate":
            p.add_argument("--partition", choices=["dev", "test"], default="dev")
            p.add_argument("--allow-unaligned", action="store_true")
            continue
        p.add_argument("--steps", type=int, default=200 if name == "fit-source" else 500)
        p.add_argument("--batch", type=int, default=32)
        p.add_argument("--interval", type=int, default=50)
        p.add_argument("--resume", type=Path)
        p.add_argument("--stop-after", type=int)
        p.add_argument("--source-lr", type=float, default=1e-4 if name == "fit-source" else 3e-5)
        if name == "fit-native":
            p.add_argument("--query-lr", type=float, default=1e-4)
            p.add_argument("--core-lr", type=float, default=0.)
    p = command("export", "adapter")
    p.add_argument("--base-id", required=True)
    p.add_argument("--encoder-id", required=True)
    return root


def summary(info):
    return {k: info[k] for k in ("stage", "sha256", "base_id", "encoder_id", "interface", "depth")}


def _inputs(a, split, device):
    from mikazuki.anima_conditioning.teacher import Teacher, check_teacher, export_teacher
    if a.command == "export-teacher":
        if a.keep_hidden < 0 or a.shard_size < 1 or not any(r["trusted"] for r in split.rows):
            raise ValueError("invalid teacher budget or empty approved set")
        teacher = Teacher(anima(), a.base, a.qwen, base_id=a.base_id, qwen_id=a.qwen_id,
                          t5_path=a.t5_path, device=device)
        info = export_teacher(teacher, a.split, a.out, keep_hidden=a.keep_hidden, shard_size=a.shard_size)
        return {k: info[k] for k in ("split_id", "encoder_id", "unique", "rows", "truncated", "truncation", "lengths")}
    from mikazuki.anima_conditioning.probes import anchors, export_probes
    from mikazuki.anima_conditioning.runtime import image_model
    teacher = FeatureStore(a.teacher, "teacher", split)
    base = teacher.identity["base_id"]
    check_teacher(teacher.identity, base_id=base)
    records = anchors(split, count=a.count, seed=a.seed, per_partition=a.per_partition,
                      shape=a.synthetic_latent, latents=a.latents, latents_sha256=a.latents_sha256, base_id=base)
    am = anima()
    model = image_model(am, a.base, base_id=base, device=device, dtype=torch.float32)
    info = export_probes(am, model, teacher, records, a.out, latent_id=a.latents_sha256)
    return dict(frames=len(info["items"]), synthetic_latents=info["synthetic_latents"],
                replay_max=max(i["replay_max"] for i in info["items"]))


def _budget(a):
    from mikazuki.anima_conditioning.distill import Budget
    if a.command not in ("fit-source", "fit-native", "evaluate"):
        return None
    steps = getattr(a, "steps", 1)
    stop = getattr(a, "stop_after", None)
    if stop is not None and not 1 <= stop <= steps:
        raise ValueError("invalid stop-after")
    return Budget(stage="native" if getattr(a, "probes", None) else "source", steps=steps,
                  seed=a.seed, batch=getattr(a, "batch", a.micro), micro=a.micro,
                  interval=getattr(a, "interval", 50), pair_weight=getattr(a, "pair_weight", .5),
                  query_lr=getattr(a, "query_lr", 1e-4), source_lr=getattr(a, "source_lr", 1e-4),
                  core_lr=getattr(a, "core_lr", 0.), blank_pairs=not getattr(a, "no_blank_pairs", False))


def _stage(a, split, native, budget, device):
    from mikazuki.anima_conditioning.distill import Examples, evaluate, fit
    from mikazuki.anima_conditioning.probes import ProbeBank
    from mikazuki.anima_conditioning.query_init import initialize_query
    from mikazuki.anima_conditioning.teacher import check_teacher
    header = artifacts.read_manifest(a.adapter)
    teacher = FeatureStore(a.teacher, "teacher", split)
    base = header["base_id"]
    check_teacher(teacher.identity, base_id=base)
    provenance = header["provenance"]
    if provenance.get("split_id", split.id) != split.id:
        raise ValueError("cannot relabel the original training partition as held out")
    if (header["encoder_id"] != native.encoder_id
            or provenance.get("teacher_id", teacher.encoder_id) != teacher.encoder_id):
        raise ValueError("adapter and offline encoders differ")
    if a.command != "evaluate":
        expected = "initialized" if a.command == "fit-source" else "source_calibrated"
        if header["stage"] != expected:
            raise ValueError("incompatible starting stage or partition")
    if getattr(a, "resume", None):
        checkpoint = read_json(a.resume / "complete.json")
        binding = checkpoint["binding"]
        bank_id = None
        if getattr(a, "probes", None):
            bank_id = fingerprint(read_json(a.probes / "manifest.json" if a.probes.is_dir() else a.probes))
        checks = dict(teacher=teacher.id, native=native.id, origin=header["sha256"], probes=bank_id,
                      budget=asdict(budget), split=split.id, world=1)
        if (any(binding.get(k) != v for k, v in checks.items())
                or not 0 < checkpoint["step"] < (a.stop_after or budget.steps)):
            raise ValueError("incompatible resume, changed resources or no remaining updates")
    am = anima()
    bank = None
    if getattr(a, "probes", None):
        bank = ProbeBank(am, a.probes, split, teacher, device, include_test=getattr(a, "partition", None) == "test")
    data = Examples(split, native, teacher, bank)
    model, origin = artifacts.load_adapter(am, a.adapter, base_id=base, encoder_id=native.encoder_id,
                                           device=device, dtype=torch.float32,
                                           allow_unaligned=getattr(a, "allow_unaligned", True))
    if origin != header:
        raise ValueError("adapter changed during admission")
    lineage = dict(parent=origin["sha256"], teacher_id=teacher.encoder_id, split_id=split.id,
                   native=native.id, teacher=teacher.id, environment=environment(device))
    if a.command == "init-query":
        result = initialize_query(model, split, native, teacher, enabled=not a.disable_ridge, seed=a.seed, alpha=a.alpha)
        saved = artifacts.save_adapter(model, a.out, base_id=base, encoder_id=native.encoder_id,
                                       stage="source_calibrated", provenance=dict(lineage, query_init=result))
        return dict(adapter=summary(saved), query=result)
    if a.command == "evaluate":
        report = dict(stage=budget.stage, **evaluate(model, data, budget, a.partition))
        with publish(a.out) as dst:
            write_json(dst / "report.json", dict(report=report, **lineage, probes=bank.id if bank else None,
                                                  stage=budget.stage, pair_weight=budget.pair_weight,
                                                  blank_pairs=budget.blank_pairs))
        return report
    result = fit(model, origin, data, budget, a.out, resume=a.resume, stop_after=a.stop_after)
    if result["complete"]:
        stage = "source_calibrated" if budget.stage == "source" else "native_aligned"
        saved = artifacts.save_adapter(model, a.out / "adapter", base_id=base, encoder_id=native.encoder_id,
                                       stage=stage, provenance=dict(lineage, run=result["binding"],
                                                                   probes=bank.id if bank else None))
        result["adapter"] = summary(saved)
    write_json(a.out / "result.json", result)
    return result


def run(argv):
    a = parser().parse_args(argv)
    single_process()
    if hasattr(a, "out"):
        dst = check_output(a.out)
        for k, value in vars(a).items():
            if k != "out" and isinstance(value, Path):
                src = value.resolve(strict=True)
                if src.name in {"manifest.json", "adapter.safetensors"}:
                    src = src.parent
                if dst.is_relative_to(src):
                    raise ValueError("do not write into an input archive")
    device = check_device(getattr(a, "device", "cpu"))
    if not 0 <= getattr(a, "seed", 0) < 1 << 63:
        raise ValueError("seed outside range")
    if a.command == "init-query" and (not math.isfinite(a.alpha) or a.alpha <= 0):
        raise ValueError("expected finite positive ridge strength")
    budget = _budget(a)
    if a.command == "split":
        return import_split(a.selection, a.out, selection_sha256=a.selection_sha256,
                            plan=a.plan, plan_sha256=a.plan_sha256)
    if a.command == "doctor":
        info = dict(environment=environment(device), mode="offline", interface="q35_native_v1",
                    depth=40, projections=5242880, student_parameters=107007488)
        if ((a.native or a.teacher) and not a.split or a.adapter and not (a.native and a.base)
                or a.probes and not a.teacher):
            raise ValueError("features require split, adapter requires native and base, probes require teacher")
        if a.split:
            split = read_split(a.split)
            info["split_id"] = split.id
        if a.native:
            native = FeatureStore(a.native, "native", split)
            check_native(native.identity)
            info.update(encoder=native.identity, encoder_id=native.encoder_id, unique=native.info["unique"],
                        lengths=native.info["lengths"], truncated=native.info["truncated"])
        am = anima()
        if a.base:
            info["base"] = artifacts.inspect_base(am, a.base)
        if a.teacher:
            from mikazuki.anima_conditioning.teacher import check_teacher
            teacher = FeatureStore(a.teacher, "teacher", split)
            check_teacher(teacher.identity, base_id=info["base"]["sha256"] if a.base else teacher.identity["base_id"])
            info.update(teacher_id=teacher.encoder_id, teacher_truncation=teacher.info.get("truncation"))
            if a.probes:
                from mikazuki.anima_conditioning.probes import ProbeBank
                bank = ProbeBank(am, a.probes, split, teacher, device)
                info.update(probe_id=bank.id, replay_max=bank.replay_max, synthetic_latents=bank.synthetic)
        if a.adapter:
            _, manifest = artifacts.load_adapter(am, a.adapter, base_id=info["base"]["sha256"],
                                                 encoder_id=native.encoder_id, allow_unaligned=True)
            info["adapter"] = summary(manifest)
            if (manifest["provenance"].get("split_id", split.id) != split.id
                    or a.teacher and manifest["provenance"].get("teacher_id", teacher.encoder_id) != teacher.encoder_id):
                raise ValueError("adapter provenance mismatch")
        info["resources_checked"] = [k for k in ("base", "split", "native", "adapter", "teacher", "probes")
                                     if getattr(a, k)]
        return info
    if a.command == "export":
        model, data = artifacts.load_adapter(anima(), a.adapter, base_id=a.base_id, encoder_id=a.encoder_id)
        return summary(artifacts.save_adapter(model, a.out, base_id=a.base_id, encoder_id=a.encoder_id,
                                              stage=data["stage"], provenance=data["provenance"]))
    split = read_split(a.split)
    if a.command in ("export-teacher", "export-probes"):
        return _inputs(a, split, device)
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
    return _stage(a, split, native, budget, device)


def main(argv=None):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        with redirect_stdout(sys.stderr):
            result = json.dumps(dict(ok=True, **run(argv)), allow_nan=False, ensure_ascii=False)
    except Exception as exc:
        print(json.dumps(dict(ok=False, error=type(exc).__name__, message=str(exc)), ensure_ascii=False), file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
