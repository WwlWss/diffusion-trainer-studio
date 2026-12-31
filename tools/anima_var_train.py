"""Experimental Anima Component training from verified, offline Qwen3.5 features."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_config(path, overrides):
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    config = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    if any(isinstance(v, dict) for v in config.values()):
        raise ValueError("use a flat effective TOML with a separate Component policy")
    for key, value in overrides.items():
        if key in config and (type(config[key]) is not type(value) or config[key] != value):
            raise ValueError(f"conflicting CLI and TOML values for {key}")
        config[key] = value
    return config


def preflight(config, policy=None, world_size=1, *, emit=None):
    from mikazuki.anima_conditioning.var_training import open_task

    with open_task(config, world_size=world_size, policy=policy) as task:
        return task.report(emit)


def _context():
    import torch
    from mikazuki.anima_ddp import _topology

    world, rank = _topology()
    if torch.cuda.is_available() and os.environ.get("ACCELERATE_USE_CPU", "").lower() not in ("1", "true"):
        if world > 1 and torch.cuda.device_count() != world:
            raise ValueError("select exactly one visible GPU per rank")
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    else:
        if os.environ.get("DTS_ANIMA_DDP_WORLD_SIZE"):
            raise ValueError("cannot fall back to CPU for a GPU launch")
        if world > 1 and os.environ.get("ACCELERATE_USE_CPU", "").lower() not in ("1", "true"):
            raise ValueError("enable ACCELERATE_USE_CPU=true for CPU Gloo")
        device = torch.device("cpu")
    return SimpleNamespace(process_index=rank, num_processes=world, device=device)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--config_file", required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--migrate", metavar="ALIGNED_STAGE0")
    parser.add_argument("--step-costs", action="store_true",
                        help="with --preflight, stream local batch cost estimates as JSON lines on stderr")
    parser.add_argument("--world-size", type=int, help="preview or migrate for this topology")
    parser.add_argument("--resume")
    parser.add_argument("--condition_type")
    parser.add_argument("--q35_max_tokens", type=int)
    parser.add_argument("--q35_overflow")
    parser.add_argument("--q35_adapter_manifest")
    parser.add_argument("--q35_feature_manifest")
    raw = list(sys.argv[1:] if argv is None else argv)
    options = [key.split("=", 1)[0] for key in raw if key.startswith("--")]
    if len(set(options)) != len(options):
        parser.error("duplicate option")
    args = vars(parser.parse_args(raw))
    path = args.pop("config_file")
    inspect = args.pop("preflight", False)
    details = args.pop("step_costs", False)
    if details and not inspect:
        parser.error("--step-costs requires --preflight")
    source = args.pop("migrate", None)
    if source is not None and not source.strip():
        parser.error("--migrate requires a nonempty Stage 0 manifest path")
    size = args.pop("world_size", None)
    cache = Path(__file__).resolve().parents[1] / "config/autosave/trainer-cache"
    if inspect or source is not None:
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise ValueError("run preflight or migration in one process")
        config = parse_config(path, args)
        size = 1 if size is None else size
        if inspect:
            def emit(row):
                print(json.dumps(row, allow_nan=False), file=sys.stderr)
            return preflight(config, world_size=size, emit=emit if details else None)
        from mikazuki.anima_conditioning import var_artifacts, var_training
        target = Path(config["q35_adapter_manifest"])
        if target.name != "manifest.json":
            raise ValueError("choose a fresh adapter directory with manifest.json")
        with var_training.open_task(config, world_size=size, migrate=True) as task:
            return var_artifacts.migrate(var_artifacts.staged(cache), source, target.parent,
                                         identity=task.store.identity, base=config["pretrained_model_name_or_path"])
    if size is not None:
        parser.error("use torchrun or accelerate launch for training topology")

    import torch.distributed as dist
    from mikazuki.anima_ddp import stage
    from mikazuki.anima_conditioning.var_training import train
    context = _context()
    own_group = context.num_processes > 1 and not dist.is_initialized()
    if own_group:
        backend = "nccl" if context.device.type == "cuda" and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=15))
    try:
        if context.num_processes > 1 and (context.process_index != dist.get_rank()
                                          or context.num_processes != dist.get_world_size()):
            raise ValueError("rank topology mismatch")
        with stage(context, "parse training configuration"):
            config = parse_config(path, args)
        return train(config, context, cache)
    finally:
        if own_group:
            dist.destroy_process_group()


def main():
    result = run()
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
