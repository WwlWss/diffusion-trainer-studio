"""One immutable, complete checkpoint per committed Visit Plan window."""
from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mikazuki.anima_ddp import stage
from .features import digest, fingerprint, publish, read_json, write_json

SCHEMA = "dts.anima.variable.state.v1"


def capture_rng(device):
    engine, keys, position, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(engine, keys.tolist(), position, gaussian, cached),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def set_rng(state, device):
    engine, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((engine, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def checkpoint_files(world):
    return ["model.safetensors", "optimization.pt", *(f"rank-{i}.pt" for i in range(world))]


def validate_state(path, identity=None, schedule=None):
    path = Path(path)
    record = read_json(path / "state.json")
    if (set(record) != {"schema", "identity", "window", "next_batch", "files", "digest"}
            or record["schema"] != SCHEMA
            or record["digest"] != fingerprint({k: v for k, v in record.items() if k != "digest"})
            or (identity is not None and fingerprint(record["identity"]) != fingerprint(identity))):
        raise ValueError("incompatible variable checkpoint identity")
    world = record["identity"]["world_size"]
    step = record["window"]
    if (type(step) is not int or step <= 0 or type(world) is not int or world < 1
            or world + 2 != len(record["files"])
            or type(record["next_batch"]) is not int or record["next_batch"] < step
            or (schedule is not None and (step > schedule.steps
                or record["next_batch"] != schedule.ends[step-1] or schedule.world_size != world))):
        raise ValueError("invalid checkpoint window")
    names = checkpoint_files(world)
    if (set(names) != set(record["files"])
            or {p.name for p in path.iterdir()} != set(names) | {"state.json"}):
        raise ValueError("incomplete or mixed checkpoint files")
    for name in names:
        file = path / name
        if file.is_symlink() or not file.is_file() or digest(file) != record["files"][name]:
            raise ValueError(f"corrupt variable checkpoint {name}")
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as f:
        if f.metadata() != dict(identity=fingerprint(record["identity"]), step=str(step)):
            raise ValueError("model and checkpoint identities differ")
    return record


def save(path, context, identity, step, next_batch, model, optimizer, scheduler):
    with stage(context, "capture rank state"):
        local = dict(rank=context.process_index, step=step, rng=capture_rng(context.device))
    ranks = [local]
    if context.num_processes > 1:
        ranks = [None] * context.num_processes
        dist.all_gather_object(ranks, local)
    with stage(context, "publish checkpoint"):
        if context.process_index == 0:
            with publish(path) as tmp:
                for i, item in enumerate(ranks):
                    if item["rank"] != i or item["step"] != step:
                        raise ValueError("ranks disagree on the checkpoint window")
                    torch.save(item, tmp / f"rank-{i}.pt")
                save_file(model.state_dict(), str(tmp / "model.safetensors"),
                          metadata={"identity": fingerprint(identity), "step": str(step)})
                torch.save(dict(step=step, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()),
                           tmp / "optimization.pt")
                record = dict(schema=SCHEMA, identity=identity, window=step, next_batch=next_batch,
                              files={name: digest(tmp / name) for name in checkpoint_files(len(ranks))})
                write_json(tmp / "state.json", dict(record, digest=fingerprint(record)))
    set_rng(local["rng"], context.device)


def restore(path, context, record, model, optimizer, scheduler):
    """Only called after collective validation, before any VAE warm-up."""
    path = Path(path)
    rank = context.process_index
    rank_state = torch.load(path / f"rank-{rank}.pt", map_location="cpu", weights_only=True)
    state = torch.load(path / "optimization.pt", map_location="cpu", weights_only=True)
    step = record["window"]
    if state["step"] != step or rank_state["step"] != step or rank_state["rank"] != rank:
        raise ValueError("checkpoint optimizer or rank cursor mismatch")
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scheduler.last_epoch != step:
        raise ValueError("checkpoint LR clock mismatch")
    set_rng(rank_state["rng"], context.device)
    return rank_state["rng"]
