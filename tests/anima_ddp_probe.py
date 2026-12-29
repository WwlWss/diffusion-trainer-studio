"""Offline, two-rank CPU launcher shared by the Anima Component DDP probes."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

REPO = Path(__file__).resolve().parents[1]


def write_policy(path: Path, group="B"):
    from tests.anima_ddp_cases import policy_for

    policy = policy_for(group)
    path.write_text(json.dumps(policy, sort_keys=True), encoding="utf-8")
    return policy


@contextmanager
def ipv4_gloo():
    """Bind the native Gloo transport to loopback on multi-homed Windows hosts.

    In torch 2.7, Gloo ignores backend_options on init_process_group. Both
    automatic selection and naming the loopback interface can yield an
    unusable IPv6 listener on Windows. Only change device selection during
    group construction. All collectives and DDP use the real native backend.
    """
    if os.name != "nt":
        yield
        return
    import torch.distributed.distributed_c10d as c10d

    base = c10d.ProcessGroupGloo

    class LoopbackGloo(base):
        def __init__(self, store, rank, size, timeout):
            options = base._Options()
            options._devices = [base.create_device(hostname="127.0.0.1")]
            options._timeout = timeout
            super().__init__(store, rank, size, options)

    c10d.ProcessGroupGloo = LoopbackGloo
    try:
        yield
    finally:
        c10d.ProcessGroupGloo = base


def init_gloo():
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    with ipv4_gloo():
        dist.init_process_group("gloo", rank=int(os.environ["RANK"]), world_size=2,
                                timeout=timedelta(seconds=60), init_method=os.environ["DTS_GLOO_RENDEZVOUS"])


def _terminate(proc):
    # On Windows the venv executable is a launcher, not the rank itself.
    import psutil

    try:
        descendants = psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    for child in reversed(descendants):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    proc.kill()
    psutil.wait_procs(descendants, timeout=10)


def run_pair(folder: Path, module: str, args: list[str], *, timeout=240, env=None) -> tuple[int, int]:
    """Run two fresh interpreters, with an external deadline even during Gloo init."""
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    rendezvous = (folder / ("rdzv-" + uuid.uuid4().hex)).as_uri()
    settings = dict(os.environ, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", PYTHONUTF8="1", USE_LIBUV="0",
                    OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", ACCELERATE_USE_CPU="true",
                    WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=port,
                    DTS_GLOO_RENDEZVOUS=rendezvous)
    settings.update(env or {})
    commands = [sys.executable, "-B", "-u", "-m", module, *args]
    with ExitStack() as stack:
        pair = []
        deadline = time.monotonic() + timeout
        try:
            for rank in ("0", "1"):
                stream = stack.enter_context((folder / f"rank{rank}.log").open("w", encoding="utf-8"))
                proc = subprocess.Popen(commands, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT,
                                        env=dict(settings, RANK=rank, LOCAL_RANK=rank))
                pair.append(proc)
            failed_at = None
            while any(p.poll() is None for p in pair):
                if any(p.poll() not in (None, 0) for p in pair):
                    # A peer in a native collective may be unable to return,
                    # particularly on Windows. Let it report a local error,
                    # then emulate launcher fail-fast termination.
                    failed_at = failed_at or time.monotonic()
                    if time.monotonic() - failed_at > 10:
                        print(f"{module}: cleaning up peers after a rank failed", flush=True)
                        break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{module} exceeded {timeout}s, rank logs in {folder}")
                time.sleep(0.1)
        finally:
            for proc in pair:
                if proc.poll() is None:
                    _terminate(proc)
            for proc in pair:
                proc.wait(timeout=15)
    return pair[0].returncode, pair[1].returncode

# Group, plan version, accumulation, static graph, activation checkpointing, latent mode.
CASES = {
    "A1": ("A", 1, 1, False, False, "off"),
    "A2": ("A", 2, 2, False, True, "disk"),
    "B2": ("B", 2, 3, True, True, "memory"),
    "C2": ("C", 2, 1, False, False, "off"),
    "D2": ("D", 2, 2, True, False, "disk"),
}
BACKEND = "anima-finetune"
CLIP = 0.04


def make_plans(root: Path):
    """One 5+3 scalar counterexample and four differently shaped image sources."""
    from PIL import Image
    from tests.test_visit_plan_mixed_ddp import _write, make_fixture, MIXED_RECORDS, PICTURES

    make_fixture(root, "v1")
    path = root / "v1"
    records = [dict(cycle=c, pos=i, root="low", image="x.png", caption=f"visit {c}/{i}")
               for c, count in enumerate((5, 3), 1) for i in range(count)]
    manifest = json.loads((path / "plan.json").read_text(encoding="utf-8"))
    manifest["cycle_counts"] = [5, 3]
    _write(path, records, manifest)
    make_fixture(root, "mixed")
    path = root / "mixed"
    for (name, image), ((w, h), color) in PICTURES.items():
        rgba = Image.new("RGBA", (w, h), (*color, 24))
        rgba.paste((color[0] + 40, *color[1:], 224), (w // 2, 0, w, h))
        rgba.save(path / name / image)
    manifest = json.loads((path / "plan.json").read_text(encoding="utf-8"))
    # Keep both "same caption" and "same file, different caption" repeats.
    records = [dict(r) for r in MIXED_RECORDS]
    records[-1]["caption"] = records[3]["caption"]
    _write(path, records, manifest)


def config_for(root, name):
    from tests.test_visit_plan_mixed_ddp import config

    group, version, accumulation, static, checkpoint, mode = CASES[name]
    plan = root / ("mixed" if version == 2 else "v1") / "plan.json"
    cfg = config(plan, root)
    if mode != "disk":
        del cfg["visit_latent_cache_dir"]
    cfg.update(
        parameter_policy_config=str(root / (group + ".json")),
        mixed_precision="no", train_qwen3_text_encoder=False,
        seed=4, train_batch_size=2 if version == 1 else 1,
        gradient_accumulation_steps=accumulation, ddp_static_graph=static,
        gradient_checkpointing=checkpoint, max_grad_norm=CLIP,
        cache_latents=mode != "off", cache_latents_to_disk=mode == "disk",
        alpha_mask=version == 2, lr_scheduler="linear", lr_warmup_steps=1,
        lr_decay_steps=0, lr_scheduler_num_cycles=1, lr_scheduler_power=1.0,
        lr_scheduler_min_lr_ratio=None, lr_scheduler_timescale=None,
        lr_scheduler_args=None, lr_scheduler_type="",
    )
    return cfg
