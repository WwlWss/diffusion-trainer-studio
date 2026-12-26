"""Offline two-rank optimizer probe, independent of trainer admission or model weights.

Run from the repository root with the main DTS environment:
    python -B -m tests.component_ddp_probe --device cpu
    python -B -m tests.component_ddp_probe --device cuda

Uses two visible GPUs in CUDA mode. Never falls back to CPU. This exercises
Accelerate checkpoint I/O, not trainer resume, dataset cursors or real SDXL.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from torch.nn.parallel import DistributedDataParallel

from mikazuki.component_ddp import OPT_IN, check_replica_plan, validate_accelerator
from mikazuki.parameter_policy_runtime import compile_parameter_policy_runtime_spec
from mikazuki.parameter_policy_torch import (
    build_parameter_policy_optimizer,
    build_parameter_policy_scheduler,
)
from mikazuki.parameter_routing import (
    AdapterTargetMetadata,
    build_parameter_routing_plan,
    scan_parameter_roots,
)
from tools.parameter_policy_execution_gpu_runtime import state_fingerprint


WORLD = 2
ACCUMULATE = 2
SAVE_STEP = 3


def _check(condition, message):
    if not condition:
        raise RuntimeError(message)


def _runtime(device, seed):
    torch.manual_seed(seed)
    # Synthetic target metadata exercises DTS routing. The bias deliberately
    # forces an AdamW fallback even when every matrix is eligible for Muon.
    layer = torch.nn.Linear(16, 8, device=device)
    policy = {
        "version": 1,
        "optimizer_profiles": {
            "matrix": {"type": "Muon", "args": {}},
            "fallback": {"type": "AdamW", "args": {}},
        },
        "components": {
            "unet.attention.adapter": {
                "train": True, "optimizer_profile": "matrix", "learning_rate": 0.01,
                "fallback_optimizer_profile": "fallback", "fallback_learning_rate": 0.001,
            },
        },
    }
    descriptors = scan_parameter_roots(
        {"network": layer},
        adapter_targets={id(layer): AdapterTargetMetadata("unet", "block.attn1.to_q", "Linear")},
    )
    plan = build_parameter_routing_plan(
        policy, train_type="sdxl-lora", effective_config={"network_train_unet_only": True},
        descriptors=descriptors,
    )
    _check(plan.is_valid, f"Invalid SDXL routing: {plan.issues}")
    routes = {a.parameter_id: (a.optimizer_profile, a.route_kind) for a in plan.assignments}
    _check(routes == {
        id(layer.weight): ("matrix", "primary"), id(layer.bias): ("fallback", "fallback"),
    }, f"Unexpected optimizer routing: {routes}")
    optimizer = build_parameter_policy_optimizer(compile_parameter_policy_runtime_spec(policy, plan))
    scheduler = build_parameter_policy_scheduler(
        optimizer, lambda spec, opt: torch.optim.lr_scheduler.StepLR(opt, step_size=WORLD, gamma=0.8),
    )
    return layer, optimizer, scheduler


def _loss(model, device, step, rank, micro):
    generator = torch.Generator().manual_seed((step * WORLD + rank) * ACCUMULATE + micro)
    x = torch.randn((8, 16), generator=generator).to(device)
    y = torch.randn((8, 8), generator=generator).to(device) + rank
    return (model(x).float() - y).square().mean()


def _reference_step(acc, reference, step):
    """Single-process oracle. Accumulate each shard locally, then average in FP32."""
    layer, optimizer, scheduler = reference
    shards = []
    for rank in range(WORLD):
        optimizer.zero_grad(set_to_none=True)
        for micro in range(ACCUMULATE):
            with acc.autocast():
                loss = _loss(layer, acc.device, step, rank, micro)
            (loss / ACCUMULATE).backward()
        shards.append([p.grad for p in layer.parameters()])
    grads = [torch.stack(parts).mean(dim=0) for parts in zip(*shards)]
    for param, grad in zip(layer.parameters(), grads):
        param.grad = grad.clone()
    torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    # Accelerate with split_batches=False advances one scheduler tick per rank.
    for _ in range(WORLD):
        scheduler.step()
    return grads


def _distributed_step(acc, prepared, step, expected_grads):
    model, optimizer, scheduler = prepared
    before = [p.detach().clone() for p in model.parameters()]
    for micro in range(ACCUMULATE):
        with acc.accumulate(model):
            sync = micro == ACCUMULATE - 1
            _check(acc.sync_gradients == sync and model.require_backward_grad_sync == sync,
                   "Unexpected DDP accumulation boundary")
            acc.backward(_loss(model, acc.device, step, acc.process_index, micro))
            if sync:
                for param, grad in zip(model.parameters(), expected_grads):
                    torch.testing.assert_close(param.grad, grad, atol=1e-6, rtol=1e-6)
                acc.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            for param, initial in zip(model.parameters(), before):
                _check(torch.isfinite(param).all().item(), "Nonfinite parameter")
                _check(torch.equal(param, initial) != sync, "Missing or premature optimizer update")
    _check(scheduler.state_dict()["last_epoch"] == step * WORLD, "Wrong scheduler step count")


def _digest(runtime):
    model, optimizer, scheduler = runtime
    if isinstance(model, DistributedDataParallel):
        model = model.module
    return state_fingerprint((model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))["sha256"]


def _verify(acc, prepared, expected):
    digest = _digest(prepared)
    device = acc.device if dist.get_backend() == "nccl" else torch.device("cpu")
    local = torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8, device=device)
    gathered = [torch.empty_like(local) for _ in range(WORLD)]
    dist.all_gather(gathered, local)
    _check(all(torch.equal(local, other) for other in gathered), "Ranks disagree on model or optimizer/scheduler")
    _check(digest == expected, f"State mismatch: got {digest}, expected {expected}")


def _check_replica_contract(acc, layer, optimizer, scheduler):
    """Even the healthy rank must reject a peer's invalid or divergent plan."""
    args = SimpleNamespace(mixed_precision=acc.mixed_precision, gradient_accumulation_steps=ACCUMULATE)
    session = SimpleNamespace(
        policy_hash="synthetic", optimizer=optimizer, runtime_spec=optimizer.runtime_spec,
        trainable_parameter_ids=frozenset(map(id, layer.parameters())),
        scheduler_signature=state_fingerprint(scheduler.state_dict())["sha256"],
    )

    def reject(expected, *, network=layer, batches=8):
        try:
            check_replica_plan(acc, session, network=network, args=args, dataloader_length=batches)
        except ValueError as exc:
            _check(expected in str(exc), f"Unexpected plan rejection: {exc}")
            _check(not hasattr(session, "ddp_world_size"), "Rejected plan marked ready")
        else:
            raise RuntimeError(f"DDP accepted a divergent plan on rank {acc.process_index}")

    reject("disagree", batches=8 + acc.process_index)
    reordered = torch.nn.Module()
    for name, parameter in reversed(list(layer.named_parameters())):
        reordered.register_parameter(name, parameter)
    reject("disagree", network=reordered if acc.process_index else layer)
    original_ids = session.trainable_parameter_ids
    if acc.process_index:
        session.trainable_parameter_ids = frozenset({id(layer.weight)})
    reject("ownership")
    session.trainable_parameter_ids = original_ids
    check_replica_plan(acc, session, network=layer, args=args, dataloader_length=8)
    _check(session.ddp_world_size == WORLD, "Matching replica plan was not recorded")


def _exercise(acc, checkpoint):
    # Different rank seeds also test DDP initialization broadcast.
    runtime = _runtime(acc.device, 100 + acc.process_index)
    _check_replica_contract(acc, *runtime)
    prepared = acc.prepare(*runtime)
    _check(isinstance(prepared[0], DistributedDataParallel), "Accelerate did not wrap with DDP")
    reference = _runtime(acc.device, 100)
    _verify(acc, prepared, _digest(reference))
    for step in range(1, SAVE_STEP + 2):
        grads = _reference_step(acc, reference, step)
        _distributed_step(acc, prepared, step, grads)
        _verify(acc, prepared, _digest(reference))
        if step == SAVE_STEP:
            checkpoint_digest = _digest(prepared)
            acc.save_state(str(checkpoint))
            acc.wait_for_everyone()

    # Restore fresh objects and require one more update to exactly reproduce
    # the uninterrupted run, including both children's moments and LR state.
    uninterrupted = _digest(prepared)
    acc.free_memory()
    restored = acc.prepare(*_runtime(acc.device, 999))
    # Keep AdamW's scalar step on CPU. Optimizer.load_state_dict moves moments
    # to the owning device, while Accelerate MULTI_GPU otherwise remaps all tensors.
    acc.load_state(str(checkpoint), map_location="cpu")
    _verify(acc, restored, checkpoint_digest)
    _distributed_step(acc, restored, SAVE_STEP + 1, grads)
    _verify(acc, restored, uninterrupted)
    acc.print(f"PASS {WORLD} ranks, {ACCUMULATE} microbatches/rank, {SAVE_STEP + 1} updates, "
              f"replica plan checks, Muon + AdamW, serial parity and Accelerate reload: {uninterrupted}")


def _worker(rank, device, backend, directory):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(WORLD),
                      LOCAL_WORLD_SIZE=str(WORLD), OMP_NUM_THREADS="1")
    torch.set_num_threads(1)
    if device == "cuda":
        os.environ[OPT_IN] = "1"
        torch.cuda.set_device(rank)
        _check(torch.cuda.is_bf16_supported(including_emulation=False), "Native BF16 required")
    directory = Path(directory)
    # Accelerate supplies the rank to init_process_group only in CPU mode.
    # CUDA file rendezvous needs it in the URL instead.
    url = (directory / "sync").as_uri()
    if device == "cuda":
        url += f"?rank={rank}&world_size={WORLD}"
    init = InitProcessGroupKwargs(
        backend=backend, init_method=url, timeout=timedelta(seconds=120),
    )
    try:
        acc = Accelerator(
            cpu=device == "cpu", mixed_precision="bf16" if device == "cuda" else "no",
            gradient_accumulation_steps=ACCUMULATE, kwargs_handlers=[init],
        )
        _check(acc.device.type == device and (device == "cpu" or acc.device.index == rank),
               f"Unexpected device {acc.device} for rank {rank}")
        _check(acc.process_index == rank and acc.num_processes == WORLD and dist.get_backend() == backend,
               "Unexpected process group")
        if device == "cuda":
            _check(validate_accelerator(acc, args=SimpleNamespace(mixed_precision="bf16"),
                                        train_type="sdxl-lora"), "CUDA DDP preflight failed")
        acc.print(f"torch={torch.__version__}, device={device}, backend={backend}, precision={acc.mixed_precision}")
        _exercise(acc, directory / "checkpoint")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        parser.error("Run directly with python, not through a distributed launcher.")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif torch.cuda.device_count() < WORLD:
        parser.error("CUDA mode requires at least two visible GPUs.")
    backend = "gloo" if args.device == "cpu" or os.name == "nt" else "nccl"
    _check(dist.is_backend_available(backend), f"Missing backend: {backend}")
    with tempfile.TemporaryDirectory(prefix="dts-ddp-") as directory:
        torch.multiprocessing.spawn(_worker, args=(args.device, backend, directory), nprocs=WORLD)


if __name__ == "__main__":
    main()
