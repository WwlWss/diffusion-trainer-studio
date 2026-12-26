"""Experimental single-host SDXL LoRA DDP. Keep Host validation torch-free."""

from __future__ import annotations

import os
from typing import Mapping

OPT_IN = "DTS_EXPERIMENTAL_COMPONENT_DDP"
EXPECTED_WORLD = "DTS_COMPONENT_DDP_WORLD_SIZE"
WARNING = (
    "实验性 Component DDP：仅单机 SDXL LoRA U-Net。尚未完成多 GPU 实机验收。"
    "每卡各持有完整模型，等效批量为每卡批量 × 卡数 × 梯度累积步数。"
    "只保存 LoRA 权重，导出后需重新选择显卡。"
)

# These options can change participation in backward, write shared state, or
# require a separate distributed data / checkpoint contract.
_UNSUPPORTED = (
    "full_bf16", "full_fp16", "deepspeed", "torch_compile", "fp8_base",
    "gradient_checkpointing", "ddp_static_graph", "network_args", "dim_from_weights",
    "resume", "resume_from_huggingface", "save_state", "save_state_on_train_end",
    "initial_epoch", "initial_step", "skip_until_initial_step", "multi_caption_config",
    "dataset_class", "dataset_config", "debug_dataset", "cache_info",
    "cache_text_encoder_outputs_to_disk", "sample_at_first", "sample_every_n_steps",
    "sample_every_n_epochs", "lr_scheduler_type",
)


def enabled() -> bool:
    return os.environ.get(OPT_IN) == "1"


def config_blockers(train_type: str, policy: Mapping, config: Mapping) -> list[str]:
    """Inspect canonical routes and the effective config, never raw editor values."""
    if not enabled():
        return [f"Component 多 GPU/DDP 尚处实验阶段，需在启动前设置 {OPT_IN}=1。"]
    if train_type != "sdxl-lora":
        return ["实验性 Component 多 GPU/DDP 目前仅支持 SDXL LoRA。"]

    blockers = []
    if (config.get("network_module") != "networks.lora"
            or config.get("network_train_unet_only") is not True
            or config.get("network_train_text_encoder_only")):
        blockers.append("Component DDP 仅支持 networks.lora 且训练目标为 U-Net only。")
    if config.get("mixed_precision", "no") not in ("bf16", "no"):
        blockers.append("Component DDP 仅支持 bf16 混合精度或 no。")
    seed = config.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**32:
        blockers.append("Component DDP 需要显式指定相同的 seed（0 到 4294967295）。")
    for name in _UNSUPPORTED:
        if config.get(name):
            blockers.append(f"实验性 Component DDP 暂不支持 {name}，请关闭此项。")
    for name, route in policy["components"].items():
        if not route["train"]:
            continue
        if not name.startswith("unet."):
            blockers.append(f"Component DDP 不支持训练 {name}。")
        for field in ("optimizer_profile", "fallback_optimizer_profile"):
            profile = route.get(field)
            if profile and policy["optimizer_profiles"][profile]["type"] not in ("Muon", "AdamW"):
                blockers.append(f"Component DDP 的 {profile} 仅可使用 Muon 或 AdamW。")
    return list(dict.fromkeys(blockers))


def visible_devices(ids: list[str], parent: str | None) -> str:
    """Translate UI logical indices within an inherited CUDA device mask."""
    if any(not value.isascii() or not value.isdecimal() for value in ids):
        raise ValueError("Component DDP requires nonnegative GPU indices.")
    indices = [int(value) for value in ids]
    if len(indices) < 2 or len(set(indices)) != len(indices):
        raise ValueError("Component DDP requires at least two distinct GPU indices.")
    if parent is None:
        return ",".join(map(str, indices))
    mask = [item.strip() for item in parent.split(",")]
    if any(i >= len(mask) for i in indices) or not all(mask) or len(set(mask)) != len(mask):
        raise ValueError("Invalid Component DDP selection within CUDA_VISIBLE_DEVICES.")
    return ",".join(mask[i] for i in indices)


def _world_size() -> int:
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world < 1 or int(os.getenv(EXPECTED_WORLD, str(world))) != world:
        raise ValueError("Component DDP WORLD_SIZE differs from the selected GPU count.")
    if world > 1 and int(os.getenv("LOCAL_WORLD_SIZE", "0")) != world:
        raise ValueError("Component DDP requires a single host with LOCAL_WORLD_SIZE == WORLD_SIZE.")
    return world


def validate_direct_launch(train_type: str, policy: Mapping, config: Mapping) -> None:
    """Run before tokenizer/model loading, including direct torchrun invocations."""
    if _world_size() > 1:
        blockers = config_blockers(train_type, policy, config)
        if blockers:
            raise ValueError("\n".join(blockers))


def validate_accelerator(accelerator, *, args, train_type: str) -> bool:
    """Validate what Accelerate actually initialized, before loading the U-Net."""
    world = _world_size()
    if world != accelerator.num_processes:
        raise ValueError("Component DDP process count mismatch.")
    if world == 1:
        return False
    import torch
    import torch.distributed as dist

    distributed = getattr(accelerator.distributed_type, "value", accelerator.distributed_type)
    rank = accelerator.local_process_index
    if (not enabled() or train_type != "sdxl-lora" or distributed != "MULTI_GPU"
            or accelerator.device.type != "cuda" or accelerator.device.index != rank
            or not dist.is_initialized() or dist.get_world_size() != world
            or dist.get_rank() != rank or accelerator.process_index != rank
            or torch.cuda.device_count() < world or torch.cuda.current_device() != rank
            or dist.get_backend() != ("gloo" if os.name == "nt" else "nccl")):
        raise ValueError("Component DDP requires single-host CUDA DDP, one process per GPU.")
    if accelerator.mixed_precision != args.mixed_precision or args.mixed_precision not in ("no", "bf16"):
        raise ValueError("Component DDP precision mismatch.")
    if args.mixed_precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Component DDP bf16 requires native BF16 on every GPU.")
    return True


def check_replica_plan(accelerator, session, *, network, args, dataloader_length: int) -> None:
    """Compare a fixed-size digest before DDP broadcasts parameters by index.

    The runtime topology covers ordered child optimizers, names, shapes, rates
    and arguments. DDP also needs identical *registration* order, including
    frozen adapters. Never communicate local Python object IDs or pickled data.
    """
    import torch
    import torch.distributed as dist
    from mikazuki.parameter_policy_admission import fingerprint_effective_training_config

    world = accelerator.num_processes
    if world < 2 or not dist.is_initialized() or dist.get_world_size() != world:
        raise ValueError("Component DDP requires an initialized process group.")
    named = list(network.named_parameters())
    trainable = {id(p): name for name, p in named if p.requires_grad}
    owned = [id(p) for group in session.optimizer.param_groups for p in group["params"]]
    valid = (
        bool(trainable) and len(owned) == len(trainable)
        and set(owned) == set(trainable) == session.trainable_parameter_ids
        and dataloader_length > 0 and bool(session.scheduler_signature)
        and all(p.dtype == torch.float32 for _, p in named if p.requires_grad)
    )
    payload = {
        "config": vars(args),
        "policy": session.policy_hash,
        "optimizer": session.runtime_spec.topology_fingerprint,
        "optimizer_groups": [
            [trainable.get(id(p)) for p in group["params"]]
            for group in session.optimizer.param_groups
        ],
        "scheduler": session.scheduler_signature,
        "batches": dataloader_length,
        "network": [(name, list(p.shape), list(p.stride()), str(p.dtype), p.requires_grad)
                    for name, p in named],
    }
    digest = bytes.fromhex(fingerprint_effective_training_config(payload))
    device = accelerator.device if dist.get_backend() == "nccl" else torch.device("cpu")
    local = torch.tensor([int(valid), *digest], dtype=torch.uint8, device=device)
    plans = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(plans, local)
    if any(not plan[0].item() for plan in plans):
        raise ValueError("Component DDP invalid parameter ownership, dtype, scheduler or batch count.")
    if any(not torch.equal(plans[0], plan) for plan in plans[1:]):
        raise ValueError("Component DDP ranks disagree on config, parameter order, optimizer, scheduler or batches.")
    session.ddp_world_size = world
