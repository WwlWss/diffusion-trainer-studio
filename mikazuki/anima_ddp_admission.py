"""Model-free admission for the replicated Anima Component trainer.

Both the host and the generated trainer evaluate this on their own effective
configuration. No GPU enumeration, assets or torch are needed here. A positive
result never replaces runtime process, policy, ownership or checkpoint checks.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping
import math
import os
from pathlib import Path
import re
import struct
from typing import Any

from mikazuki.anima_finetune_config import ANIMA_FINETUNE_GUI_KEYS
from mikazuki.model_component_profiles import get_model_component_profile
from mikazuki.parameter_policy import serialize_parameter_policy, validate_parameter_policy
from mikazuki.parameter_policy_matrix import PARAMETER_POLICY_QUALIFICATION_BLOCKER_FIELDS
from mikazuki.parameter_policy_runtime_bools import component_runtime_boolean_type_blockers, strict_component_runtime_bool
from mikazuki.visit_plan import validate_config


# Launcher settings are intentionally not portable trainer options. In
# particular, do not confuse the scheduler factory's process count with W.
LAUNCHER_FIELDS = frozenset({
    "gpu_ids", "cuda_visible_devices", "num_processes", "num_machines",
    "machine_rank", "world_size", "local_world_size", "rank", "local_rank",
    "distributed_type", "multi_gpu", "dts_anima_ddp_world_size",
})
ANIMA_SCHEDULERS = (
    "constant", "constant_with_warmup", "linear", "cosine", "cosine_with_restarts",
    "polynomial", "inverse_sqrt", "cosine_with_min_lr", "warmup_stable_decay", "piecewise_constant",
)


def _accelerate_blockers(cfg: Mapping[str, Any]) -> list[str]:
    issues = []
    if os.environ.get("ACCELERATE_TORCH_DEVICE", "").strip():
        issues.append("请取消 ACCELERATE_TORCH_DEVICE，由单机 DDP 按 LOCAL_RANK 绑定设备。")
    for name in ("DEEPSPEED", "FSDP", "MEGATRON_LM", "TP"):
        key = "ACCELERATE_USE_" + name
        if os.environ.get(key, "").strip().lower() not in ("", "0", "no", "false", "off"):
            issues.append(f"请取消 {key}，Component 仅支持普通 DDP。")
    if os.environ.get("ACCELERATE_DYNAMO_BACKEND", "NO").upper() != "NO":
        issues.append("请关闭 ACCELERATE_DYNAMO_BACKEND，Component DDP 不支持编译。")
    accumulation = os.environ.get("ACCELERATE_GRADIENT_ACCUMULATION_STEPS")
    if accumulation and accumulation != str(cfg.get("gradient_accumulation_steps", 1)):
        issues.append("ACCELERATE_GRADIENT_ACCUMULATION_STEPS 与 gradient_accumulation_steps 不一致，请移除环境变量。")
    return issues


def _schedule_blockers(cfg):
    """Catch invalid provider arguments before the VAE cache or model is opened."""
    issues = []
    clip = cfg.get("max_grad_norm", 1.0)
    if type(clip) not in (int, float) or not math.isfinite(clip) or clip < 0:
        issues.append("max_grad_norm 必须是非负有限数，设为 0 可关闭裁剪。")
    scheduler = cfg.get("lr_scheduler", "constant")
    if scheduler == "constant" and cfg.get("lr_warmup_steps"):
        issues.append("constant 需要 lr_warmup_steps=0。需要预热时请选择 constant_with_warmup。")
    extras = cfg.get("lr_scheduler_args") or []
    if not isinstance(extras, (list, tuple)):
        return [*issues, "lr_scheduler_args 必须是 key=value 字符串列表。"]
    options = {}
    for arg in extras:
        try:
            k, v = arg.split("=", 1)
            if not k.isidentifier() or k in options:
                raise ValueError
            options[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError, AttributeError):
            return [*issues, "lr_scheduler_args 需要不重复的 key=value 和有效字面量。"]
    if options.get("last_epoch", -1) != -1:
        issues.append("请删除 lr_scheduler_args.last_epoch，通过完整断点恢复调度进度。")
    if scheduler == "cosine_with_min_lr" and (
        (cfg.get("lr_scheduler_min_lr_ratio") is None) == (options.get("min_lr") is None)
    ):
        issues.append("cosine_with_min_lr 需要在 lr_scheduler_min_lr_ratio 和 min_lr 中选择一项。")
    if scheduler == "piecewise_constant" and not isinstance(options.get("step_rules"), str):
        issues.append("piecewise_constant 需要在 lr_scheduler_args 中设置 step_rules 字符串。")
    return issues


def _valid_constant_huber(cfg):
    # Match the pinned Anima parser defaults and get_huber_threshold_if_needed.
    c, scale = cfg.get("huber_c", 0.1), cfg.get("huber_scale", 1.0)
    if any(type(v) not in (int, float) or v <= 0 for v in (c, scale)):
        return False
    try:
        value = c * scale
        # torch.full infers int64 for two integer TOML values. Both paths
        # square the threshold before adding it to the squared residual.
        if type(value) is int:
            return value <= math.isqrt(2**63 - 1)
        fp32 = struct.Struct("=f")
        rounded = fp32.unpack(fp32.pack(value))[0]
        square = fp32.unpack(fp32.pack(rounded * rounded))[0]
        return math.isfinite(square) and square > 0
    except OverflowError:
        return False


def anima_ddp_blockers(
    policy: Mapping[str, Any], *, train_type: str,
    effective_config: Mapping[str, Any], world_size: int,
) -> list[str]:
    """Check only the explicitly selected multi-process Component path."""
    if type(world_size) is not int or world_size < 2:
        return ["Component DDP requires world_size >= 2. Check the launcher and GPU selection."]
    if train_type != "anima-finetune":
        return [f"Component DDP 不支持 {train_type}。请选择单卡或 Anima 全参 Visit Plan。"]
    cfg = effective_config
    issues = component_runtime_boolean_type_blockers(cfg, train_type=train_type)
    issues.extend(_accelerate_blockers(cfg))
    issues.extend(_schedule_blockers(cfg))
    # TOML defaults injected into argparse can bypass parser choices and types.
    seed = cfg.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        issues.append("Anima Component DDP 的 seed 必须是 0 到 4294967295 之间的整数。")
    loss_type = cfg.get("loss_type", "l2")
    if loss_type not in ("l1", "l2", "huber", "smooth_l1"):
        issues.append("Anima Component DDP 的 loss_type 必须是 l1、l2、huber 或 smooth_l1。")
    # The pinned Anima loop passes no diffusion scheduler to the Huber
    # threshold helper. Its parser default ("snr") also needs a scheduler.
    if loss_type in ("huber", "smooth_l1"):
        if cfg.get("huber_schedule", "snr") != "constant":
            issues.append('Anima Component DDP 使用 huber 或 smooth_l1 时，请显式设置 huber_schedule="constant"。')
        elif not _valid_constant_huber(cfg):
            issues.append("huber_c 和 huber_scale 须为有限正数。两者乘积及其平方须在训练精度下保持为有限正数。")
    for key in ("ddp_static_graph", "ddp_gradient_as_bucket_view", "bucket_no_upscale"):
        try:
            strict_component_runtime_bool(cfg.get(key), field=key)
        except ValueError as exc:
            issues.append(str(exc))
    if not cfg.get("visit_plan_config"):
        issues.append("Anima Component DDP 需要 visit_plan_config。请选择 Visit Plan v1/v2，或改用单卡。")
    else:
        try:
            validate_config(dict(cfg), train_type)
        except ValueError as exc:
            issues.append(str(exc))
    launch_keys = sorted(key for key in cfg if key.lower() in LAUNCHER_FIELDS)
    if launch_keys:
        issues.append(f"请删除训练配置中的 {', '.join(launch_keys)}，仅通过 GPU 选择或 Accelerate 指定单机拓扑。")
    if cfg.get("mixed_precision", "no") not in ("no", "bf16"):
        issues.append("Component DDP 的 mixed_precision 仅支持 bf16 或 no（FP32）。")
    # argparse accepts unknown keys from hand-edited TOML but does not
    # translate GUI aliases. Require exactly the values the trainer can use.
    # The staged Visit parser also declares anima_text_encoder_cache_mode
    # with a single option, off. validate_config checks that field above.
    aliases = sorted(ANIMA_FINETUNE_GUI_KEYS.intersection(cfg) - {"anima_text_encoder_cache_mode"})
    if aliases:
        issues.append(f"训练 TOML 不能使用界面字段 {', '.join(aliases)}，请重新导出有效配置。")
    if cfg.get("lr_scheduler_type") or cfg.get("lr_scheduler", "constant") not in ANIMA_SCHEDULERS:
        issues.append("Component DDP 请清空 lr_scheduler_type，选择兼容 AdamW/Muon 的内置 lr_scheduler。")
    forbidden = PARAMETER_POLICY_QUALIFICATION_BLOCKER_FIELDS | {
        "train_qwen3_text_encoder", "train_text_encoder", "train_vae", "use_fsdp",
        "fsdp", "use_deepspeed", "use_megatron_lm", "use_tp", "zero3_init_flag",
        "offload_optimizer_device", "offload_param_device", "distributed_muon", "fp8_scaled", "fp8",
        "train_qwen3", "qwen3_gradient_checkpointing", "train_text_encoder1", "train_text_encoder2",
        "train_vae_encoder", "train_vae_decoder", "fused_optimizer", "optimizer_schedulefree_wrapper",
        # The native random crop and color transforms depend on the worker
        # stream. Only the Visit-ID-based horizontal flip survives re-sharding.
        "fp16_master_weights_and_gradients", "random_crop", "color_aug",
    }
    active = sorted(key for key in forbidden if cfg.get(key))
    if active:
        issues.append("Component DDP 请关闭 " + ", ".join(active) + "。仅支持复制式 DDP 与普通梯度检查点。")
    if cfg.get("optimization_mode") not in (None, "component"):
        issues.append("optimization_mode 与 Component 策略冲突，请仅使用 parameter_policy_config。")
    canonical = validate_parameter_policy(policy)
    path = cfg.get("parameter_policy_config")
    if not path:
        issues.append("Component DDP 缺少 parameter_policy_config，请重新导出 Component 配置。")
    else:
        # A free-standing CLI sidecar may have a human-readable filename.
        # DTS bundles use a content address which must still match on disk.
        stem = Path(path).stem
        if re.fullmatch("[a-f0-9]{24}", stem) and stem != Path(serialize_parameter_policy(canonical)[0]).stem:
            issues.append("parameter_policy_config hash 与策略内容不一致，请重新导出配置。")

    components = canonical["components"]
    expected = set(get_model_component_profile(
        train_type, condition_type=cfg.get("condition_type") or "legacy",
    ).components)
    if expected != set(components):
        issues.append("请使用 Anima 全参完整组件表。缺少或未知组件: " + ", ".join(sorted(expected ^ set(components))))
    if components.get("qwen3", {}).get("train"):
        issues.append("Component DDP 要求 qwen3.train=false，请冻结 Qwen3。")
    if not any(k.startswith("dit.") and v["train"] for k, v in components.items()):
        issues.append("请至少启用一个 dit.* 组件的训练。")
    profiles = canonical["optimizer_profiles"]
    used = set()
    for key, route in components.items():
        if not route["train"]:
            continue
        profile = route["optimizer_profile"]
        used.add(profile)
        kind = profiles[profile]["type"]
        if kind not in ("Muon", "AdamW"):
            issues.append(f"{key} 的 optimizer_profile={profile} ({kind}) 不支持 DDP，请使用 Muon 或 AdamW。")
        if kind == "Muon":
            fallback = route.get("fallback_optimizer_profile")
            if not fallback or profiles[fallback]["type"] != "AdamW":
                issues.append(f"{key} 使用 Muon，请显式将 fallback_optimizer_profile 指向独立 AdamW。")
            else:
                used.add(fallback)
    for name in sorted(used):
        args = profiles[name]["args"]
        for option in ("fused", "differentiable", "capturable"):
            if args.get(option):
                issues.append(f"Component DDP 请关闭 optimizer_profiles.{name}.args.{option}。")
    return list(dict.fromkeys(issues))
