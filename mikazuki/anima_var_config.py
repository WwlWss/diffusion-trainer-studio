"""Model-free contract shared by Anima Stage 1 CLI, GUI and training workers."""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path

from mikazuki.anima_conditioning.contract import validate_legacy_config

VAR_TYPE = "q35_native_var_v1"
TRAINER = "tools/anima_var_train.py"
MANIFESTS = ("q35_adapter_manifest", "q35_feature_manifest")
VAR_FIELDS = frozenset(("condition_type", "q35_max_tokens", "q35_overflow", *MANIFESTS))
_LEGACY_TEXT_CONTROLS = (
    "qwen3", "t5_tokenizer_path", "qwen3_max_token_length", "t5_max_token_length",
    "train_qwen3_text_encoder", "qwen3_gradient_checkpointing", "qwen3_lr", "qwen3_output_dir",
    "text_encoder_batch_size", "anima_text_encoder_cache_mode", "cache_text_encoder_outputs",
    "cache_text_encoder_outputs_to_disk",
)
_LEGACY_OUTPUT_CONTROLS = (
    "optimizer_type", "optimizer_args_custom", "optimizer_args",
    "anima_custom_optimizer_type", "save_precision", "save_state", "save_state_on_train_end",
    "save_n_epoch_ratio", "save_last_n_epochs", "save_last_n_steps", "save_last_n_epochs_state",
    "save_last_n_steps_state", "log_with", "logging_dir", "log_config", "log_prefix", "log_tracker_name",
    "log_tracker_config", "wandb_api_key", "wandb_run_name", "async_upload", "resume_from_huggingface",
    "save_state_to_huggingface",
)
HIDDEN_CONTROLS = _LEGACY_TEXT_CONTROLS + _LEGACY_OUTPUT_CONTROLS
HIDDEN_PREFIXES = ("metadata_", "huggingface_", "prodigy_")

# Only flat, effective Trainer TOML reaches this allow-list. Inactive legacy
# booleans are accepted because the Anima page always serializes them.
_OFF = frozenset("""
    train_qwen3 train_qwen3_text_encoder train_text_encoder train_vae
    cache_text_encoder_outputs cache_text_encoder_outputs_to_disk cache_text_encoder_outputs_to_disk_legacy
    shuffle_caption weighted_captions enable_wildcard enable_preview randomly_choice_prompt sample_at_first
    xformers flash_attn split_attn full_bf16 full_fp16 fp8_base fp8_base_unet cpu_offload_checkpointing
    unsloth_offload_checkpointing compile torch_compile deepspeed fused_backward_pass ddp_static_graph
    fsdp use_fsdp color_aug random_crop highvram cache_info debug_dataset skip_cache_check masked_loss
""".split())
EFFECTIVE_FIELDS = VAR_FIELDS | _OFF | frozenset("""
    pretrained_model_name_or_path vae parameter_policy_config visit_plan_config visit_latent_cache_dir
    train_batch_size gradient_accumulation_steps max_train_steps max_train_epochs dataset_repeats
    output_dir output_name resume save_every_n_steps save_every_n_epochs
    seed max_data_loader_n_workers persistent_data_loader_workers ddp_gradient_as_bucket_view
    resolution enable_bucket min_bucket_reso max_bucket_reso bucket_reso_steps bucket_no_upscale
    resize_interpolation flip_aug alpha_mask cache_latents cache_latents_to_disk
    mixed_precision gradient_checkpointing attn_mode blocks_to_swap vae_batch_size vae_chunk_size
    vae_disable_cache qwen_image_vae_2d max_grad_norm loss_type huber_schedule huber_c huber_scale
    timestep_sampling timestep_sampling_offset discrete_flow_shift sigmoid_scale weighting_scheme
    logit_mean logit_std mode_scale ip_noise_gamma ip_noise_gamma_random_strength
    learning_rate lr_scheduler lr_scheduler_args lr_warmup_steps lr_decay_steps lr_scheduler_num_cycles
    lr_scheduler_power lr_scheduler_timescale lr_scheduler_min_lr_ratio
""".split())


def _validate_training_options(config: Mapping, *, effective: bool) -> None:
    # Reuse the same scheduler syntax and Huber arithmetic in both single
    # process and DDP. Import lazily because DDP also calls the plan validator.
    from mikazuki.anima_ddp_admission import ANIMA_SCHEDULERS, _schedule_blockers, _valid_constant_huber

    for key in (
        "gradient_checkpointing", "cache_latents", "cache_latents_to_disk", "enable_bucket",
        "bucket_no_upscale", "flip_aug", "alpha_mask", "persistent_data_loader_workers",
        "vae_disable_cache", "qwen_image_vae_2d", "ddp_gradient_as_bucket_view", "ip_noise_gamma_random_strength",
    ):
        if key in config and type(config[key]) is not bool:
            raise ValueError(f"{key} 必须是布尔值。")
    for key in (
        "seed", "max_data_loader_n_workers", "train_batch_size", "gradient_accumulation_steps",
        "max_train_steps", "max_train_epochs", "save_every_n_epochs", "save_every_n_steps",
        "lr_scheduler_num_cycles", "lr_scheduler_timescale", "vae_batch_size", "vae_chunk_size",
    ):
        if key not in config:
            continue
        lower = 0 if key in ("max_data_loader_n_workers", "seed") else 1
        value = config[key]
        if type(value) is not int or value < lower or (key == "seed" and value >= 2**32):
            raise ValueError(f"{key} 必须是大于等于 {lower} 的整数，seed 须小于 2^32。")
    for key in (
        "max_grad_norm", "lr_scheduler_power", "lr_scheduler_min_lr_ratio", "lr_warmup_steps",
        "lr_decay_steps", "logit_mean", "logit_std", "mode_scale", "sigmoid_scale", "discrete_flow_shift",
        "huber_c", "huber_scale", "timestep_sampling_offset", "ip_noise_gamma", "learning_rate",
    ):
        if key not in config:
            continue
        value = config[key]
        if not effective and isinstance(value, str) and key in (
            "learning_rate", "logit_mean", "logit_std", "mode_scale", "ip_noise_gamma",
        ):
            continue  # text widgets, converted by training_gui_args before final validation
        if (type(value) not in (int, float) or abs(value) > 3.4028234663852886e38 or not math.isfinite(value)
                or (key != "logit_mean" and value < 0)
                or (key in {"lr_scheduler_power", "logit_std", "sigmoid_scale", "discrete_flow_shift",
                            "huber_c", "huber_scale"} and value == 0)
                or (key == "lr_scheduler_min_lr_ratio" and value > 1)
                or (key in ("lr_warmup_steps", "lr_decay_steps") and type(value) is float and value > 1)):
            raise ValueError(f"{key} 数值无效。请使用有限数值，预热与衰减步数为整数或 0 至 1 的比例。")
    choices = {
        "timestep_sampling": ("uniform", "sigmoid", "shift", "flux_shift", "sigma"),
        "loss_type": ("l1", "l2", "huber", "smooth_l1"),
        "weighting_scheme": ("uniform", "none", "sigma_sqrt", "cosmap", "logit_normal", "mode"),
        "lr_scheduler": ANIMA_SCHEDULERS,
        "resize_interpolation": ("lanczos", "nearest", "bilinear", "linear", "bicubic", "cubic", "area"),
    }
    for key, options in choices.items():
        if key in config and config[key] not in options:
            raise ValueError(f"{key} 只支持 " + ", ".join(options))
    if not effective:
        return  # a companion setting such as huber_schedule may come from custom TOML
    if config.get("save_every_n_epochs", 1) != 1:
        raise ValueError("Visit Plan 只遍历一次。save_every_n_epochs 请设为 1，额外保存请用 save_every_n_steps。")
    if config.get("weighting_scheme") in ("logit_normal", "mode") and config.get("timestep_sampling") != "sigma":
        raise ValueError("weighting_scheme=logit_normal/mode 必须同时选择 timestep_sampling=sigma。")
    if config.get("huber_schedule", "constant") != "constant":
        raise ValueError('仅支持 huber_schedule="constant"。')
    if config.get("loss_type") in ("huber", "smooth_l1"):
        if config.get("huber_schedule") != "constant" or not _valid_constant_huber(config):
            raise ValueError('使用 huber 或 smooth_l1 须显式设置 huber_schedule="constant"，并检查 huber_c 和 huber_scale。')
    if config.get("lr_scheduler_type") or not isinstance(config.get("lr_scheduler_args", []), list):
        raise ValueError("请使用内置 lr_scheduler 与 key=value 字符串列表 lr_scheduler_args。")
    issues = _schedule_blockers(config)
    if issues:
        raise ValueError(issues[0])


def _path(config: Mapping, key: str, *, check: bool) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{VAR_TYPE} 需要填写 {key} 本地文件路径。")
    if check and not Path(value).is_file():
        raise ValueError(f"{VAR_TYPE} 的 {key} 不是可用文件，请检查路径。")
    return value


def validate_var_options(config: Mapping, *, train_type: str = "anima-finetune") -> None:
    """Reject incompatible controls before a GUI normalizer can discard them.

    This also runs inside the Visit Plan validator. Keep it independent of the
    plan reader and accelerator state so old and new jobs can coexist.
    """
    if not isinstance(config, Mapping) or config.get("condition_type") != VAR_TYPE:
        raise ValueError(f"请显式选择 condition_type={VAR_TYPE}。")
    if (train_type != "anima-finetune" or config.get("anima_training_mode", "finetune") != "finetune"
            or config.get("model_type", "anima") != "anima"
            or config.get("anima_model_variant", "2.9b") != "2.9b"
            or config.get("optimization_mode", "component") != "component"):
        raise ValueError(f"{VAR_TYPE} 仅支持 Anima 2.9B 40 层全参 Component。")
    if config.get("dataset_source", "visit_plan") != "visit_plan" or not config.get("visit_plan_config"):
        raise ValueError(f"{VAR_TYPE} 需要 Visit Plan v1/v2，不能读取目录 caption。")
    cap = config.get("q35_max_tokens", 2048)
    if type(cap) is not int or not 512 <= cap <= 2048:
        raise ValueError("q35_max_tokens 必须是 512 至 2048 的整数，包含 EOS。")
    if config.get("q35_overflow", "error") != "error":
        raise ValueError('q35_overflow 只支持 "error"，请先处理超长文本。')
    for key in MANIFESTS:
        _path(config, key, check=False)
    _validate_training_options(config, effective=False)
    # Foreign native interfaces and misspellings cannot opt into this route.
    validate_legacy_config({k: v for k, v in config.items() if k not in VAR_FIELDS})
    if config.get("attn_mode", "torch") not in ("torch", "sdpa"):
        raise ValueError(f"{VAR_TYPE} 的 attn_mode 只支持 torch (SDPA)。")
    if (config.get("anima_precision_mode", "fp32") not in ("fp32", "mixed_bf16")
            or config.get("mixed_precision", "no") not in ("no", "bf16")):
        raise ValueError(f"{VAR_TYPE} 仅支持 FP32 或 BF16 混合精度。")
    if config.get("anima_checkpoint_mode", "off") not in ("off", "standard"):
        raise ValueError(f"{VAR_TYPE} 仅支持普通梯度检查点。")
    if config.get("anima_text_encoder_cache_mode", "off") != "off":
        raise ValueError(f"{VAR_TYPE} 请将 anima_text_encoder_cache_mode 设为 off。")
    if config.get("caption_mode", "standard") not in ("standard", "visit_plan", "off"):
        raise ValueError(f"{VAR_TYPE} 不允许二次抽取 caption。")
    if config.get("show_timesteps") not in (None, "", "off"):
        raise ValueError(f"{VAR_TYPE} 请关闭 show_timesteps。")
    forbidden = {
        "llm_adapter_path", "max_token_length", "text_encoder_batch_size",
        "precomputed_final", "final_condition", "cache_final_condition", "text_encoder_lr",
        "sample_prompts", "sample_every_n_steps", "sample_every_n_epochs",
        *_LEGACY_OUTPUT_CONTROLS,
    }
    fields = [
        k for k in config
        if k in forbidden or k.startswith(("t5", "qwen3", "multi_caption_", "train_t5", *HIDDEN_PREFIXES))
    ]
    if fields:
        raise ValueError(f"{VAR_TYPE} 请移除不适用的字段 " + ", ".join(sorted(fields)))
    active = sorted(k for k in _OFF if k in config and config[k] is not False)
    if config.get("timestep_sampling_offset", 0) != 0:
        active.append("timestep_sampling_offset")
    if type(config.get("blocks_to_swap", 0)) is not int or config.get("blocks_to_swap"):
        active.append("blocks_to_swap")
    if active:
        raise ValueError(f"{VAR_TYPE} 请关闭 " + ", ".join(active))


def validate_condition_request(config: Mapping, train_type: str, overrides: Mapping) -> None:
    """Condition fields live at top level, never inside an override table."""
    validate_legacy_config(overrides)
    if "condition_type" in overrides:
        raise ValueError("请在页面选择 condition_type，不能在自定义参数中覆盖。")
    if config.get("condition_type") == VAR_TYPE:
        validate_var_options(config, train_type=train_type)
        if overrides:
            validate_var_options({**config, **overrides}, train_type=train_type)
    else:
        validate_legacy_config(config)


def normalize_var_config(
    config: Mapping, *, train_type: str = "anima-finetune", check_paths: bool = False,
) -> dict:
    """Validate a flat effective TOML. The caller owns the policy sidecar."""
    from mikazuki.training_data_contract import validate_visit_plan_config

    validate_var_options(config, train_type=train_type)
    for key in ("visit_plan_config", *MANIFESTS):
        _path(config, key, check=check_paths)
    _path(config, "parameter_policy_config", check=False)
    result = dict(config)
    result.setdefault("q35_max_tokens", 2048)
    result.setdefault("q35_overflow", "error")
    result["attn_mode"] = "torch"
    for key in ("show_timesteps", "show_timesteps_resolution", "show_timesteps_offset"):
        result.pop(key, None)
    validate_visit_plan_config(result, train_type)
    unexpected = result.keys() - EFFECTIVE_FIELDS
    if unexpected:
        raise ValueError(f"{VAR_TYPE} 不支持这些 Trainer 参数 " + ", ".join(sorted(unexpected)))
    _validate_training_options(result, effective=True)
    # Canonicalize before fingerprinting. The legacy page discards inactive
    # controls and supplies its own seed, worker, bucket and VAE defaults.
    # Importing an otherwise identical CLI job must not change its identity.
    for key in _OFF:
        result.pop(key, None)
    for key, value in (
        ("seed", 0), ("max_data_loader_n_workers", 0), ("persistent_data_loader_workers", False),
        ("enable_bucket", False), ("max_bucket_reso", 1024), ("alpha_mask", False),
        ("vae_disable_cache", False), ("qwen_image_vae_2d", False),
    ):
        result.setdefault(key, value)
    if not result.get("lr_scheduler_args"):
        result.pop("lr_scheduler_args", None)
    if result.get("weighting_scheme", "none") == "none":
        result["weighting_scheme"] = "uniform"
    if "max_grad_norm" in result:
        result["max_grad_norm"] = float(result["max_grad_norm"])
    for key in ("resume", "pretrained_model_name_or_path", "vae", "output_dir", "output_name"):
        if key in result:
            _path(result, key, check=False)
    name = result.get("output_name", "anima-var")
    if name in (".", "..") or "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError("output_name 请只填写单个文件名。")
    return result
