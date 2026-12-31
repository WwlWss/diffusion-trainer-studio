"""Inverse mapping from effective trainer TOML to semantic GUI state."""

from __future__ import annotations

from copy import deepcopy
import ast
import json
from pathlib import Path

from mikazuki.multi_caption_config import rehydrate_multi_caption_policy
from mikazuki.parameter_policy import validate_parameter_policy
from mikazuki.sd3_full_bf16_scope import sd3_reproducible_blockers
from mikazuki.training_data_contract import normalize_visit_plan_options, validate_visit_plan_config
from mikazuki.training_gui_args import (
    PRODIGY_TYPES,
    _arg_key,
    _as_bool,
    _items,
    _network_arg_items,
    parse_ui_custom_params,
)


def checked_sd3_overrides(config: dict, custom: dict, *, component: bool) -> dict:
    """Keep UI controls unambiguous before applying the final TOML overlay."""
    nested = config.get("__ui_custom_overrides", {})
    if not isinstance(nested, dict):
        raise ValueError("__ui_custom_overrides must be a mapping.")
    for overlay in (custom, nested):
        if "ui_custom_params" in overlay or "__ui_custom_overrides" in overlay:
            raise ValueError("Trainer TOML cannot recursively override UI parameters or sd3_reproducible.")
    for source in (config, custom, nested):
        if "experimental_full_bf16_ack" in source:
            raise ValueError("experimental_full_bf16_ack is a per-run confirmation and cannot be imported.")
        if type(source.get("sd3_reproducible", False)) is not bool:
            raise ValueError("sd3_reproducible must be a boolean.")
        # The Trainer flattens TOML tables into its argparse namespace.
        # Even Standard jobs must not acquire a sidecar or Host-only
        # controls this way, including before launch-time staging.
        for section in source.values():
            if isinstance(section, dict):
                if "experimental_full_bf16_ack" in section:
                    raise ValueError("experimental_full_bf16_ack is a per-run confirmation, forbidden in TOML.")
                if "sd3_reproducible" in section:
                    raise ValueError("sd3_reproducible must be a top-level boolean.")
                if not component:
                    for field in ("parameter_policy_config", "multi_caption_config", "admission", "admission_intent"):
                        if field in section:
                            raise ValueError(f"{field} is Host-owned and cannot appear in a Trainer TOML table.")
    return custom or nested


def check_component_trainer_tables(config: dict) -> None:
    """Only inspect Trainer fields, after removing the GUI editor dictionaries."""
    for key, value in config.items():
        if isinstance(value, dict):
            mode = "sd3_reproducible" if config.get("sd3_reproducible") is True else "Component"
            raise ValueError(f"{mode} requires flat Trainer TOML, found table [{key}].")


def _extract_arg(args: list[str], key: str) -> tuple[object | None, list[str]]:
    key_lower = key.lower()
    found = None
    remaining: list[str] = []
    for item in args:
        if _arg_key(item) == key_lower:
            found = item.split("=", 1)[1] if "=" in item else ""
        else:
            remaining.append(item)
    return found, remaining


def _extract_exact_arg(args: list[str], key: str) -> tuple[object | None, list[str]]:
    """Extract only the exact raw kwarg consumed by sd-scripts network modules."""
    found = None
    remaining: list[str] = []
    for item in args:
        if "=" in item and item.split("=", 1)[0] == key:
            found = item.split("=", 1)[1]
        else:
            remaining.append(item)
    return found, remaining


def _infer_anima_precision_mode(config: dict) -> str:
    mixed = str(config.pop("mixed_precision", "no") or "no").lower()
    full_fp16 = _as_bool(config.pop("full_fp16", False))
    full_bf16 = _as_bool(config.pop("full_bf16", False))
    if full_fp16:
        return "full_fp16"
    if full_bf16:
        return "full_bf16"
    if mixed == "fp16":
        return "mixed_fp16"
    if mixed == "bf16":
        return "mixed_bf16"
    return "fp32"


def _infer_cache_mode(config: dict, key: str, disk_key: str) -> str:
    disk = _as_bool(config.pop(disk_key, False))
    enabled = _as_bool(config.pop(key, False))
    return "disk" if disk else "memory" if enabled else "off"


def _parse_repr_list(value: object) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return [str(value)]
    if isinstance(parsed, (list, tuple)):
        return [str(item) for item in parsed]
    return [str(parsed)]


def _infer_checkpoint_mode(config: dict) -> str:
    gradient = _as_bool(config.pop("gradient_checkpointing", False))
    cpu = _as_bool(config.pop("cpu_offload_checkpointing", False))
    unsloth = _as_bool(config.pop("unsloth_offload_checkpointing", False))
    if unsloth:
        return "unsloth"
    if cpu:
        return "cpu"
    return "standard" if gradient else "off"


def rehydrate_trainer_config(
    effective_config: dict,
    page_train_type: str,
    *,
    sidecars: dict[str, str] | None = None,
) -> dict:
    """Inverse-map an exported trainer TOML into current-page GUI state.

    The inverse is semantic rather than byte-for-byte historical state: values
    that were deliberately compiled away (for example a D-Adapt GUI LR before
    it became trainer LR=1) cannot be recovered, but re-preparing the returned
    state yields an equivalent trainer configuration.
    """
    from mikazuki.diffsynth_standard import TRAIN_TYPES, standard_config
    from mikazuki.anima_var_config import VAR_TYPE, normalize_var_config, validate_condition_request

    validate_condition_request(effective_config, page_train_type,
                               parse_ui_custom_params(effective_config.get("ui_custom_params")))
    if effective_config.get("condition_type") == VAR_TYPE:
        effective_config = normalize_var_config(effective_config, train_type=page_train_type)

    if page_train_type in TRAIN_TYPES:
        if sidecars:
            raise ValueError("标准 DiffSynth 配置不包含附加文件。")
        config = standard_config(effective_config, page_train_type)
        config.pop("model_train_type")
        return config
    if effective_config.get("model_train_type") in TRAIN_TYPES:
        raise ValueError("请在匹配的 MOSS-Image 或 Krea 2 页面导入。")
    config = deepcopy(effective_config)
    overrides = checked_sd3_overrides(
        config, parse_ui_custom_params(config.get("ui_custom_params")),
        component=bool(config.get("parameter_policy_config")),
    )
    if "sd3_reproducible" in overrides:
        raise ValueError("Imported Trainer TOML must specify sd3_reproducible at the top level.")
    backend = "sdxl-finetune" if page_train_type == "sdxl-full" else page_train_type
    normalize_visit_plan_options(config, backend, overrides)
    validate_visit_plan_config(config, backend, overrides)
    # Import reads trainer flags. A GUI-only mode or a custom override would
    # leave the directory on a hidden branch when the form infers cache mode.
    if "visit_latent_cache_dir" in config and config.get("cache_latents_to_disk") is not True:
        raise ValueError("导入含 visit_latent_cache_dir 的训练配置时，请在 TOML 顶层设置 cache_latents_to_disk=true。")
    parameter_policy_path = config.pop("parameter_policy_config", None)
    blockers = sd3_reproducible_blockers(
        {**config, **overrides}, train_type=page_train_type, component=bool(parameter_policy_path),
    )
    if blockers:
        raise ValueError(blockers[0])
    if parameter_policy_path:
        check_component_trainer_tables({**config, **overrides})
        path_key = str(parameter_policy_path)
        sidecar_content = (sidecars or {}).get(path_key)
        if sidecar_content is None:
            path = Path(path_key)
            if not path.is_file():
                raise ValueError(f"Parameter Policy sidecar 不存在，不能静默回退 Standard: {path}")
            try:
                sidecar_content = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(f"Parameter Policy sidecar 读取失败: {path}: {exc}") from exc
        try:
            raw_policy = json.loads(sidecar_content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Parameter Policy sidecar JSON 无效: {path_key}: {exc}") from exc
        policy = validate_parameter_policy(raw_policy)
        # Lazy import avoids training_config -> training_gui_semantics ->
        # training_rehydrate -> parameter_policy_editor ->
        # parameter_policy_bootstrap -> training_config during module startup.
        from mikazuki.parameter_policy_editor import parameter_policy_editor_preview, rehydrate_parameter_policy_editor

        # Do not let the UI's mode-switch cleanup silently remap an imported
        # legacy policy to the two projections (or drop the projections).
        if page_train_type == "anima-finetune" and (
            config.get("condition_type") == VAR_TYPE
            or any(k.startswith("dit.llm_adapter.") for k in policy["components"])
        ):
            parameter_policy_editor_preview(policy, page_train_type,
                                            condition_type=config.get("condition_type", "legacy"))
        parameter_policy_gui = rehydrate_parameter_policy_editor(policy)
    else:
        # Standard rehydrate remains byte-for-byte semantic surface unchanged;
        # add Component editor state only when a real Parameter Policy sidecar
        # is present.
        parameter_policy_gui = {}

    multi_caption_path = config.pop("multi_caption_config", None)
    if multi_caption_path:
        path_key = str(multi_caption_path)
        sidecar_content = (sidecars or {}).get(path_key)
        if sidecar_content is None:
            path = Path(path_key)
            if not path.is_file():
                raise ValueError(f"Multi-Caption sidecar 不存在，不能静默回退 Standard: {path}")
            try:
                sidecar_content = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(f"Multi-Caption sidecar 读取失败: {path}: {exc}") from exc
        try:
            policy = json.loads(sidecar_content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Multi-Caption sidecar JSON 无效: {path_key}: {exc}") from exc
        multi_caption_gui = rehydrate_multi_caption_policy(policy, page_train_type)
    else:
        multi_caption_gui = {"caption_mode": "standard"}

    if page_train_type != "lora-basic":
        if _as_bool(config.pop("lowram", False)):
            config["memory_mode"] = "lowram"
            config.pop("highvram", None)
        elif _as_bool(config.pop("highvram", False)):
            config["memory_mode"] = "highvram"
        else:
            config.pop("highvram", None)
            config["memory_mode"] = "auto"

    sd_pages = {"lora-basic", "lora-master", "sd-lora", "sdxl-lora", "dreambooth", "sd-dreambooth"}
    if page_train_type in sd_pages:
        token = config.pop("max_token_length", None)
        config["sd_max_token_length_mode"] = str(token) if token in {150, 225, "150", "225"} else "75"

    if page_train_type in {"lora-basic", "lora-master", "sd-lora", "sdxl-lora"}:
        unet_only = _as_bool(config.pop("network_train_unet_only", False))
        te_only = _as_bool(config.pop("network_train_text_encoder_only", False))
        config["lora_target"] = "unet" if unet_only else "text_encoder" if te_only else "unet_text_encoder"

    args = _network_arg_items(config.pop("network_args", None))
    if page_train_type == "sd3-lora":
        # The trainer emits numbers but the shared GUI uses string inputs
        # for decimal and scientific notation. Leave non-numeric types alone.
        for field in ("learning_rate", "unet_lr", "text_encoder_lr"):
            if type(config.get(field)) in (int, float):
                config[field] = str(config[field])
        # For an imported Full-BF16 run, absent store_true flags mean no
        # optional features. The GUI's new-job defaults would enable them.
        if config.get("full_bf16") is True:
            if parameter_policy_path:
                config.setdefault("sd3_reproducible", False)
            for field in (
                "cache_latents_to_disk", "cache_text_encoder_outputs_to_disk",
                "fp8_base", "gradient_checkpointing", "enable_bucket",
            ):
                config.setdefault(field, False)
            config.setdefault("save_precision", "bf16")
        # Existing/legacy trainer TOML contains one or both raw duration flags.
        # Rehydrate a single semantic UI target. Historical sd-scripts gives
        # max_train_epochs priority when both flags were provided.
        raw_epochs = config.pop("max_train_epochs", None)
        raw_steps = config.pop("max_train_steps", None)
        if raw_epochs not in (None, ""):
            config["sd3_training_target_mode"] = "epochs"
            config["sd3_training_target_epochs"] = raw_epochs
        elif raw_steps not in (None, ""):
            config["sd3_training_target_mode"] = "steps"
            config["sd3_training_target_steps"] = raw_steps
        # A converted Resume effective config contains absolute steps; importing
        # it as Steps intentionally preserves the final optimizer-step target.
        train_t5_raw, args = _extract_exact_arg(args, "train_t5xxl")
        config["train_t5xxl"] = train_t5_raw == "True" if train_t5_raw is not None else False
        unet_only = _as_bool(config.pop("network_train_unet_only", False))
        te_only = _as_bool(config.pop("network_train_text_encoder_only", False))
        if unet_only and te_only:
            raise ValueError(
                "SD3 LoRA effective config 同时启用了 network_train_unet_only "
                "与 network_train_text_encoder_only，无法安全 rehydrate。"
            )
        config["sd3_lora_target"] = (
            "mmdit"
            if unet_only
            else "text_encoder"
            if te_only
            else "mmdit_text_encoder"
        )

    if page_train_type == "anima-lora":
        value, args = _extract_arg(args, "train_llm_adapter")
        if value is not None:
            config["anima_lora_train_llm_adapter"] = _as_bool(value)

        for arg_key, field in (
            ("rank_dropout", "anima_lora_rank_dropout"),
            ("module_dropout", "anima_lora_module_dropout"),
            ("network_reg_dims", "anima_lora_network_reg_dims"),
            ("network_reg_lrs", "anima_lora_network_reg_lrs"),
            ("loraplus_lr_ratio", "anima_lora_loraplus_lr_ratio"),
            ("loraplus_unet_lr_ratio", "anima_lora_loraplus_unet_lr_ratio"),
            ("loraplus_text_encoder_lr_ratio", "anima_lora_loraplus_text_encoder_lr_ratio"),
        ):
            value, args = _extract_arg(args, arg_key)
            if value is not None:
                config[field] = value

        for arg_key, field in (
            ("include_patterns", "anima_lora_include_patterns"),
            ("exclude_patterns", "anima_lora_exclude_patterns"),
        ):
            value, args = _extract_arg(args, arg_key)
            if value is not None:
                config[field] = "\n".join(_parse_repr_list(value))

        value, args = _extract_arg(args, "verbose")
        if value is not None:
            config["anima_lora_network_verbose"] = _as_bool(value)

    if page_train_type in {"flux-lora", "chroma-lora"}:
        train_t5_raw, args = _extract_exact_arg(args, "train_t5xxl")
        train_t5 = train_t5_raw == "True"
        unet_only = _as_bool(config.pop("network_train_unet_only", False))
        if page_train_type == "chroma-lora":
            config["flux_lora_target"] = "dit_t5xxl" if train_t5 else "dit"
        else:
            config["flux_lora_target"] = "dit" if unet_only else "dit_clip_l_t5xxl" if train_t5 else "dit_clip_l"

    if page_train_type == "anima-lora":
        unet_only = _as_bool(config.pop("network_train_unet_only", False))
        te_only = _as_bool(config.pop("network_train_text_encoder_only", False))
        config["anima_lora_target"] = "dit" if unet_only else "qwen3" if te_only else "dit_qwen3"
        if "text_encoder_lr" in config:
            config["anima_lora_text_encoder_lr"] = str(config.pop("text_encoder_lr"))
        if "learning_rate" in config:
            config["learning_rate"] = str(config["learning_rate"])
        for field in ("ip_noise_gamma", "logit_mean", "logit_std", "mode_scale"):
            if field in config and config[field] not in (None, ""):
                config[field] = str(config[field])

        # Restore semantic controls rather than forcing imported configs into
        # opaque raw booleans/custom args. Re-exporting the GUI state must
        # compile to the same effective sd-scripts configuration.
        config["anima_lora_checkpoint_mode"] = _infer_checkpoint_mode(config)

        accelerate_compile = _as_bool(config.pop("torch_compile", False))
        per_block_compile = _as_bool(config.pop("compile", False))
        if per_block_compile:
            config["anima_lora_compile_mode"] = "per_block"
            config.pop("dynamo_backend", None)
        elif accelerate_compile:
            config["anima_lora_compile_mode"] = "accelerate"
            for key in ("compile_backend", "compile_mode", "compile_dynamic", "compile_fullgraph", "compile_cache_size_limit"):
                config.pop(key, None)
        else:
            config["anima_lora_compile_mode"] = "off"
            config.pop("dynamo_backend", None)
            for key in ("compile_backend", "compile_mode", "compile_dynamic", "compile_fullgraph", "compile_cache_size_limit"):
                config.pop(key, None)

        optimizer = str(config.get("optimizer_type") or "")
        known_optimizers = {
            "AdamW", "AdamW8bit", "PagedAdamW8bit", "RAdamScheduleFree",
            "Lion", "Lion8bit", "PagedLion8bit", "SGDNesterov", "SGDNesterov8bit",
            "DAdaptation", "DAdaptAdam", "DAdaptAdaGrad", "DAdaptAdanIP",
            "DAdaptLion", "DAdaptSGD", "AdaFactor", "Prodigy",
            "prodigyplus.ProdigyPlusScheduleFree", "pytorch_optimizer.CAME",
        }
        if optimizer and optimizer not in known_optimizers:
            config["anima_lora_custom_optimizer_type"] = optimizer
            config["optimizer_type"] = "Custom"

        scheduler_type = config.pop("lr_scheduler_type", None)
        if scheduler_type:
            config["anima_lora_custom_lr_scheduler_type"] = str(scheduler_type)
            config["lr_scheduler"] = "custom"

    if page_train_type == "anima-finetune":
        # A Component import must not turn the optional low-level trainer
        # default into a GUI alias which the policy compiler discards.
        if "learning_rate" in config and not (parameter_policy_path and config.get("visit_plan_config")):
            config["anima_finetune_learning_rate"] = str(config.pop("learning_rate"))
        for field in (
            "self_attn_lr", "cross_attn_lr", "mlp_lr", "mod_lr", "llm_adapter_lr",
            "qwen3_lr", "ip_noise_gamma", "logit_mean", "logit_std", "mode_scale",
        ):
            if field in config and config[field] not in (None, ""):
                config[field] = str(config[field])
        config["anima_precision_mode"] = _infer_anima_precision_mode(config)
        config["anima_latent_cache_mode"] = _infer_cache_mode(config, "cache_latents", "cache_latents_to_disk")
        config["anima_text_encoder_cache_mode"] = _infer_cache_mode(
            config, "cache_text_encoder_outputs", "cache_text_encoder_outputs_to_disk"
        )
        config["anima_checkpoint_mode"] = _infer_checkpoint_mode(config)

    module = str(config.get("network_module") or "")
    if module == "lycoris.kohya":
        reverse = {
            "algo": "lycoris_algo",
            "conv_dim": "conv_dim",
            "conv_alpha": "conv_alpha",
            "factor": "lokr_factor",
            "dropout": "dropout",
            "train_norm": "train_norm",
        }
        for arg_key, field in reverse.items():
            value, args = _extract_arg(args, arg_key)
            if value is not None:
                config[field] = value
    elif module == "networks.dylora":
        value, args = _extract_arg(args, "unit")
        if value is not None:
            config["dylora_unit"] = value

    block_found = False
    for field in ("down_lr_weight", "mid_lr_weight", "up_lr_weight", "block_lr_zero_threshold"):
        value, args = _extract_arg(args, field)
        if value is not None:
            config[field] = value
            block_found = True
    if block_found:
        config["enable_block_weights"] = True

    if args:
        config["network_args_custom"] = args
    else:
        config.pop("network_args", None)

    weights = config.get("base_weights")
    if isinstance(weights, list) and weights:
        config["enable_base_weight"] = True
        config["base_weights"] = "\n".join(str(item) for item in weights)
        multipliers = config.get("base_weights_multiplier")
        if isinstance(multipliers, list):
            config["base_weights_multiplier"] = "\n".join(str(item) for item in multipliers)

    opt_args = _items(config.pop("optimizer_args", None))
    optimizer = str(config.get("optimizer_type") or "").lower()
    if optimizer in PRODIGY_TYPES:
        value, opt_args = _extract_arg(opt_args, "d0")
        if value is not None:
            config["prodigy_d0"] = value
        value, opt_args = _extract_arg(opt_args, "d_coef")
        if value is not None:
            config["prodigy_d_coef"] = value
    if opt_args:
        config["optimizer_args_custom"] = opt_args

    if backend == "sdxl-finetune":
        # Both dataset branches share string inputs for scientific notation.
        for key in ("learning_rate", "learning_rate_te1", "learning_rate_te2"):
            if type(config.get(key)) in (int, float):
                config[key] = str(config[key])
    if "visit_plan_config" in config:
        config["dataset_source"] = "visit_plan"
        if page_train_type == "anima-finetune":
            config.setdefault("anima_model_variant", "2.9b")
        elif backend == "sdxl-finetune":
            # The page defaults to 225, whereas a CLI config without this
            # option uses a single 75-token content block.
            config.setdefault("max_token_length", 75)
    elif page_train_type in {"anima-finetune", "sdxl-full"}:
        config["dataset_source"] = "standard"
    else:
        config["dataset_source"] = "config" if config.get("dataset_config") else "folder"

    # Split-prompt pages can faithfully round-trip an exported generated sidecar
    # by treating the already-materialized file as their prompt_file. Basic's
    # historical inline sample_prompts control is kept as-is.
    if page_train_type != "lora-basic" and config.get("sample_prompts"):
        config["prompt_file"] = config.pop("sample_prompts")

    config.update(multi_caption_gui)
    config.update(parameter_policy_gui)
    return config
