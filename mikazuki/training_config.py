"""Single effective-config pipeline shared by preview, export, import and launch."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

# Runtime type resolution (typing.get_type_hints / future API serializers)
# must see the real class, not only a TYPE_CHECKING forward name. This
# low-dependency first-party adapter imports Policy and optimizer metadata,
# but never imports training_config at module initialization.
from mikazuki.parameter_policy_admission import ComponentAdmission
from mikazuki.diffsynth_standard import TRAIN_TYPES as DIFFSYNTH_TYPES, prepare_standard

from mikazuki.anima_var_config import VAR_TYPE, TRAINER as VAR_TRAINER, normalize_var_config, validate_condition_request
from mikazuki.anima_effective_config import prepare_anima_config, validate_post_override_anima_config
from mikazuki.full_trainer_contract import normalize_validate_flux_full, normalize_validate_sdxl_full
from mikazuki.sd3_resume_ui import normalize_sd3_training_duration, validate_sd3_resume_gpu_selection
from mikazuki.training_gui_args import normalize_numeric_fields
from mikazuki.training_data_contract import normalize_visit_plan_options, validate_visit_plan_config
from mikazuki.training_gui_semantics import (
    apply_raw_gui_semantics,
    apply_ui_custom_overrides,
    normalize_adaptive_optimizer_learning_rates,
    normalize_common_dataloader,
    normalize_dataset_source,
    normalize_flux_lora_target,
    normalize_sd3_lora_target,
    normalize_sd_lora_target,
    normalize_sd_token_length,
    validate_legacy_common_conflicts,
)

PAGE_BACKEND_MAP = {
    "lora-basic": "sd-lora", "lora-master": "sd-lora", "sd-lora": "sd-lora",
    "sdxl-lora": "sdxl-lora", "dreambooth": "sd-dreambooth", "sd-dreambooth": "sd-dreambooth",
    "sdxl-full": "sdxl-finetune", "sdxl-finetune": "sdxl-finetune", "flux-lora": "flux-lora",
    "chroma-lora": "chroma-lora", "anima-lora": "anima-lora", "flux-finetune": "flux-finetune",
    "anima-finetune": "anima-finetune", "sd3-lora": "sd3-lora",
    **{name: name for name in DIFFSYNTH_TYPES},
}


@dataclass(frozen=True, slots=True)
class RequestAdmissionIntent:
    """Per-request control-plane intent; never a Trainer argument or proof.

    A later API gate must capture a visible, explicit UI acknowledgement.
    This object carries that single request's intent to the Host classifier;
    it does not authorize Start or persist through Export/Checkpoint.
    """

    experimental_full_bf16_ack: bool = False
    origin: Literal["default", "webui_start"] = "default"

    def __post_init__(self) -> None:
        if type(self.experimental_full_bf16_ack) is not bool:
            raise ValueError(
                "experimental_full_bf16_ack must be an explicit boolean."
            )
        if type(self.origin) is not str or self.origin not in {
            "default", "webui_start"
        }:
            raise ValueError("Unknown Request Admission intent origin.")
        if self.experimental_full_bf16_ack and self.origin != "webui_start":
            raise ValueError(
                "Experimental Full-BF16 acknowledgement requires a "
                "dedicated per-job WebUI Start origin."
            )


@dataclass
class PreparedTrainingConfig:
    train_type: str
    trainer_file: str
    config: dict
    gpu_ids: Optional[list] = None
    warnings: list[str] = field(default_factory=list)
    sidecars: dict[str, str] = field(default_factory=dict)
    runtime_blockers: list[str] = field(default_factory=list)
    # QG-2-A1: host diagnostics and ephemeral intent are separate from the
    # Trainer config/sidecars.  Append defaults to preserve positional ABI.
    admission: ComponentAdmission | None = None
    admission_intent: RequestAdmissionIntent | None = None


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _normalize_legacy_optimizer_learning_rates(config: dict, warnings: list[str]) -> None:
    """Apply legacy adaptive-LR rewrites only when legacy optimizer owns LR."""

    if config.get("parameter_policy_config") not in (None, ""):
        return
    normalize_adaptive_optimizer_learning_rates(config, warnings)


def _strip_network_training_keys(config: dict) -> None:
    for key in list(config.keys()):
        if key.startswith("network_") or key in {
            "scale_weight_norms", "enable_base_weight", "base_weights", "base_weights_multiplier",
            "unet_lr", "text_encoder_lr", "lora_target", "flux_lora_target",
        }:
            config.pop(key, None)


def _resolve_requested_backend(config: dict, page_train_type: str | None) -> str:
    embedded = config.pop("model_train_type", None)
    requested = page_train_type or embedded or "sd-lora"
    return str(PAGE_BACKEND_MAP.get(requested, requested))


def _enforce_page_discriminators(config: dict, requested: str) -> None:
    if requested in {"flux-lora", "flux-finetune"}:
        config["model_type"] = "flux"
        config.pop("anima_training_mode", None)
    elif requested == "chroma-lora":
        config["model_type"] = "chroma"
        config.pop("anima_training_mode", None)
    elif requested in {"anima-lora", "anima-finetune"}:
        config["model_type"] = "anima"
        config["anima_training_mode"] = "lora" if requested == "anima-lora" else "finetune"
    else:
        config.pop("model_type", None)
        config.pop("anima_training_mode", None)


def _normalize_memory_mode(config: dict, effective_train_type: str) -> None:
    semantic = config.pop("memory_mode", None)
    if semantic not in (None, ""):
        mode = str(semantic).lower()
        allowed = {"auto", "highvram"} if effective_train_type == "anima-finetune" else {"auto", "lowram", "highvram"}
        if mode not in allowed:
            if effective_train_type == "anima-finetune" and mode == "lowram":
                raise ValueError("Anima Full 当前 trainer 尚未实现 Low RAM；请选择 Auto 或 High VRAM。")
            raise ValueError(f"memory_mode 只能是 {' / '.join(sorted(allowed))}。")
        config["lowram"] = mode == "lowram"
        config["highvram"] = mode == "highvram"
    if effective_train_type == "anima-finetune" and _as_bool(config.get("lowram")):
        raise ValueError("Anima Full 当前 trainer 尚未实现 lowram=true。")
    if _as_bool(config.get("lowram")) and _as_bool(config.get("highvram")):
        raise ValueError("lowram 与 highvram 不能同时启用。")


def _validate_final_effective_config(config: dict, effective_train_type: str) -> None:
    if _as_bool(config.get("lowram")) and _as_bool(config.get("highvram")):
        raise ValueError("ui_custom_params 产生了非法组合：lowram 与 highvram 不能同时为 true。")
    if effective_train_type == "anima-finetune" and _as_bool(config.get("lowram")):
        raise ValueError("ui_custom_params 不能为 Anima Full 开启尚未实现的 lowram。")
    workers = config.get("max_data_loader_n_workers")
    if workers not in (None, "") and int(workers) == 0 and _as_bool(config.get("persistent_data_loader_workers")):
        config["persistent_data_loader_workers"] = False


def _post_override_normalize(
    config: dict,
    effective_train_type: str,
    warnings: list[str],
) -> None:
    """Re-assert all trainer invariants after ui_custom_params has overwritten values."""
    # ui_custom_params is intentionally last-write-wins, but it must obey the
    # same type contract as ordinary GUI fields. sd-scripts seeds argparse from
    # TOML values directly, so quoted scientific-notation strings must be
    # coerced here rather than relying on argparse type=... conversions.
    normalize_numeric_fields(config)
    normalize_dataset_source(config)
    normalize_common_dataloader(config)
    _normalize_memory_mode(config, effective_train_type)

    if effective_train_type in {"sd-lora", "sdxl-lora"}:
        normalize_sd_token_length(config, warnings)
        normalize_sd_lora_target(
            config,
            defer_component_text_encoder_cache=(
                effective_train_type == "sdxl-lora"
                and config.get("parameter_policy_config") not in (None, "")
            ),
        )
    elif effective_train_type == "sd-dreambooth":
        normalize_sd_token_length(config, warnings)
        if str(config.get("save_model_as") or "").lower() == "pt":
            raise ValueError("SD DreamBooth: 当前 trainer 不支持 save_model_as=pt。")
    elif effective_train_type in {"flux-lora", "chroma-lora"}:
        normalize_flux_lora_target(config, chroma=effective_train_type == "chroma-lora")
    elif effective_train_type == "sd3-lora":
        normalize_sd3_lora_target(config)
        # Run once, after ui_custom_params: raw trainer duration overrides
        # must not bypass the selected UI target or the resume contract.
        normalize_sd3_training_duration(config, warnings)
    elif effective_train_type == "sdxl-finetune":
        _strip_network_training_keys(config)
        normalize_validate_sdxl_full(config)
    elif effective_train_type == "flux-finetune":
        _strip_network_training_keys(config)
        normalize_validate_flux_full(config)
    elif effective_train_type in {"anima-lora", "anima-finetune"}:
        validate_post_override_anima_config(config, effective_train_type)

    _normalize_legacy_optimizer_learning_rates(config, warnings)
    validate_legacy_common_conflicts(config, effective_train_type)
    _validate_final_effective_config(config, effective_train_type)


def prepare_training_config(
    raw_config: dict, *, page_train_type: str | None, resolve_backend,
    launch: bool = False, toml_path: str | None = None,
) -> PreparedTrainingConfig:
    """Compile raw GUI state into the one effective config used everywhere."""
    embedded = raw_config.get("model_train_type")
    requested = page_train_type or embedded
    validate_condition_request(raw_config, requested, raw_config.get("__ui_custom_overrides") or {})
    if requested in DIFFSYNTH_TYPES:
        config, gpu_ids = prepare_standard(raw_config, requested)
        backend, trainer = resolve_backend(config, requested)
        return PreparedTrainingConfig(backend, trainer, config, gpu_ids, [
            "实验性标准训练，仅优化 DiT，冻结文本编码器和 VAE。需单卡 BF16 和独立的 DiffSynth 环境。",
        ])
    if embedded in DIFFSYNTH_TYPES:
        raise ValueError("不能将 MOSS-Image 或 Krea 2 配置用于其他页面。")
    config = apply_raw_gui_semantics(raw_config, page_train_type=page_train_type)
    warnings: list[str] = []
    gpu_ids = config.pop("gpu_ids", None)
    requested = _resolve_requested_backend(config, page_train_type)
    selected_plan = config.get("dataset_source") == "visit_plan"
    if selected_plan or "visit_plan_config" in config:
        normalize_dataset_source(config)
    overrides = config.get("__ui_custom_overrides")
    validate_condition_request(config, requested, overrides or {})
    if (requested == "anima-finetune" and config.get("parameter_policy_config")
            and isinstance(gpu_ids, (list, tuple)) and len(gpu_ids) > 1):
        # Legacy Anima page normalization removes these stale Flux/LoRA
        # controls. A DDP request must explicitly resolve them instead.
        discarded = [key for key in ("compile", "fp8_base", "fp8_base_unet")
                     if (overrides or {}).get(key, config.get(key))]
        if discarded:
            raise ValueError("Anima Component DDP 请关闭 " + ", ".join(discarded))
    normalize_visit_plan_options(config, requested, overrides)
    validate_visit_plan_config(config, requested, overrides)
    if "visit_plan_config" in config:
        if requested == "anima-finetune":
            config.setdefault("anima_model_variant", "2.9b")
        elif selected_plan and (page_train_type or embedded) == "sdxl-full":
            config.setdefault("max_token_length", 225)
        if "max_train_steps" not in config:
            config.setdefault("max_train_epochs", 1)
    _enforce_page_discriminators(config, requested)
    effective_train_type, trainer_file = resolve_backend(config, requested)

    _normalize_memory_mode(config, effective_train_type)
    normalize_dataset_source(config)
    normalize_common_dataloader(config)

    if effective_train_type in {"sd-lora", "sdxl-lora"}:
        normalize_sd_token_length(config, warnings)
        normalize_sd_lora_target(
            config,
            defer_component_text_encoder_cache=(
                effective_train_type == "sdxl-lora"
                and config.get("parameter_policy_config") not in (None, "")
            ),
        )
        _normalize_legacy_optimizer_learning_rates(config, warnings)
    elif effective_train_type == "sd-dreambooth":
        normalize_sd_token_length(config, warnings)
        _normalize_legacy_optimizer_learning_rates(config, warnings)
        if str(config.get("save_model_as") or "").lower() == "pt":
            raise ValueError("SD DreamBooth: 当前 trainer 不支持 save_model_as=pt。")
    elif effective_train_type in {"flux-lora", "chroma-lora"}:
        normalize_flux_lora_target(config, chroma=effective_train_type == "chroma-lora")
        _normalize_legacy_optimizer_learning_rates(config, warnings)
    elif effective_train_type == "sd3-lora":
        normalize_sd3_lora_target(config)
        _normalize_legacy_optimizer_learning_rates(config, warnings)
    elif effective_train_type == "sdxl-finetune":
        if config.get("max_train_steps") not in (None, "", 0, "0") and config.get("max_train_epochs") not in (None, "", 0, "0"):
            warnings.append("SDXL: 同时设置 step 与 epoch；按页面语义采用 max_train_steps。")
        _strip_network_training_keys(config)
        _normalize_legacy_optimizer_learning_rates(config, warnings)
        normalize_validate_sdxl_full(config)
    elif effective_train_type == "flux-finetune":
        if config.get("max_train_steps") not in (None, "", 0, "0") and config.get("max_train_epochs") not in (None, "", 0, "0"):
            warnings.append("Flux: 同时设置 step 与 epoch；按页面语义采用 max_train_steps。")
        _strip_network_training_keys(config)
        _normalize_legacy_optimizer_learning_rates(config, warnings)
        normalize_validate_flux_full(config)
    elif effective_train_type in {"anima-lora", "anima-finetune"}:
        prepare_anima_config(config, effective_train_type, trainer_file, launch=launch, toml_path=toml_path)
        _normalize_legacy_optimizer_learning_rates(config, warnings)
        config.pop("model_type", None)

    # Historical ui_custom_params behavior is intentionally last-write-wins for
    # trainer values, but it may not bypass page routing or trainer invariants.
    apply_ui_custom_overrides(config)
    _post_override_normalize(config, effective_train_type, warnings)
    if "visit_plan_config" in config:
        validate_visit_plan_config(config, effective_train_type)
        if effective_train_type == "sdxl-finetune" and config.get("max_token_length") == 75:
            # stable represents the one-block (75 content tokens) path by omission.
            config.pop("max_token_length")
    if effective_train_type == "sd3-lora":
        validate_sd3_resume_gpu_selection(config, gpu_ids)

    config.pop("model_train_type", None)
    config.pop("anima_training_mode", None)
    config.pop("dataset_source", None)
    if config.get("condition_type") == VAR_TYPE:
        config = normalize_var_config(config, train_type=effective_train_type)
        trainer_file = VAR_TRAINER
        warnings.append("实验性 Qwen3.5 可变长度模式。仅使用单条无填充冻结特征，短文本保留 512 槽位，超限拒绝训练。"
                        "请将 output_dir 设在 Git 仓库外。学习率仅以 Component 策略为准。")
    if effective_train_type in {"flux-lora", "flux-finetune"}:
        config["model_type"] = "flux"
    elif effective_train_type == "chroma-lora":
        config["model_type"] = "chroma"
    else:
        config.pop("model_type", None)
    # Two normalization passes may discover the same informational warning.
    warnings[:] = list(dict.fromkeys(warnings))
    return PreparedTrainingConfig(effective_train_type, trainer_file, config, gpu_ids, warnings)


def prepare_non_anima_config(raw_config: dict, *, page_train_type: str | None, resolve_backend) -> PreparedTrainingConfig:
    return prepare_training_config(raw_config, page_train_type=page_train_type, resolve_backend=resolve_backend, launch=False)
