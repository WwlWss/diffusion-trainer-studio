"""Dataset source contract shared by every training backend."""

from __future__ import annotations

import os
from collections.abc import Callable


DATASET_CONFIG_TRAIN_TYPES = {
    "sd-lora",
    "sdxl-lora",
    "sd-dreambooth",
    "sdxl-finetune",
    "flux-lora",
    "chroma-lora",
    "flux-finetune",
    "anima-lora",
    "anima-finetune",
    "sd3-lora",
}

OPTIONAL_DATASET_PATH_KEYS = (
    "dataset_config",
    "in_json",
    "conditioning_data_dir",
)


def normalize_optional_dataset_paths(config: dict) -> None:
    for key in OPTIONAL_DATASET_PATH_KEYS:
        if not config.get(key):
            config.pop(key, None)


def validate_visit_plan_path(config: dict) -> None:
    """Validate the reference without touching an unmounted filesystem."""
    path = config.get("visit_plan_config")
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise ValueError("Visit Plan 需要填写 visit_plan_config 本地清单文件路径。")


def normalize_visit_plan_options(config: dict, train_type: str, overrides: dict | None) -> None:
    """Keep numeric controls and sparse trainer configs stable across GUI reloads."""
    if config.get("visit_latent_cache_dir") in (None, ""):
        config.pop("visit_latent_cache_dir", None)
    if "visit_plan_config" not in config:
        return
    if train_type == "sdxl-finetune":
        # The form defaults both toggles to true. CLI store_true flags default
        # to false, so reloading an uncached or memory-only plan must say so.
        config.setdefault("cache_latents_to_disk", False)
        config.setdefault("cache_latents", config["cache_latents_to_disk"])
    for source in (config, overrides or {}):
        for key in ("train_batch_size", "gradient_accumulation_steps", "max_train_steps", "max_train_epochs"):
            value = source.get(key)
            if isinstance(value, str) and value.isdecimal():
                source[key] = int(value)


def validate_visit_plan_config(config: dict, train_type: str, overrides: dict | None = None) -> None:
    """Check routing before any backend can discard conflicting fields."""
    active = "visit_plan_config" in config or config.get("dataset_source") == "visit_plan"
    overrides = overrides or {}
    if active and config.get("parameter_policy_config"):
        from mikazuki.anima_ddp_admission import LAUNCHER_FIELDS

        keys = sorted(k for k in config.keys() | overrides.keys() if k.lower() in LAUNCHER_FIELDS)
        if keys:
            raise ValueError("Visit Plan 请通过显卡设置指定 " + ", ".join(keys) + "，请勿在训练配置中覆盖启动拓扑。")
    elif active and "gpu_ids" in overrides:
        raise ValueError("Visit Plan 请通过显卡设置选择 gpu_ids，不能在自定义参数中覆盖启动卡数。")
    if "visit_latent_cache_dir" in overrides:
        raise ValueError("请通过 Visit Plan 的 visit_latent_cache_dir 设置缓存目录，不能在自定义参数中覆盖。")
    if (
        "visit_plan_config" in overrides
        or (active and "dataset_source" in overrides)
        or overrides.get("dataset_source") == "visit_plan"
    ):
        raise ValueError("请通过数据集来源设置 dataset_source / visit_plan_config，不能在自定义参数中切换 Visit Plan。")
    effective = {key: value for key, value in config.items() if key != "__ui_custom_overrides"}
    effective.update(overrides)
    # sd-scripts flattens TOML tables into the argparse namespace, where
    # they could shadow an already validated source or cache setting.
    for key, value in effective.items():
        if isinstance(value, dict) and (
            active or "visit_plan_config" in value or "visit_latent_cache_dir" in value
            or value.get("dataset_source") == "visit_plan"
        ):
            raise ValueError(f"Visit Plan 仅支持顶层参数。请将 [{key}] 中的参数移到 TOML 顶层。")
    if not active and "visit_latent_cache_dir" not in effective:
        return
    from mikazuki.visit_plan import validate_config

    if active:
        validate_visit_plan_path(effective)
    validate_config(effective, train_type)


def validate_dataset_source(
    config: dict,
    effective_train_type: str,
    *,
    is_file: Callable[[str], bool],
    is_dir: Callable[[str], bool],
    inspect_data_dir: Callable[[str], tuple[bool, str]],
) -> None:
    """Validate the selected dataset source without modifying user files."""
    normalize_optional_dataset_paths(config)

    if "visit_plan_config" in config or config.get("dataset_source") == "visit_plan":
        validate_visit_plan_config(config, effective_train_type)
        if not is_file(os.path.expanduser(config["visit_plan_config"])):
            raise ValueError(f"visit_plan_config 清单文件不存在: {config['visit_plan_config']}")
        return

    dataset_class = config.get("dataset_class")
    if dataset_class:
        # Arbitrary dataset classes are loaded directly by sd-scripts and own
        # their source/path validation. Requiring train_data_dir here would
        # make the GUI field impossible to launch through the unified /run API.
        for key in ("dataset_config", "train_data_dir", "reg_data_dir", "in_json"):
            config.pop(key, None)
        return

    dataset_config = config.get("dataset_config")
    if dataset_config:
        if effective_train_type not in DATASET_CONFIG_TRAIN_TYPES:
            raise ValueError("当前训练后端不支持 dataset_config。")
        if not is_file(str(dataset_config)):
            raise ValueError(f"dataset_config 文件不存在: {dataset_config}")
        for key in ("train_data_dir", "reg_data_dir", "in_json"):
            config.pop(key, None)
        return

    train_data_dir = config.get("train_data_dir")
    if not train_data_dir:
        raise ValueError("训练数据集路径不能为空；或请选择 dataset_config 数据源。")

    in_json = config.get("in_json")
    if in_json:
        if not is_file(str(in_json)):
            raise ValueError(f"metadata JSON 文件不存在: {in_json}")
        if not is_dir(str(train_data_dir)):
            raise ValueError(f"metadata 训练图片目录不存在: {train_data_dir}")
        return

    valid, message = inspect_data_dir(str(train_data_dir))
    if not valid:
        raise ValueError(message)
