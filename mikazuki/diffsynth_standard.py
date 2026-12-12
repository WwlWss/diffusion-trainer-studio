"""Shared, dependency-free contract for the optional DiffSynth worker and WebUI."""
from __future__ import annotations

import math
import os
import re
from pathlib import Path, PureWindowsPath

from mikazuki.diffsynth_data import collect_samples, resolve_models

TRAIN_TYPES = ("moss-image-lora", "moss-image-finetune", "krea2-lora", "krea2-finetune")
TRAINER = "./scripts/diffsynth_train.py"
_PATHS = ("pretrained_model_name_or_path", "text_encoder", "vae", "tokenizer_path", "train_data_dir", "output_dir")


def worker_python() -> Path:
    # Only the server operator can select an interpreter. Never accept one in TOML.
    default = Path(__file__).resolve().parents[1] / ".venv-diffsynth"
    executable = default / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return Path(os.environ.get("DTS_DIFFSYNTH_PYTHON") or executable).absolute()


def standard_config(raw: dict, train_type: str) -> dict:
    """Compile only supported settings. Recheck the same contract inside the worker."""
    if train_type not in TRAIN_TYPES or raw.get("model_train_type", train_type) != train_type:
        raise ValueError("模型和训练模式必须与当前 MOSS-Image / Krea 2 页面一致。")
    lora = train_type.endswith("-lora")
    defaults = {
        "model_train_type": train_type, "resolution": 512, "max_train_epochs": 1,
        "learning_rate": 1e-4 if lora else 1e-5, "gradient_accumulation_steps": 1,
        "gradient_checkpointing": True, "text_encoder_cpu": train_type == "moss-image-lora",
        "output_dir": "./output", "output_name": train_type,
    }
    bounds = {"resolution": (256, 2048), "max_train_epochs": (1, 10000), "gradient_accumulation_steps": (1, 1024)}
    if lora:
        defaults["network_dim"] = 32
        bounds["network_dim"] = (1, 512)
    unknown = set(raw).difference(_PATHS, defaults)
    if unknown:
        raise ValueError(f"{train_type} 仅支持标准训练，不能使用参数 {', '.join(sorted(unknown))}。")
    config = {**defaults, **raw}
    for key in _PATHS:
        value = config.get(key, "")
        if not isinstance(value, str) or any(c in value for c in ("\0", "\n", "\r", "://")) or value.strip().replace("\\", "/").startswith("//"):
            raise ValueError(f"{key} 必须为本地路径。")
        config[key] = value.strip()
    if not config["output_dir"]:
        raise ValueError("请填写输出目录。")
    name = config["output_name"]
    if (not isinstance(name, str) or not name.strip() or len(name) > 128
            or name != name.strip() or name.endswith(".") or PureWindowsPath(name).is_reserved()
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)):
        raise ValueError("output_name 必须是单个有效的子目录名。")
    for key, (low, high) in bounds.items():
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError(f"{key} 必须为 {low} 到 {high} 的整数。")
    if config["resolution"] % 32:
        raise ValueError("训练边长必须为 32 的倍数。")
    for key in ("gradient_checkpointing", "text_encoder_cpu"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} 必须为布尔值。")
    rate = config["learning_rate"]
    if type(rate) not in (float, int) or not 0 < rate <= 1 or not math.isfinite(rate):
        raise ValueError("learning_rate 必须大于 0 且不超过 1。")
    if train_type.startswith("krea2-") and "turbo" in PureWindowsPath(config["pretrained_model_name_or_path"]).name.lower():
        raise ValueError("Krea 2 训练请选择 RAW 底模，暂不支持 Turbo。")
    return config


def prepare_standard(raw: dict, train_type: str) -> tuple[dict, list]:
    config = dict(raw)
    if config.pop("optimization_mode", "standard") != "standard" or config.pop("caption_mode", "standard") != "standard":
        raise ValueError("MOSS-Image 与 Krea 2 仅支持标准训练和单份 .txt 标注。")
    gpu_ids = config.pop("gpu_ids", None)
    if gpu_ids is None:
        gpu_ids = []
    if not isinstance(gpu_ids, list) or len(gpu_ids) > 1 or any(
        type(i) not in (str, int) or not re.fullmatch("[0-9]+", str(i)) for i in gpu_ids
    ):
        raise ValueError("MOSS-Image 与 Krea 2 仅支持单卡训练，请选择一张 GPU。")
    return standard_config(config, train_type), gpu_ids


def training_inputs(config: dict):
    weights = resolve_models(config)
    dit = weights[0] if isinstance(weights[0], list) else [weights[0]]
    if config["model_train_type"].startswith("krea2-") and any("turbo" in Path(path).name.lower() for path in dit):
        raise ValueError("Krea 2 训练请选择 RAW 底模，暂不支持 Turbo。")
    samples = collect_samples(config["train_data_dir"])
    output = Path(config["output_dir"]).absolute() / config["output_name"]
    if output.exists() or output.is_symlink():
        raise ValueError(f"输出目录已存在，请更换 output_name 以免覆盖训练结果。{output}")
    return weights, samples, output
