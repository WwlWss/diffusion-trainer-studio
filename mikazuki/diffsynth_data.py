"""Local weights and image/caption inputs for the DiffSynth training scripts."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PureWindowsPath


_SHARD = re.compile(r"(.+)-([0-9]+)-of-([0-9]+)\.safetensors$")
_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# UnifiedDataset materializes every metadata row in memory, including repeats.
_MAX_ROWS = 1_000_000


def _local_path(value: str | Path, label: str) -> Path:
    if not isinstance(value, (Path, str)) or not str(value).strip():
        raise ValueError(f"请填写{label}的本地路径。")
    name = str(value)
    if "\0" in name or "://" in name or name.replace("\\", "/").startswith("//"):
        raise ValueError(f"{label}仅支持本地路径。")
    # Keep the names of symlinks in local Hugging Face snapshots. Their blob
    # targets may have neither a shard number nor a file extension.
    return Path(os.path.abspath(name))


def _weights(path: Path, label: str) -> str | list[str]:
    """Accept one file, a shard directory, or any member of a numbered set."""
    if path.is_dir():
        files = [p for p in path.iterdir() if p.name.endswith(".safetensors")]
    elif path.is_file() and path.suffix == ".safetensors":
        member = _SHARD.fullmatch(path.name)
        if not member:
            return str(path)
        files = [
            p for p in path.parent.iterdir()
            if (part := _SHARD.fullmatch(p.name)) and part[1] == member[1] and part[3] == member[3]
        ]
    else:
        raise ValueError(f"{label}需要本地 .safetensors 文件或分片目录，未找到可用权重 {path}")

    if not files or not all(p.is_file() for p in files):
        raise ValueError(f"{label}目录中缺少 .safetensors 文件，请检查 {path}")
    if len(files) == 1 and not _SHARD.fullmatch(files[0].name):
        return str(files[0])
    shards = [(part[1], int(part[2]), int(part[3]), p) for p in files if (part := _SHARD.fullmatch(p.name))]
    if len(shards) != len(files) or len({s[0] for s in shards}) != 1:
        raise ValueError(f"{label}目录包含多套权重，请指定一个文件或一套分片。")
    shards.sort()
    for expected, (_, number, total, file) in enumerate(shards, start=1):
        if total != len(files) or number != expected:
            raise ValueError(f"{label}的分片不完整或编号重复，请检查 {file}")
    return [str(file) for _, _, _, file in shards]


def resolve_models(config: dict) -> list[str | list[str]]:
    """Build the three --model_paths entries. --tokenizer_path is separate."""
    if not isinstance(config, dict):
        raise ValueError("缺少模型配置。")
    try:
        dit = _weights(_local_path(config.get("pretrained_model_name_or_path"), "DiT"), "DiT")
        encoder = _weights(_local_path(config.get("text_encoder"), "文本编码器"), "文本编码器")
        vae = _local_path(config.get("vae"), "VAE")
        if not vae.is_file() or vae.suffix != ".safetensors" or _SHARD.fullmatch(vae.name):
            raise ValueError(f"VAE 需要单个 .safetensors 文件，请检查 {vae}")
        tokenizer = _local_path(config.get("tokenizer_path"), "分词器")
        if not (tokenizer / "tokenizer.json").is_file():
            raise ValueError(f"分词器目录缺少 tokenizer.json，请检查 {tokenizer}")
        return [dit, encoder, str(vae)]
    except OSError as exc:
        raise ValueError(f"无法读取本地模型文件，{exc}") from exc


def _raise_walk_error(error: OSError) -> None:
    raise error


def collect_samples(train_data_dir: str) -> list[tuple[str, str]]:
    """Read UTF-8 sidecars recursively. Only top-level N_name folders set repeats."""
    samples = []
    try:
        root = _local_path(train_data_dir, "训练数据集").resolve()
        if not root.is_dir():
            raise ValueError(f"训练数据集目录不存在，请检查 {root}")
        for folder, dirs, files in os.walk(root, onerror=_raise_walk_error):
            current = Path(folder)
            dirs.sort()
            for name in dirs:
                subdir = current / name
                if subdir.is_symlink() or subdir.resolve() != subdir:
                    raise ValueError(f"训练数据集不支持链接子目录，请检查 {subdir}")
            parts = current.relative_to(root).parts
            match = re.fullmatch(r"([0-9]+)_.+", parts[0]) if parts else None
            repeats = int(match[1]) if match else 1
            for name in sorted(files):
                image = current / name
                if image.suffix.lower() not in _IMAGES:
                    continue
                if repeats < 1 or repeats + len(samples) > _MAX_ROWS:
                    raise ValueError(f"请检查 {folder} 的重复次数，需为正数且展开后总样本数不超过 {_MAX_ROWS}。")
                caption = image.with_suffix(".txt")
                for path in (image, caption):
                    if not path.resolve().is_relative_to(root) or not path.is_file():
                        raise ValueError(f"训练目录内缺少有效图片或同名 .txt 标注，请检查 {path}")
                try:
                    prompt = caption.read_text(encoding="utf-8-sig").strip()
                except UnicodeDecodeError as exc:
                    raise ValueError(f"请将标注文件保存为 UTF-8 编码，{caption}") from exc
                if not prompt:
                    raise ValueError(f"图片标注不能为空，请检查 {caption}")
                samples.extend([(image.relative_to(root).as_posix(), prompt)] * repeats)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"无法读取训练数据集，{exc}") from exc
    if not samples:
        raise ValueError("训练目录内没有可用的 JPG、JPEG、PNG、WebP 或 BMP 图片。")
    return samples


def write_metadata(path: Path, samples: list[tuple[str, str]]) -> None:
    """Create a new JSONL file. DiffSynth reads JSONL with the system encoding."""
    target = _local_path(path, "训练元数据")
    if target.suffix != ".jsonl" or not isinstance(samples, list) or not samples:
        raise ValueError("请提供非空训练样本和 .jsonl 元数据文件路径。")
    for pair in samples:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
            raise ValueError("训练样本需包含图片路径和标注两个字符串。")
        image, prompt = pair
        rel = PureWindowsPath(image)
        if rel.anchor or ".." in rel.parts or ":" in image or "\0" in image or not rel.name or not prompt.strip():
            raise ValueError("训练样本必须包含本地相对图片路径和非空标注。")
    try:
        with target.open("x", encoding="ascii", newline="\n") as stream:
            for image, prompt in samples:
                stream.write(json.dumps({"image": image, "prompt": prompt}, ensure_ascii=True) + "\n")
    except OSError as exc:
        raise ValueError(f"无法创建训练元数据文件 {target}，{exc}") from exc
