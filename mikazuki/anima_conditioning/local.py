"""Local-only Stage 0 entry points and provenance."""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch

from .features import fingerprint

ROOT = Path(__file__).resolve().parents[2]
SD = ROOT / "sd-scripts"
CORE = {
    "anima_models.py": "83d467b44cc5818c4f2a22e22671c5042004c8d6782fd57fba7476837ffb6a00",
    "attention.py": "4aa915b41bfa157332960acf3340370b5da5f5ac4b01e1689ec4aaec47714cf0",
}


def single_process():
    if (any(int(os.environ.get(k, "1")) != 1 for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "DTS_ANIMA_DDP_WORLD_SIZE"))
            or int(os.environ.get("RANK", "0")) != 0
            or (torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1)):
        raise ValueError("Stage 0 is single-process only")


def lf_digest(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def anima():
    for file, checksum in CORE.items():
        if lf_digest(SD / "library" / file) != checksum:
            raise ValueError(f"expected sd-scripts 45dddfc {file}")
    sys.path.insert(0, str(SD))
    try:
        from library import anima_models as am
    finally:
        sys.path.pop(0)
    for module in (am, am.attention):
        if Path(module.__file__).resolve().parent != SD / "library":
            raise ValueError("conflicting sd-scripts import")
    return am


def environment(device):
    def git(path, rev):
        try:
            return subprocess.check_output(["git", "-C", str(path), "rev-parse", rev],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    paths = list(Path(__file__).parent.glob("*.py")) + [ROOT / "tools" / "anima_condition_distill.py"]
    cuda = torch.device(device).type == "cuda"
    return dict(tree=git(ROOT, "HEAD^{tree}"), submodule=git(SD, "HEAD"),
                implementation=fingerprint({p.name: lf_digest(p) for p in paths}), core=CORE,
                python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                threads=torch.get_num_threads(), torch=str(torch.__version__), precision=torch.get_float32_matmul_precision(),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if cuda else None,
                cudnn=torch.backends.cudnn.version() if cuda else None, device=str(device),
                deterministic=torch.are_deterministic_algorithms_enabled())


def check_device(spec):
    device = torch.device(spec)
    if (device.type not in {"cuda", "cpu"}
            or device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count()):
        raise ValueError("expected an available CPU or CUDA device")
    return device


def check_native(identity):
    from .qwen_loader import BATCH_POLICY, ENCODERS, DTYPES, LAYERS, NORMS
    import re
    if (identity.get("encoder_id") not in ENCODERS or not identity.get("revision")
            or identity.get("layer_one_based") not in LAYERS or identity.get("dtype") not in DTYPES
            or identity.get("normalization") not in NORMS or identity.get("token_policy") != "raw-eos-v1"
            or identity.get("max_length") != 512 or identity.get("extractor_version") != "q35_native_v1"
            or identity.get("padding_side") != "right" or identity.get("chat_template") is not False
            or identity.get("use_cache") is not False or identity.get("add_special_tokens") is not False
            or identity.get("eos_token_id") not in identity.get("reserved_ids", [])
            or any(not re.fullmatch("[0-9a-f]{64}", identity.get(k, ""))
                   for k in ("tokenizer_sha256", "config_sha256", "weights_sha256", "extractor_sha256"))):
        raise ValueError("unsupported frozen native feature contract")
    if identity.get("batch_policy") != BATCH_POLICY:
        raise ValueError("unverified Qwen batch policy: re-extract native features and rebuild dependent artifacts")
