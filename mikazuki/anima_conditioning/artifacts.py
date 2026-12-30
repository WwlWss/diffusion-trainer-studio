"""Strict, local Anima Preview V1 conversion and standalone native adapter I/O."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .adapter import FLOATS, PROJECTIONS, SLOTS, NativeAdapter
from .features import check_output, digest as hash_file, fingerprint, publish, read_json, write_json

_LAYOUT = {
    "schema": "anima_condition_adapter_v1",
    "interface": "q35_native_v1",
    "depth": 40,
    "input_width": 2560,
    "condition_width": 1024,
    "physical_slots": SLOTS,
}
_STAGES = {"initialized", "source_calibrated", "native_aligned", "image_adapted"}
_WEIGHTS = "adapter.safetensors"
_MANIFEST = "manifest.json"
_LEGACY = "llm_adapter."


def _check_id(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("expected a lowercase SHA-256 fingerprint")


def _tensor_record(t):
    view = t.detach().cpu().contiguous()
    if view.dtype not in FLOATS or not torch.isfinite(view).all():
        raise ValueError("non-finite or unsupported weight")
    return {"dtype": str(view.dtype), "shape": list(view.shape),
            "sha256": hashlib.sha256(view.view(torch.uint8).numpy()).hexdigest()}


def base_model(am, *, use_llm_adapter=True):
    """Use the same 40-layer configuration as sd-scripts' Anima loader."""
    return am.Anima(
        max_img_h=512, max_img_w=512, max_frames=128, in_channels=16, out_channels=16,
        patch_spatial=2, patch_temporal=1, model_channels=2048, num_blocks=40,
        concat_padding_mask=True, crossattn_emb_channels=1024, num_heads=16,
        pos_emb_cls="rope3d", pos_emb_learnable=True, use_adaln_lora=True, adaln_lora_dim=256,
        rope_h_extrapolation_ratio=4.0, rope_w_extrapolation_ratio=4.0,
        rope_enable_fps_modulation=False, use_llm_adapter=use_llm_adapter,
    )


def _base_header(am, handle, image_only):
    keys = handle.keys()
    prefix = next((p for p in ("net.", "model.diffusion_model.") if keys and keys[0].startswith(p)), "")
    if not keys or any(not key.startswith(prefix) for key in keys):
        raise ValueError("empty or mixed Anima checkpoint prefixes")
    names = {k[len(prefix):] for k in keys}
    blocks = {int(m[1]) for key in names if (m := re.match(r"blocks\.(\d+)\.", key))}
    if blocks != set(range(40)):
        raise ValueError("expected exactly 40 contiguous image blocks (28/48 are unsupported)")
    for name, value in (handle.metadata() or {}).items():
        if name in {"depth", "num_blocks", "num_layers", "dit_depth", "image_depth"} and value != "40":
            raise ValueError("checkpoint depth metadata conflicts with image blocks")
    has_legacy = any(k.startswith(_LEGACY) for k in names)
    if not image_only and not has_legacy:
        raise ValueError("conversion requires a legacy adapter")
    with torch.device("meta"):
        expected = base_model(am, use_llm_adapter=has_legacy).state_dict()
    if names != expected.keys():
        raise ValueError(f"missing, unexpected or mixed Anima keys: {sorted(names ^ expected.keys())[:3]}")
    for key, t in expected.items():
        info = handle.get_slice(prefix + key)
        if info.get_shape() != list(t.shape) or info.get_dtype() not in ("F32", "BF16", "F16"):
            raise ValueError(f"incorrect Anima shape or dtype: {key}")
    return {"depth": 40, "prefix": prefix, "has_legacy": has_legacy}


def inspect_base(am, path, *, image_only=False):
    """Check the complete image schema without allocating the image backbone."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        info = _base_header(am, handle, image_only)
        return {**info, "sha256": hash_file(path)}


def _legacy(am, path, base_id):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        info = _base_header(am, handle, False)
        actual = hash_file(path)
        if base_id is not None and base_id != actual:
            raise ValueError("wrong Anima base identity")
        prefix = info["prefix"] + _LEGACY
        state = {k[len(prefix):]: handle.get_tensor(k) for k in handle.keys() if k.startswith(prefix)}
        return actual, state


def legacy_state(am, path, *, base_id):
    _check_id(base_id)
    return _legacy(am, path, base_id)[1]


def _directory(path):
    path = Path(path)
    if path.is_file() and path.name in {_MANIFEST, _WEIGHTS}:
        return path.parent
    if not path.is_dir():
        raise ValueError("expected an adapter directory, manifest.json or adapter.safetensors")
    return path


def _metadata(header):
    return {"manifest_sha256": fingerprint(header)}


def read_manifest(path):
    directory = _directory(path)
    data = read_json(directory / _MANIFEST)
    fields = {"stage", "base_id", "encoder_id", "tensors", "provenance", "sha256"}
    if (not isinstance(data, dict) or data.keys() != _LAYOUT.keys() | fields
            or any(data[k] != v for k, v in _LAYOUT.items())
            or not isinstance(data["stage"], str) or data["stage"] not in _STAGES
            or not isinstance(data["provenance"], dict) or not isinstance(data["tensors"], dict)):
        raise ValueError("invalid native adapter manifest")
    for name in ("sha256", "base_id", "encoder_id"):
        _check_id(data[name])
    with safe_open(str(directory / _WEIGHTS), framework="pt", device="cpu") as handle:
        if handle.metadata() != _metadata({k: v for k, v in data.items() if k != "sha256"}):
            raise ValueError("adapter manifest does not match safetensors metadata")
    return data


def _validate_file(directory, data, shapes):
    path = directory / _WEIGHTS
    if hash_file(path) != data["sha256"]:
        raise ValueError("adapter file hash mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != shapes.keys() or data["tensors"].keys() != shapes.keys():
            raise ValueError("invalid native adapter keys")
        state = {}
        for name, shape in shapes.items():
            if handle.get_slice(name).get_shape() != list(shape):
                raise ValueError(f"invalid adapter tensor shape: {name}")
            t = handle.get_tensor(name)
            if data["tensors"][name] != _tensor_record(t):
                raise ValueError(f"adapter tensor mismatch: {name}")
            state[name] = t
    if len({t.dtype for t in state.values()}) != 1:
        raise ValueError("mixed native adapter dtypes")
    return state


def save_adapter(model, out, *, base_id, encoder_id, stage, provenance=None):
    """Publish adapter-only weights after re-reading and verifying the temporary files."""
    out = check_output(out)
    _check_id(base_id)
    _check_id(encoder_id)
    if stage not in _STAGES or not isinstance(model, NativeAdapter):
        raise ValueError("invalid stage or adapter type")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("invalid adapter provenance")
    state = model.state_dict()
    if {k: tuple(v.shape) for k, v in state.items()} != model._state_shapes:
        raise ValueError("missing, extra or changed adapter tensors")
    state = {k: v.detach().cpu().contiguous() for k, v in state.items()}
    header = dict(_LAYOUT, stage=stage, base_id=base_id, encoder_id=encoder_id,
                  provenance=provenance or {}, tensors={k: _tensor_record(v) for k, v in state.items()})
    with publish(out) as staged:
        save_file(state, str(staged / _WEIGHTS), metadata=_metadata(header))
        data = dict(header, sha256=hash_file(staged / _WEIGHTS))
        write_json(staged / _MANIFEST, data)
        _validate_file(staged, read_manifest(staged), model._state_shapes)
    return data


def load_adapter(am, path, *, base_id, encoder_id, allow_unaligned=False, device="cpu", dtype=None):
    _check_id(base_id)
    _check_id(encoder_id)
    if type(allow_unaligned) is not bool or (dtype is not None and dtype not in FLOATS):
        raise ValueError("invalid adapter load options")
    data = read_manifest(path)
    if data["base_id"] != base_id or data["encoder_id"] != encoder_id:
        raise ValueError("wrong base or native encoder identity")
    if not allow_unaligned and data["stage"] in {"initialized", "source_calibrated"}:
        raise ValueError("unaligned adapter requires explicit approval")
    with torch.random.fork_rng(devices=[]):
        model = NativeAdapter(am)
    state = _validate_file(_directory(path), data, model._state_shapes)
    stored_dtype = next(iter(state.values())).dtype
    model.to(dtype=stored_dtype)
    model.load_state_dict(state, strict=True)
    if dtype is not None and dtype != stored_dtype:
        model.to(dtype=dtype)
        if not all(torch.isfinite(t).all() for t in model.parameters()):
            raise ValueError("non-finite cast of adapter weights")
    return model.to(device=device).requires_grad_(False).eval(), data


def convert(am, path, out, *, encoder_id, seed=20261230, dtype=torch.float32, base_id=None):
    check_output(out)
    _check_id(encoder_id)
    if base_id is not None:
        _check_id(base_id)
    if type(seed) is not int or not 0 <= seed < (1 << 63) or dtype not in FLOATS:
        raise ValueError("invalid adapter seed or dtype")
    actual, state = _legacy(am, path, base_id)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = NativeAdapter(am).to(dtype=dtype)
    casts = model.migrate(state, allow_cast=True)
    provenance = {
        "seed": seed, "casts": casts, "removed": ["embed.weight"], "added": sorted(PROJECTIONS),
        "source_tensors": {k: _tensor_record(v) for k, v in state.items()},
    }
    return save_adapter(model, out, base_id=actual, encoder_id=encoder_id,
                        stage="initialized", provenance=provenance)
