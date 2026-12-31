"""Stage 0 image-side contract. No tokenizer, train loop or 4B dependency."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from .adapter import FLOATS, SLOTS, NativeAdapter, pad_condition
from .contract import NATIVE


@dataclass(frozen=True)
class NativeFeatures:
    e: torch.Tensor
    h: torch.Tensor
    mask: torch.Tensor
    version: str = NATIVE


def staged_trainer(*, cache_root):
    """Import the generated entry in a fresh process, rejecting stale sd-scripts imports."""
    from mikazuki.anima_runtime import materialize_anima_runtime_tree

    source = Path(__file__).resolve().parents[2] / "sd-scripts"
    tree = materialize_anima_runtime_tree((NATIVE,), source_dir=source, cache_root=cache_root)
    for name, module in tuple(sys.modules.items()):
        if name in {"anima_train", "library"} or name.startswith("library."):
            path = getattr(module, "__file__", None)
            if not path or not Path(path).resolve().is_relative_to(tree):
                raise RuntimeError("conflicting sd-scripts imports, run Stage 0 in a fresh process")
    sys.path.insert(0, str(tree))
    try:
        return importlib.import_module("anima_train")
    finally:
        sys.path.remove(str(tree))


def image_model(am, path, *, base_id, device, dtype):
    """Read only image tensors, excluding the entire teacher adapter and vocabulary."""
    from .artifacts import base_model, inspect_base

    if dtype not in FLOATS:
        raise ValueError("Stage 0 requires a floating image dtype")
    info = inspect_base(am, path, image_only=True)
    if info["sha256"] != base_id or info["depth"] != 40:
        raise ValueError("Stage 0 requires the identified 40-block base")
    with torch.device("meta"):
        model = base_model(am, use_llm_adapter=False)
    weights = {}
    with safe_open(str(path), framework="pt", device="cpu") as src:
        for name in model.state_dict():
            value = src.get_tensor(info["prefix"] + name).to(device=device, dtype=dtype)
            if not torch.isfinite(value).all():
                raise ValueError(f"non-finite image weight after conversion: {name}")
            weights[name] = value
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def _require_runtime(model):
    if not getattr(model, "_dts_q35_native_v1", False):
        raise ValueError("load the generated q35_native_v1 runtime first")
    if model.num_blocks != 40 or len(model.blocks) != 40:
        raise ValueError("q35_native_v1 requires exactly 40 image blocks")


def attach_native(model, student):
    """Bind before calling forward, so both projections belong to the model."""
    _require_runtime(model)
    if not isinstance(student, NativeAdapter):
        raise ValueError("expected NativeAdapter")
    model.llm_adapter = student
    model.use_llm_adapter = True
    return model


def route_condition(model, x, condition_type, context, target_ids, target_mask, source_mask):
    """Single dispatch shared by both public forward entry points of the staged model."""
    _require_runtime(model)
    adapter = getattr(model, "llm_adapter", None)
    if condition_type != "legacy" and any(arg is not None for arg in (target_ids, target_mask, source_mask)):
        raise ValueError("legacy ids/masks cannot accompany a native or final condition")
    if condition_type == NATIVE:
        if not isinstance(context, NativeFeatures) or context.version != condition_type:
            raise ValueError("expected versioned NativeFeatures")
        if not model.use_llm_adapter or not isinstance(adapter, NativeAdapter):
            raise ValueError("attach a native adapter before forwarding")
        result = adapter(context.e, context.h, context.mask)
    elif condition_type == "precomputed_final":
        if adapter is not None and any(p.requires_grad for p in adapter.parameters()):
            raise ValueError("precomputed_final requires a frozen condition path")
        if not isinstance(context, torch.Tensor) or context.requires_grad:
            raise ValueError("precomputed_final requires a detached tensor")
        result = context
    elif condition_type == "legacy":
        if not model.use_llm_adapter or adapter is None or isinstance(adapter, NativeAdapter):
            raise ValueError("legacy input requires the original adapter")
        if not all(isinstance(v, torch.Tensor) for v in (context, target_ids, target_mask, source_mask)):
            raise ValueError("legacy requires source features, T5 ids and both masks")
        if target_ids.shape != target_mask.shape or target_ids.ndim != 2 or target_ids.size(0) != x.size(0):
            raise ValueError("invalid legacy ids or mask shape")
        # The legacy tokenizer can emit an all-zero source mask for the empty prompt.
        if (context.ndim != 3 or source_mask.ndim != 2 or context.shape != (x.size(0), source_mask.size(-1), 1024)
                or source_mask.shape != context.shape[:2] or not 1 <= context.size(1) <= SLOTS
                or not 1 <= target_ids.size(1) <= SLOTS or context.dtype not in FLOATS
                or not torch.isfinite(context).all() or target_ids.dtype != torch.long
                or target_ids.min() < 0 or target_ids.max() >= 32128
                or any(not ((mask == 0) | (mask == 1)).all() for mask in (target_mask, source_mask))):
            raise ValueError("invalid legacy conditioning")
        result = pad_condition(adapter(context, target_ids, target_attention_mask=target_mask,
                                       source_attention_mask=source_mask), target_mask.bool())
    else:
        raise ValueError("explicit condition_type must be legacy, q35_native_v1 or precomputed_final")
    if (result.shape != (x.size(0), SLOTS, 1024) or result.dtype not in FLOATS
            or result.device != x.device or not torch.isfinite(result).all()):
        raise ValueError("expected finite [B,512,1024] condition on the image device")
    # Never trim the zero tail or mask it out of the image attention denominator.
    return result
