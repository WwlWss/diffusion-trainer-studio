"""Anima's six inherited blocks, with a single native Qwen3.5 token grid."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import nn

SLOTS = 512
PROJECTIONS = frozenset({"query_proj.weight", "source_proj.weight"})
FLOATS = (torch.float32, torch.bfloat16, torch.float16)


def check_sequence(x, mask, width):
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or x.dtype not in FLOATS or x.size(-1) != width:
        raise ValueError(f"expected floating features [batch, length, {width}]")
    if not 0 < x.size(1) <= SLOTS or x.size(0) < 1:
        raise ValueError("invalid batch size or sequence length")
    if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.device != x.device or mask.shape != x.shape[:2]):
        raise ValueError("expected same-device boolean mask matching the sequence")
    if not mask[:, 0].all() or ((~mask[:, :-1]) & mask[:, 1:]).any():
        raise ValueError("empty or non-right-padded sequence")
    if not torch.isfinite(x).all():
        raise ValueError("non-finite features")


def pad_condition(y, mask):
    check_sequence(y, mask, 1024)
    # Zero slots still participate in the DiT softmax denominator.
    return F.pad(y.masked_fill(~mask[..., None], 0), (0, 0, 0, SLOTS - y.size(1)))


def _project(layer, features):
    if features.device != layer.weight.device:
        raise ValueError("features and adapter must be on the same device")
    # Offline features may be BF16 while the trainable master weights are FP32.
    fixed = features.detach().to(dtype=layer.weight.dtype)
    return layer(fixed.clone() if fixed.is_inference() else fixed)


class NativeAdapter(nn.Module):
    """No vocabulary, tokenizer or teacher state. The only native inputs are E, H and one mask."""

    def __init__(self, am):
        super().__init__()
        self.query_proj = nn.Linear(2560, 1024, bias=False)
        self.source_proj = nn.Linear(2560, 1024, bias=False)
        self.rotary_emb = am.AdapterRotaryEmbedding(64)
        self.blocks = nn.ModuleList(am.LLMAdapterTransformerBlock(1024, 1024, self_attn=True) for _ in range(6))
        self.out_proj = nn.Linear(1024, 1024)
        self.norm = am.LLMAdapterRMSNorm(1024)
        self._state_shapes = {key: tuple(t.shape) for key, t in self.state_dict().items()}
        self.train_inputs(query=True, source=True)

    def train_inputs(self, *, query: bool, source: bool, core: bool = False):
        if not all(type(flag) is bool for flag in (query, source, core)):
            raise ValueError("query, source and core must be booleans")
        self.requires_grad_(core)
        self.query_proj.requires_grad_(query)
        self.source_proj.requires_grad_(source)
        self.zero_grad(set_to_none=True)

    @torch.no_grad()
    def migrate(self, adapter_state: Mapping, *, allow_cast: bool = False):
        """Validate the whole legacy adapter before changing any parameter."""
        if not isinstance(adapter_state, Mapping) or type(allow_cast) is not bool:
            raise ValueError("expected a legacy adapter mapping and explicit cast policy")
        current = self.state_dict()
        inherited = set(current) - PROJECTIONS
        if len(inherited) != 117 or sum(current[key].numel() for key in inherited) != 101_764_608:
            raise ValueError("unsupported six-layer adapter")
        if set(adapter_state) != inherited | {"embed.weight"}:
            raise ValueError("unexpected, missing or mixed legacy/native adapter keys")
        prepared, casts = {}, {}
        for key, tensor in adapter_state.items():
            table = key == "embed.weight"
            shape = (32128, 1024) if table else current[key].shape
            if not isinstance(tensor, torch.Tensor) or tensor.dtype not in FLOATS or tensor.shape != shape:
                raise ValueError(f"invalid legacy shape or dtype for {key}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite legacy tensor {key}")
            if table:
                continue
            target = current[key]
            if tensor.dtype != target.dtype:
                if not allow_cast:
                    raise ValueError(f"dtype mismatch for {key}")
                casts[key] = {"from": str(tensor.dtype), "to": str(target.dtype)}
                tensor = tensor.to(target.dtype)
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"non-finite cast of {key}")
            prepared[key] = tensor.to(target.device)
        self.load_state_dict({**prepared, **{k: current[k] for k in PROJECTIONS}}, strict=True)
        after = self.state_dict()
        for key, value in prepared.items():
            if not torch.equal(value, after[key]):
                raise ValueError(f"changed inherited tensor {key}")
        self.train_inputs(query=True, source=True)
        return casts

    def _core(self, x, memory, mx, ms):
        check_sequence(x, mx, 1024)
        check_sequence(memory, ms, 1024)
        if x.size(0) != memory.size(0) or x.device != memory.device or x.dtype != memory.dtype:
            raise ValueError("incompatible target and source")
        # The bridge can have different query and source lengths.
        rx = self.rotary_emb(x, torch.arange(x.size(1), device=x.device)[None, :])
        rs = self.rotary_emb(memory, torch.arange(memory.size(1), device=memory.device)[None, :])
        for block in self.blocks:
            x = block(
                x, memory,
                target_attention_mask=mx[:, None, None, :],
                source_attention_mask=ms[:, None, None, :],
                position_embeddings=rx, position_embeddings_context=rs,
            )
        return pad_condition(self.norm(self.out_proj(x)), mx)

    def forward(self, e, h, mask):
        check_sequence(e, mask, 2560)
        check_sequence(h, mask, 2560)
        if e.dtype != h.dtype:
            raise ValueError("native input dtypes differ")
        mask = mask.clone() if mask.is_inference() else mask
        return self._core(_project(self.query_proj, e), _project(self.source_proj, h), mask, mask)


def source_only_probe(student, teacher_x, mt, h, ms):
    """Isolated calibration bridge. Never called from NativeAdapter.forward."""
    check_sequence(teacher_x, mt, 1024)
    check_sequence(h, ms, 2560)
    memory = _project(student.source_proj, h)
    fixed = teacher_x.detach().to(memory.dtype)
    return student._core(fixed.clone() if fixed.is_inference() else fixed, memory,
                         mt.clone() if mt.is_inference() else mt, ms.clone() if ms.is_inference() else ms)
