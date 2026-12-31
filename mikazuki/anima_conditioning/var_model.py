"""Image training with one unpadded native sequence per prompt.

L is the number of real tokens (including EOS). Each image sees S=max(512,L)
text keys. M=max(S) is only a packing width. All grouping is local to one
forward, including when the image blocks are recomputed by checkpointing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from .adapter import FLOATS, SLOTS, NativeAdapter, _project

NATIVE_VAR = "q35_native_var_v1"
MASK_POLICY = "anima_grouped_cross_v1"
MAX_TOKENS = 2048


def _lengths(e, h, mask, cap):
    if type(cap) is not int or not SLOTS <= cap <= MAX_TOKENS:
        raise ValueError("expected integer cap between 512 and 2048 including EOS")
    if (not isinstance(e, torch.Tensor) or e.ndim != 3 or e.shape[-1] != 2560
            or not 0 < e.shape[1] <= cap or not e.shape[0] or e.dtype not in FLOATS
            or not isinstance(h, torch.Tensor) or e.shape != h.shape
            or e.dtype != h.dtype or e.device != h.device):
        raise ValueError("expected matching floating E/H [batch, length, 2560]")
    if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.device != e.device or mask.shape != e.shape[:2]):
        raise ValueError("expected a same-device boolean mask for E and H")
    if not mask[:, 0].all() or ((~mask[:, :-1]) & mask[:, 1:]).any():
        raise ValueError("empty or non-right-padded E/H mask")
    if not torch.isfinite(e).all() or not torch.isfinite(h).all():
        raise ValueError("non-finite E/H")
    return tuple(mask.sum(dim=1).tolist())


@dataclass(frozen=True)
class VarFeatures:
    e: torch.Tensor
    h: torch.Tensor
    mask: torch.Tensor
    version: str = NATIVE_VAR
    cap: int = field(default=MAX_TOKENS, kw_only=True)

    @classmethod
    def from_rows(cls, rows, *, cap=MAX_TOKENS):
        """Pack verified (E, H) pairs, including either side of CFG, in caller order."""
        rows = list(rows)
        if not rows:
            raise ValueError("expected at least one prompt")
        first = rows[0][0]
        for e, h in rows:
            if (not isinstance(e, torch.Tensor) or e.ndim != 2 or e.size(1) != 2560
                    or type(cap) is not int or not SLOTS <= cap <= MAX_TOKENS or not 0 < len(e) <= cap
                    or not isinstance(h, torch.Tensor) or h.shape != e.shape or e.dtype not in FLOATS
                    or e.dtype != h.dtype or e.device != h.device
                    or e.dtype != first.dtype or e.device != first.device):
                raise ValueError("expected matching effective-length E/H rows")
        e, h = (nn.utils.rnn.pad_sequence(xs, batch_first=True) for xs in zip(*rows))
        lengths = torch.tensor([len(x) for x, _ in rows], device=e.device)
        mask = torch.arange(e.size(1), device=e.device)[None, :] < lengths[:, None]
        return cls(e, h, mask, cap=cap)


@dataclass(frozen=True)
class VarCondition:
    """Transient Adapter output. Training never accepts a saved final C."""

    values: torch.Tensor
    lengths: tuple[int, ...]

    @property
    def slots(self):
        return tuple(max(SLOTS, length) for length in self.lengths)

    def metadata(self):
        return dict(interface=NATIVE_VAR, mask_policy=MASK_POLICY, lengths=list(self.lengths),
                    slots=list(self.slots), physical_width=self.values.size(1))

    def validate(self, expected):
        c = self.values
        if (not isinstance(self.lengths, tuple) or not self.lengths
                or any(type(n) is not int or not 1 <= n <= MAX_TOKENS for n in self.lengths)
                or self.lengths != expected):
            raise ValueError("condition lengths disagree with E/H")
        if (not isinstance(c, torch.Tensor) or c.dtype not in FLOATS
                or c.shape != (len(expected), max(self.slots), 1024) or not torch.isfinite(c).all()):
            raise ValueError("expected finite [batch, physical width, 1024] condition")
        # Unused transport storage beyond S never reaches K/V projection.
        if any(c[i, n:s].count_nonzero() for i, (n, s) in enumerate(zip(expected, self.slots)) if n < s):
            raise ValueError("nonzero logical padding within 512 text slots")


def _partition(widths, device):
    """Group by equal width, preserving intra-group order and an inverse gather."""
    by_width = {}
    for i, width in enumerate(widths):
        by_width.setdefault(width, []).append(i)
    order = torch.tensor([i for group in by_width.values() for i in group], device=device)
    chunks = order.split([len(group) for group in by_width.values()])
    return tuple(zip(by_width, chunks)), order.argsort()


class VariableAdapter(nn.Module):
    """Same 119 parameters as Stage 0, with a distinct output type and no new weights."""

    def __init__(self, am):
        super().__init__()
        native = NativeAdapter(am)
        for name, module in native.named_children():
            self.add_module(name, module)
        self._state_shapes = native._state_shapes

    train_inputs = NativeAdapter.train_inputs
    _core = NativeAdapter._core  # Only the all-short path uses the original fixed-shape core.

    def _unpadded(self, e, h):
        x = _project(self.query_proj, e)
        memory = _project(self.source_proj, h)
        positions = torch.arange(x.size(1), device=x.device)[None, :]
        rotary = self.rotary_emb(x, positions)
        for block in self.blocks:
            # Equal-L groups have no invalid queries or keys on either side.
            x = block(x, memory, position_embeddings=rotary, position_embeddings_context=rotary)
        return self.norm(self.out_proj(x))

    def forward(self, e, h, mask):
        lengths = _lengths(e, h, mask, MAX_TOKENS)
        m = max(lengths)
        if m <= SLOTS:
            # Keep Stage 0's short-batch math, including its final zero slots.
            mask = mask[:, :m]
            e = e[:, :m].masked_fill(~mask[..., None], 0)
            h = h[:, :m].masked_fill(~mask[..., None], 0)
            values = NativeAdapter.forward(self, e, h, mask)
        elif min(lengths) == m:
            values = self._unpadded(e[:, :m], h[:, :m])
        else:
            groups, restore = _partition(lengths, e.device)
            packed = []
            for n, ix in groups:
                c = self._unpadded(e[:, :n].index_select(0, ix), h[:, :n].index_select(0, ix))
                packed.append(F.pad(c, (0, 0, 0, m - n)))
            values = torch.cat(packed).index_select(0, restore)
        return VarCondition(values, lengths)


def _check_model(model):
    if (not getattr(model, "_dts_q35_native_var_v1", False)
            or model.num_blocks != 40 or len(model.blocks) != 40):
        raise ValueError("load the generated 40-block q35_native_var_v1 runtime")
    if model.attn_mode != "torch" or model.split_attn:
        raise ValueError("variable conditioning requires unsplit torch SDPA")
    if model.blocks_to_swap or any(
        b.cpu_offload_checkpointing or b.unsloth_offload_checkpointing for b in model.blocks
    ):
        raise ValueError("variable conditioning supports standard gradient checkpointing only")


def attach_variable(model, adapter):
    _check_model(model)
    if not isinstance(adapter, VariableAdapter) or getattr(model, "llm_adapter", None) is not None:
        raise ValueError("attach one VariableAdapter to an image-only model")
    model.llm_adapter = adapter
    model.use_llm_adapter = True
    return model


@dataclass(frozen=True)
class _TextGroups:
    # Compact contexts and indices computed once and reused in all 40 blocks.
    groups: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    restore: torch.Tensor


def route_condition(model, x, condition_type, context):
    _check_model(model)
    if (condition_type != NATIVE_VAR or not isinstance(context, VarFeatures)
            or context.version != NATIVE_VAR or not model.use_llm_adapter
            or not isinstance(getattr(model, "llm_adapter", None), VariableAdapter)):
        raise ValueError("q35_native_var_v1 requires VarFeatures and an attached VariableAdapter")
    lengths = _lengths(context.e, context.h, context.mask, context.cap)
    if x.size(0) != len(lengths) or x.device != context.e.device:
        raise ValueError("different image/text batch sizes or devices")
    c = model.llm_adapter(context.e, context.h, context.mask)
    if not isinstance(c, VarCondition) or c.values.device != x.device:
        raise ValueError("expected VarCondition on image device")
    c.validate(lengths)
    if min(c.slots) == max(c.slots):
        return c.values
    groups, restore = _partition(c.slots, x.device)
    return _TextGroups(tuple((ix, c.values[:, :s].index_select(0, ix)) for s, ix in groups), restore)


def grouped_cross_attention(layer, x, attn_params, context, *, rope_emb):
    """Partition only the cross-attention call. Never change shared image attention parameters."""
    if isinstance(context, torch.Tensor):
        return layer(x, attn_params, context, rope_emb=rope_emb)
    results = [
        layer(x.index_select(0, ix), attn_params, keys, rope_emb=rope_emb)
        for ix, keys in context.groups
    ]
    return torch.cat(results).index_select(0, context.restore)
