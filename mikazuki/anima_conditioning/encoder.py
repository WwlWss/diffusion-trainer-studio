"""Single-tokenizer, frozen native Anima conditioning features for stage 0."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .qwen_loader import MAX_LENGTH, local_tower


@dataclass(frozen=True)
class Tokens:
    ids: list[int]
    offsets: list[tuple[int, int]]
    truncated: bool


def raw_tokens(tokenizer, key, text, *, eos, reserved, vocab_size):
    """Keep the caller's final caption verbatim and always reserve the EOS row."""
    if not isinstance(text, str):
        raise ValueError(f"expected final caption string for {key}")
    encoded = tokenizer.encode(text, add_special_tokens=False)
    ids, spans = encoded.ids, encoded.offsets
    if len(ids) != len(spans) or (not text and ids):
        raise ValueError(f"invalid tokenizer output for {key}")
    # Check the *entire* body before truncation, including discarded suffixes.
    if any(type(i) is not int or not 0 <= i < vocab_size or i in reserved for i in ids):
        raise ValueError(f"invalid or reserved token in caption {key}")
    offsets, covered = [], 0
    ordered = all(spans[i - 1][0] <= spans[i][0] for i in range(1, len(spans)))
    for i, token in enumerate(ids[:MAX_LENGTH - 1]):
        start, end = spans[i]
        exact = (
            ordered and covered <= start < end <= len(text)
            and (i + 1 == len(ids) or end <= spans[i + 1][0])
            and tokenizer.decode([token], skip_special_tokens=False) == text[start:end]
        )
        offsets.append((start, end) if exact else (-1, -1))
        covered = max(covered, end)
    return Tokens(ids[:MAX_LENGTH - 1] + [eos], offsets + [(-1, -1)], len(ids) >= MAX_LENGTH)


def validate_tokens(ids, mask, *, vocab_size, eos, reserved):
    if (ids.ndim != 2 or ids.shape != mask.shape or not ids.size(0)
            or not 1 <= ids.size(1) <= MAX_LENGTH or ids.dtype != torch.long
            or mask.dtype != torch.bool or mask.device != ids.device):
        raise ValueError("invalid native token batch")
    lengths = mask.long().sum(dim=1, keepdim=True)
    positions = torch.arange(ids.size(1), device=ids.device)
    if (lengths < 1).any() or not torch.equal(positions < lengths, mask):
        raise ValueError("expected contiguous right padding with at least one valid row")
    if (ids < 0).any() or (ids >= vocab_size).any() or (ids.gather(1, lengths - 1) != eos).any():
        raise ValueError("invalid token IDs or missing final EOS")
    if any(i in reserved for i in ids[positions < lengths - 1].tolist()):
        raise ValueError("reserved token before final EOS")


class NativeEncoder:
    """Extract valid rows only. Use from_local for a verified production tower."""

    @classmethod
    def from_local(cls, model, *, revision, encoder_id="Qwen/Qwen3.5-4B-Base", device="cuda",
                   embedding_device="cpu", dtype="bf16", layer=32, normalization="post_final_norm",
                   expected_identity=None):
        return cls(*local_tower(
            model, encoder_id=encoder_id, revision=revision, device=device, embedding_device=embedding_device,
            dtype=dtype, layer=layer, normalization=normalization, expected_identity=expected_identity,
        ))

    def __init__(self, tower, tokenizer, identity):
        self.tower = tower.eval().requires_grad_(False)
        self.tokenizer, self.identity = tokenizer, identity
        self.table = tower.embed_tokens
        self.device = tower.norm.weight.device
        self.layer, self.norm = identity["layer_one_based"], identity["normalization"]
        self.pad = identity["pad_token_id"]
        self.policy = dict(eos=identity["eos_token_id"], reserved=set(identity["reserved_ids"]),
                           vocab_size=self.table.num_embeddings)
        self.tol = (1e-5, 1e-4) if self.table.weight.dtype == torch.float32 else (0.03125, 0.03125)
        self.diagnostics = dict(
            samples=0, truncated=0, min_length=None, max_length=0, mean_hidden_std=0.,
            tower_device=str(self.device), embedding_device=str(self.table.weight.device),
            atol=self.tol[0], rtol=self.tol[1], ids_max_abs=None, padding_max_abs=None,
            checked_mixed_samples=0, equal_length_fallback=False,
            checked_equal_samples=0, equal_max_abs=None, batch_close_not_exact=0,
            batch_mismatches=0, single_fallback=False, bypassed_batch_samples=0,
        )

    def tokenize(self, text, *, key="prompt"):
        return raw_tokens(self.tokenizer, key, text, **self.policy)

    def encode(self, text, *, key="prompt"):
        return self.extract([(key, text)])[0]

    def _hidden(self, mask, *, ids=None, embeds=None):
        # Inspect only the selected one-based block. The last post-norm output
        # must be the tower's own last_hidden_state, with no second RMSNorm.
        capture = []
        hooks = []
        direct = self.layer == len(self.tower.layers) and self.norm == "post_final_norm"
        if not direct:
            def save(_module, _args, output):
                capture.append(output[0] if isinstance(output, tuple) else output)

            hooks.append(self.tower.layers[self.layer - 1].register_forward_hook(save))
        if ids is not None:
            # Exercise HF's actual input_ids route even when only the selected
            # vectors can travel to CUDA. No duplicate GPU vocabulary.
            hooks.append(self.table.register_forward_hook(lambda _m, _a, out: out.to(self.device)))
        try:
            positions = torch.arange(mask.size(1), device=self.device).expand_as(mask)
            output = self.tower(input_ids=ids, inputs_embeds=embeds, attention_mask=mask,
                                position_ids=positions, use_cache=False, output_hidden_states=False,
                                return_dict=True)
        finally:
            for hook in hooks:
                hook.remove()
        if direct:
            return output.last_hidden_state
        if len(capture) != 1:
            raise RuntimeError("selected Qwen block did not run exactly once")
        return self.tower.norm(capture[0]) if self.norm == "post_final_norm" else capture[0]

    def _compare(self, a, b, field):
        delta = float((a.float() - b.float()).abs().max())
        self.diagnostics[field] = max(self.diagnostics[field] or 0., delta)
        return torch.allclose(a.float(), b.float(), atol=self.tol[0], rtol=self.tol[1])

    def _batch(self, rows):
        lengths = [len(item.ids) for item in rows]
        n = max(lengths)
        ids = torch.tensor([item.ids + [self.pad] * (n - len(item.ids)) for item in rows], dtype=torch.long)
        mask = torch.arange(n) < torch.tensor(lengths)[:, None]
        validate_tokens(ids, mask, **self.policy)
        lookup = ids.to(self.table.weight.device)
        m = mask.to(self.device)
        e = self.table(lookup).to(self.device)
        h = self._hidden(m, embeds=e)
        if e.shape != h.shape or e.dtype != h.dtype or not torch.isfinite(e).all() or not torch.isfinite(h).all():
            raise ValueError("invalid Qwen embedding or hidden values")
        if self.diagnostics["ids_max_abs"] is None:
            other = self._hidden(m, ids=lookup)
            if not self._compare(h[m], other[m], "ids_max_abs"):
                self.diagnostics["ids_max_abs"] = None
                raise ValueError("Qwen input_ids and inputs_embeds disagree")
        return [dict(ids=ids[i, :length].clone(), offsets=torch.tensor(row.offsets), truncated=row.truncated,
                     e=e[i, :length].to("cpu", copy=True), h=h[i, :length].to("cpu", copy=True))
                for i, (row, length) in enumerate(zip(rows, lengths))]

    def _checked(self, rows):
        # Unpadded singleton forwards are the canonical features for both
        # offline export and inference. Reuse them even on a near match:
        # batch shape, sharding and call history must not select the value of H.
        singles = [self._batch([row])[0] for row in rows]
        if len(rows) == 1:
            return singles
        d = self.diagnostics
        if d["single_fallback"]:
            d["bypassed_batch_samples"] += len(rows)
            return singles

        # Multi-row requests probe the kernel only until the first bad batch.
        # An equal-length group can drift even without a single padding token.
        equal = len({len(row.ids) for row in rows}) == 1
        count = "checked_equal_samples" if equal else "checked_mixed_samples"
        peak = "equal_max_abs" if equal else "padding_max_abs"
        for candidate, reference in zip(self._batch(rows), singles, strict=True):
            if not torch.equal(candidate["e"], reference["e"]):
                raise ValueError("Qwen batch embedding differs from single lookup")
            d[count] += 1
            # allclose uses the second operand as the relative reference.
            if not self._compare(candidate["h"], reference["h"], peak):
                d["batch_mismatches"] += 1
                d["single_fallback"] = True
                # Preserve the previous diagnostic for mixed-batch consumers.
                d["equal_length_fallback"] = not equal
            elif not torch.equal(candidate["h"], reference["h"]):
                d["batch_close_not_exact"] += 1
        return singles

    @torch.inference_mode(False)
    @torch.no_grad()
    def extract(self, batch):
        """Return unpadded CPU rows. Valid length is len(ids), including the EOS."""
        if not batch:
            raise ValueError("empty Qwen batch")
        rows = [self.tokenize(text, key=key) for key, text in batch]
        try:
            with torch.autocast(self.device.type, enabled=False):
                result = self._checked(rows)
        except ValueError as exc:
            raise ValueError(f"{exc} for keys {[key for key, _ in batch]}") from exc
        d = self.diagnostics
        for item in result:
            d["samples"] += 1
            d["truncated"] += int(item["truncated"])
            n = len(item["ids"])
            d["min_length"] = min(d["min_length"] or n, n)
            d["max_length"] = max(d["max_length"], n)
            std = float(item["h"].float().std(unbiased=False))
            d["mean_hidden_std"] += (std - d["mean_hidden_std"]) / d["samples"]
        return result
