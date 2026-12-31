"""Test-only, deterministic per-codepoint encoder. Never load checkpoint weights here."""
import hashlib
from types import SimpleNamespace

import torch

from mikazuki.anima_conditioning import var_tokens as vt


class CodepointTokenizer:
    @staticmethod
    def decode(ids, *, skip_special_tokens):
        return chr(ids[0])

    @staticmethod
    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))])


class SyntheticEncoder:
    def __init__(self, cap=2048, dtype="bf16"):
        # Deliberately distinct from any real extraction environment.
        legacy = dict(vt._legacy_policy(), dtype=dtype, torch="synthetic",
                      transformers="synthetic", tokenizers="synthetic")
        self.identity = vt.variable_identity(legacy, cap)
        self.tokenizer = vt.CaptionTokenizer(CodepointTokenizer(), cap)
        self.calls = 0

    def encode(self, text, *, key="prompt"):
        self.calls += 1
        row = self.tokenizer.tokenize(text, key=key)
        ids = torch.tensor(row.ids)
        dtype = vt.loader.DTYPES[self.identity["dtype"]]
        x = ids[:, None].float() * 0.13 + torch.arange(vt.WIDTH)[None, :] * 0.37
        return dict(ids=ids, e=torch.sin(x).to(dtype), h=torch.cos(x).to(dtype),
                    offsets=torch.tensor(row.offsets), text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    length=row.length, logical=row.logical)


def synthetic_encoder(cap=2048, dtype="bf16"):
    return SyntheticEncoder(cap, dtype)


def build_synthetic(manifest, plan, *, cap=2048, dtype="bf16", required=None):
    from mikazuki.anima_conditioning.var_features import FeatureStore, export_features

    enc = synthetic_encoder(cap, dtype)
    required = tuple(required) if required is not None else None
    export_features(manifest, plan, enc.tokenizer, lambda: enc, required=required)
    return FeatureStore(manifest, plan, cap=cap, required=required)
