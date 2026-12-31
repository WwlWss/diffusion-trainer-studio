"""Stage 1 text contract. This path never calls the fixed-slot Stage 0 tokenizer."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import struct

import torch

from . import qwen_loader as loader
from .encoder import NativeEncoder


MODEL = "Qwen/Qwen3.5-4B-Base"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
EOS = 248044
VOCAB = 248077  # Tokenizer vocabulary, not the 248320 rows of the embedding table.
FLOOR = 512
CAP = 2048
WIDTH = 2560
RESERVED = (*range(248044, 248058), *range(248070, 248077))
METADATA = {
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "tokenizer_config.json": "3891e840d7dc5fca0af33d3a25083a735e36fe06214e3f707024820cb6b9f89c",
    "tokenizer.json": "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927",
}
# Same canonical filename -> sha256 encoding as the checked Stage 0 loader.
WEIGHTS_SHA256 = "88411e910dcf16a6a6dc68c470a5570ac0d97f20d056f338db8a168d995e7229"
TOKENIZER_SHA256 = "9874a2f2287bb52a319a947054fb785b7508326b708c2903e3416ea60808cf6b"
LENGTH_POLICY = "logical_floor512_v1"
TOKEN_POLICY = "complete-eos-error-v1"


def validate_cap(cap):
    if type(cap) is not int or not FLOOR <= cap <= CAP:
        raise ValueError("q35_max_tokens must be an integer in [512, 2048] including EOS")
    return cap


def token_digest(ids):
    """Hash the full sequence in canonical uint32 little-endian order."""
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def _code_hash(*names):
    paths = [Path(__file__).with_name(name) for name in names]
    return sha256(b"\0".join(p.read_bytes().replace(b"\r\n", b"\n") for p in paths)).hexdigest()


def _legacy_policy():
    return dict(
        encoder_id=MODEL, revision=REVISION, config_sha256=METADATA["config.json"],
        weights_sha256=WEIGHTS_SHA256, tokenizer_sha256=TOKENIZER_SHA256, eos_token_id=EOS,
        pad_token_id=EOS, bos_token_id=None, reserved_ids=list(RESERVED),
        token_policy="raw-eos-v1", batch_policy=loader.BATCH_POLICY, max_length=FLOOR,
        add_special_tokens=False, chat_template=False, padding_side="right",
        positions="zero-based-text", use_cache=False, layer_one_based=32,
        normalization="post_final_norm", attention="sdpa", extractor_version="q35_native_v1",
        extractor_sha256=_code_hash("qwen_loader.py", "encoder.py"),
    )


def _validate(identity, policy):
    if not isinstance(identity, dict) or identity.get("dtype") not in ("fp32", "bf16"):
        raise ValueError("unsupported Qwen3.5 extraction precision")
    versions = ("torch", "transformers", "tokenizers")
    if any(not isinstance(identity.get(k), str) or not identity[k].strip() for k in versions):
        raise ValueError("incomplete Qwen3.5 extraction environment")
    if set(identity) != (set(policy) | {"dtype", *versions}):
        raise ValueError("invalid Qwen3.5 extraction fields")
    for key, expected in policy.items():
        if type(identity[key]) is not type(expected) or json.dumps(identity[key]) != json.dumps(expected):
            raise ValueError(f"incompatible Qwen3.5 {key}")


def variable_identity(legacy_identity, cap=CAP):
    """Upgrade extraction semantics only. Prior model, code and version claims remain bound."""
    policy = _legacy_policy()
    _validate(legacy_identity, policy)
    return dict(
        legacy_identity, max_length=validate_cap(cap), token_policy=TOKEN_POLICY,
        logical_length_policy=LENGTH_POLICY, overflow="error", tokenizer_size=VOCAB,
        extractor_version="q35_native_var_v1",
        stage0_extractor_sha256=policy["extractor_sha256"],
        extractor_sha256=_code_hash("qwen_loader.py", "encoder.py", "var_tokens.py"),
    )


def stage0_identity(identity):
    """Return exactly the Stage 0 identity required for an explicit adapter handoff."""
    if not isinstance(identity, dict):
        raise ValueError("missing variable extraction identity")
    legacy = dict(_legacy_policy(), **{k: identity.get(k) for k in ("torch", "transformers", "tokenizers", "dtype")})
    expected = variable_identity(legacy, identity.get("max_length"))
    _validate(identity, expected)
    return legacy


def check_identity(identity, cap=None):
    stage0_identity(identity)
    if cap is not None and identity["max_length"] != validate_cap(cap):
        raise ValueError("feature archive cap differs from q35_max_tokens")


class CaptionError(ValueError):
    def __init__(self, key, body, cap, reason):
        self.key, self.body, self.cap, self.reason = key, body, cap, reason
        super().__init__(f"Visit {key}: {reason}, n={body}, L={body + 1}, cap={cap}")


@dataclass(frozen=True)
class CompleteTokens:
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    text_sha256: str

    @property
    def length(self):
        return len(self.ids)

    @property
    def logical(self):
        return max(FLOOR, self.length)

    @property
    def ids_sha256(self):
        return token_digest(self.ids)


class CaptionTokenizer:
    """No templates, padding, second caption read, implicit truncation or re-encoding."""

    def __init__(self, tokenizer, cap=CAP, *, eos=EOS, reserved=RESERVED, vocab_size=VOCAB):
        self.tokenizer = tokenizer
        self.cap = validate_cap(cap)
        if type(vocab_size) is not int or not 0 < vocab_size <= 2**32:
            raise ValueError("invalid tokenizer vocabulary")
        self.eos, self.vocab_size = eos, vocab_size
        self.reserved = frozenset((*reserved, eos))
        if any(type(i) is not int or not 0 <= i < vocab_size for i in self.reserved):
            raise ValueError("invalid tokenizer policy")

    def tokenize(self, text, *, key="prompt", offsets=True):
        if not isinstance(text, str):
            raise ValueError(f"expected final string at {key}")
        raw = text.encode("utf-8")
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        body = encoded.ids
        n = len(body)
        if not text and n:
            raise CaptionError(key, n, self.cap, "unexpected empty-prompt tokens")
        # A reserved suffix must still be visible when the body also exceeds the cap.
        for token in body:
            if type(token) is not int or not 0 <= token < self.vocab_size:
                raise CaptionError(key, n, self.cap, "invalid ID")
            if token in self.reserved:
                raise CaptionError(key, n, self.cap, "reserved")
        if n >= self.cap:
            raise CaptionError(key, n, self.cap, "overflow")
        spans = self._spans(text, body, encoded.offsets) if offsets else ()
        return CompleteTokens((*body, self.eos), spans, sha256(raw).hexdigest())

    def _spans(self, text, body, spans):
        # A split Unicode scalar or normalized span has no reliable one-to-one offset.
        if len(body) != len(spans):
            raise ValueError("invalid tokenizer offsets")
        covered = 0
        result = []
        ordered = all(a[0] <= b[0] for a, b in zip(spans, spans[1:]))
        for i, (start, end) in enumerate(spans):
            reliable = (ordered and covered <= start < end <= len(text)
                        and (i == len(body) - 1 or end <= spans[i + 1][0])
                        and self.tokenizer.decode([body[i]], skip_special_tokens=False) == text[start:end])
            result.append((start, end) if reliable else (-1, -1))
            covered = max(end, covered)
        return (*result, (-1, -1))


def snapshot_tokenizer(model, cap=CAP):
    """Verify a metadata-only Base snapshot. No model index, weight or image access."""
    validate_cap(cap)
    root = Path(model)
    for name, expected in METADATA.items():
        path = root / name
        if not path.is_file() or loader._sha(path) != expected:
            raise ValueError(f"expected the pinned Qwen3.5-4B-Base {name}")
    config = loader._json(root / "config.json")
    tokenizer, policy = loader._tokenizer(root, config, config["text_config"], encoder_id=MODEL)
    if (tokenizer.get_vocab_size() != VOCAB or config["text_config"]["vocab_size"] != 248320
            or policy != dict(tokenizer_sha256=TOKENIZER_SHA256, eos_token_id=EOS,
                              pad_token_id=EOS, bos_token_id=None, reserved_ids=list(RESERVED))):
        raise ValueError("expected the verified Base tokenizer policy")
    return CaptionTokenizer(tokenizer, cap)


class VariableEncoder:
    """Extract the frozen text tower one complete sequence at a time."""

    @classmethod
    def from_local(cls, model, *, cap=CAP, device="cuda", embedding_device="cpu", dtype="bf16"):
        import tokenizers
        import transformers

        tok = snapshot_tokenizer(model, cap)
        legacy = dict(_legacy_policy(), dtype=dtype, torch=str(torch.__version__),
                      tokenizers=tokenizers.__version__, transformers=transformers.__version__)
        identity = variable_identity(legacy, cap)
        # local_tower verifies config, registered tokens, every weight shard and
        # all code digests against this identity before populating the tower.
        native = NativeEncoder.from_local(
            model, encoder_id=MODEL, revision=REVISION, device=device, embedding_device=embedding_device,
            dtype=dtype, layer=32, normalization="post_final_norm", expected_identity=legacy,
        )
        return cls(native, tok, identity)

    def __init__(self, native, tokenizer, identity):
        self.native = native
        self.tokenizer = tokenizer
        self.identity = identity

    @torch.inference_mode(False)
    @torch.no_grad()
    def encode(self, text, *, key="prompt"):
        row = self.tokenizer.tokenize(text, key=key)
        native = self.native
        ids = torch.tensor(row.ids, dtype=torch.long)
        with torch.autocast(native.device.type, enabled=False):
            lookup = ids[None, :].to(native.table.weight.device)
            e = native.table(lookup).to(native.device)
            mask = torch.ones_like(lookup, device=native.device, dtype=torch.bool)
            # NativeEncoder._hidden supplies zero-based positions and use_cache=False.
            h = native._hidden(mask, embeds=e)
            if (h.shape != e.shape or h.dtype != e.dtype or not torch.isfinite(h).all()
                    or not torch.isfinite(e).all()):
                raise ValueError(f"invalid frozen E/H for {key}")
            return dict(ids=ids, offsets=torch.tensor(row.offsets, dtype=torch.long),
                        e=e[0].to("cpu", copy=True), h=h[0].to("cpu", copy=True),
                        text_sha256=row.text_sha256, length=row.length, logical=row.logical)

    def extract(self, batch):
        if not batch:
            raise ValueError("empty Qwen input batch")
        unique = {}
        for key, text in batch:
            if text not in unique:
                unique[text] = self.encode(text, key=key)
        return [unique[text] for _, text in batch]
