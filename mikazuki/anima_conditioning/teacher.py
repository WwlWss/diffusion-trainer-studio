"""Local legacy teacher extraction only. The student never imports or stores these models."""
from __future__ import annotations

from pathlib import Path
import re

import torch
from safetensors import safe_open

from .adapter import FLOATS, SLOTS, pad_condition
from .artifacts import legacy_state
from .features import digest, export_features, fingerprint
from .local import CORE, SD, check_device, lf_digest


def check_teacher(identity, *, base_id):
    """Check the teacher contract independently of the optional local teacher assets."""
    digests = ("base_id", "qwen_id", "qwen_assets", "t5_assets", "extractor")
    if (not isinstance(identity, dict) or identity.get("schema") != "q35.teacher.v1"
            or identity.get("base_id") != base_id or identity.get("max_length") != SLOTS
            or identity.get("padding_side") != "right" or identity.get("use_cache") is not False
            or identity.get("core") != CORE or identity.get("dtype") not in tuple(map(str, FLOATS))
            or any(not isinstance(identity.get(k), str) or not re.fullmatch("[a-f0-9]{64}", identity[k])
                   for k in digests)):
        raise ValueError("incompatible legacy teacher or base identity")
    reserved = identity.get("reserved_ids")
    if (not isinstance(reserved, list) or not reserved
            or any(type(v) is not int or not 0 <= v < 32128 for v in reserved)
            or reserved != sorted(set(reserved))):
        raise ValueError("invalid T5 special IDs")


def _assets(root):
    return fingerprint({p.name: digest(p) for p in root.iterdir() if p.is_file()
                        and p.suffix in {".json", ".model", ".txt", ".jinja"}})


def _tokenizers(qwen_dir, t5_path):
    # Preserve sd-scripts' two distinct tokenizer calls, including the lack of
    # Qwen source tokens for the blank prompt. No T5 encoder is instantiated.
    from transformers import AutoTokenizer, T5TokenizerFast

    qwen = AutoTokenizer.from_pretrained(qwen_dir, local_files_only=True, trust_remote_code=False)
    if qwen.pad_token is None:
        qwen.pad_token = qwen.eos_token
    if t5_path is None:
        t5_dir = SD / "configs" / "t5_old"
        t5 = T5TokenizerFast(vocab_file=str(t5_dir / "spiece.model"), tokenizer_file=str(t5_dir / "tokenizer.json"))
    else:
        t5_dir = Path(t5_path)
        if not t5_dir.is_dir():
            raise ValueError("expected a local T5 tokenizer directory")
        t5 = T5TokenizerFast.from_pretrained(t5_dir, local_files_only=True)
    if any(t.padding_side != "right" or t.truncation_side != "right" or not t.is_fast for t in (qwen, t5)):
        raise ValueError("expected legacy fast tokenizers with right padding and truncation")
    return qwen, t5, {"qwen_assets": _assets(qwen_dir), "t5_assets": _assets(t5_dir)}


def _load_qwen(path, config_dir, device, dtype):
    from transformers import Qwen3Config, Qwen3Model

    config = Qwen3Config.from_pretrained(config_dir, local_files_only=True)
    if (config.hidden_size, config.num_hidden_layers, config.vocab_size,
            config.num_attention_heads, config.num_key_value_heads, config.intermediate_size) != (
            1024, 28, 151936, 16, 8, 3072):
        raise ValueError("expected Qwen3-0.6B config")
    config.use_cache = False
    with torch.device("meta"):
        model = Qwen3Model(config)
    expected = model.state_dict()
    with safe_open(str(path), framework="pt", device="cpu") as src:
        keys = set(src.keys())
        prefix = "model." if "model.embed_tokens.weight" in keys else ""
        if keys != {prefix + k for k in expected}:
            raise ValueError("expected the complete, unmodified Qwen3-0.6B tower")
        state = {}
        for k, target in expected.items():
            t = src.get_tensor(prefix + k)
            if t.shape != target.shape or t.dtype not in FLOATS:
                raise ValueError(f"invalid legacy Qwen tensor {k}")
            value = t.to(device=device, dtype=dtype, copy=True)
            if not all(torch.isfinite(c).all() for c in value.view(-1).split(4 << 20)):
                raise ValueError(f"non-finite legacy Qwen tensor {k}")
            state[k] = value
    model.load_state_dict(state, strict=True, assign=True)
    # The non-persistent rotary frequencies are absent from the checkpoint.
    model.rotary_emb = type(model.rotary_emb)(config=config).to(device=device, dtype=dtype)
    if any(b.is_meta for b in model.buffers()):
        raise ValueError("uninitialized Qwen3-0.6B buffer")
    return model.eval().requires_grad_(False)


def _tokens(tok, text, *, offsets=False):
    raw = tok(text, padding=False, truncation=False)["input_ids"]
    row = tok(text, return_tensors="pt", return_offsets_mapping=offsets,
              padding="max_length", truncation=True, max_length=SLOTS)
    ids, mask = row["input_ids"], row["attention_mask"]
    if (ids.shape != (1, SLOTS) or mask.shape != ids.shape or ids.dtype != torch.long
            or not ((mask == 0) | (mask == 1)).all() or (mask[:, 1:] > mask[:, :-1]).any()):
        raise ValueError("invalid teacher IDs or attention mask")
    return row, len(raw) > SLOTS


def _safe_offsets(tok, row, text, truncated):
    """Keep only unique, exact, non-overlapping spans suitable for paired initialization."""
    result = torch.full((SLOTS, 2), -1, dtype=torch.long)
    if truncated:
        return result
    count = int(row["attention_mask"].sum())
    ids = row["input_ids"][0, :count].tolist()
    if tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False) != text:
        return result
    raw = row["offset_mapping"][0, :count].tolist()
    spans = sorted((a, b, i) for i, (a, b) in enumerate(raw) if 0 <= a < b <= len(text))
    reserved = set(tok.all_special_ids)
    covered = 0
    for j, (start, end, i) in enumerate(spans):
        overlap = start < covered or (j + 1 < len(spans) and spans[j + 1][0] < end)
        covered = max(covered, end)
        token = ids[i]
        if (not overlap and token not in reserved
                and tok.decode([token], clean_up_tokenization_spaces=False) == text[start:end]):
            result[i] = torch.tensor([start, end])
    return result


class Teacher:
    """Frozen legacy text path. A base file is read only for its 118 adapter tensors."""

    def __init__(self, am, base_path, qwen_path, *, base_id, device="cpu", dtype=torch.float32,
                 t5_path=None, qwen_id=None):
        import transformers
        import tokenizers

        self.device = check_device(device)
        if dtype not in FLOATS:
            raise ValueError("unsupported teacher precision")
        path = Path(qwen_path)
        config_dir = path if path.is_dir() else SD / "configs" / "qwen3_06b"
        weights = path / "model.safetensors" if path.is_dir() else path
        if weights.suffix != ".safetensors" or not weights.is_file():
            raise ValueError("expected a local Qwen3-0.6B safetensors file")
        self.qwen, self.t5, token_files = _tokenizers(config_dir, t5_path)
        checksum = digest(weights)
        if qwen_id is not None and qwen_id != checksum:
            raise ValueError("wrong Qwen3-0.6B identity")
        state = legacy_state(am, base_path, base_id=base_id)
        with torch.random.fork_rng(devices=[]):
            adapter = am.LLMAdapter(1024, 1024, 1024, self_attn=True)
        adapter.load_state_dict(state, strict=True)
        del state
        self.adapter = adapter.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        if not all(torch.isfinite(p).all() for p in self.adapter.parameters()):
            raise ValueError("non-finite legacy adapter")
        self.tower = _load_qwen(weights, config_dir, self.device, dtype)
        self.identity = dict(
            schema="q35.teacher.v1", base_id=base_id, qwen_id=checksum,
            dtype=str(dtype), max_length=SLOTS, use_cache=False,
            reserved_ids=sorted(set(self.t5.all_special_ids)), padding_side="right",
            core=CORE, extractor=lf_digest(Path(__file__)), torch=str(torch.__version__),
            transformers=transformers.__version__, tokenizers=tokenizers.__version__, **token_files,
        )
        check_teacher(self.identity, base_id=base_id)

    @torch.no_grad()
    def __call__(self, text, *, keep_hidden=False):
        if not isinstance(text, str) or type(keep_hidden) is not bool:
            raise ValueError("invalid teacher input")
        if any(m.training or any(p.requires_grad for p in m.parameters()) for m in (self.tower, self.adapter)):
            raise ValueError("teacher must be frozen and in eval mode")
        source, qs = _tokens(self.qwen, text)
        target, ts = _tokens(self.t5, text, offsets=True)
        source_ids, source_mask = (source[key].to(self.device) for key in ("input_ids", "attention_mask"))
        ids, mask = (target[key].to(self.device) for key in ("input_ids", "attention_mask"))
        if not mask.any() or (text and not source_mask.any()) or (not text and source_mask.any()):
            raise ValueError("legacy tokenizer changed blank prompt semantics")
        if ids.min() < 0 or ids.max() >= 32128 or source_ids.min() < 0 or source_ids.max() >= 151936:
            raise ValueError("teacher token outside vocabulary")
        h = self.tower(input_ids=source_ids, attention_mask=source_mask, use_cache=False).last_hidden_state
        if h.shape != (1, SLOTS, 1024) or not torch.isfinite(h).all():
            raise ValueError("invalid or non-finite teacher hidden state")
        h = h.masked_fill(~source_mask.bool()[..., None], 0)
        x = self.adapter.embed(ids)
        c = self.adapter(h, ids, target_attention_mask=mask, source_attention_mask=source_mask)
        c = pad_condition(c, mask.bool())
        result = dict(x=x[0], c=c[0], mask=mask[0].bool(), t5_ids=ids[0],
                      offsets=_safe_offsets(self.t5, target, text, ts or qs), truncated=ts or qs,
                      truncation={"qwen3": qs, "t5": ts})
        if keep_hidden:
            result.update(h=h[0], source_mask=source_mask[0].bool())
        return result


def export_teacher(teacher, split_path, out, *, keep_hidden=4, shard_size=64):
    """Archive only approved trusted references, retaining a few non-empty source traces."""
    if type(keep_hidden) is not int or keep_hidden < 0:
        raise ValueError("keep_hidden must be a nonnegative count")
    remaining = keep_hidden

    def extract(rows):
        nonlocal remaining
        for key, text in rows:
            try:
                row = teacher(text, keep_hidden=remaining > 0 and bool(text))
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"{key}: {exc}") from exc
            size = int(row["mask"].sum())
            values = {name: row[name][:size] for name in ("x", "c", "t5_ids", "offsets")}
            if "h" in row:
                values["h"] = row["h"][:int(row["source_mask"].sum())]
                remaining -= 1
            yield dict(values, truncated=row["truncated"], truncation=row["truncation"])

    return export_features(split_path, out, teacher.identity, extract,
                           kind="teacher", shard_size=shard_size, batch_size=1)
