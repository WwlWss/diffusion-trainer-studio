"""Local-only Qwen3.5-4B text weights. Imports no HF model on the DTS path."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors import safe_open

ENCODERS = ("Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-4B")
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
LAYERS = (24, 28, 32)
NORMS = ("post_final_norm", "pre_final_norm")
MAX_LENGTH = 512
BATCH_POLICY = "singleton_unpadded_v1"

# Ignore only known non-text subtrees of the official combined model. Everything
# under the text namespace must match the instantiated bare tower exactly.
_UNUSED = ("model.visual.", "visual.", "lm_head.", "mtp.", "model.mtp.")
_PREFIXES = ("model.language_model.", "language_model.", "model.", "")


def _json(path):
    def unique(pairs):
        obj = dict(pairs)
        if len(pairs) != len(obj):
            raise ValueError(f"duplicate keys in {path.name}")
        return obj

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path.name}")
    return value


def _sha(path):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _group_hash(paths):
    digests = {p.name: _sha(p) for p in paths}
    return sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


def _weight_files(root):
    index = root / "model.safetensors.index.json"
    single = root / "model.safetensors"
    if not index.is_file():
        if not single.is_file():
            raise ValueError("missing local model.safetensors or its shard index")
        return [single], None
    if single.exists():
        raise ValueError("ambiguous model weights, found both single and sharded snapshots")
    mapping = _json(index).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("invalid safetensors shard index")
    for name in mapping.values():
        if (not isinstance(name, str) or not name.endswith(".safetensors")
                or any(c in name for c in "/\\:") or not (root / name).is_file()):
            raise ValueError("invalid or missing local safetensors shard")
    return [root / name for name in sorted(set(mapping.values()))], mapping


def _load_weights(model, files, mapping, *, dtype, device, embedding_device):
    expected = model.state_dict()
    found, state, namespace = set(), {}, None
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as shard:
            for source in shard.keys():
                if source in found or (mapping is not None and mapping.get(source) != path.name):
                    raise ValueError(f"duplicate or incorrectly indexed tensor {source}")
                found.add(source)
                if source.startswith(_UNUSED):
                    continue
                prefix = next(p for p in _PREFIXES if source.startswith(p))
                name = source[len(prefix):]
                if namespace is not None and prefix != namespace:
                    raise ValueError("mixed text tower namespaces")
                namespace = prefix
                if name not in expected or name in state:
                    raise ValueError(f"unexpected text tensor {source}")
                tensor = shard.get_tensor(source)
                if tensor.shape != expected[name].shape or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise ValueError(f"invalid shape or dtype for {source}")
                target = embedding_device if name == "embed_tokens.weight" else device
                tensor = tensor.to(target, dtype=dtype, copy=True)
                # Bound the size of the temporary finiteness mask on large tables.
                for chunk in tensor.view(-1).split(4 << 20):
                    if not torch.isfinite(chunk).all():
                        raise ValueError(f"non-finite tensor {source}")
                state[name] = tensor
    if mapping is not None and set(mapping) != found:
        raise ValueError("shard index contains missing tensors")
    if missing := expected.keys() - state.keys():
        raise ValueError(f"missing text tensor {min(missing)}")
    model.load_state_dict(state, strict=True, assign=True)
    # The non-persistent rotary buffers have no checkpoint entries. Recompute
    # them from the pinned config instead of using uninitialized meta storage.
    model.rotary_emb = type(model.rotary_emb)(model.config).to(device)
    if any(b.is_meta for b in model.buffers()) or any(p.is_meta for p in model.parameters()):
        raise ValueError("uninitialized text tower state")
    return model.eval().requires_grad_(False)


def _merge_config_tokens(tok, decoder, vocab_size):
    """Support a contiguous config-only suffix without repairing conflicting IDs."""
    from tokenizers import AddedToken

    flags = {"single_word", "lstrip", "rstrip", "normalized", "special"}
    if not isinstance(decoder, dict) or any(
            not key.isascii() or not key.isdecimal() or len(key) > 10 or str(int(key)) != key
            for key in decoder):
        raise ValueError("invalid added token IDs")
    for raw in sorted(decoder, key=int):
        index, spec = int(raw), decoder[raw]
        if (index >= vocab_size or not isinstance(spec, dict) or set(spec) != flags | {"content"}
                or not isinstance(spec["content"], str) or not spec["content"]
                or any(type(spec[k]) is not bool for k in flags)):
            raise ValueError("invalid added token definition")
        text = spec["content"]
        if tok.token_to_id(text) is None:
            if index != tok.get_vocab_size(with_added_tokens=True) or tok.id_to_token(index) is not None:
                raise ValueError("added token would overwrite or skip a tokenizer ID")
            add = tok.add_special_tokens if spec["special"] else tok.add_tokens
            if add([AddedToken(**spec)]) != 1:
                raise ValueError("could not append configured token")
        actual = tok.get_added_tokens_decoder().get(index)
        if (tok.token_to_id(text) != index or tok.id_to_token(index) != text
                or actual is None or any(getattr(actual, k) != v for k, v in spec.items())):
            raise ValueError("tokenizer files disagree on added token ID or attributes")


def _tokenizer(root, config, text, *, encoder_id=ENCODERS[0]):
    # tokenizer.json already contains the exact normalization and pre-tokenizer.
    # Do not instantiate AutoTokenizer, templates, a model repository processor
    # or a tokenizer selected by arbitrary code in the snapshot.
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    tc = _json(root / "tokenizer_config.json")
    special = _json(root / "special_tokens_map.json") if (root / "special_tokens_map.json").is_file() else {}

    def resolve(token):
        content = token.get("content") if isinstance(token, dict) else token
        index = tok.token_to_id(content) if isinstance(content, str) else None
        if index is None:
            raise ValueError("unresolved configured special token")
        return index

    _merge_config_tokens(tok, tc.get("added_tokens_decoder", {}), text["vocab_size"])
    reserved = {i for i, t in tok.get_added_tokens_decoder().items() if t.special}
    if (root / "added_tokens.json").is_file():
        if any(resolve(token) != index for token, index in _json(root / "added_tokens.json").items()):
            raise ValueError("inconsistent added token IDs")
    for doc in (tc, special):
        for name, token in doc.items():
            if name.endswith("_token") and token is not None and not isinstance(token, bool):
                reserved.add(resolve(token))
            elif name in ("extra_special_tokens", "additional_special_tokens") and token:
                reserved.update(resolve(t) for t in (token.values() if isinstance(token, dict) else token))
    for doc in (config, text):
        reserved.update(v for k, v in doc.items() if k.endswith("_token_id") and type(v) is int)

    # In the published non-Base snapshot the tokenizer terminates text with
    # im_end while text_config uses endoftext. Accept just that exact split
    # when the caller explicitly selected the non-Base encoder. No template.
    separate_eos = (
        encoder_id == "Qwen/Qwen3.5-4B"
        and config.get("eos_token_id") is None
        and type(text.get("eos_token_id")) is int and text["eos_token_id"] == 248044
        and tc.get("eos_token") == "<|im_end|>" and tc.get("pad_token") == "<|endoftext|>"
        and tok.token_to_id("<|endoftext|>") == 248044
        and tok.token_to_id("<|im_end|>") == 248046
        and all((t := tok.get_added_tokens_decoder().get(i)) is not None and t.special
                for i in (248044, 248046))
    )

    def fixed(kind, default=None):
        ids = [doc.get(kind + "_token_id") for doc in (text, config)]
        if kind == "eos" and separate_eos:
            ids = [248046]  # still check independently supplied special_tokens_map.json
        ids.extend(resolve(doc[kind + "_token"]) for doc in (tc, special) if doc.get(kind + "_token"))
        ids = [value for value in ids if value is not None]
        if not ids:
            return default
        if any(type(value) is not int or value != ids[0] for value in ids):
            raise ValueError(f"ambiguous {kind} token ID")
        return ids[0]

    eos = fixed("eos")
    if eos is None:
        raise ValueError("snapshot must define a unique EOS")
    pad, bos = fixed("pad", eos), fixed("bos")
    reserved.update(i for i in (eos, pad, bos) if i is not None)
    if any(not 0 <= i < text["vocab_size"] or tok.id_to_token(i) is None for i in reserved):
        raise ValueError("configured special ID outside tokenizer vocabulary")
    files = [p for p in root.iterdir() if p.is_file() and (
        p.name.startswith(("tokenizer", "chat_template"))
        or p.name in ("added_tokens.json", "vocab.json", "merges.txt", "special_tokens_map.json", "generation_config.json")
    )]
    policy = dict(tokenizer_sha256=_group_hash(files), eos_token_id=eos, pad_token_id=pad,
                  bos_token_id=bos, reserved_ids=sorted(reserved))
    if separate_eos:
        policy.update(model_eos_token_id=248044, eos_source="q35-instruct-tokenizer-v1")
    return tok, policy


def _make_model(text):
    try:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    except ImportError as exc:
        raise RuntimeError("use an isolated Transformers build with native Qwen3_5TextModel support") from exc

    cfg = Qwen3_5TextConfig.from_dict(text)
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5TextModel(cfg)
    if (sum(p.numel() for p in model.parameters()) != 4_205_751_296
            or cfg.layer_types != ["full_attention" if i % 4 == 0 else "linear_attention" for i in range(1, 33)]):
        raise ValueError("unexpected Qwen3.5-4B text architecture")
    return model


def local_tower(model, *, encoder_id, revision, device, embedding_device, dtype, layer,
                normalization, expected_identity):
    """Read one named local snapshot. A revision alone never identifies a tower."""
    if encoder_id not in ENCODERS or not isinstance(revision, str) or not revision.strip():
        raise ValueError("specify the Qwen3.5-4B candidate and a fixed revision")
    if type(layer) is not int or layer not in LAYERS or normalization not in NORMS or dtype not in DTYPES:
        raise ValueError("unsupported layer, normalization or dtype")
    device = torch.device(device)
    embedding_device = device if embedding_device == "same" else torch.device(embedding_device)
    if device.type not in ("cpu", "cuda") or (embedding_device.type != "cpu" and embedding_device != device):
        raise ValueError("use CPU or CUDA and place the table on CPU or on the tower device")
    if device.type == "cuda" and (not torch.cuda.is_available()
                                  or (device.index is not None and device.index >= torch.cuda.device_count())):
        raise ValueError("requested CUDA device unavailable")
    root = Path(model)
    if not root.is_dir():
        raise ValueError("expected a local Qwen3.5-4B snapshot directory")
    config = _json(root / "config.json")
    text = config.get("text_config", config)
    shape = (text.get("hidden_size"), text.get("vocab_size"), text.get("num_hidden_layers"))
    if text.get("model_type") != "qwen3_5_text" or shape != (2560, 248320, 32):
        raise ValueError("expected the Qwen3.5-4B text configuration")
    files, mapping = _weight_files(root)
    tokenizer, policy = _tokenizer(root, config, text, encoder_id=encoder_id)
    tower = _make_model(text)
    import tokenizers
    import transformers

    index = [root / "model.safetensors.index.json"] if mapping is not None else []
    code = [Path(__file__), Path(__file__).with_name("encoder.py")]
    code_hash = sha256(b"\0".join(p.read_bytes().replace(b"\r\n", b"\n") for p in code)).hexdigest()
    identity = dict(
        encoder_id=encoder_id, revision=revision, config_sha256=_sha(root / "config.json"),
        weights_sha256=_group_hash(files + index), **policy,
        token_policy="raw-eos-v1", batch_policy=BATCH_POLICY, max_length=MAX_LENGTH, add_special_tokens=False,
        chat_template=False, padding_side="right", positions="zero-based-text", use_cache=False,
        dtype=dtype, layer_one_based=layer, normalization=normalization, attention="sdpa",
        extractor_version="q35_native_v1", extractor_sha256=code_hash, torch=str(torch.__version__),
        transformers=transformers.__version__, tokenizers=tokenizers.__version__,
    )
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("Qwen3.5-4B snapshot or extraction policy differs from the required identity")
    _load_weights(tower, files, mapping, dtype=DTYPES[dtype], device=device, embedding_device=embedding_device)
    return tower, tokenizer, identity
