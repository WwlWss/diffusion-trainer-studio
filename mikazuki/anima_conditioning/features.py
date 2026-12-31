"""Private, immutable split and per-encoder feature archives.

Only the approved selection is imported. This module never walks image directories,
chooses captions or schedules visits. A text can own many visit keys.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
import unicodedata

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .qwen_loader import DTYPES


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return sha256(canonical(value).encode()).hexdigest()


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def read_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=_unique)


def write_json(path, data):
    with Path(path).open("x", encoding="utf8", newline="\n") as f:
        f.write(canonical(data) + "\n")


def check_output(out):
    p = Path(out).expanduser().absolute()
    if p.is_symlink() or p.exists():
        raise FileExistsError("output must be a new directory")
    p = p.resolve()
    # A dotfiles checkout at HOME can also contain the system temp directory.
    if any((parent / ".git").exists() and parent != Path.home() for parent in p.parents):
        raise ValueError("keep private artifacts outside git worktrees")
    return p


@contextmanager
def publish(out):
    """Readers never see a half-written archive."""
    target = check_output(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        yield staging
        check_output(target)
        staging.rename(target)


def _root(path):
    path = Path(path)
    return path.parent if path.name == "manifest.json" else path


def _jsonl(data):
    # str.splitlines would split legal caption characters such as U+2028.
    return [json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
            for line in data.removeprefix(b"\xef\xbb\xbf").splitlines()]


@dataclass(frozen=True)
class Split:
    rows: list[dict]
    id: str


def _partition(rows):
    keys, owners, pairs = set(), {}, defaultdict(list)
    visits = set()
    near = defaultdict(set)
    required = {"key", "caption", "split", "family", "trusted"}
    allowed = required | {"teacher", "work", "template", "pair", "visit", "kind", "pair_trusted"}
    for r in rows:
        if not isinstance(r, dict) or not required <= r.keys() <= allowed:
            raise ValueError("invalid approved selection fields")
        if any(not isinstance(v, str) or "\x00" in v or not v.strip()
               for k, v in r.items() if k not in {"caption", "teacher", "visit", "trusted", "pair_trusted"}):
            raise ValueError("invalid group or key")
        key, part, caption = r["key"], r["split"], r["caption"]
        teacher = r.get("teacher", caption)
        if key in keys or part not in {"train", "dev", "test", "calibration"}:
            raise ValueError("duplicate key or unknown partition")
        keys.add(key)
        if type(r["trusted"]) is not bool or type(r.get("pair_trusted", True)) is not bool:
            raise ValueError("trust decisions must be explicit booleans")
        if "visit" in r:
            vid = r["visit"]
            if (not isinstance(vid, list) or len(vid) != 2 or any(type(x) is not int for x in vid)
                    or vid[0] < 1 or vid[1] < 0 or tuple(vid) in visits or part == "calibration"):
                raise ValueError("invalid or duplicate visit ID")
            visits.add(tuple(vid))
        if part == "calibration":
            if caption != "" or teacher != "" or not r["trusted"] or "pair" in r:
                raise ValueError("only the trusted blank belongs in calibration")
        elif any(not isinstance(v, str) or not v.strip() or "\x00" in v for v in (caption, teacher)):
            raise ValueError("invalid caption or reference")
        # Match across roles too, e.g. a dev translation of an English training example.
        groups = [(k, r[k]) for k in ("family", "work", "template") if k in r]
        for t in (caption, teacher):
            groups.append(("text", t))
            normalized = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", t).casefold())
            near[normalized].add(key)
        for g in groups:
            if owners.setdefault(g, part) != part:
                raise ValueError("text or family crosses partitions")
        if "pair" in r:
            pairs[r["pair"]].append(part)
        elif "pair_trusted" in r:
            raise ValueError("pair decision without pair")
    if not rows or any(len(v) != 2 or v[0] != v[1] or v[0] == "calibration" for v in pairs.values()):
        raise ValueError("empty selection or invalid contrast pair")
    counts = Counter(r["split"] for r in rows)
    if counts["calibration"] > 1:
        raise ValueError("duplicate blank")
    return {"counts": dict(counts), "near_groups": [sorted(g) for g in near.values() if len(g) > 1]}


def import_split(selection, out, *, selection_sha256, plan=None, plan_sha256=None):
    check_output(out)
    data = Path(selection).read_bytes()
    if sha256(data).hexdigest() != selection_sha256:
        raise ValueError("approved selection digest mismatch")
    rows = _jsonl(data)
    info = _partition(rows)
    visits = [r for r in rows if "visit" in r]
    if bool(visits) != bool(plan) or bool(plan) != bool(plan_sha256):
        raise ValueError("visit references require a pinned plan")
    if plan:
        from mikazuki.visit_plan import VisitPlan
        if digest(plan) != plan_sha256:
            raise ValueError("wrong plan manifest")
        with VisitPlan(plan) as vp:
            for r in visits:
                if vp.at(*r["visit"]).caption != r["caption"]:
                    raise ValueError("final caption mismatch")
            info["plan_id"] = vp.fingerprint
        if digest(plan) != plan_sha256:
            raise ValueError("plan changed during import")
    info.update(schema="q35.split.v1", selection_sha256=selection_sha256, plan_sha256=plan_sha256)
    with publish(out) as dst:
        (dst / "selection.jsonl").write_bytes(data)
        write_json(dst / "manifest.json", info)
    return {"split_id": fingerprint(info), "counts": info["counts"], "near_groups": len(info["near_groups"])}


def read_split(path):
    root = _root(path)
    info = read_json(root / "manifest.json")
    data = (root / "selection.jsonl").read_bytes()
    if info["schema"] != "q35.split.v1" or sha256(data).hexdigest() != info["selection_sha256"]:
        raise ValueError("corrupt split")
    rows = _jsonl(data)
    if any(info[k] != v for k, v in _partition(rows).items()):
        raise ValueError("changed split")
    pinned = (info.get("plan_id"), info.get("plan_sha256"))
    if any("visit" in r for r in rows):
        if any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in pinned):
            raise ValueError("visit references require a pinned plan")
    elif pinned != (None, None):
        raise ValueError("unexpected plan identity without visits")
    return Split(rows, fingerprint(info))


def _mapping(split, kind, identity):
    texts, keys = {}, {}
    encoder = fingerprint(identity)
    for row in split.rows:
        if kind == "teacher" and not row["trusted"]:
            continue
        text = row["caption"] if kind == "native" else row.get("teacher", row["caption"])
        ref = fingerprint([kind, encoder, text])
        texts.setdefault(ref, (row["key"], text))
        keys[row["key"]] = ref
    if not texts:
        raise ValueError("no eligible feature rows")
    return texts, keys


def _validate(kind, ts, identity, text, truncated):
    native = kind == "native"
    names = {"ids", "e", "h", "offsets"} if native else {"t5_ids", "x", "c", "offsets"}
    if set(ts) != names and (native or set(ts) != names | {"h"}):
        raise ValueError("wrong feature fields")
    ids = ts["ids" if native else "t5_ids"]
    n = ids.numel()
    if (ids.dtype != torch.long or ids.shape != (n,) or not 1 <= n <= 512 or ids.min() < 0
            or ids.max() >= (248320 if native else 32128) or type(truncated) is not bool):
        raise ValueError("invalid token sequence")
    if native:
        if ids[-1] != identity["eos_token_id"] or set(ids[:-1].tolist()).intersection(identity["reserved_ids"]):
            raise ValueError("incorrect EOS or reserved token")
        if (not text and n != 1) or (truncated and n != 512):
            raise ValueError("inconsistent native blank or truncation length")
    offsets = ts["offsets"]
    if offsets.dtype != torch.long or offsets.shape != (n, 2):
        raise ValueError("invalid offsets")
    if native and (offsets[-1] != -1).any():
        raise ValueError("native EOS cannot have a text span")
    i, j = offsets.T
    if not (((i == -1) & (j == -1)) | ((0 <= i) & (i < j) & (j <= len(text)))).all():
        raise ValueError("offset outside caption")
    for name, t in ts.items():
        if name in {"ids", "t5_ids", "offsets"}:
            continue
        length = t.size(0) if name == "h" and not native else n
        if (t.dtype not in (torch.float32, torch.bfloat16, torch.float16)
                or t.shape != (length, 2560 if native else 1024) or not 1 <= length <= 512
                or not torch.isfinite(t).all()):
            raise ValueError(f"invalid or non-finite {name}")
    if native and (ts["e"].dtype != ts["h"].dtype
                   or ("dtype" in identity and ts["e"].dtype != DTYPES.get(identity["dtype"]))):
        raise ValueError("inconsistent native precision")
    return n


def _summary(index, rows):
    """Count each deduplicated text exactly once, independently of its visits."""
    extra = {}
    if any("truncation" in row for row in index.values()):
        extra["truncation"] = {key: sum(i["truncation"][key] for i in index.values())
                               for key in ("qwen3", "t5")}
    return dict(**extra, unique=len(index), rows=rows, truncated=sum(i["truncated"] for i in index.values()),
                lengths=dict(Counter(str(i["length"]) for i in index.values())))


def _check_effective_inputs(split, refs, effective, kind):
    """Check each encoder independently. Only trusted rows have a teacher."""
    label = "native token IDs" if kind == "native" else "teacher conditions"
    owners, contrasts = {}, {}
    for row in split.rows:
        if kind == "teacher" and not row["trusted"]:
            continue
        key, part = row["key"], row["split"]
        signature = effective[refs[key]]
        if owners.setdefault(signature, part) != part:
            raise ValueError(f"{key}: effective {label} cross partitions")
        if "pair" in row and row["trusted"] and row.get("pair_trusted", True):
            if contrasts.get(row["pair"]) == signature:
                what = "effective teacher conditions" if kind == "teacher" else label
                raise ValueError(f"{key}: trusted contrast collapsed to identical {what}")
            contrasts[row["pair"]] = signature


def _teacher_signature(c, length):
    """Compare the final teacher C, not just the T5 IDs. No similarity threshold."""
    if c.dtype not in (torch.float32, torch.float16, torch.bfloat16) or c.shape != (length, 1024):
        raise ValueError("invalid teacher condition")
    # Each C is right-padded with zeros to the same [512, 1024] in the DiT.
    # Canonicalize signed zeros without mutating the archive, and omit the zero
    # byte suffix instead of materializing 512 rows for every short prompt.
    values = c.float().numpy() + 0.0
    return sha256(values.tobytes().rstrip(b"\x00")).digest()


def _token_signature(ids):
    if ids.dtype != torch.long or ids.ndim != 1 or not 1 <= ids.numel() <= 512:
        raise ValueError("invalid native token sequence")
    return sha256(ids.contiguous().numpy().tobytes()).digest()


def export_native(split_path, out, identity, extract, *, shard_size=128, batch_size=1):
    return export_features(split_path, out, identity, extract, kind="native",
                           shard_size=shard_size, batch_size=batch_size)


def export_features(split_path, out, identity, extract, *, kind, shard_size, batch_size):
    if kind not in {"native", "teacher"} or any(type(x) is not int or x < 1 for x in (shard_size, batch_size)):
        raise ValueError("invalid archive type or size")
    split = read_split(split_path)
    texts, keys = _mapping(split, kind, identity)
    refs = list(texts)
    hashes, index, effective = {}, {}, {}
    with publish(out) as dst:
        for start in range(0, len(refs), shard_size):
            group = refs[start:start + shard_size]
            filename = f"{len(hashes):06d}.safetensors"
            tensors = {}
            for b in range(0, len(group), batch_size):
                chunk = group[b:b + batch_size]
                results = extract([texts[ref] for ref in chunk])
                for ref, result in zip(chunk, results, strict=True):
                    row = dict(result)
                    truncated = row.pop("truncated")
                    flags = row.pop("truncation", None)
                    ts = {k: v.detach().cpu().contiguous().clone() for k, v in row.items()}
                    key, text = texts[ref]
                    try:
                        length = _validate(kind, ts, identity, text, truncated)
                    except ValueError as exc:
                        raise ValueError(f"{key}: {exc}") from exc
                    if kind == "native":
                        effective[ref] = _token_signature(ts["ids"])
                    else:
                        effective[ref] = _teacher_signature(ts["c"], length)
                    tensors.update({ref + "." + k: v for k, v in ts.items()})
                    index[ref] = dict(ref=ref, file=filename, fields=sorted(ts),
                                      length=length, truncated=truncated)
                    if flags is not None:
                        if (kind != "teacher" or set(flags) != {"qwen3", "t5"}
                                or any(type(v) is not bool for v in flags.values()) or any(flags.values()) != truncated):
                            raise ValueError("invalid per-tokenizer truncation flags")
                        index[ref]["truncation"] = flags
            save_file(tensors, str(dst / filename))
            hashes[filename] = digest(dst / filename)
        _check_effective_inputs(split, keys, effective, kind)
        with (dst / "index.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for key, ref in keys.items():
                f.write(canonical(dict(key=key, **index[ref])) + "\n")
        info = dict(schema="q35.features.v1", kind=kind, split_id=split.id, identity=identity,
                    encoder_id=fingerprint(identity), files=hashes, index=digest(dst / "index.jsonl"),
                    **_summary(index, len(keys)))
        write_json(dst / "manifest.json", info)
    return info


class FeatureStore:
    """Verify all shards before work, read only the requested effective rows."""

    def __init__(self, path, kind, split: Split):
        self.root = _root(path)
        info = read_json(self.root / "manifest.json")
        if (kind not in {"teacher", "native"} or info["schema"] != "q35.features.v1" or info["kind"] != kind
                or info["split_id"] != split.id or info["encoder_id"] != fingerprint(info["identity"])):
            raise ValueError("feature identity mismatch")
        self.info, self.id = info, fingerprint(info)
        self.kind, self.identity = kind, info["identity"]
        self.encoder_id = info["encoder_id"]
        self.texts, keys = _mapping(split, kind, self.identity)
        data = (self.root / "index.jsonl").read_bytes()
        if sha256(data).hexdigest() != info["index"]:
            raise ValueError("index digest mismatch")
        self.index, unique = {}, {}
        fields = {"key", "ref", "file", "fields", "length", "truncated"}
        if kind == "teacher" and "truncation" in info:
            fields.add("truncation")
        for r in _jsonl(data):
            if (not isinstance(r, dict) or set(r) != fields
                    or type(r["truncated"]) is not bool or type(r["length"]) is not int
                    or not 1 <= r["length"] <= 512):
                raise ValueError("invalid feature index entry")
            if "truncation" in r:
                flags = r["truncation"]
                if (set(flags) != {"qwen3", "t5"} or any(type(v) is not bool for v in flags.values())
                        or any(flags.values()) != r["truncated"]):
                    raise ValueError("invalid truncation flags")
            if r["key"] in self.index or r["ref"] != keys.get(r["key"]) or r["file"] not in info["files"]:
                raise ValueError("wrong text binding")
            item = {k: v for k, v in r.items() if k != "key"}
            if unique.setdefault(r["ref"], item) != item:
                raise ValueError("inconsistent index for repeated text")
            self.index[r["key"]] = r
        if self.index.keys() != keys.keys():
            raise ValueError("incomplete index")
        summary = _summary(unique, len(keys))
        if (set(info["files"]) != {r["file"] for r in unique.values()}
                or canonical(summary) != canonical({k: info.get(k) for k in summary})):
            raise ValueError("feature manifest does not match its index")
        self.stamps = {}
        for name, checksum in info["files"].items():
            if not re.fullmatch(r"[0-9]{6}\.safetensors", name):
                raise ValueError("invalid shard name")
            path = self.root / name
            self.stamps[name] = path.stat()
            if path.is_symlink() or digest(path) != checksum:
                raise ValueError("shard digest mismatch")

        # Also check pre-existing archives. Read one field per unique text,
        # grouped by shard. Do not load embeddings, hidden states or offsets.
        grouped, effective = defaultdict(list), {}
        for ref, item in unique.items():
            grouped[item["file"]].append(ref)
        for name, refs in grouped.items():
            with safe_open(str(self.root / name), framework="pt", device="cpu") as f:
                for ref in refs:
                    if kind == "native":
                        effective[ref] = _token_signature(f.get_tensor(ref + ".ids"))
                    else:
                        effective[ref] = _teacher_signature(f.get_tensor(ref + ".c"), unique[ref]["length"])
        _check_effective_inputs(split, keys, effective, kind)

    def __getitem__(self, key):
        r = self.index[key]
        name, ref = r["file"], r["ref"]
        path = self.root / name
        st, old = path.stat(), self.stamps[name]
        if (st.st_size, st.st_mtime_ns, st.st_ino) != (old.st_size, old.st_mtime_ns, old.st_ino):
            raise ValueError("shard changed while in use")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            ts = {k: f.get_tensor(ref + "." + k) for k in r["fields"]}
        if _validate(self.kind, ts, self.identity, self.texts[ref][1], r["truncated"]) != r["length"]:
            raise ValueError("wrong feature length")
        return dict(ts, truncated=r["truncated"])
