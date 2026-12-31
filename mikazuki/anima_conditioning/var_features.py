"""Stage 1 visit indexes and resumable, content-verified frozen E/H storage.

One writer per destination, sixteen bounded fan-out SQLite shards per encoder.
A completed row is a checkpoint for extraction. No unpublished index is
usable by training. Readers never need a tokenizer, tower or writable cache.
"""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

import torch

from .features import canonical, check_output, digest, fingerprint, read_json, write_json
from .qwen_loader import DTYPES
from .var_scan import _Stats, scan_plan, selection, update_digest
from .var_tokens import CAP, EOS, FLOOR, RESERVED, VOCAB, WIDTH, check_identity, token_digest


SCHEMA = "q35.visit_features.v1"
LAYOUT = "ids_i32_offsets_i32_e_h_le_v1"


def _source(plan, visit):
    return fingerprint([visit.root, visit.image, plan.variant(visit.root)])


def _text(visit):
    return sha256(visit.caption.encode("utf-8")).hexdigest()


def _key(encoder_id, text_sha, ids_sha, length):
    return fingerprint([SCHEMA, encoder_id, text_sha, ids_sha, length])


def _layout(length, dtype):
    if sys.byteorder != "little":
        raise ValueError("only little-endian feature archives supported")
    if type(length) is not int or not 1 <= length <= CAP:
        raise ValueError("invalid variable feature length")
    start_e = 12 * length  # ID and two offset integers per valid row
    block = length * WIDTH * (2 if dtype == torch.bfloat16 else 4)
    return start_e, start_e + block, start_e + 2 * block


def _validate(row, caption, dtype, ids_sha, length):
    ids, offsets = row["ids"], row["offsets"]
    if (ids.shape != (length,) or ids.dtype != torch.long or offsets.shape != (length, 2)
            or offsets.dtype != torch.long or row["length"] != length or row["logical"] != max(FLOOR, length)):
        raise ValueError("invalid token tensor layout")
    values = ids.tolist()
    if (values[-1] != EOS or any(i < 0 or i >= VOCAB or i in RESERVED for i in values[:-1])
            or token_digest(values) != ids_sha):
        raise ValueError("invalid Base token IDs or EOS")
    spans = offsets.tolist()
    if (spans[-1] != [-1, -1] or any((a, b) != (-1, -1) and not 0 <= a < b <= len(caption)
                                     for a, b in spans[:-1])):
        raise ValueError("invalid token offsets")
    for matrix in (row["e"], row["h"]):
        if (matrix.shape != (length, WIDTH) or matrix.dtype != dtype or matrix.requires_grad
                or matrix.device.type != "cpu" or not torch.isfinite(matrix).all()):
            raise ValueError("invalid or non-finite frozen E/H")


def _pack(row):
    parts = (row["ids"].int(), row["offsets"].int(), row["e"], row["h"])
    return b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in parts)


def _unpack(raw, length, dtype):
    e_start, h_start, size = _layout(length, dtype)
    if not isinstance(raw, bytes) or len(raw) != size:
        raise ValueError("invalid feature payload byte count")
    buf = bytearray(raw)
    return dict(
        ids=torch.frombuffer(buf, dtype=torch.int32, count=length).long(),
        offsets=torch.frombuffer(buf, dtype=torch.int32, count=length*2, offset=length*4).long().view(length, 2),
        e=torch.frombuffer(buf, dtype=dtype, count=length*WIDTH, offset=e_start).view(length, WIDTH),
        h=torch.frombuffer(buf, dtype=dtype, count=length*WIDTH, offset=h_start).view(length, WIDTH),
        length=length, logical=max(FLOOR, length),
    )


def _readonly(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked native feature database")
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    return db


def _writable(path):
    if path.is_symlink():
        raise ValueError("refusing linked native feature database")
    db = sqlite3.connect(path, timeout=3600)
    db.execute("PRAGMA trusted_schema=OFF")
    return db


class _Shards:
    def __init__(self, directory, encoder_id, write=False):
        self.directory, self.encoder_id, self.write = directory, encoder_id, write
        self.opened = {}

    def _db(self, key):
        tag = key[0]
        if tag not in self.opened:
            path = self.directory / f"features-{self.encoder_id}-{tag}.sqlite"
            db = _writable(path) if self.write else _readonly(path)
            if self.write:
                db.execute("CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, "
                           "content TEXT NOT NULL, payload BLOB NOT NULL)")
            self.opened[tag] = db
        return self.opened[tag]

    def close(self):
        for db in self.opened.values():
            db.close()
        self.opened.clear()

    def fetch(self, key, size, expected=None):
        db = self._db(key)
        # Never materialize a malformed, arbitrarily large BLOB.
        row = db.execute("SELECT content, length(payload), CASE WHEN length(payload)=? THEN payload END "
                         "FROM records WHERE key=?", (size, key)).fetchone()
        if row is None and self.write:
            return None
        if (row is None or row[1] != size or not isinstance(row[2], bytes) or len(row[2]) != size
                or row[0] != _content(key, row[2]) or (expected is not None and row[0] != expected)):
            raise ValueError("missing, truncated or misbound frozen feature")
        return row[0], row[2]

    def insert(self, key, blob):
        db = self._db(key)
        checksum = _content(key, blob)
        with db:
            db.execute("INSERT INTO records VALUES(?,?,?)", (key, checksum, blob))
        return checksum


def _content(key, blob):
    h = sha256(key.encode("ascii"))
    h.update(blob)
    return h.hexdigest()


def _index_path(manifest, checksum):
    if not isinstance(checksum, str) or len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum):
        raise ValueError("invalid native index digest")
    return manifest.parent / f"index-{checksum}.sqlite"


def _map_digest(db):
    h = sha256()
    for sql in ("SELECT * FROM items ORDER BY text_sha", "SELECT * FROM visits ORDER BY cycle,pos"):
        for row in db.execute(sql):
            h.update(canonical(row).encode() + b"\n")
    return h.hexdigest()


def _index(db, cache, plan, encoder, flags, encoder_id, dtype):
    db.execute("CREATE TABLE items (text_sha TEXT PRIMARY KEY, ids_sha TEXT, n INTEGER, "
               "key TEXT, e_start INTEGER, h_start INTEGER, size INTEGER, content TEXT) WITHOUT ROWID")
    db.execute("CREATE TABLE visits (cycle INTEGER, pos INTEGER, source TEXT, text_sha TEXT, "
               "PRIMARY KEY(cycle,pos)) WITHOUT ROWID")
    unique = 0
    token_hash = sha256()
    for i, visit in enumerate(plan):
        if not flags[i]:
            continue
        text_sha = _text(visit)
        db.execute("INSERT INTO visits VALUES(?,?,?,?)", (*visit.id, _source(plan, visit), text_sha))
        prior = db.execute("SELECT ids_sha FROM items WHERE text_sha=?", (text_sha,)).fetchone()
        if prior:
            update_digest(token_hash, visit, prior[0])
            continue
        token = encoder.tokenizer.tokenize(visit.caption, key=visit.id)
        length, ids_sha = token.length, token.ids_sha256
        update_digest(token_hash, visit, ids_sha)
        key = _key(encoder_id, text_sha, ids_sha, length)
        e_start, h_start, size = _layout(length, dtype)
        try:
            cached = cache.fetch(key, size)
            if cached is None:
                row = encoder.encode(visit.caption, key=visit.id)
            else:
                row = _unpack(cached[1], length, dtype)
            _validate(row, visit.caption, dtype, ids_sha, length)
            if row["offsets"].tolist() != [list(span) for span in token.offsets]:
                raise ValueError("token offsets disagree")
            checksum = cache.insert(key, _pack(row)) if cached is None else cached[0]
        except (RuntimeError, ValueError, sqlite3.Error) as error:
            raise ValueError(f"feature extraction failed at {visit.id}, L={length}: {error}") from error
        db.execute("INSERT INTO items VALUES(?,?,?,?,?,?,?,?)",
                   (text_sha, ids_sha, length, key, e_start, h_start, size, checksum))
        unique += 1
    db.commit()
    return unique, _map_digest(db), token_hash.hexdigest()


def _logical_digest(header):
    # SQLite page order and paths do not identify a training task.
    return fingerprint({k: v for k, v in header.items() if k not in ("digest", "index_sha256")})


def export_features(manifest, plan, tokenizer, load_encoder, *, required=None):
    """Preflight the whole plan before loading the tower. Encode only scheduled rows."""
    flags = selection(plan, required)
    scan = scan_plan(plan, tokenizer, flags)
    if not scan["ok"]:
        raise PreflightFailed(scan)
    manifest = Path(manifest).expanduser().absolute()
    if not manifest.exists():
        check_output(manifest)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # A separate SQLite transaction supplies an inter-process lock which the OS
    # releases on crash. No checkpoint or in-flight activation is shared.
    lock = manifest.parent / ".q35-build.sqlite"
    with closing(_writable(lock)) as owner:
        owner.execute("BEGIN EXCLUSIVE")
        if manifest.exists():
            with FeatureStore(manifest, plan, cap=tokenizer.cap,
                              required=(v.id for i, v in enumerate(plan) if flags[i])) as store:
                if store.header["scan"] != scan:
                    raise ValueError("immutable feature manifest already exists for another selection")
                return store.header
        encoder = load_encoder()
        check_identity(encoder.identity, tokenizer.cap)
        encoder_id = fingerprint(encoder.identity)
        dtype = DTYPES[encoder.identity["dtype"]]
        with tempfile.TemporaryDirectory(dir=manifest.parent) as temp:
            temp = Path(temp)
            index = temp / "index.sqlite"
            with closing(_writable(index)) as db, closing(_Shards(manifest.parent, encoder_id, write=True)) as cache:
                unique, logical, token_hash = _index(db, cache, plan, encoder, flags, encoder_id, dtype)
            if token_hash != scan["budget"]["token_sha256"] or unique != scan["budget"]["unique"]:
                raise ValueError("published token selection would differ from preflight")
            header = dict(schema=SCHEMA, layout=LAYOUT, identity=encoder.identity, encoder_id=encoder_id,
                          plan_sha256=plan.fingerprint, visits=sum(flags), unique=unique, scan=scan,
                          index_sha256=digest(index), map_sha256=logical)
            header["digest"] = _logical_digest(header)
            target = _index_path(manifest, header["index_sha256"])
            if target.exists():
                if target.is_symlink() or digest(target) != header["index_sha256"]:
                    raise ValueError("damaged existing native index")
            else:
                os.link(index, target)
            write_json(temp/"header", header)
            os.link(temp/"header", manifest)
            return header


class PreflightFailed(ValueError):
    def __init__(self, scan):
        self.scan = scan
        super().__init__(f"full text check failed: {scan['full']['examples']}")


class FeatureStore:
    """Content-checked worker-local read handles, no connection inherited by another process."""

    def __init__(self, manifest, plan, *, cap=CAP, required=None, verify=True):
        self.manifest = Path(manifest).expanduser().absolute()
        if self.manifest.is_symlink() or not self.manifest.is_file():
            raise ValueError("expected a published feature manifest")
        self.plan = plan
        header = self.header = read_json(self.manifest)
        fields = {"schema", "layout", "identity", "encoder_id", "plan_sha256", "visits", "unique",
                  "scan", "index_sha256", "map_sha256", "digest"}
        if (not isinstance(header, dict) or set(header) != fields or header["schema"] != SCHEMA
                or header["layout"] != LAYOUT or header["plan_sha256"] != plan.fingerprint
                or header["digest"] != _logical_digest(header)):
            raise ValueError("incompatible or corrupt native feature manifest")
        self.identity, self.encoder_id, self.digest = header["identity"], header["encoder_id"], header["digest"]
        check_identity(self.identity, cap)
        self.dtype = DTYPES[self.identity["dtype"]]
        self.scan = scan = header["scan"]
        if (self.encoder_id != fingerprint(self.identity) or scan["plan_sha256"] != plan.fingerprint
                or scan["ok"] is not True or scan["full"]["visits"] != len(plan)
                or scan["cap"] != cap or scan["eos"] != EOS or scan["full"]["rejected"]
                or scan["full"]["over_cap"] or scan["budget"]["unique"] != header["unique"]
                or scan["budget"]["visits"] != header["visits"]):
            raise ValueError("incompatible feature scan or extraction identity")
        self.path = _index_path(self.manifest, header["index_sha256"])
        self._pid = self._db = self._shards = None
        try:
            self._open()
            if (_map_digest(self._db) != header["map_sha256"]
                    or self._db.execute("SELECT count(*) FROM items").fetchone()[0] != header["unique"]
                    or self._db.execute("SELECT count(*) FROM visits").fetchone()[0] != header["visits"]):
                raise ValueError("corrupt native visit or feature index")
            self._verify(selection(plan, required), verify)
        except BaseException:
            self.close()
            raise

    def _verify(self, flags, verify):
        # A larger, immutable archive can cover a smaller training job.
        # Derive its selected statistics during the existing admission pass.
        subset = sum(flags) != self.header["visits"]
        selected = _Stats(self.scan["cap"]) if subset else None
        with closing(sqlite3.connect("")) as checked:
            checked.execute("CREATE TABLE seen (key TEXT PRIMARY KEY) WITHOUT ROWID")
            for i, visit in enumerate(self.plan):
                if not flags[i]:
                    continue
                entry = self._entry(visit)
                if not verify and not subset:
                    continue
                first = checked.execute("INSERT OR IGNORE INTO seen VALUES(?)", (entry[3],)).rowcount
                if selected is not None:
                    text_sha, ids_sha, length = entry[:3]
                    selected.add(visit, self.plan.variant(visit.root), length, text_sha, ids_sha, None, first)
                if verify and first:
                    self._read(visit, entry)
        if selected is not None:
            self.scan = dict(self.scan, budget=selected.report(), archive_budget=self.scan["budget"])

    def _open(self):
        if self._pid != os.getpid():
            self.close()
            if digest(self.path) != self.header["index_sha256"]:
                raise ValueError("native index checksum mismatch")
            self._db = _readonly(self.path)
            self._shards = _Shards(self.manifest.parent, self.encoder_id)
            self._pid = os.getpid()

    def _entry(self, visit):
        self._open()
        row = self._db.execute(
            "SELECT visits.source,items.* FROM visits JOIN items USING(text_sha) "
            "WHERE cycle=? AND pos=?", visit.id,
        ).fetchone()
        if row is None or row[0] != _source(self.plan, visit) or row[1] != _text(visit):
            raise ValueError(f"absent or misbound features for visit {visit.id}")
        text_sha, ids_sha, length, key, e_start, h_start, size, checksum = row[1:]
        if (_layout(length, self.dtype) != (e_start, h_start, size) or length > self.identity["max_length"]
                or _key(self.encoder_id, text_sha, ids_sha, length) != key):
            raise ValueError(f"invalid length, offset or identity for visit {visit.id}")
        return row[1:]

    def _read(self, visit, entry):
        text_sha, ids_sha, length, key, _, _, size, checksum = entry
        try:
            _, raw = self._shards.fetch(key, size, checksum)
            row = _unpack(raw, length, self.dtype)
            _validate(row, visit.caption, self.dtype, ids_sha, length)
        except (ValueError, RuntimeError, sqlite3.Error) as exc:
            raise ValueError(f"feature read failed at {visit.id}, L={length}: {exc}") from exc
        return dict(row, key=key, text_sha256=text_sha)

    def __getitem__(self, key):
        visit = self.plan.at(*key)
        return self._read(visit, self._entry(visit))

    def length(self, key):
        return self._entry(self.plan.at(*key))[2]

    def close(self):
        if self._db is not None:
            self._db.close()
        if self._shards is not None:
            self._shards.close()
        self._pid = self._db = self._shards = None

    def __getstate__(self):
        return dict(self.__dict__, _db=None, _shards=None, _pid=None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
