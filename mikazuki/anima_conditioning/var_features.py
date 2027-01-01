"""Stage 1 visit indexes and resumable, content-verified frozen E/H storage.

One writer per destination, sixteen bounded fan-out SQLite shards per encoder.
A completed row is a checkpoint for extraction. No unpublished index is
usable by training. Readers never need a tokenizer, tower or writable cache.
"""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

import torch

from . import var_shared
from .features import canonical, check_output, digest, fingerprint, read_json, write_json
from .qwen_loader import DTYPES
from .var_scan import _Stats, scan_plan, selection, update_digest
from .var_shared import storage_report as storage_report
from .var_tokens import CAP, EOS, FLOOR, RESERVED, VOCAB, WIDTH, check_identity, token_digest


SCHEMA = "q35.visit_features.v1"
LAYOUT = "ids_i32_offsets_i32_e_h_le_v1"


def archive_layout(header):
    if isinstance(header, dict):
        kind = header.get("schema"), header.get("layout")
        if kind == (SCHEMA, LAYOUT):
            return "v1"
        if kind == (var_shared.SCHEMA, var_shared.LAYOUT):
            return "shared-e"
    raise ValueError("incompatible native feature manifest layout")


def _source(plan, visit):
    return fingerprint([visit.root, visit.image, plan.variant(visit.root)])


def _text(visit):
    return sha256(visit.caption.encode("utf-8")).hexdigest()


def _key(encoder_id, text_sha, ids_sha, length, table_id=None):
    if table_id is not None:
        return fingerprint([var_shared.SCHEMA, var_shared.LAYOUT, table_id,
                            encoder_id, text_sha, ids_sha, length])
    return fingerprint([SCHEMA, encoder_id, text_sha, ids_sha, length])


def _layout(length, dtype, shared=False):
    if sys.byteorder != "little":
        raise ValueError("only little-endian feature archives supported")
    if type(length) is not int or not 1 <= length <= CAP:
        raise ValueError("invalid variable feature length")
    start_e = 12 * length  # ID and two offset integers per valid row
    block = length * WIDTH * (2 if dtype == torch.bfloat16 else 4)
    if shared:
        return -1, start_e, start_e + block  # no in-record E
    return start_e, start_e + block, start_e + 2 * block


def _validate_tokens(row, caption, ids_sha, length):
    ids, offsets = row["ids"], row["offsets"]
    if (ids.shape != (length,) or ids.dtype != torch.long or offsets.shape != (length, 2)
            or offsets.dtype != torch.long or row["length"] != length or row["logical"] != max(FLOOR, length)
            or ids.device.type != "cpu" or offsets.device.type != "cpu"):
        raise ValueError("invalid token tensor layout")
    values = ids.tolist()
    if (values[-1] != EOS or any(i < 0 or i >= VOCAB or i in RESERVED for i in values[:-1])
            or token_digest(values) != ids_sha):
        raise ValueError("invalid Base token IDs or EOS")
    spans = offsets.tolist()
    if (spans[-1] != [-1, -1] or any((a, b) != (-1, -1) and not 0 <= a < b <= len(caption)
                                     for a, b in spans[:-1])):
        raise ValueError("invalid token offsets")


def _validate_matrices(row, dtype, length):
    for matrix in (row["e"], row["h"]):
        if (matrix.shape != (length, WIDTH) or matrix.dtype != dtype or matrix.requires_grad
                or matrix.device.type != "cpu" or not torch.isfinite(matrix).all()):
            raise ValueError("invalid or non-finite frozen E/H")


def _validate(row, caption, dtype, ids_sha, length):
    _validate_tokens(row, caption, ids_sha, length)
    _validate_matrices(row, dtype, length)


def _pack(row, shared=False):
    parts = [row["ids"].int(), row["offsets"].int()]
    if not shared:
        parts.append(row["e"])
    parts.append(row["h"])
    return b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in parts)


def _unpack(raw, length, dtype, *, table=None, caption=None, ids_sha=None):
    e_start, h_start, size = _layout(length, dtype, table is not None)
    if not isinstance(raw, bytes) or len(raw) != size:
        raise ValueError("invalid feature payload byte count")
    buf = bytearray(raw)
    row = dict(
        ids=torch.frombuffer(buf, dtype=torch.int32, count=length).long(),
        offsets=torch.frombuffer(buf, dtype=torch.int32, count=length*2, offset=length*4).long().view(length, 2),
        h=torch.frombuffer(buf, dtype=dtype, count=length*WIDTH, offset=h_start).view(length, WIDTH),
        length=length, logical=max(FLOOR, length),
    )
    if table is None:
        row["e"] = torch.frombuffer(buf, dtype=dtype, count=length*WIDTH, offset=e_start).view(length, WIDTH)
    else:
        _validate_tokens(row, caption, ids_sha, length)
        row["e"] = table.gather(row["ids"])
    return row


def _restore(raw, length, dtype, table, caption, ids_sha):
    row = _unpack(raw, length, dtype, table=table, caption=caption, ids_sha=ids_sha)
    if table is None:
        _validate_tokens(row, caption, ids_sha, length)
    _validate_matrices(row, dtype, length)
    return row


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


@contextmanager
def _new_database(path):
    # A crash while creating SQLite's schema must not leave an ambiguous empty
    # file in the immutable namespace. The directory owner serializes writers.
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "new.sqlite"
        with closing(_writable(staged)) as db, db:
            yield db
        os.link(staged, path)


def _prior_indexes(directory):
    for path in directory.glob("index-*.sqlite"):
        if var_shared._hex(path.stem[6:]):
            var_shared.check_path(path)
            yield path


def _check_library(directory, encoder_id, table_id, reused):
    """Do not turn loss of both the ledger and shards into a fresh library."""
    ledger = directory / f"bindings-{table_id}.sqlite"
    var_shared.check_path(ledger)
    if reused and ledger.is_file():
        return
    # The table can legitimately exist alone after an interrupted first build.
    # An immutable index with a key from this namespace proves a prior export.
    # Read at most one item per index, including when v1 and v2 coexist.
    for index in _prior_indexes(directory):
        with closing(_readonly(index)) as db:
            item = db.execute("SELECT text_sha,ids_sha,n,key FROM items LIMIT 1").fetchone()
        if item and _key(encoder_id, *item[:3], table_id) == item[3]:
            raise ValueError("missing shared table or bindings for existing feature index")


def _bindings(directory, table_id):
    """An independent commitment to every completed row, including interrupted builds."""
    path = directory / f"bindings-{table_id}.sqlite"
    var_shared.check_path(path)
    if not path.exists():
        if any(directory.glob(f"shared-e-{table_id}-*.sqlite")):
            raise ValueError("missing shared feature bindings")
        with _new_database(path) as db:
            db.execute("CREATE TABLE origin (table_id TEXT)")
            db.execute("INSERT INTO origin VALUES(?)", (table_id,))
            db.execute("CREATE TABLE shards (tag TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE bindings (key BLOB PRIMARY KEY, content BLOB NOT NULL) WITHOUT ROWID")
    return path


class _Shards:
    def __init__(self, directory, encoder_id, write=False, *, table_id=None):
        self.directory, self.encoder_id, self.write = directory, encoder_id, write
        self.table_id = table_id
        self.opened = {}
        self.bindings = _bindings(directory, table_id) if write and table_id is not None else None
        self._prior = None
        self._readers = {}

    def _guard_miss(self, text_sha, key):
        """Older shards and bindings can agree yet predate a surviving index."""
        if not var_shared._hex(text_sha):
            raise ValueError("expected text digest on shared feature miss")
        if self._prior is None:
            # The directory writer lock covers this entire export. Do not
            # scan old payloads, or touch any indexes on ordinary row hits.
            self._prior = tuple(_prior_indexes(self.directory))
        for index in self._prior:
            # Bound the number of retained handles even with many old plans.
            # items is keyed by text_sha. The physical key also binds the
            # layout, encoder and embedding table, so other stores can coexist.
            query = "SELECT 1 FROM items WHERE text_sha=? AND key=?"
            if index not in self._readers and len(self._readers) < 16:
                self._readers[index] = _readonly(index)
            if index in self._readers:
                found = self._readers[index].execute(query, (text_sha, key)).fetchone()
            else:
                with closing(_readonly(index)) as db:
                    found = db.execute(query, (text_sha, key)).fetchone()
            if found:
                raise ValueError("missing shared feature referenced by existing feature index")

    def _db(self, key, text_sha=None):
        tag = key[0]
        if tag not in self.opened:
            path = self.directory / f"features-{self.encoder_id}-{tag}.sqlite"
            if self.table_id is not None:
                path = self.directory / f"shared-e-{self.table_id}-{tag}.sqlite"
                var_shared.check_path(path)
                if self.write and not path.exists():
                    with closing(_readonly(self.bindings)) as ledger:
                        prior = ledger.execute("SELECT 1 FROM shards WHERE tag=?", (tag,)).fetchone()
                    if prior:
                        raise ValueError("missing published shared feature shard")
                    # A stale ledger might not list this shard yet.
                    self._guard_miss(text_sha, key)
                    with _new_database(path) as db:
                        db.execute("CREATE TABLE records (key TEXT PRIMARY KEY, content TEXT NOT NULL, "
                                   "payload BLOB NOT NULL)")
                        db.execute("CREATE TABLE origin (table_id TEXT, tag TEXT)")
                        db.execute("INSERT INTO origin VALUES(?,?)", (self.table_id, tag))
            db = _writable(path) if self.write else _readonly(path)
            try:
                if self.write and self.table_id is None:
                    db.execute("CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, "
                               "content TEXT NOT NULL, payload BLOB NOT NULL)")
                if self.table_id is not None:
                    if db.execute("SELECT * FROM origin LIMIT 2").fetchall() != [(self.table_id, tag)]:
                        raise ValueError("misplaced shared feature shard")
                if self.bindings is not None:
                    db.execute("ATTACH DATABASE ? AS ledger", (str(self.bindings),))
                    if db.execute("SELECT * FROM ledger.origin LIMIT 2").fetchall() != [(self.table_id,)]:
                        raise ValueError("misplaced shared feature bindings")
                    # SQLite's multi-file commit requires rollback journals on both databases.
                    for name in ("main", "ledger"):
                        if db.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] != "delete":
                            raise ValueError("shared feature publication requires rollback journals")
            except BaseException:
                db.close()
                raise
            self.opened[tag] = db
        return self.opened[tag]

    def close(self):
        for db in self.opened.values():
            db.close()
        self.opened.clear()
        for db in self._readers.values():
            db.close()
        self._readers.clear()
        self._prior = None

    def fetch(self, key, size, expected=None, *, text_sha=None):
        db = self._db(key, text_sha)
        # Never materialize a malformed, arbitrarily large BLOB.
        row = db.execute("SELECT content, length(payload), CASE WHEN length(payload)=? THEN payload END "
                         "FROM records WHERE key=?", (size, key)).fetchone()
        if self.bindings is not None:
            sealed = db.execute("SELECT content FROM ledger.bindings WHERE key=?", (bytes.fromhex(key),)).fetchone()
            if (sealed is None) != (row is None) or (
                    sealed is not None and (not isinstance(sealed[0], bytes) or sealed[0].hex() != row[0])):
                raise ValueError("shared feature binding mismatch")
        if row is None and self.write:
            if self.bindings is not None:
                self._guard_miss(text_sha, key)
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
            if self.bindings is not None:
                db.execute("INSERT OR IGNORE INTO ledger.shards VALUES(?)", (key[0],))
                db.execute("INSERT INTO ledger.bindings VALUES(?,?)", (bytes.fromhex(key), bytes.fromhex(checksum)))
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


def _index(db, cache, plan, encoder, flags, encoder_id, dtype, table, usage):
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
        key = _key(encoder_id, text_sha, ids_sha, length, cache.table_id)
        shared = table is not None
        e_start, h_start, size = _layout(length, dtype, shared)
        try:
            cached = cache.fetch(key, size, text_sha=text_sha)
            if cached is None:
                row = encoder.encode(visit.caption, key=visit.id)
                _validate(row, visit.caption, dtype, ids_sha, length)
                if shared:
                    expected = table.gather(row["ids"])
                    if (row["text_sha256"] != text_sha or
                            not torch.equal(row["e"].contiguous().view(torch.uint8), expected.view(torch.uint8))):
                        raise ValueError("frozen embedding lookup or text mismatch")
            else:
                row = _restore(cached[1], length, dtype, table, visit.caption, ids_sha)
            if row["offsets"].tolist() != [list(span) for span in token.offsets]:
                raise ValueError("token offsets disagree")
            checksum = cache.insert(key, _pack(row, shared)) if cached is None else cached[0]
            status = "written" if cached is None else "reused"
            usage["rows_" + status] += 1
            usage["positions_" + status] += length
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


def export_features(manifest, plan, tokenizer, load_encoder, *, required=None, layout="v1", dtype=None,
                    expected_identity=None, report=None):
    """Preflight the whole plan before loading the tower. Encode only scheduled rows."""
    shared = layout == "shared-e"
    var_shared.check_layout(layout, "bf16" if dtype is None else dtype)
    if expected_identity is not None:
        check_identity(expected_identity, tokenizer.cap)
        var_shared.check_layout(layout, expected_identity["dtype"])
        if dtype is not None and expected_identity["dtype"] != dtype:
            raise ValueError("incompatible expected feature dtype")

    def check_requested(identity):
        check_identity(identity, tokenizer.cap)
        var_shared.check_layout(layout, identity["dtype"])
        if dtype is not None and dtype != identity["dtype"]:
            raise ValueError("requested feature dtype differs from encoder or existing archive")
        if expected_identity is not None and fingerprint(identity) != fingerprint(expected_identity):
            raise ValueError("unexpected feature encoder identity")

    usage = dict(manifest_reused=False, table_reused=None, rows_written=0, rows_reused=0,
                 positions_written=0, positions_reused=0)
    flags = selection(plan, required)
    scan = scan_plan(plan, tokenizer, flags)
    if not scan["ok"]:
        raise PreflightFailed(scan)
    manifest = Path(manifest).expanduser().absolute()
    if shared:
        var_shared.check_path(manifest)

    def existing():
        with FeatureStore(manifest, plan, cap=tokenizer.cap, layout=layout,
                          required=(v.id for i, v in enumerate(plan) if flags[i])) as store:
            check_requested(store.identity)
            if store.header["scan"] != scan:
                raise ValueError("immutable feature manifest already exists for another selection")
            if report is not None:
                usage.update(manifest_reused=True, table_reused=True if shared else None,
                             rows_reused=store.header["unique"],
                             positions_reused=scan["budget"]["unique_positions"])
                report.update(usage)
            return store.header

    try:
        check_output(manifest)
    except FileExistsError:
        return existing()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # A separate SQLite transaction supplies an inter-process lock which the OS
    # releases on crash. No checkpoint or in-flight activation is shared.
    lock = manifest.parent / ".q35-build.sqlite"
    if shared:
        var_shared.check_path(lock)
    with closing(_writable(lock)) as owner:
        owner.execute("BEGIN EXCLUSIVE")
        if manifest.exists():
            return existing()
        encoder = load_encoder()
        check_requested(encoder.identity)
        encoder_id = fingerprint(encoder.identity)
        precision = DTYPES[encoder.identity["dtype"]]
        with tempfile.TemporaryDirectory(dir=manifest.parent) as temp:
            temp = Path(temp)
            index = temp / "index.sqlite"
            table = table_id = None
            with ExitStack() as resources:
                if shared:
                    desc, table_id, usage["table_reused"] = var_shared.publish(
                        manifest.parent, temp, encoder, encoder_id, check_library=_check_library)
                    table = var_shared.Table(manifest.parent, desc, table_id, encoder_id)
                    resources.callback(table.close)
                db = resources.enter_context(closing(_writable(index)))
                cache = resources.enter_context(closing(_Shards(manifest.parent, encoder_id, write=True,
                                                               table_id=table_id)))
                unique, logical, token_hash = _index(db, cache, plan, encoder, flags, encoder_id, precision,
                                                     table, usage)
            if token_hash != scan["budget"]["token_sha256"] or unique != scan["budget"]["unique"]:
                raise ValueError("published token selection would differ from preflight")
            header = dict(schema=SCHEMA, layout=LAYOUT, identity=encoder.identity, encoder_id=encoder_id,
                          plan_sha256=plan.fingerprint, visits=sum(flags), unique=unique, scan=scan,
                          index_sha256=digest(index), map_sha256=logical)
            if shared:
                header.update(schema=var_shared.SCHEMA, layout=var_shared.LAYOUT, table=desc, table_id=table_id)
            header["digest"] = _logical_digest(header)
            target = _index_path(manifest, header["index_sha256"])
            if shared:
                var_shared.check_path(target)
            if target.exists():
                if target.is_symlink() or digest(target) != header["index_sha256"]:
                    raise ValueError("damaged existing native index")
            else:
                os.link(index, target)
            write_json(temp/"header", header)
            if shared:
                table.verify_publication(desc["sha256"])
            os.link(temp/"header", manifest)
            if report is not None:
                report.update(usage)
            return header


class PreflightFailed(ValueError):
    def __init__(self, scan):
        self.scan = scan
        super().__init__(f"full text check failed: {scan['full']['examples']}")


class FeatureStore:
    """Content-checked worker-local read handles, no connection inherited by another process."""

    def __init__(self, manifest, plan, *, cap=CAP, required=None, verify=True, layout=None):
        self.manifest = Path(manifest).expanduser().absolute()
        if layout == "shared-e":
            var_shared.check_path(self.manifest)
        if self.manifest.is_symlink() or not self.manifest.is_file():
            raise ValueError("expected a published feature manifest")
        self.plan = plan
        header = self.header = read_json(self.manifest)
        self.layout = archive_layout(header)
        if layout is not None and layout != self.layout:
            raise ValueError("requested feature layout conflicts with immutable manifest")
        fields = {"schema", "layout", "identity", "encoder_id", "plan_sha256", "visits", "unique",
                  "scan", "index_sha256", "map_sha256", "digest"}
        if self.layout == "shared-e":
            var_shared.check_path(self.manifest)
            fields.update(("table", "table_id"))
        if (set(header) != fields or header["plan_sha256"] != plan.fingerprint
                or header["digest"] != _logical_digest(header)):
            raise ValueError("incompatible or corrupt native feature manifest")
        self.identity, self.encoder_id, self.digest = header["identity"], header["encoder_id"], header["digest"]
        check_identity(self.identity, cap)
        var_shared.check_layout(self.layout, self.identity["dtype"])
        if self.layout == "shared-e":
            var_shared.validate_descriptor(header["table"], header["table_id"], self.encoder_id)
        self.dtype = DTYPES[self.identity["dtype"]]
        self.scan = scan = header["scan"]
        if (self.encoder_id != fingerprint(self.identity) or scan["plan_sha256"] != plan.fingerprint
                or scan["ok"] is not True or scan["full"]["visits"] != len(plan)
                or scan["cap"] != cap or scan["eos"] != EOS or scan["full"]["rejected"]
                or scan["full"]["over_cap"] or scan["budget"]["unique"] != header["unique"]
                or scan["budget"]["visits"] != header["visits"]):
            raise ValueError("incompatible feature scan or extraction identity")
        self.path = _index_path(self.manifest, header["index_sha256"])
        self._pid = self._db = self._shards = self._table = None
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
            table_id = self.header.get("table_id")
            if table_id is not None:
                var_shared.check_path(self.path)
            if digest(self.path) != self.header["index_sha256"]:
                raise ValueError("native index checksum mismatch")
            try:
                if table_id is not None:
                    self._table = var_shared.Table(self.manifest.parent, self.header["table"],
                                                   table_id, self.encoder_id)
                self._db = _readonly(self.path)
                self._shards = _Shards(self.manifest.parent, self.encoder_id, table_id=table_id)
            except BaseException:
                self.close()
                raise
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
        if (_layout(length, self.dtype, self._table is not None) != (e_start, h_start, size)
                or length > self.identity["max_length"]
                or _key(self.encoder_id, text_sha, ids_sha, length, self.header.get("table_id")) != key):
            raise ValueError(f"invalid length, offset or identity for visit {visit.id}")
        return row[1:]

    def _read(self, visit, entry):
        text_sha, ids_sha, length, key, _, _, size, checksum = entry
        try:
            _, raw = self._shards.fetch(key, size, checksum)
            row = _restore(raw, length, self.dtype, self._table, visit.caption, ids_sha)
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
        if self._table is not None:
            self._table.close()
        self._pid = self._db = self._shards = self._table = None

    def __getstate__(self):
        return dict(self.__dict__, _db=None, _shards=None, _pid=None, _table=None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
