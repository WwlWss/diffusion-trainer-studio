"""Shared-E wire format, full-size publication, process boundaries and corruption controls."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
from shutil import copy2
import pickle
import sqlite3
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from mikazuki.anima_conditioning import var_features as vf, var_shared as shared, var_tokens as vt
from mikazuki.anima_conditioning.checkpoint_compat import checkpoint_runtime
from mikazuki.visit_plan import VisitPlan
from tests.shared_e_fixture import encoder
from tests.test_var_features import mixed


def _child(store, conn):
    with store, store.plan, conn:
        prior = store._pid
        value = store[1, 0]
        conn.send((prior, store._pid, sha256(vf._pack(value)).hexdigest()))


class SharedControls(unittest.TestCase):
    def test_estimates_and_break_even(self):
        for count in (1, shared.ROWS - 1, shared.ROWS, shared.ROWS + 1):
            stats = dict(unique=count, unique_positions=count, visits=count + 1)
            scan = dict(full=stats, budget=stats, cap=2048)
            old = vf.storage_report(scan)["full"]
            new = vf.storage_report(scan, "shared-e")["full"]
            self.assertEqual(old["steady_bytes"], 1024 * count + 256 * (count + 1) + 10252 * count)
            self.assertEqual(new["saved_bytes"], 5120 * (count - shared.ROWS))
            self.assertEqual(new["steady_bytes"], old["steady_bytes"] - new["saved_bytes"])
            self.assertEqual(new["peak_bytes"], new["steady_bytes"] + new["temporary_bytes"] + new["reserve_bytes"])
            self.assertEqual(new["new_table_bytes"], 1271398400)
        with self.assertRaises(ValueError):
            vf.storage_report(scan, "shared-e", table_reused=True)
        with self.assertRaises(ValueError):
            vf.storage_report(scan, "shared-e", "fp32")
        with self.assertRaises(ValueError):
            vf.storage_report(dict(scan, full=dict(stats, unique=-1)))

    def test_v1_runtime_transition_is_exact(self):
        from mikazuki.anima_runtime import _cache_key
        read_bytes = Path.read_bytes
        for eol, legacy in ((b"\n", "cbcf4de60f359486"), (b"\r\n", "b9db96c07ef7535c")):
            def read(path):
                data = read_bytes(path)
                if path.name == "anima_runtime.py":
                    return data.replace(b"\r\n", b"\n").replace(b"\n", eol)
                return data

            with patch.object(Path, "read_bytes", read):
                current = _cache_key(("q35_native_var_v1",))
            self.assertEqual(checkpoint_runtime(current, "v1"), legacy)
            self.assertEqual(checkpoint_runtime(current, "shared-e"), current)
        self.assertEqual(checkpoint_runtime("different-build", "v1"), "different-build")

    def test_preflight_rejects_before_model_and_output(self):
        enc = encoder()
        with TemporaryDirectory() as d:
            root = Path(d)
            path = root / "new" / "features.json"
            with VisitPlan(mixed(root, ["valid", "x" * 2048])) as plan:
                for opts in (dict(dtype="fp32"), dict(expected_identity=dict(enc.identity, dtype="fp32")),
                             dict(expected_identity=dict(enc.identity, revision="other"))):
                    with self.assertRaises(ValueError) as rejected:
                        vf.export_features(path, plan, enc.tokenizer, self.fail, layout="shared-e", **opts)
                    self.assertNotIsInstance(rejected.exception, vf.PreflightFailed)
                with self.assertRaises(vf.PreflightFailed):
                    vf.export_features(path, plan, enc.tokenizer, self.fail, layout="shared-e", required=[(1, 0)])
            self.assertFalse(path.parent.exists())

    def test_reject_wrong_weight_before_any_record(self):
        enc = encoder()
        with TemporaryDirectory() as d:
            root = Path(d)
            with VisitPlan(mixed(root, ["first"])) as plan:
                for tensor in (torch.empty(2, vt.WIDTH, dtype=torch.bfloat16),
                               torch.tensor(0.).expand(shared.ROWS, vt.WIDTH),
                               torch.tensor(1., dtype=torch.bfloat16, requires_grad=True).expand(shared.ROWS, vt.WIDTH),
                               torch.tensor(float("nan"), dtype=torch.bfloat16).expand(shared.ROWS, vt.WIDTH)):
                    enc.native.table.weight = tensor
                    with self.assertRaises(ValueError):
                        vf.export_features(root / "bad.json", plan, enc.tokenizer, lambda: enc, layout="shared-e")
            self.assertFalse((root / "bad.json").exists())
            self.assertFalse(list(root.glob("table-*")))
            self.assertEqual(enc.calls, 0)

    def test_invalid_ids_and_offsets_never_reach_lookup(self):
        enc = encoder()
        row = enc.encode("ab")
        ids = row["ids"].tolist()
        raw = vf._pack(row, shared=True)

        class Forbidden:
            @staticmethod
            def gather(_):
                raise AssertionError("gather before validation")

        def bad(blob, digest=vt.token_digest(ids)):
            with self.assertRaises(ValueError):
                vf._restore(blob, 3, torch.bfloat16, Forbidden(), "ab", digest)

        for first in (-1, vt.EOS, vt.RESERVED[-1], vt.VOCAB, shared.ROWS - 1, shared.ROWS, 2**31 - 1):
            blob = struct.pack("<i", first) + raw[4:]
            # Keep even the ID digest consistent where uint32 permits it.
            bad(blob, vt.token_digest([max(0, first), *ids[1:]]))
        bad(raw[:8] + struct.pack("<i", 7) + raw[12:], vt.token_digest([*ids[:2], 7]))
        bad(raw, "0" * 64)
        bad(raw[:12] + struct.pack("<ii", -1, 0) + raw[20:])
        bad(raw[:28] + struct.pack("<ii", 0, 1) + raw[36:])
        bad(raw[:-1])
        bad(raw + b"\0")
        bad(vf._pack(row))


class SharedArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root / "library" / "shared.json"
        cls.v1 = cls.path.with_name("old.json")
        cls.captions = ["ABBA", "A\n图", "ABBA", "BABA"] + ["x" * n for n in (510, 511, 512, 1789, 2047)]
        cls.planfile = mixed(cls.root, cls.captions)
        enc = encoder()
        with VisitPlan(cls.planfile) as plan:
            cls.old = vf.export_features(cls.v1, plan, enc.tokenizer, lambda: enc)
            cls.header = vf.export_features(cls.path, plan, enc.tokenizer, lambda: enc, layout="shared-e")
        cls.target = shared.table_path(cls.path.parent, cls.header["table_id"])

    def setUp(self):
        self.plan = self.enterContext(VisitPlan(self.planfile))

    def test_gather_matches_verified_rows_with_unchanged_file_stamp(self):
        # A private mapping models stale/corrupt pages without ever modifying the archive.
        with vf.FeatureStore(self.path, self.plan) as store:
            row = store[1, 0]
            offset = int(row["ids"][0]) * 2 * vt.WIDTH
            with self.target.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY) as view:
                with patch.object(store._table, "_map", view):
                    view[offset] ^= 1
                    with self.assertRaisesRegex(ValueError, "shared embedding row changed"):
                        store[1, 0]
            self.assertEqual(vf._pack(store[1, 0]), vf._pack(row))

    def test_gate_table_after_last_lookup_before_manifest_link(self):
        path = self.path.with_name("late-table-change.json")
        enc = encoder()
        before = self.target.stat()
        with self.target.open("rb") as src:
            previous = src.read(1)
        original = vf.write_json

        def change(data):
            with self.target.open("r+b") as f:
                f.write(data)
            os.utime(self.target, ns=(before.st_atime_ns, before.st_mtime_ns))

        def late(*args, **kwargs):
            original(*args, **kwargs)
            # Change even an unused row. Publication must cover the entire table.
            change(bytes([previous[0] ^ 1]))

        try:
            with patch.object(vf, "write_json", late), self.assertRaisesRegex(ValueError, "shared embedding"):
                vf.export_features(path, self.plan, enc.tokenizer, lambda: enc, layout="shared-e")
            self.assertFalse(path.exists())
            self.assertEqual(enc.calls, 0)
        finally:
            change(previous)

    def test_incomplete_copy_cannot_recreate_shards_and_ledger(self):
        index = vf._index_path(self.path, self.header["index_sha256"])
        for keep_table in (True, False):
            with self.subTest(keep_table=keep_table), TemporaryDirectory(dir=self.root) as d:
                root = Path(d)
                for old in (self.path, index):
                    os.link(old, root / old.name)
                if keep_table:
                    os.link(self.target, root / self.target.name)
                enc = encoder()
                path = root / "second.json"
                with self.assertRaisesRegex(ValueError, "existing feature index"):
                    vf.export_features(path, self.plan, enc.tokenizer, lambda: enc, layout="shared-e")
                self.assertFalse(path.exists())
                self.assertEqual(enc.calls, 0)
                self.assertFalse(list(root.glob("bindings-*.sqlite")))
                self.assertFalse(list(root.glob("shared-e-*.sqlite")))
                self.assertEqual((root / self.target.name).exists(), keep_table)

    def test_stale_bindings_and_shard_cannot_repair_a_later_index(self):
        # Restore a genuine older database snapshot with a newer index and
        # manifest. Even the *names* of all the files can match a good backup.
        with TemporaryDirectory(dir=self.root) as tmp:
            root = Path(tmp)
            good, stale = root / "current", root / "older"
            for folder in (good, stale):
                folder.mkdir()
                os.link(self.target, folder / self.target.name)
            enc = encoder()
            table_id = self.header["table_id"]

            def tag(text):
                token = enc.tokenizer.tokenize(text)
                return vf._key(self.header["encoder_id"], sha256(text.encode()).hexdigest(),
                               token.ids_sha256, token.length, table_id)[0]

            # Select an unseen caption in an existing shard on every platform.
            first = "snapshot first"
            shard = tag(first)
            later = next(s for i in range(4096) if tag(s := f"snapshot later {i}") == shard)
            pa, pb, pc = [root / name for name in ("a", "b", "c")]
            for d in (pa, pb, pc):
                d.mkdir()
            with VisitPlan(mixed(pa, [first])) as a, VisitPlan(mixed(pb, [first, later])) as b, \
                    VisitPlan(mixed(pc, [later, first])) as c:
                vf.export_features(good / "a.json", a, enc.tokenizer, lambda: enc, layout="shared-e")
                for path in good.iterdir():
                    if path != good / self.target.name:
                        copy2(path, stale / path.name)
                h = vf.export_features(good / "b.json", b, enc.tokenizer, lambda: enc, layout="shared-e")
                self.assertEqual(enc.calls, 2)
                for path in (good / "b.json", vf._index_path(good / "b.json", h["index_sha256"])):
                    copy2(path, stale / path.name)
                self.assertEqual({p.name for p in stale.iterdir()}, {p.name for p in good.iterdir()})
                with self.assertRaisesRegex(ValueError, "feature read"):
                    vf.FeatureStore(stale / "b.json", b)

                def snapshot():
                    return {p.name: vf.digest(p) for p in stale.iterdir() if p.suffix != ".bf16"}

                before = snapshot()
                dest = stale / "c.json"
                with self.assertRaisesRegex(ValueError, "existing feature index"):
                    vf.export_features(dest, c, enc.tokenizer, lambda: enc, layout="shared-e")
                self.assertEqual(enc.calls, 2)
                self.assertFalse(dest.exists())
                self.assertEqual(snapshot(), before)

    def test_v1_v2_repack_and_empty_negative(self):
        self.assertEqual(self.old["identity"], self.header["identity"])
        self.assertEqual(self.old["scan"], self.header["scan"])
        self.assertNotEqual(self.old["digest"], self.header["digest"])
        self.assertEqual(self.target.stat().st_size, 1271398400)
        with vf.FeatureStore(self.v1, self.plan) as v1, vf.FeatureStore(self.path, self.plan) as v2:
            for visit in self.plan:
                a, b = v1[visit.id], v2[visit.id]
                self.assertEqual(set(a), set(b))
                self.assertNotEqual(a["key"], b["key"])
                for k in ("length", "logical", "text_sha256"):
                    self.assertEqual(a[k], b[k])
                raw = vf._pack(a)
                self.assertEqual(raw, vf._pack(b))
                self.assertEqual(len(vf._pack(b, True)), 5132 * b["length"])
                b["e"].zero_()
                self.assertEqual(raw, vf._pack(v2[visit.id]))
            # Empty negative conditioning is EOS-only. Visit Plan still forbids blank captions.
            row = encoder().encode("")
            row["h"][0, 1] = -0.0
            restored = vf._restore(vf._pack(row, True), 1, torch.bfloat16, v2._table, "", vt.token_digest([vt.EOS]))
            self.assertEqual(vf._pack(row), vf._pack(restored))
            self.assertEqual(restored["logical"], 512)
            row = encoder().encode("x")
            row["offsets"][0].fill_(-1)
            digest = vt.token_digest(row["ids"].tolist())
            raw = vf._pack(row, True)
            self.assertEqual(vf._pack(row), vf._pack(vf._restore(raw, 2, torch.bfloat16, v2._table, "x", digest)))
            for value in (torch.nan, torch.inf):
                row["h"][0, 1] = value
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    vf._restore(vf._pack(row, True), 2, torch.bfloat16, v2._table, "x", digest)

    def test_verified_worker_pickle_reopen_and_move(self):
        with vf.FeatureStore(self.path, self.plan) as store:
            ref = sha256(vf._pack(store[1, 0])).hexdigest()
            serialized = pickle.dumps(store)
            self.assertLess(len(serialized), 65536)
            worker = pickle.loads(serialized)
            with worker, worker.plan:
                self.assertIsNone(worker._table)
                self.assertIsNone(worker._db)
                self.assertEqual(sha256(vf._pack(worker[1, 0])).hexdigest(), ref)
            for method in ("spawn", "fork") if os.name != "nt" else ("spawn",):
                ctx = mp.get_context(method)
                receiver, sender = ctx.Pipe(duplex=False)
                with receiver, sender:
                    proc = ctx.Process(target=_child, args=(store, sender))
                    proc.start()
                    try:
                        self.assertTrue(receiver.poll(120))
                        self.assertEqual(receiver.recv(), (None if method == "spawn" else os.getpid(), proc.pid, ref))
                        proc.join(30)
                        self.assertEqual(proc.exitcode, 0)
                    finally:
                        if proc.is_alive():
                            proc.terminate()
                            proc.join()
            store.close()
            self.assertEqual(sha256(vf._pack(store[1, 0])).hexdigest(), ref)
        moved = self.path.parent.with_name("relocated")
        self.path.parent.rename(moved)
        try:
            with vf.FeatureStore(moved / self.path.name, self.plan) as reopened:
                self.assertEqual(reopened.digest, self.header["digest"])
                self.assertEqual(sha256(vf._pack(reopened[1, 0])).hexdigest(), ref)
        finally:
            moved.rename(self.path.parent)

    def test_header_and_index_binding(self):
        path = self.path.with_name("bad-header.json")
        for changes in (dict(layout=vf.LAYOUT), dict(table_id="../bad"), dict(schema=vf.SCHEMA),
                        dict(table_path="elsewhere"), dict(table_id="f" * 64), dict(table=None),
                        dict(identity=dict(self.header["identity"], dtype="fp32"))):
            data = {**self.header, **changes}
            data["digest"] = vf._logical_digest(data)
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                vf.FeatureStore(path, self.plan)
        for key, value in (("rows", vt.VOCAB), ("dtype", "fp32"), ("layout", "other"),
                           ("encoder_id", "f" * 64), ("weights_sha256", "0" * 64), ("file", "../table")):
            desc = dict(self.header["table"], **{key: value})
            data = dict(self.header, table=desc, table_id=vf.fingerprint(desc))
            data["digest"] = vf._logical_digest(data)
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                vf.FeatureStore(path, self.plan)
        data = dict(self.header, **{k: self.old[k] for k in ("index_sha256", "map_sha256")})
        data["digest"] = vf._logical_digest(data)
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "identity"):
            vf.FeatureStore(path, self.plan)

    def test_subset_budget_and_unmodified_retry(self):
        enc = encoder()
        with vf.FeatureStore(self.path, self.plan, required=[(1, 0), (1, 2)]) as store:
            self.assertEqual(store.scan["budget"]["unique"], 1)
            report = vf.storage_report(store.scan, store.layout, table_verified=True, table_reused=True)
            self.assertEqual(report["budget"]["unique_positions"], 5)
            self.assertEqual(report["archive_budget"], report["full"])
            self.assertEqual(report["budget"]["new_table_bytes"], 0)
        before = self.path.read_bytes()
        for opts in (dict(required=[(1, 0)]), dict(layout="v1"),
                     dict(expected_identity=dict(enc.identity, transformers="other"))):
            with self.assertRaises(ValueError):
                vf.export_features(self.path, self.plan, enc.tokenizer, self.fail, **{"layout": "shared-e", **opts})
        self.assertEqual(before, self.path.read_bytes())
        self.assertEqual(vf.export_features(self.path, self.plan, enc.tokenizer, self.fail,
                                            layout="shared-e"), self.header)

    def test_tampered_table_or_reparse_path(self):
        original = self.target.with_suffix(".old")
        self.target.rename(original)
        try:
            for truncated in (False, True):
                if truncated:
                    self.target.write_bytes(b"x")
                with self.assertRaises((OSError, ValueError)):
                    vf.FeatureStore(self.path, self.plan, verify=False)
            self.target.unlink()
            if os.name != "nt":
                self.target.symlink_to(original)
                with self.assertRaisesRegex(ValueError, "linked"):
                    vf.FeatureStore(self.path, self.plan)
                self.target.unlink()
        finally:
            original.replace(self.target)
        with self.target.open("r+b") as stream:
            first = stream.read(1)
            try:
                stream.seek(0)
                stream.write(bytes([first[0] ^ 1]))
                stream.flush()
                with self.assertRaisesRegex(ValueError, "checksum"):
                    vf.FeatureStore(self.path, self.plan)
            finally:
                stream.seek(0)
                stream.write(first)
        link = self.root / "directory-link"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.path.parent), str(link))
        else:
            link.symlink_to(self.path.parent, target_is_directory=True)
        try:
            with self.assertRaisesRegex(ValueError, "linked"):
                vf.FeatureStore(link / self.path.name, self.plan)
            with self.assertRaisesRegex(ValueError, "linked"):
                vf.export_features(link / "new.json", self.plan, encoder().tokenizer, self.fail, layout="shared-e")
        finally:
            if os.name == "nt":
                link.rmdir()
            else:
                link.unlink()

    def test_misplaced_missing_and_corrupted_shards(self):
        with vf.FeatureStore(self.path, self.plan) as store:
            key = store[1, 0]["key"]
        path = self.path.parent / f"shared-e-{self.header['table_id']}-{key[0]}.sqlite"
        backup = path.with_suffix(".saved")
        path.rename(backup)
        try:
            enc = encoder()
            with self.assertRaisesRegex(ValueError, "missing"):
                vf.export_features(self.path.with_name("lost.json"), self.plan, enc.tokenizer, lambda: enc,
                                   layout="shared-e")
            self.assertFalse(path.exists())
            self.assertEqual(enc.calls, 0)
            other = next(path.parent.glob("shared-e-*.sqlite"))
            os.link(other, path)
            with self.assertRaisesRegex(ValueError, "misplaced"):
                vf.FeatureStore(self.path, self.plan)
            path.unlink()
        finally:
            backup.replace(path)
        with closing(sqlite3.connect(path)) as db:
            blob, checksum = db.execute("SELECT payload,content FROM records WHERE key=?", (key,)).fetchone()
            try:
                for damaged in (blob[:-1], blob[:-1] + bytes([blob[-1] ^ 1])):
                    with db:
                        db.execute("UPDATE records SET payload=?,content=? WHERE key=?",
                                   (damaged, vf._content(key, damaged), key))
                    with self.assertRaisesRegex(ValueError, "feature read"):
                        vf.export_features(self.path, self.plan, enc.tokenizer, self.fail, layout="shared-e")
            finally:
                with db:
                    db.execute("UPDATE records SET payload=?,content=? WHERE key=?", (blob, checksum, key))

    def test_cross_plan_reuse_refuses_resigned_or_deleted_row(self):
        with vf.FeatureStore(self.path, self.plan) as store:
            key = store[1, 0]["key"]
        enc = encoder()
        shard = self.path.parent / f"shared-e-{self.header['table_id']}-{key[0]}.sqlite"
        root = self.root / "reordered"
        root.mkdir()
        with VisitPlan(mixed(root, ["ABBA", "ABBA"])) as reordered, closing(sqlite3.connect(shard)) as db:
            blob, checksum = db.execute("SELECT payload,content FROM records WHERE key=?", (key,)).fetchone()
            try:
                for fault in ("resigned", "deleted"):
                    with self.subTest(fault=fault):
                        with db:
                            if fault == "deleted":
                                db.execute("DELETE FROM records WHERE key=?", (key,))
                            else:
                                # Change a finite H mantissa and recompute the shard-local checksum.
                                damaged = blob[:-2] + bytes([blob[-2] ^ 1, blob[-1]])
                                db.execute("UPDATE records SET payload=?,content=? WHERE key=?",
                                           (damaged, vf._content(key, damaged), key))
                        path = self.path.with_name(fault + ".json")
                        with self.assertRaisesRegex(ValueError, "binding"):
                            vf.export_features(path, reordered, enc.tokenizer, lambda: enc, layout="shared-e")
                        self.assertFalse(path.exists())
                        self.assertEqual(enc.calls, 0)
            finally:
                with db:
                    db.execute("INSERT OR REPLACE INTO records VALUES(?,?,?)", (key, checksum, blob))

    def test_binding_failure_rolls_back_record(self):
        root = self.root / "rollback"
        root.mkdir()
        enc = encoder()
        planfile = mixed(root, ["rollback independent commitment"])
        path = self.path.with_name("rollback.json")
        ledger = path.parent / f"bindings-{self.header['table_id']}.sqlite"
        with VisitPlan(planfile) as plan, closing(sqlite3.connect(ledger)) as db:
            db.execute("CREATE TRIGGER stop BEFORE INSERT ON bindings "
                       "BEGIN SELECT RAISE(ABORT, 'interrupted binding'); END")
            try:
                with self.assertRaisesRegex(ValueError, "interrupted binding"):
                    vf.export_features(path, plan, enc.tokenizer, lambda: enc, layout="shared-e")
                self.assertFalse(path.exists())
            finally:
                db.execute("DROP TRIGGER stop")
            usage = {}
            vf.export_features(path, plan, enc.tokenizer, lambda: enc, layout="shared-e", report=usage)
            self.assertEqual(enc.calls, 2)
            self.assertEqual(usage["rows_written"], 1)

    def test_interrupt_race_and_lookup_mismatch(self):
        where = self.root / "new-plan"
        where.mkdir()
        manifest = self.path.with_name("next.json")
        planfile = mixed(where, ["previously unseen", "interrupt", "ABBA"])
        enc = encoder()
        original = enc.encode

        def wrong(text, **opts):
            row = original(text, **opts)
            row["e"][0, 0] = -42
            return row

        def interrupt(text, **opts):
            if text == "interrupt":
                raise InterruptedError
            return original(text, **opts)

        def publish(_):
            usage = {}
            with VisitPlan(planfile) as plan:
                header = vf.export_features(manifest, plan, enc.tokenizer, lambda: enc,
                                            layout="shared-e", report=usage)
            return header, usage

        with patch.object(enc, "encode", wrong), self.assertRaisesRegex(ValueError, "lookup"):
            publish(None)
        with patch.object(enc, "encode", interrupt), self.assertRaises(InterruptedError):
            publish(None)
        self.assertFalse(manifest.exists())
        self.assertEqual(enc.calls, 2)
        with ThreadPoolExecutor(2) as pool:
            (a, one), (b, two) = pool.map(publish, range(2))
        self.assertEqual(a, b)
        self.assertEqual(a["table_id"], self.header["table_id"])
        self.assertEqual(enc.calls, 3)
        self.assertEqual(sorted(r["rows_written"] for r in (one, two)), [0, 1])
        self.assertEqual(sorted(r["rows_reused"] for r in (one, two)), [2, 3])
        self.assertEqual(len(list(manifest.parent.glob("table-*.bf16"))), 1)
