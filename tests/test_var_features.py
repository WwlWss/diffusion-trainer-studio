"""Stage 1 synthetic Visit Plan scans, append-only records and read-only training lookups."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import pickle
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from mikazuki.anima_conditioning import var_features as vf
from mikazuki.anima_conditioning import var_tokens as vt
from mikazuki.visit_plan import VisitPlan
from tests.test_visit_plan import make_plan, write
from tests.var_feature_fixture import build_synthetic, synthetic_encoder
from tools import anima_var_features as cli


def mixed(root, captions):
    records = [dict(cycle=1, pos=i, root=("low", "high", "other")[i % 3], image="same.png", caption=caption)
               for i, caption in enumerate(captions)]
    return write(root, records, dict(
        format="dts.visit_plan", version=2, source_variant="mixed", visits="visits.jsonl",
        roots={"low": "missing-A", "high": "missing-B", "other": "missing-C"},
        cycle_counts=[len(records)], root_variants={"low": "1024", "high": "1536", "other": "1024"},
    ))


class StageOne(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "新 目录" / "features.json"

    def plan(self, captions):
        plan = VisitPlan(mixed(self.root, captions))
        self.addCleanup(plan.close)
        return plan

    def test_scan_only_no_images_model_or_publication(self):
        samples = ["abc", "abc", "@_@ 中文\n ", "a"*512, "b"*1789, "c"*2047, "d"*2048]
        plan = self.plan(samples)
        tok = synthetic_encoder().tokenizer
        before = sorted(self.root.rglob("*"))
        with patch.object(VisitPlan, "locate", side_effect=AssertionError), \
                patch.object(cli, "snapshot_tokenizer", return_value=tok), \
                patch.object(cli.VariableEncoder, "from_local", side_effect=AssertionError) as load:
            argv = ["--model", "fake", "--plan", str(plan.manifest)]
            for action in ("check", "extract"):
                output = io.StringIO()
                extras = ["--manifest", str(self.manifest)] if action == "extract" else []
                with redirect_stdout(output):
                    self.assertEqual(cli.main([action, *argv, *extras]), 3)
                self.assertNotIn("中文", output.getvalue())
                self.assertNotIn(str(self.root), output.getvalue())
                report = json.loads(output.getvalue())
                self.assertFalse(report["ok"])
                self.assertIsNone(report["verified"]["image_metadata"])
                stats = report["full"]
                self.assertEqual((stats["visits"], stats["unique"], stats["rejected"]), (7, 6, 1))
                self.assertEqual((stats["over_512"], stats["over_cap"]), (4, 1))
                self.assertEqual(stats["variants"]["1536"]["visits"], 2)
                self.assertEqual(stats["cycles"]["1"]["L"]["p50"], 513)
                self.assertEqual(stats["L"]["max"], 2049)
                self.assertEqual(stats["examples"], [dict(cycle=1, pos=6, n=2048, L=2049, cap=2048, reason="overflow")])
                self.assertEqual(stats["estimated_bytes"]["e_h_bf16"], stats["unique_positions"] * 10240)
                self.assertEqual(stats["truncated"] + stats["skipped"] + stats["rewritten"], 0)
            load.assert_not_called()
        self.assertEqual(before, sorted(self.root.rglob("*")))
        with self.assertRaises(vf.PreflightFailed):
            vf.export_features(self.manifest, plan, tok, lambda: self.fail("opened model"), required=[(1, 0)])

    def test_short_budget_reuse_and_worker_reopen(self):
        plan = self.plan(["x"*512+"a", "x"*512+"a", "x"*512+"b", "abc"])
        enc = synthetic_encoder()
        required = [(1, 0), (1, 1), (1, 2)]
        header = vf.export_features(self.manifest, plan, enc.tokenizer, lambda: enc, required=required)
        self.assertEqual(enc.calls, 2)
        self.assertEqual((header["scan"]["full"]["unique"], header["scan"]["budget"]["unique"]), (3, 2))
        with self.assertRaisesRegex(ValueError, "absent"):
            vf.FeatureStore(self.manifest, plan)
        with vf.FeatureStore(self.manifest, plan, required=required) as store:
            self.assertEqual(store.length((1, 2)), 514)
            a, dup, b = [store[key] for key in required]
            self.assertEqual(a["key"], dup["key"])
            self.assertNotEqual(a["key"], b["key"])
            self.assertTrue(torch.equal(a["e"], dup["e"]))
            self.assertFalse(torch.equal(a["h"], b["h"]))
            with pickle.loads(pickle.dumps(store)) as worker:
                self.assertIsNone(worker._db)
                self.assertTrue(torch.equal(worker[(1, 2)]["h"], b["h"]))
                worker.close()
                worker.close()
                self.assertTrue(torch.equal(worker[(1, 0)]["e"], a["e"]))
                self.assertNotEqual(worker._db, store._db)
                with self.assertRaises(sqlite3.OperationalError):
                    worker._db.execute("DELETE FROM visits")
                worker.plan.close()
        old = {p: vf.digest(p) for p in self.manifest.parent.glob("features-*.sqlite")}
        path = self.manifest.with_name("all.json")
        vf.export_features(path, plan, enc.tokenizer, lambda: enc)
        self.assertEqual(enc.calls, 3)
        self.assertLessEqual(len(old), 2)
        with vf.FeatureStore(path, plan) as store:
            self.assertTrue(torch.equal(store[(1, 0)]["e"], a["e"]))
        with self.assertRaisesRegex(ValueError, "cap"):
            vf.FeatureStore(path, plan, cap=1024)
        relocated = self.root / "moved"
        shutil.copytree(path.parent, relocated)
        with vf.FeatureStore(relocated / path.name, plan) as relocated_store:
            self.assertEqual(relocated_store.digest, store.digest)
        plan.close()
        altered = self.plan(["x"*512+"c", "x"*512+"a", "x"*512+"b", "abc"])
        with self.assertRaisesRegex(ValueError, "manifest"):
            vf.FeatureStore(path, altered)
        vf.export_features(path.with_name("tail.json"), altered, enc.tokenizer, lambda: enc)
        self.assertEqual(enc.calls, 4)

    def test_smaller_reader_cannot_republish_a_full_manifest(self):
        plan = self.plan(["a", "b", "a", "c"])
        enc = synthetic_encoder()
        saved = vf.export_features(self.manifest, plan, enc.tokenizer, lambda: enc)
        before = vf.digest(self.manifest)
        required = [(1, 2), (1, 0)]
        with vf.FeatureStore(self.manifest, plan, required=required) as store:
            self.assertEqual(store.header, saved)
            self.assertEqual(store.scan["budget"]["unique"], 1)
            self.assertEqual(store.scan["budget"]["visits"], 2)
            self.assertEqual(store.scan["archive_budget"]["visits"], 4)
        with self.assertRaisesRegex(ValueError, "another selection"):
            vf.export_features(self.manifest, plan, enc.tokenizer, lambda: enc, required=required)
        self.assertEqual(vf.digest(self.manifest), before)
        self.assertEqual(enc.calls, 3)

    def test_interruption_concurrency_and_deduplication(self):
        plan = self.plan(["abc", "def", "abc", "ghi"])
        enc = synthetic_encoder()
        real = enc.encode

        def interrupt(text, **kwargs):
            if text == "def":
                raise InterruptedError()
            return real(text, **kwargs)

        with patch.object(enc, "encode", side_effect=interrupt), self.assertRaises(InterruptedError):
            vf.export_features(self.manifest, plan, enc.tokenizer, lambda: enc)
        self.assertFalse(self.manifest.exists())
        self.assertEqual(enc.calls, 1)
        # A lookup for the interrupted text may have created an empty
        # second shard. Directory enumeration has no guaranteed order.
        row = enc.tokenizer.tokenize("abc")
        encoder_id = vf.fingerprint(enc.identity)
        key = vf._key(encoder_id, row.text_sha256, row.ids_sha256, row.length)
        shard = self.manifest.parent / f"features-{encoder_id}-{key[0]}.sqlite"
        with closing(vf._readonly(shard)) as db:
            first = db.execute("SELECT key,content,payload FROM records WHERE key=?", (key,)).fetchone()
        self.assertIsNotNone(first)

        def worker(_):
            with VisitPlan(plan.manifest) as current:
                return vf.export_features(self.manifest, current, enc.tokenizer, lambda: enc)

        with ThreadPoolExecutor(2) as pool:
            left, right = pool.map(worker, range(2))
        self.assertEqual(left, right)
        self.assertEqual(enc.calls, 3)
        with closing(vf._readonly(shard)) as db:
            self.assertEqual(first, db.execute("SELECT key,content,payload FROM records WHERE key=?",
                                                (first[0],)).fetchone())
        self.assertEqual(len(list(self.manifest.parent.glob("index-*.sqlite"))), 1)

    def test_bad_payload_wrong_binding_offset_index_count_and_legacy(self):
        plan = self.plan(["first", "other"])
        with build_synthetic(self.manifest, plan) as store:
            a, b = store[(1, 0)], store[(1, 1)]
            index, header = store.path, store.header
        shard = next(index.parent.glob(f"features-*-{a['key'][0]}.sqlite"))
        second = next(index.parent.glob(f"features-*-{b['key'][0]}.sqlite"))
        with closing(sqlite3.connect(second)) as db:
            wrong = db.execute("SELECT payload FROM records WHERE key=?", (b["key"],)).fetchone()[0]
        with closing(sqlite3.connect(shard)) as db:
            key = a["key"]
            raw = db.execute("SELECT payload FROM records WHERE key=?", (key,)).fetchone()[0]
            for payload in (raw[:-1], wrong):
                with db:
                    db.execute("UPDATE records SET payload=?,content=? WHERE key=?",
                               (payload, vf._content(key, payload), key))
                with self.assertRaisesRegex(ValueError, "feature read"):
                    vf.FeatureStore(self.manifest, plan)
            with db:
                db.execute("UPDATE records SET payload=?,content=? WHERE key=?", (raw, vf._content(key, raw), key))
        with vf.FeatureStore(self.manifest, plan):
            pass
        data = shard.read_bytes()
        shard.unlink()
        with self.assertRaisesRegex(ValueError, "feature read"):
            vf.FeatureStore(self.manifest, plan)
        shard.write_bytes(data)
        for field, wrong in (("schema", "legacy"), ("plan_sha256", "foreign"), ("unique", 1)):
            bad = dict(header, **{field: wrong})
            bad["digest"] = vf._logical_digest(bad)
            self.manifest.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                vf.FeatureStore(self.manifest, plan)
        self.manifest.write_text(json.dumps(header))
        with closing(sqlite3.connect(index)) as db, db:
            db.execute("UPDATE items SET h_start=h_start+1")
            logical = vf._map_digest(db)
        with self.assertRaisesRegex(ValueError, "index checksum"):
            vf.FeatureStore(self.manifest, plan)
        # Even with locally recomputed checksums, wrong physical offsets are illegal.
        altered = dict(header, index_sha256=vf.digest(index), map_sha256=logical)
        altered["digest"] = vf._logical_digest(altered)
        index.rename(vf._index_path(self.manifest, altered["index_sha256"]))
        self.manifest.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "offset"):
            vf.FeatureStore(self.manifest, plan)

    def test_real_cli_toml_budget_and_no_implicit_extraction(self):
        plan = make_plan(self.root, counts=(9,))
        cfg = self.root / "小 试.toml"
        cfg.write_text(
            f'condition_type="q35_native_var_v1"\nvisit_plan_config="{plan.as_posix()}"\n'
            f'q35_feature_manifest="{self.manifest.as_posix()}"\nq35_adapter_manifest="adapter.json"\n'
            'parameter_policy_config="component.json"\nresolution="64,64"\nenable_bucket=true\n'
            'min_bucket_reso=32\nmax_bucket_reso=128\nbucket_reso_steps=32\nseed=57\n'
            'train_batch_size=1\ngradient_accumulation_steps=1\nmax_train_steps=1\n',
            encoding="utf-8",
        )
        argv = ["--config", str(cfg), "--world-size", "2", "--plan", str(plan)]
        model_args = ["--model", "dummy"]
        manifest_args = ["--manifest", str(self.manifest)]
        enc = synthetic_encoder()
        with patch.object(cli, "snapshot_tokenizer", return_value=enc.tokenizer), \
                patch.object(cli, "_verify_reuse") as retry, \
                patch.object(cli.VariableEncoder, "from_local", return_value=enc) as load:
            report = cli.run(["check", *argv, *model_args])
            self.assertEqual(report["full"]["visits"], 9)
            self.assertLessEqual(report["budget"]["visits"], 2)
            self.assertEqual(report["verified"]["buckets"], True)
            self.assertFalse(self.manifest.exists())
            with self.assertRaises(ValueError):
                cli.run(["verify", *argv, *manifest_args])
            load.assert_not_called()
            results = [cli.run(["extract", *argv, *manifest_args, *model_args]) for _ in range(2)]
            results.append(cli.run(["verify", *argv, *manifest_args]))
            load.assert_called_once()
            retry.assert_called_once()
            self.assertEqual(len({row["digest"] for row in results}), 1)
            for extra in (["--cap", "512"], ["--model", "again"], ["--plan", str(plan)]):
                with self.assertRaises(ValueError):
                    cli.run(["check", *argv, *model_args, *extra])

    def test_cli_shared_e_estimates_and_invalid_options_do_not_touch_weights_or_images(self):
        plan = self.plan(["abc", "abc", "中\n文"])
        before = sorted(self.root.rglob("*"))
        argv = ["--plan", str(plan.manifest), "--model", "metadata"]
        shared = ["--layout", "shared-e"]
        with patch.object(VisitPlan, "locate", side_effect=AssertionError), \
                patch.object(cli, "snapshot_tokenizer", return_value=synthetic_encoder().tokenizer) as tokenize, \
                patch.object(cli.qwen_loader, "_weight_files", side_effect=AssertionError), \
                patch.object(cli.VariableEncoder, "from_local", side_effect=AssertionError):
            for args in (["check", *shared, "--dtype", "fp32"],
                         ["extract", *shared, "--dtype", "fp32", "--manifest", str(self.manifest)],
                         ["check", *shared, "--layout=v1"], ["check", "--layout=unknown"]):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    cli.run([*args, *argv])
            tokenize.assert_not_called()
            default = cli.run(["check", *argv])
            self.assertEqual(default["layout"], "v1")
            fp32 = cli.run(["check", *argv, "--dtype", "fp32"])
            self.assertEqual(fp32["storage"]["full"]["h_bytes"], 8 * 2560 * 4)
            estimate = cli.run(["check", *argv, *shared])
            self.assertEqual(estimate["full"], default["full"])
            self.assertIsNone(estimate["verified"]["features"])
            self.assertNotIn("extraction", estimate)
            storage = estimate["storage"]
            self.assertFalse(storage["table_verified"])
            self.assertIsNone(storage["table_reused"])
            self.assertEqual(storage["budget"], storage["full"])
            scope = storage["full"]
            self.assertEqual((scope["visits"], scope["unique"], scope["unique_positions"]), (3, 2, 8))
            self.assertEqual(scope["h_bytes"], 8 * 2560 * 2)
            self.assertEqual(scope["table_bytes"], 248320 * 2560 * 2)
            self.assertEqual(scope["saved_bytes"], scope["h_bytes"] - scope["table_bytes"])
            self.assertLess(scope["saved_bytes"], 0)
        self.assertEqual(before, sorted(self.root.rglob("*")))

    def test_cli_shared_e_publish_retry_verify_and_layout_conflict(self):
        from tests.shared_e_fixture import encoder

        plan = self.plan(["a", "a", "b" * 512])
        archive = ["--manifest", str(self.manifest), "--plan", str(plan.manifest)]
        extract = ["extract", *archive, "--model", "snapshot"]
        verify = ["verify", *archive]
        shared = ["--layout", "shared-e"]
        enc = encoder()
        with patch.object(cli, "snapshot_tokenizer", return_value=enc.tokenizer), \
                patch.object(cli.VariableEncoder, "from_local", return_value=enc) as load, \
                patch.object(cli, "_verify_reuse") as retry:
            first = cli.run([*extract, *shared])
            before = self.manifest.read_bytes()
            self.assertEqual(first["layout"], "shared-e")
            self.assertTrue(first["storage"]["table_verified"])
            self.assertFalse(first["storage"]["table_reused"])
            self.assertEqual(first["extraction"]["rows_written"], 2)
            self.assertEqual(first["extraction"]["rows_reused"], 0)
            for conflict in (extract, [*extract, "--layout=v1"], [*verify, "--layout=v1"]):
                with self.subTest(conflict=conflict), self.assertRaisesRegex(ValueError, "layout"):
                    cli.run(conflict)
            second = cli.run([*extract, *shared])
            self.assertTrue(second["extraction"]["manifest_reused"])
            self.assertTrue(second["storage"]["table_reused"])
            self.assertEqual(second["storage"]["budget"]["new_table_bytes"], 0)
            self.assertEqual(second["extraction"]["rows_written"], 0)
            self.assertEqual(second["extraction"]["rows_reused"], 2)
            self.assertEqual(second["digest"], first["digest"])
            retry.assert_called_once()
            load.assert_called_once()
        with patch.object(cli, "snapshot_tokenizer", side_effect=AssertionError), \
                patch.object(cli.VariableEncoder, "from_local", side_effect=AssertionError):
            auto = cli.run(verify)
            self.assertEqual(cli.run([*verify, *shared]), auto)
            self.assertEqual(auto["layout"], "shared-e")
            self.assertEqual(auto["digest"], first["digest"])
            self.assertTrue(auto["storage"]["table_verified"])
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_cli_retry_requires_same_weights_index_runtime_and_dtype(self):
        model = self.root / "snapshot"
        model.mkdir()
        shard = model / "one.safetensors"
        shard.write_bytes(b"fake shard")
        index = model / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"one": shard.name}}))
        plan = self.plan(["caption"])
        archive = ["--manifest", str(self.manifest), "--plan", str(plan.manifest)]
        args = ["extract", *archive, "--model", str(model)]
        versions = dict.fromkeys(("torch", "tokenizers", "transformers"), "synthetic")
        with patch.object(vt, "WEIGHTS_SHA256", vt.loader._group_hash([shard, index])), \
                patch.object(cli, "_runtime_versions", return_value=versions):
            enc = synthetic_encoder()
            with patch.object(cli, "snapshot_tokenizer", return_value=enc.tokenizer), \
                    patch.object(cli.VariableEncoder, "from_local", return_value=enc) as load:
                result = cli.run(args)
                frozen = self.manifest.read_bytes()
                self.assertEqual(cli.run(args), result)

                def refuse(argv, expected):
                    output = io.StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(cli.main(argv), 2)
                    report = json.loads(output.getvalue())
                    self.assertFalse(report["ok"])
                    self.assertIn(expected, report["message"])
                    self.assertNotIn(str(self.root), report["message"])
                    self.assertEqual(self.manifest.read_bytes(), frozen)

                refuse([*args, "--dtype", "fp32"], "dtype")
                refuse([*args[:-1], str(self.root / "missing")], "missing")
                with patch.dict(versions, torch="different"):
                    refuse(args, "environment")
                shard.write_bytes(b"different")
                refuse(args, "weights")
                shard.write_bytes(b"fake shard")
                index.write_text(index.read_text() + " ")
                refuse(args, "weights")
                shard.unlink()
                refuse(args, "missing")
                self.assertEqual(cli.run(["verify", *archive])["digest"], result["digest"])
                load.assert_called_once()

    def test_nonfinite_and_wrong_precision_prevent_publication(self):
        plan = self.plan(["first"])
        enc = synthetic_encoder()
        for key in ("e", "h"):
            row = enc.encode("first")
            row[key][-1] = torch.inf
            with patch.object(enc, "encode", return_value=row), self.assertRaisesRegex(ValueError, "non-finite"):
                vf.export_features(self.manifest, plan, enc.tokenizer, lambda: enc)
            self.assertFalse(self.manifest.exists())
            row[key] = torch.ones_like(row[key]).float()
            with patch.object(enc, "encode", return_value=row), self.assertRaisesRegex(ValueError, "invalid"):
                vf.export_features(self.manifest, plan, enc.tokenizer, lambda: enc)
            self.assertFalse(self.manifest.exists())
