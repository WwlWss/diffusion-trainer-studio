"""Synthetic approved text only. No image file needs to exist."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from mikazuki.anima_conditioning.features import (
    FeatureStore, canonical, check_output, digest, export_features, export_native, fingerprint,
    import_split, read_json, read_split, write_json,
)


def lines(path, rows):
    path.write_bytes("".join(canonical(r) + "\n" for r in rows).encode())
    return digest(path)


def mock_encode(batch):
    for key, text in batch:
        size = len(text) + 1
        yield dict(ids=torch.tensor([1] * len(text) + [2]), e=torch.ones(size, 2560),
                   h=torch.full((size, 2560), float(size)),
                   offsets=torch.full((size, 2), -1), truncated=False)


class Features(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = self.d = Path(tmp.name)
        self.source, self.split, self.out = d / "input", d / "split", d / "native"
        self.identity = dict(eos_token_id=2, reserved_ids=[2], layer=32)
        self.rows = [dict(key=k, caption=t, split=s, family=g, trusted=True)
                     for k, t, s, g in [("a", "@_@, score 7", "train", "g"),
                                        ("b", "best quality", "train", "g"),
                                        ("c", "@_@, score 7", "train", "g"),
                                        ("d", "red", "dev", "other"),
                                        ("blank", "", "calibration", "null")]]

    def prepare(self, **kw):
        return import_split(self.source, self.split, selection_sha256=lines(self.source, self.rows), **kw)

    def test_offline_commands_fail_before_model_loading(self):
        from tools.anima_condition_distill import run
        checksum = lines(self.source, self.rows)
        args = ["split", "--selection", str(self.source), "--out", str(self.split),
                "--selection-sha256", checksum]
        with patch("os.environ", dict(os.environ, WORLD_SIZE="2")), self.assertRaisesRegex(ValueError, "single-process"):
            run(args)
        with self.assertRaises(ValueError):
            run(args + ["--train_qwen3_text_encoder"])
        self.assertFalse(self.split.exists())
        self.assertEqual(run(args)["counts"]["train"], 3)
        export_native(self.split, self.out, self.identity, mock_encode)
        with patch("tools.anima_condition_distill.anima", side_effect=AssertionError), self.assertRaisesRegex(
                ValueError, "feature contract"):
            run(["doctor", "--split", str(self.split), "--native", str(self.out)])

    def test_verified_mixed_plan_same_image_two_captions_and_two_sizes_one_text(self):
        visits = []
        for i, r in enumerate(self.rows[:3]):
            r["visit"] = [1, i]
            visits.append(dict(cycle=1, pos=i, image="same.png", root="L" if i < 2 else "H", caption=r["caption"]))
        plan = self.d / "plan"
        write_json(plan, dict(format="dts.visit_plan", version=2, source_variant="mixed",
                              cycle_counts=[3], roots={"L": "low", "H": "high"},
                              root_variants={"L": "1024", "H": "1536"}, visits="visits.jsonl",
                              visits_sha256=lines(self.d / "visits.jsonl", visits)))
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.prepare(plan=plan, plan_sha256="0" * 64)
        self.rows[1]["caption"] += " "
        with self.assertRaisesRegex(ValueError, "caption"):
            self.prepare(plan=plan, plan_sha256=digest(plan))
        self.rows[1]["caption"] = visits[1]["caption"]
        self.prepare(plan=plan, plan_sha256=digest(plan))
        info = export_native(self.split, self.out, self.identity, mock_encode, shard_size=3, batch_size=2)
        self.assertEqual((info["rows"], info["unique"], len(info["files"])), (5, 4, 2))
        split = read_split(self.split)
        store = FeatureStore(self.out, "native", split)
        self.assertEqual(store.index["a"]["ref"], store.index["c"]["ref"])
        self.assertNotEqual(store.index["a"]["ref"], store.index["b"]["ref"])
        self.assertEqual(store["blank"]["ids"].tolist(), [2])
        self.assertNotEqual(store.encoder_id, fingerprint(dict(self.identity, layer=24)))
        with self.assertRaises(ValueError):
            FeatureStore(self.out, "teacher", split)
        with self.assertRaises(FileExistsError):
            export_native(self.split, self.out, self.identity, mock_encode)
        (self.out / store.index["a"]["file"]).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "changed"):
            store["a"]
        with self.assertRaisesRegex(ValueError, "digest"):
            FeatureStore(self.out, "native", split)

    def test_leakage_mapping_and_publication(self):
        for bad in (dict(family="g"), dict(teacher="best quality"), dict(pair="absent"),
                    dict(key="b"), dict(visit=[1, 2]), dict(trusted="false")):
            before = self.rows[3]
            self.rows[3] = dict(before, **bad)
            with self.assertRaises(ValueError):
                self.prepare()
            self.rows[3] = before
        with self.assertRaises(ValueError):
            check_output(Path(__file__).resolve().parent / "private")
        self.prepare()
        with self.assertRaisesRegex(ValueError, "selection"):
            import_split(self.source, self.out, selection_sha256="bad")
        with self.assertRaises(ValueError):
            export_native(self.split, self.out, self.identity, lambda batch: [])
        self.assertFalse(self.out.exists())
        (self.split / "selection.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            read_split(self.split)

    def test_effective_prefix_overlap_across_shards(self):
        # Different text tails are invisible after token 511.
        self.rows[0]["caption"] = "a" * 511 + "b"
        self.rows[3]["caption"] = "a" * 511 + "c"
        self.prepare()

        def truncate(batch):
            for key, text in batch:
                row = next(mock_encode([(key, text[:511])]))
                yield dict(row, truncated=len(text) > 511)

        with self.assertRaisesRegex(ValueError, "cross partitions"):
            export_native(self.split, self.out, self.identity, truncate, shard_size=1)
        self.assertFalse(self.out.exists())
        # A previously generated archive with these IDs must also be rejected.
        with patch("mikazuki.anima_conditioning.features._check_effective_inputs"):
            export_native(self.split, self.out, self.identity, truncate, shard_size=1)
        with self.assertRaisesRegex(ValueError, "cross partitions"):
            FeatureStore(self.out, "native", read_split(self.split))

    def test_collapsed_trusted_pair_rejected(self):
        self.rows[0].update(pair="p", caption="ab")
        self.rows[1].update(pair="p", caption="cd")
        self.prepare()
        with self.assertRaisesRegex(ValueError, "contrast collapsed"):
            export_native(self.split, self.out, self.identity, mock_encode)
        self.assertFalse(self.out.exists())

    def test_disabled_pair_and_repeated_visits_allowed(self):
        self.rows[0].update(pair="p", caption="ab")
        self.rows[1].update(pair="p", caption="cd", pair_trusted=False)
        self.prepare()
        export_native(self.split, self.out, self.identity, mock_encode)
        FeatureStore(self.out, "native", read_split(self.split))

    def teacher_archive(self, duplicate):
        def encode(batch):
            for key, _ in batch:
                # Identical T5 IDs can still have different Qwen3 context.
                value = 1 if key in duplicate else {"a": 2, "b": 3, "d": 4, "blank": 5}[key]
                yield dict(t5_ids=torch.tensor([2]), x=torch.zeros(1, 1024),
                           c=torch.full((1, 1024), value, dtype=torch.bfloat16),
                           offsets=torch.full((1, 2), -1), truncated=True,
                           truncation={"qwen3": True, "t5": True})
        export_features(self.split, self.out, {}, encode, kind="teacher", shard_size=1, batch_size=1)

    def test_same_teacher_condition_crosses_shards_and_partitions(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "effective teacher conditions cross partitions"):
            self.teacher_archive("ad")
        self.assertFalse(self.out.exists())
        # Recreate an older archive that predates the teacher check.
        with patch("mikazuki.anima_conditioning.features._check_effective_inputs"):
            self.teacher_archive("ad")
        with self.assertRaisesRegex(ValueError, "effective teacher conditions cross partitions"):
            FeatureStore(self.out, "teacher", read_split(self.split))

    def test_same_teacher_condition_in_trusted_pair(self):
        for row in self.rows[:2]:
            row.update(pair="contrast")
        self.prepare()
        with self.assertRaisesRegex(ValueError, "contrast collapsed.*teacher"):
            self.teacher_archive("ab")
        self.assertFalse(self.out.exists())
        with patch("mikazuki.anima_conditioning.features._check_effective_inputs"):
            self.teacher_archive("ab")
        with self.assertRaisesRegex(ValueError, "contrast collapsed.*teacher"):
            FeatureStore(self.out, "teacher", read_split(self.split))

    def test_distinct_condition_despite_same_t5_ids(self):
        for row in self.rows[:2]:
            row.update(pair="contrast")
        self.prepare()
        self.teacher_archive("")
        store = FeatureStore(self.out, "teacher", read_split(self.split))
        self.assertTrue(torch.equal(store["a"]["t5_ids"], store["b"]["t5_ids"]))
        self.assertFalse(torch.equal(store["a"]["c"], store["b"]["c"]))

    def test_ordinary_shared_teacher_and_disabled_pair(self):
        self.rows[0].update(pair="contrast")
        self.rows[1].update(pair="contrast", pair_trusted=False)
        self.rows[3].update(trusted=False)
        self.prepare()
        self.teacher_archive("ab")
        store = FeatureStore(self.out, "teacher", read_split(self.split))
        self.assertNotIn("d", store.index)
        self.assertEqual(store.index["a"]["ref"], store.index["c"]["ref"])

    def test_teacher_signature_respects_zero_padding_and_precision(self):
        from mikazuki.anima_conditioning.features import _teacher_signature
        c = torch.ones(1, 1024, dtype=torch.bfloat16)
        padded = torch.cat([c.float(), torch.full((1, 1024), -0.)])
        self.assertEqual(_teacher_signature(c, 1), _teacher_signature(padded, 2))
        self.assertTrue(padded[1].signbit().all())
        padded[1, 1] = 1e-8
        self.assertNotEqual(_teacher_signature(c, 1), _teacher_signature(padded, 2))

    def test_corrupt_tensor_and_index(self):
        self.prepare()
        def bad(batch):
            for r in mock_encode(batch):
                r["h"][0, 0] = torch.nan
                yield r
        with self.assertRaisesRegex(ValueError, "non-finite"):
            export_native(self.split, self.out, self.identity, bad)
        export_native(self.split, self.out, self.identity, mock_encode)
        index = self.out / "index.jsonl"
        index.write_bytes(index.read_bytes().replace(b'"a"', b'"x"'))
        with self.assertRaisesRegex(ValueError, "digest"):
            FeatureStore(self.out, "native", read_split(self.split))

    def test_jsonl_preserves_unicode_line_separators(self):
        self.rows[1].update(key="b\u2028b", caption="a\u2028b\u0085c\u2029d")
        self.prepare()
        split = read_split(self.split)
        self.assertEqual(split.rows, self.rows)
        export_native(self.split, self.out, self.identity, mock_encode)
        store = FeatureStore(self.out, "native", split)
        self.assertEqual(store["b\u2028b"]["ids"].numel(), 8)

    def test_visit_revalidation_on_read(self):
        self.prepare()
        manifest = self.split / "manifest.json"
        info = read_json(manifest)
        info.update(plan_id="a"*64, plan_sha256="b"*64)
        for visit in ([True, 0], [1, -1], [0, 1], [1, 2, 3], [1, 0]):
            rows = [dict(r) for r in self.rows]
            rows[0]["visit"], rows[1]["visit"] = [1, 0], visit
            info["selection_sha256"] = lines(self.split / "selection.jsonl", rows)
            manifest.write_bytes(canonical(info).encode())
            with self.assertRaisesRegex(ValueError, "visit"):
                read_split(self.split)
        rows[1]["visit"] = [1, 1]
        info["selection_sha256"] = lines(self.split / "selection.jsonl", rows)
        for key in ("plan_id", "plan_sha256"):
            manifest.write_bytes(canonical(dict(info, **{key: None})).encode())
            with self.assertRaisesRegex(ValueError, "pinned plan"):
                read_split(self.split)

    def test_native_policy_and_dtype_rejections(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, "precision"):
            export_native(self.split, self.out, dict(self.identity, dtype="bf16"), mock_encode)
        for problem in ("blank", "truncation", "EOS"):
            def invalid(batch):
                for key, text in batch:
                    row = next(mock_encode([(key, text or "a" if problem == "blank" else text)]))
                    if problem == "truncation":
                        row["truncated"] = True
                    elif problem == "EOS" and text:
                        row["offsets"][-1] = torch.tensor([0, 1])
                    yield row
            with self.assertRaisesRegex(ValueError, problem):
                export_native(self.split, self.out, self.identity, invalid)
            self.assertFalse(self.out.exists())

    def test_archive_consistency_before_reading_any_row(self):
        self.prepare()
        split = read_split(self.split)
        info = export_native(self.split, self.out, self.identity, mock_encode)
        manifest = self.out / "manifest.json"
        for change in (dict(unique=999), dict(rows=999), dict(truncated=1), dict(lengths={"1": 999}),
                       dict(files={**info["files"], "000001.safetensors": "a"*64})):
            manifest.write_bytes(canonical(dict(info, **change)).encode())
            with self.assertRaisesRegex(ValueError, "manifest"):
                FeatureStore(self.out, "native", split)
        index = self.out / "index.jsonl"
        entries = [json.loads(line) for line in index.read_bytes().splitlines()]
        entries[2]["length"] += 1  # Same text as first row.
        info["index"] = lines(index, entries)
        manifest.write_bytes(canonical(info).encode())
        with self.assertRaisesRegex(ValueError, "repeated text"):
            FeatureStore(self.out, "native", split)
