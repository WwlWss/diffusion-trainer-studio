"""Synthetic approved text only. No image file needs to exist."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from mikazuki.anima_conditioning.features import (
    FeatureStore, canonical, check_output, digest, export_native, fingerprint,
    import_split, read_split, write_json,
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
        with patch.dict(os.environ, WORLD_SIZE="2"), self.assertRaisesRegex(ValueError, "single-process"):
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
