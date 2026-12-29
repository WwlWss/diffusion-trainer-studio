"""Synthetic tests for mixed-source (version 2) Visit Plans. Anima is the supported backend."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from mikazuki.visit_plan import VisitPlan, VisitSchedule, BucketSettings, preflight, validate_config


def _first_item(items):
    """Module-level (picklable) collate for a single-item DataLoader batch."""
    return items[0]


def write(path, records, manifest):
    raw = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in records)
    (path / "visits.jsonl").write_bytes(raw)
    manifest["visits_sha256"] = sha256(raw).hexdigest()
    dst = path / "plan.json"
    dst.write_text(json.dumps(manifest), encoding="utf-8")
    return dst


def mixed_config(path):
    return dict(visit_plan_config=str(path), resolution="1536", enable_bucket=True, bucket_no_upscale=True,
                min_bucket_reso=256, max_bucket_reso=1536, bucket_reso_steps=32, seed=7,
                train_batch_size=1, gradient_accumulation_steps=1)


PICTURES = {
    ("low", "a.png"): ((960, 1152), (120, 20, 20)),
    ("high", "a.png"): ((1408, 1728), (20, 20, 120)),
    ("low", "b.png"): ((640, 640), (130, 30, 30)),
    ("high", "b.png"): ((1024, 1024), (30, 30, 130)),
    ("other", "a.png"): ((960, 1152), (140, 40, 10)),
    ("low", "c.png"): ((1536, 1536), (150, 50, 20)),
    ("high", "c.png"): ((3072, 64), (20, 60, 140)),
    ("high", "d.png"): ((2000, 2400), (10, 10, 160)),
    ("low", "tiny.png"): ((19, 25), (160, 60, 30)),
}

RECORDS = [
    dict(cycle=1, pos=0, root="low", image="a.png", caption="score 7, sky, @_@"),
    dict(cycle=1, pos=1, root="high", image="b.png", caption="best quality, cloud, @demo"),
    dict(cycle=1, pos=2, root="other", image="a.png", caption="score 8, best quality, cloud"),
    dict(cycle=1, pos=3, root="low", image="b.png", caption="cloud, repeat caption"),
    dict(cycle=1, pos=4, root="high", image="a.png", caption="score 7, high, @demo"),
    dict(cycle=1, pos=5, root="low", image="c.png", caption="cloud, low c"),
    dict(cycle=2, pos=0, root="high", image="a.png", caption="best quality, sky, @_@"),
    dict(cycle=2, pos=1, root="low", image="b.png", caption="cloud, repeat caption"),
    dict(cycle=2, pos=2, root="high", image="b.png", caption="score 8, best quality, cloud"),
    dict(cycle=2, pos=3, root="low", image="a.png", caption="cloud, low a"),
    dict(cycle=2, pos=4, root="high", image="c.png", caption="cloud, high c"),
    dict(cycle=2, pos=5, root="high", image="d.png", caption="score 6, cloud, @demo"),
]


def make_mixed(root, name="mixed", records=None, extra_manifest=None, pictures=None):
    base = root / name
    base.mkdir(exist_ok=True)
    for root_name in ("low", "high", "other"):
        (base / root_name).mkdir(exist_ok=True)
    for (root_name, image), ((w, h), colour) in (pictures or PICTURES).items():
        Image.new("RGB", (w, h), colour).save(base / root_name / image)
        (base / root_name / image).with_suffix(".txt").write_text("WRONG TEXT", encoding="utf-8")
    manifest = dict(format="dts.visit_plan", version=2, source_variant="mixed",
                    roots={"low": "low", "high": "high", "other": "other"},
                    root_variants={"low": "1024", "high": "1536", "other": "1024"},
                    cycle_counts=[6, 6], visits="visits.jsonl")
    if extra_manifest:
        manifest.update(extra_manifest)
    return write(base, records or RECORDS, manifest)


def small_config(path):
    return dict(visit_plan_config=str(path), resolution="128,128", enable_bucket=True, bucket_no_upscale=True,
                min_bucket_reso=32, max_bucket_reso=128, bucket_reso_steps=32, seed=45,
                train_batch_size=1, gradient_accumulation_steps=1)


class MixedContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = make_mixed(self.root)
        self.cfg = mixed_config(self.path)

    def test_fixture_contract(self):
        with VisitPlan(self.path) as plan:
            self.assertEqual((plan.version, plan.source_variant, plan.mixed), (2, "mixed", True))
            self.assertEqual(plan.root_variants, {"low": "1024", "high": "1536", "other": "1024"})
            self.assertEqual(plan.variants, ["1024", "1536"])
            self.assertEqual(plan.variant("low"), "1024")
            self.assertEqual(plan.variant("high"), "1536")
            self.assertEqual(plan.root_cycle_visits, {"low": [3, 2], "high": [2, 4], "other": [1, 0]})
            rows = list(plan)
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows[0].caption, "score 7, sky, @_@")
            # Same file name under two roots resolves to different real files.
            self.assertNotEqual(plan.locate(rows[0]), plan.locate(rows[4]))
            self.assertEqual(plan.at(2, 0), rows[6])
            with self.assertRaises(ValueError):
                plan.variant("missing")
            # JSON object key order of root_variants alone must not change identity.
            manifest = json.loads(self.path.read_text(encoding="utf-8"))
            reordered = manifest | dict(root_variants={"other": "1024", "high": "1536", "low": "1024"},
                                        roots={"other": "other", "high": "high", "low": "low"})
            self.path.write_text(json.dumps(reordered), encoding="utf-8")
            with VisitPlan(self.path) as other:
                self.assertEqual(other.fingerprint, plan.fingerprint)
            changed = manifest | dict(root_variants={"low": "1536", "high": "1536", "other": "1024"})
            self.path.write_text(json.dumps(changed), encoding="utf-8")
            with VisitPlan(self.path) as other:
                self.assertNotEqual(other.fingerprint, plan.fingerprint)

    def test_version_1_identity_and_output_unchanged(self):
        v1 = dict(format="dts.visit_plan", version=1, source_variant="1024",
                  roots={"low": "low", "high": "high", "other": "other"}, cycle_counts=[6, 6], visits="visits.jsonl")
        path = write(self.root / "mixed", RECORDS, v1)
        from mikazuki.visit_plan import fingerprint
        with VisitPlan(path) as v1plan:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(v1plan.fingerprint, fingerprint(
                ["dts.visit_plan", 1, "1024", [6, 6], ["high", "low", "other"], manifest["visits_sha256"]]))
            self.assertFalse(v1plan.mixed)
            self.assertIsNone(v1plan.root_variants)
            self.assertEqual(v1plan.variants, ["1024"])
            self.assertEqual(v1plan.variant("low"), "1024")
        v1pre = preflight(dict(self.cfg, resolution="128,128", min_bucket_reso=32, max_bucket_reso=128),
                          "anima-finetune", inspect_images=False)
        self.assertNotIn("mixed", v1pre)
        self.assertNotIn("root_variants", v1pre)
        self.path = make_mixed(self.root)
        result = preflight(self.cfg, "anima-finetune")
        self.assertEqual(result["source_variant"], "mixed")

    def test_invalid_mixed_manifests(self):
        manifest = json.loads(self.path.read_text(encoding="utf-8"))
        bad = [
            {"version": 2, "source_variant": "1024"},
            {"version": 2, "source_variant": "mixed", "root_variants": None},
            {"version": 2, "source_variant": "mixed", "root_variants": {"low": "1024", "high": "1536"}},
            {"version": 2, "source_variant": "mixed",
             "root_variants": {"low": "1024", "high": "1536", "other": "1024", "extra": "1536"}},
            {"version": 2, "source_variant": "mixed", "root_variants": {"low": "2048", "high": "1536", "other": "1024"}},
            {"version": 2, "source_variant": "mixed", "root_variants": {"low": 1024, "high": "1536", "other": "1024"}},
            {"version": 2, "source_variant": "mixed", "root_variants": {"low": True, "high": "1536", "other": "1024"}},
            {"version": 1, "source_variant": "mixed"},
            {"version": 1, "source_variant": "1024",
             "root_variants": {"low": "1024", "high": "1024", "other": "1024"}},
            {"version": 3, "source_variant": "mixed",
             "root_variants": {"low": "1024", "high": "1536", "other": "1024"}},
        ]
        for patch_ in bad:
            with self.subTest(patch=patch_):
                path = write(self.root / "mixed", RECORDS, manifest | patch_)
                with self.assertRaises(ValueError):
                    VisitPlan(path)
                write(self.root / "mixed", RECORDS, manifest)

    def test_bucket_settings_and_reference_buckets(self):
        with self.assertRaisesRegex(ValueError, "explicit resolution"):
            BucketSettings.create(dict(self.cfg, resolution=None), "mixed", "anima-finetune")
        b = BucketSettings.create(self.cfg, "mixed", "anima-finetune")
        self.assertEqual((b.resolution, b.enabled, b.minimum, b.maximum, b.stride, b.no_upscale),
                         ((1536, 1536), True, 256, 1536, 32, True))
        # Reference results from the prompt (baseline 1536^2, stride 32, no upscale).
        self.assertEqual(b.select(960, 1152), ((960, 1152), (960, 1152)))
        self.assertEqual(b.select(1408, 1728), ((1376, 1696), (1382, 1696)))
        self.assertEqual(b.select(640, 640), ((640, 640), (640, 640)))
        self.assertEqual(b.select(1024, 1024), ((1024, 1024), (1024, 1024)))
        self.assertEqual(b.select(1536, 1536), ((1536, 1536), (1536, 1536)))
        self.assertEqual(b.select(3072, 64), ((3072, 64), (3072, 64)))
        self.assertEqual(b.select(1152, 960), ((1152, 960), (1152, 960)))
        self.assertEqual(b.select(1728, 1408), ((1696, 1376), (1696, 1382)))
        with self.assertRaises(ValueError):
            b.select(19, 25)

    def test_schedule_and_preflight(self):
        plan = VisitPlan(self.path)
        self.addCleanup(plan.close)
        schedule = VisitSchedule(plan, self.cfg, "anima-finetune")
        self.assertEqual(schedule.details["source_variant"], "mixed")
        self.assertEqual(schedule.details["root_variants"],
                         [["high", "1536"], ["low", "1024"], ["other", "1024"]])
        report = schedule.mixed_report
        self.assertEqual(report["1024"]["visits"], 6)
        self.assertEqual(report["1536"]["visits"], 6)
        self.assertEqual(report["1024"]["cycle_visits"], [4, 2])
        self.assertEqual(report["1536"]["cycle_visits"], [2, 4])
        self.assertEqual(report["1024"]["assets"], 4)  # low a,b,c + other a
        self.assertEqual(report["1536"]["assets"], 4)  # high a,b,c,d
        self.assertEqual(report["1536"]["bucket_dims_assets"]["1376x1696"], 1)  # high/a 1408x1728
        self.assertEqual(report["1024"]["asset_resized_gt_file"], 0)
        self.assertEqual(report["1024"]["visit_resized_gt_file"], 0)
        self.assertGreaterEqual(report["1536"]["asset_area_lt90pct"], 1)  # high/d 2000x2400
        self.assertGreaterEqual(report["1536"]["assets_bucket_long_gt_maximum"], 1)  # 3072x64
        self.assertEqual(report["1024"]["bucket_short_min"], 640)
        self.assertEqual(report["1536"]["bucket_axis_max"], 3072)
        checked = preflight(self.cfg, "anima-finetune")
        self.assertTrue(checked["images_checked"])
        self.assertTrue(checked["mixed"]["checked"])
        self.assertEqual(checked["root_variants"], {"high": "1536", "low": "1024", "other": "1024"})
        self.assertEqual(checked["mixed"]["variants"], report)
        self.assertTrue(any("max_bucket_reso" in w for w in checked["mixed"]["warnings"]))
        self.assertTrue(any(">10% bucket area" in w for w in checked["mixed"]["warnings"]))
        meta = preflight(self.cfg, "anima-finetune", inspect_images=False)
        self.assertFalse(meta["images_checked"])
        self.assertFalse(meta["mixed"]["checked"])
        self.assertEqual(meta["mixed"]["variants"]["1024"],
                         {"visits": 6, "cycle_visits": [4, 2], "assets": None})
        self.assertIn("未核对", meta["mixed"]["note"])
        self.assertEqual(meta["root_variants"], {"high": "1536", "low": "1024", "other": "1024"})

    def test_preflight_reports_an_unused_declared_variant(self):
        path = make_mixed(self.root, name="one-used", records=[RECORDS[0], dict(RECORDS[0], cycle=2)],
                          extra_manifest={"cycle_counts": [1, 1]})
        cfg = mixed_config(path)
        meta = preflight(cfg, "anima-finetune", inspect_images=False)["mixed"]["variants"]
        full = preflight(cfg, "anima-finetune", inspect_images=True)["mixed"]["variants"]
        self.assertEqual(set(meta), set(full))
        self.assertEqual(full["1024"]["cycle_visits"], [1, 1])
        self.assertEqual(meta["1536"], {"visits": 0, "cycle_visits": [0, 0], "assets": None})
        row = full["1536"]
        self.assertEqual((row["visits"], row["cycle_visits"], row["assets"]), (0, [0, 0], 0))
        self.assertEqual(row["bucket_dims_assets"], {})
        for key in ("file_aspect_max", "bucket_axis_min", "bucket_axis_max", "asset_area_ratio"):
            self.assertIsNone(row[key])

    def test_mixed_configuration_requirements(self):
        for cfg, regex in (
            ({k: v for k, v in self.cfg.items() if k != "resolution"}, "explicit resolution"),
            (self.cfg | dict(enable_bucket=False), "enable_bucket"),
            (self.cfg | dict(bucket_no_upscale=False), "bucket_no_upscale"),
        ):
            for images in (True, False):
                with self.subTest(cfg=cfg, images=images), self.assertRaisesRegex(ValueError, regex):
                    preflight(cfg, "anima-finetune", inspect_images=images)
        for images in (True, False):
            with self.subTest(backend="sdxl", images=images), self.assertRaisesRegex(ValueError, "anima-finetune"):
                preflight(self.cfg, "sdxl-finetune", inspect_images=images)
        plan = VisitPlan(self.path)
        self.addCleanup(plan.close)
        with self.assertRaisesRegex(ValueError, "anima-finetune"):
            VisitSchedule(plan, self.cfg, "sdxl-finetune")
        with self.assertRaisesRegex(ValueError, "enable_bucket"):
            VisitSchedule(plan, self.cfg | dict(bucket_no_upscale=False), "anima-finetune")

    def test_tiny_image_is_explicit_rejection(self):
        pictures = dict(PICTURES)
        tiny = self.root / "tiny"
        tiny.mkdir()
        Image.new("RGB", (19, 25), (1, 2, 3)).save(tiny / "tiny.png")
        records = [dict(cycle=1, pos=0, root="low", image="tiny.png", caption="cloud")]
        path = write(tiny, records, dict(format="dts.visit_plan", version=2, source_variant="mixed",
                                         roots={"low": "."}, root_variants={"low": "1024"},
                                         cycle_counts=[1], visits="visits.jsonl"))
        with self.assertRaisesRegex(ValueError, r"\(1, 0\).*too small|too small"):
            preflight(dict(self.cfg, visit_plan_config=str(path)), "anima-finetune")

    def test_mapping_change_invalidates_schedule_fingerprint(self):
        plan = VisitPlan(self.path)
        self.addCleanup(plan.close)
        first = VisitSchedule(plan, self.cfg, "anima-finetune")
        manifest = json.loads(self.path.read_text(encoding="utf-8"))
        self.path.write_text(json.dumps(manifest | dict(
            root_variants={"low": "1536", "high": "1536", "other": "1024"})), encoding="utf-8")
        changed = VisitPlan(self.path)
        self.addCleanup(changed.close)
        second = VisitSchedule(changed, self.cfg, "anima-finetune")
        self.assertNotEqual(changed.fingerprint, plan.fingerprint)
        self.assertNotEqual(second.fingerprint, first.fingerprint)
        self.assertEqual(len(changed.fingerprint), 64)


class MixedLatentCache(unittest.TestCase):
    def test_encoder_identities_match_single_identity(self):
        import torch
        from mikazuki.visit_latent_cache import encoder_identity, encoder_identities, latent_key
        model = torch.nn.Linear(1, 1)
        model.register_buffer("factor", torch.tensor(1.0))
        kwargs = dict(flip=False, alpha=False, interpolation=None)
        ids = encoder_identities(model, "anima-finetune", ["1024", "1536"], **kwargs)
        self.assertEqual(set(ids), {"1024", "1536"})
        self.assertEqual(ids["1024"], encoder_identity(model, "anima-finetune", "1024", **kwargs))
        self.assertEqual(ids["1536"], encoder_identity(model, "anima-finetune", "1536", **kwargs))
        self.assertNotEqual(ids["1024"], ids["1536"])
        model.factor.add_(1)
        changed = encoder_identities(model, "anima-finetune", ["1024", "1536"], **kwargs)
        self.assertNotEqual(changed, ids)

    def test_runtime_mixed_assets_cache_isolation_and_v1_reuse(self):
        import numpy as np
        import torch
        from mikazuki.visit_plan import fingerprint
        from mikazuki.visit_plan_runtime import VisitRuntime
        from mikazuki.visit_latent_cache import encoder_identities
        from tests.test_visit_plan_progress import AcceleratorStub

        class Info:
            def __init__(self, key, repeat, caption, reg, path):
                self.absolute_path = path
                self.caption = caption
                self.image_key = key

        class Base:
            def __init__(self, **kwargs):
                pass

            def is_latent_cacheable(self):
                return True

        class Module:
            ImageInfo = Info
            BaseDataset = Base

            @staticmethod
            def coder(model, batch, flip, alpha, crop):
                for info in batch:
                    w, h = info.bucket_reso
                    iw, ih = info.image_size
                    suffix = f"_{h // 8}x{w // 8}"
                    ratio = iw / ih
                    rw, rh = (h * ratio, h) if w / h > ratio else (w, w / ratio)
                    left, top = (w - rw) // 2, (h - rh) // 2
                    fields = {"latents" + suffix: np.zeros((16, h // 8, w // 8), np.float32),
                              "original_size" + suffix: np.array([iw, ih]),
                              "crop_ltrb" + suffix: np.array([left, top, left + rw, top + rh])}
                    if flip:
                        fields["latents_flipped" + suffix] = np.zeros((16, h // 8, w // 8), np.float32)
                    if alpha:
                        fields["alpha_mask" + suffix] = np.ones((h, w), np.float32)
                    np.savez(info.latents_npz, **fields)
                model.calls.extend(Path(info.absolute_path).name for info in batch)

        picture = {("low", "x.png"): ((64, 64), (200, 10, 10)),
                   ("low", "y.png"): ((32, 64), (210, 20, 20)),
                   ("high", "x.png"): ((96, 64), (10, 10, 200)),
                   ("high", "y.png"): ((64, 128), (20, 20, 210))}
        base = self.root = self._tmp()
        for (root_name, image), ((w, h), colour) in picture.items():
            (base / root_name).mkdir(exist_ok=True)
            Image.new("RGB", (w, h), colour).save(base / root_name / image)
        records = [
            dict(cycle=1, pos=0, root="low", image="x.png", caption="low x one"),
            dict(cycle=1, pos=1, root="high", image="x.png", caption="high x one"),
            dict(cycle=1, pos=2, root="low", image="y.png", caption="low y"),
            dict(cycle=1, pos=3, root="high", image="y.png", caption="high y"),
            dict(cycle=2, pos=0, root="low", image="x.png", caption="low x two"),
            dict(cycle=2, pos=1, root="high", image="x.png", caption="high x two"),
            dict(cycle=2, pos=2, root="high", image="y.png", caption="high y again"),
            dict(cycle=2, pos=3, root="low", image="y.png", caption="low y again"),
        ]
        manifest = dict(format="dts.visit_plan", version=2, source_variant="mixed",
                        roots={"low": "low", "high": "high"},
                        root_variants={"low": "1024", "high": "1536"},
                        cycle_counts=[4, 4], visits="visits.jsonl")
        path = write(base, records, manifest)
        cfg = small_config(path) | dict(cache_latents=True, cache_latents_to_disk=True,
                                        visit_latent_cache_dir=str(base / "cache"), output_dir=str(base / "out"))
        model = torch.nn.Linear(1, 1)
        model.register_buffer("factor", torch.tensor(1.0))
        model.calls = []
        acc = AcceleratorStub()
        acc.gradient_accumulation_steps = 1
        acc.is_main_process = True

        def make_runtime(plan_path, **overrides):
            rt = VisitRuntime(SimpleNamespace(**(cfg | dict(visit_plan_config=str(plan_path)) | overrides)),
                              "anima-finetune", dataset_module=Module)
            self.addCleanup(rt.plan.close)
            ds = rt.dataset
            ds.base.set_current_strategies = lambda: None
            ds.base.latents_caching_strategy = SimpleNamespace(
                cache_to_disk=True, batch_size=1, cache_batch_latents=Module.coder)
            return rt

        # v1 single-source cache first (same root/file layout for the 1024 source).
        v1_records = []
        for cycle in (1, 2):
            rows = [r for r in records if r["root"] == "low" and r["cycle"] == cycle]
            v1_records += [dict(r, pos=i) for i, r in enumerate(rows)]
        v1_manifest = dict(format="dts.visit_plan", version=1, source_variant="1024",
                           roots={"low": "../low"}, cycle_counts=[2, 2], visits="visits.jsonl")
        (base / "v1").mkdir()
        v1_path = write(base / "v1", v1_records, v1_manifest)
        v1 = make_runtime(v1_path)
        v1.dataset.new_cache_latents(model, acc)
        self.assertEqual(v1.dataset.cache_stats["encoded"], 2)
        self.assertEqual(v1.dataset.encoder_id, None)  # Anima never stores the single ID

        mixed = make_runtime(path)
        mixed.dataset.new_cache_latents(model, acc)
        self.assertEqual(mixed.dataset.cache_stats, dict(assets=4, hits=2, invalid=0, encoded=2))
        self.assertEqual(set(mixed.dataset.encoder_ids), {"1024", "1536"})
        self.assertEqual(len(list((base / "cache").rglob("*.npz"))), 4)
        low_info = mixed.dataset._info(0, mixed.plan[0])
        high_info = mixed.dataset._info(1, mixed.plan[1])
        low_repeat = mixed.dataset._info(4, mixed.plan[4])  # same low asset, different caption
        self.assertNotEqual(low_info.latents_npz, high_info.latents_npz)
        self.assertEqual(low_info.latents_npz, low_repeat.latents_npz)
        self.assertEqual((low_info.bucket_reso, high_info.bucket_reso), ((64, 64), (96, 64)))

        # Second run: every asset hits, and unchanged captions do not re-encode.
        model.calls = []
        again = make_runtime(path)
        again.dataset.new_cache_latents(model, acc)
        self.assertEqual(again.dataset.cache_stats, dict(assets=4, hits=4, invalid=0, encoded=0))
        self.assertEqual(model.calls, [])

        # Resume: unchanged plan resumes; mapping/default changes are rejected.
        batch = 1
        for i in range(batch):
            mixed._observed = mixed.next_batch + 1
            mixed.commit({"visit_batch": mixed.next_batch}, acc)
        folder = base / "state"
        mixed.save_state(acc, folder)
        resumed = make_runtime(path, resume=str(folder))
        self.assertEqual(resumed.progress(), mixed.progress())
        for rt in (mixed, again, resumed, v1):
            rt.plan.close()
        swapped = json.loads(path.read_text(encoding="utf-8")) | dict(
            root_variants={"low": "1536", "high": "1024"})
        path.write_text(json.dumps(swapped), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "plan fingerprint changed"):
            make_runtime(path, resume=str(folder))
        path.write_text(json.dumps(manifest), encoding="utf-8")
        changed_records = [dict(records[0], root="high")] + records[1:]
        changed_dir = base / "changed"
        changed_dir.mkdir()
        changed_path = write(changed_dir, changed_records,
                             manifest | dict(roots={"low": "../low", "high": "../high"}))
        with self.assertRaisesRegex(ValueError, "plan fingerprint changed"):
            make_runtime(changed_path, resume=str(folder))

    def _tmp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_mixed_rejected_for_sdxl_runtime(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "low").mkdir()
        Image.new("RGB", (64, 64), (1, 2, 3)).save(root / "low" / "a.png")
        records = [dict(cycle=1, pos=0, root="low", image="a.png", caption="cloud")]
        path = write(root, records, dict(format="dts.visit_plan", version=2, source_variant="mixed",
                                         roots={"low": "."}, root_variants={"low": "1024"},
                                         cycle_counts=[1], visits="visits.jsonl"))
        from mikazuki.visit_plan_runtime import VisitRuntime
        cfg = config(path) | dict(cache_latents=False)
        with self.assertRaisesRegex(ValueError, "anima-finetune"):
            VisitRuntime(SimpleNamespace(**cfg), "sdxl-finetune", dataset_module=SimpleNamespace())


def config(path):
    from tests.test_visit_plan import config as base
    return base(path)


def _native_mixed(root):
    """Real Anima dataset_util + strategies on synthetic two-version images (CPU, no weights)."""
    import sys
    import torch
    from PIL import Image
    from tests.test_visit_plan_flip import _Tokenizer
    from tests.test_visit_plan_progress import AcceleratorStub
    from mikazuki.visit_plan import fingerprint
    from mikazuki.visit_plan_runtime import VisitRuntime

    torch.set_num_threads(1)
    picture = {
        ("low", "x.png"): ((64, 64), (200, 30, 30)),
        ("low", "y.png"): ((32, 64), (210, 20, 20)),
        ("high", "x.png"): ((96, 64), (30, 30, 200)),
        ("high", "y.png"): ((64, 128), (20, 20, 210)),
    }
    for (root_name, image), ((w, h), colour) in picture.items():
        (root / root_name).mkdir(exist_ok=True)
        Image.new("RGB", (w, h), colour).save(root / root_name / image)
        (root / root_name / image).with_suffix(".txt").write_text("WRONG TEXT", encoding="utf-8")
    records = [
        dict(cycle=1, pos=0, root="low", image="x.png", caption="score 7, sky, @_@"),
        dict(cycle=1, pos=1, root="high", image="y.png", caption="best quality, cloud, @demo"),
        dict(cycle=1, pos=2, root="high", image="x.png", caption="high x caption"),
        dict(cycle=1, pos=3, root="low", image="y.png", caption="low y caption"),
        dict(cycle=2, pos=0, root="high", image="x.png", caption="score 8, best quality, cloud"),
        dict(cycle=2, pos=1, root="low", image="x.png", caption="low x second"),
        dict(cycle=2, pos=2, root="low", image="y.png", caption="low y second"),
        dict(cycle=2, pos=3, root="high", image="y.png", caption="best quality, sky, @_@"),
    ]
    manifest = dict(format="dts.visit_plan", version=2, source_variant="mixed",
                    roots={"low": "low", "high": "high"},
                    root_variants={"low": "1024", "high": "1536"},
                    cycle_counts=[4, 4], visits="visits.jsonl")
    plan_path = write(root, records, manifest)

    stage = root / "stage"
    from mikazuki.anima_runtime import materialize_anima_runtime_tree
    tree = materialize_anima_runtime_tree(("visit_plan",), cache_root=stage)
    sys.path.insert(0, str(tree))
    from library import dataset as native, strategy_anima, strategy_base, accelerator_setup
    accelerator_setup.HIGH_VRAM = True
    strategy_base.TokenizeStrategy._strategy = _Tokenizer()

    class Encoder(torch.nn.Module):
        device, dtype = torch.device("cpu"), torch.float32

        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(1))

        def encode_pixels_to_latents(self, images):
            return images[:, :1, ::8, ::8].repeat(1, 16, 1, 1) * self.scale

    acc = AcceleratorStub()
    acc.gradient_accumulation_steps = 1
    acc.is_main_process = True

    def mirror(run):
        return [run.dataset[i] for i in range(run.next_batch, len(run.dataset))]

    def check(run, batches):
        seen = []
        for batch in batches:
            visit_id = batch["visit_ids"][0]
            index = visit_id[1] + (run.plan.cycle_counts[0] if visit_id[0] == 2 else 0)
            self_visit = run.plan[index]
            assert visit_id == self_visit.id, (visit_id, self_visit.id)
            assert batch["captions"] == [self_visit.caption], (batch["captions"], self_visit.caption)
            values = batch["images"] if batch["latents"] is None else batch["latents"]
            if batch["images"] is not None:  # online or cached-memory per-batch images
                assert values is not None
            sign = values[0, 0, 0, 0].item()
            want_positive = run.plan.variant(self_visit.root) == "1024"
            assert (sign > 0.1) == want_positive and abs(sign) > 0.1, (visit_id, sign, want_positive)
            bucket = run.schedule.buckets.select(*run.schedule.sizes[2*index:2*index+2])[0]
            if batch["latents"] is not None:
                assert tuple(values.shape[2:]) == (bucket[1] // 8, bucket[0] // 8), (values.shape, bucket)
            else:
                assert tuple(values.shape[2:]) == (bucket[1], bucket[0]), (values.shape, bucket)
            flip_id = fingerprint(["anima-flip-v1", run.schedule.seed, visit_id])
            assert batch["flippeds"] == [int(flip_id[:2], 16) < 128], batch["flippeds"]
            seen.append(visit_id)
        return seen

    expected_ids = None
    for mode, workers in (("online", 0), ("memory", 0), ("memory", 2), ("disk", 0)):
        disk = mode == "disk"
        opts = small_config(plan_path) | dict(
            seed=42, train_batch_size=1, gradient_accumulation_steps=1,
            max_data_loader_n_workers=workers, persistent_data_loader_workers=True,
            flip_aug=True, alpha_mask=False, output_dir=str(root),
            cache_latents_to_disk=disk, cache_latents=mode != "online",
            visit_latent_cache_dir=str(root / "cache") if disk else None,
        )
        run = VisitRuntime(SimpleNamespace(**opts), "anima-finetune", dataset_module=native, tokenizer=_Tokenizer())
        try:
            strategy_base.LatentsCachingStrategy._strategy = (
                None if mode == "online" else strategy_anima.AnimaLatentsCachingStrategy(disk, 1, False))
            run.dataset.set_current_strategies()
            if mode != "online":
                run.dataset.new_cache_latents(Encoder(), acc)
            loader = run.dataloader(acc)
            loader.collate_fn = _first_item
            batches = list(loader)
            assert len(batches) == len(records), (mode, workers, len(batches))
            # The loader batch dict keeps the dataset view fields; the mirror path is direct.
            ids = check(run, batches)
            if expected_ids is None:
                expected_ids = ids
            assert ids == expected_ids, (mode, workers)
            if workers:
                again = list(loader)
                assert [b["visit_ids"] for b in again] == [b["visit_ids"] for b in batches]
            del loader
        finally:
            run.plan.close()

    # Disk cache reuse across a new task: identical assets hit, nothing re-encoded.
    opts = small_config(plan_path) | dict(
        seed=42, train_batch_size=1, gradient_accumulation_steps=1, max_data_loader_n_workers=0,
        flip_aug=True, alpha_mask=False, output_dir=str(root),
        cache_latents_to_disk=True, cache_latents=True, visit_latent_cache_dir=str(root / "cache"),
    )
    strategy_base.LatentsCachingStrategy._strategy = strategy_anima.AnimaLatentsCachingStrategy(True, 1, False)
    warm = VisitRuntime(SimpleNamespace(**opts), "anima-finetune", dataset_module=native, tokenizer=_Tokenizer())
    try:
        warm.dataset.set_current_strategies()
        warm.dataset.new_cache_latents(Encoder(), acc)
        assert warm.dataset.cache_stats == dict(assets=4, hits=4, invalid=0, encoded=0), warm.dataset.cache_stats
    finally:
        warm.plan.close()

    # Resume from the middle of a memory-cache run: remaining sequence is unchanged.
    opts = small_config(plan_path) | dict(
        seed=42, train_batch_size=1, gradient_accumulation_steps=1, max_data_loader_n_workers=0,
        flip_aug=True, alpha_mask=False, output_dir=str(root),
        cache_latents_to_disk=False, cache_latents=True, visit_latent_cache_dir=None,
    )
    strategy_base.LatentsCachingStrategy._strategy = strategy_anima.AnimaLatentsCachingStrategy(False, 1, False)
    run = VisitRuntime(SimpleNamespace(**opts), "anima-finetune", dataset_module=native, tokenizer=_Tokenizer())
    try:
        run.dataset.set_current_strategies()
        run.dataset.new_cache_latents(Encoder(), acc)
        loader = run.dataloader(acc)
        loader.collate_fn = _first_item
        iterator = iter(loader)
        first = [next(iterator) for _ in range(3)]
        for batch in first:
            run._observed = batch["visit_batch"] + 1
            run.commit(batch, acc)
        folder = root / "state"
        run.save_state(acc, folder)
        expected = first + [run.dataset[i] for i in range(run.next_batch, len(run.dataset))]
        del loader, iterator
    finally:
        run.plan.close()
    resumed = None
    try:
        resumed = VisitRuntime(SimpleNamespace(**(opts | dict(resume=str(folder)))), "anima-finetune",
                               dataset_module=native, tokenizer=_Tokenizer())
        strategy_base.LatentsCachingStrategy._strategy = strategy_anima.AnimaLatentsCachingStrategy(False, 1, False)
        resumed.dataset.set_current_strategies()
        resumed.dataset.new_cache_latents(Encoder(), acc)
        count = sum(1 for _ in resumed.schedule.warm_indices(resumed.next_batch))
        assert count and resumed.dataset.cache_stats["encoded"] == count
        loader = resumed.dataloader(acc)
        loader.collate_fn = _first_item
        actual = list(loader)
        assert [b["visit_batch"] for b in actual] == list(range(3, len(records)))
        assert [b["visit_ids"] for b in actual] == [b["visit_ids"] for b in expected[3:]]
        for got, want in zip(actual, expected[3:]):
            assert got["captions"] == want["captions"]
            assert got["flippeds"] == want["flippeds"]
            assert got["latents"] is not None and want["latents"] is not None
            assert torch.equal(got["latents"], want["latents"])
        assert resumed.progress() == run.progress()
    finally:
        if resumed is not None:
            resumed.plan.close()


class MixedNativeAnima(unittest.TestCase):
    def test_mixed_native_anima_reads_every_visit(self):
        import importlib.util
        import subprocess
        import sys
        self.assertTrue(all(importlib.util.find_spec(m) for m in ("torch", "accelerate", "PIL")))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        result = subprocess.run(
            [sys.executable, "-m", "tests.test_visit_plan_mixed", "--native-mixed", tmp.name],
            cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True, encoding="utf-8", timeout=900,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", ACCELERATE_USE_CPU="true", HF_HUB_OFFLINE="1",
                     TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", PYTHONUTF8="1", WORLD_SIZE="1", RANK="0",
                     PYTHONPATH=str(Path(__file__).resolve().parents[1])),
        )
        self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-4000:])


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--native-mixed"]:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        _native_mixed(Path(sys.argv[2]))
    else:
        unittest.main()
