"""Synthetic checks for Visit Plan's capped scan and disposable dimensions."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from mikazuki.visit_plan import VisitPlan, VisitSchedule, fingerprint, preflight
from tests.test_visit_plan import config, make_plan


class ScheduleIndexTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = make_plan(self.root, (13, 0, 9))
        self.cfg = config(self.manifest) | dict(train_batch_size=1, gradient_accumulation_steps=1,
                                               max_train_steps=1, output_dir=str(self.root))
        self.disk = dict(cache_latents_to_disk=True, visit_latent_cache_dir=str(self.root / "cache"))

    def schedule(self, *, world=1, **opts):
        with VisitPlan(self.manifest) as plan:
            return VisitSchedule(plan, self.cfg | opts, "anima-finetune", world_size=world)

    def test_full_and_legacy_capped_fingerprints(self):
        with VisitPlan(self.manifest) as plan:
            images = [plan.locate(v) for v in plan]
        expected = sha256(b"".join(p.read_bytes() for p in dict.fromkeys(images))).hexdigest()
        with patch.object(Image, "open", wraps=Image.open) as opened:
            full = self.schedule(max_train_steps=None)
            self.assertEqual(opened.call_count, len(set(images)))
        self.assertEqual(full.inputs_digest, expected)
        self.assertNotIn("inputs_scope", full.details)
        self.assertEqual(full.fingerprint, self.schedule(max_train_steps=full.steps).fingerprint)
        with patch.object(Path, "open", side_effect=AssertionError("digest reread")):
            digests = [full.image_digest(i) for i in range(len(images))]
        self.assertEqual(digests, [sha256(p.read_bytes()).hexdigest() for p in images])

        legacy = full.details | dict(max_train_steps=1)
        (self.root / "dts_visit_progress.json").write_text(json.dumps({"schedule": legacy}), encoding="utf-8")
        resumed = self.schedule(resume=self.root)
        self.assertEqual(resumed.fingerprint, fingerprint(legacy))
        self.assertEqual([resumed.image_digest(i) for i in range(len(images))], digests)

    def test_every_capped_window_matches_full_order_and_pixel_preflight(self):
        for world in (1, 2):
            cfg = dict(train_batch_size=2, gradient_accumulation_steps=2)
            full = self.schedule(world=world, max_train_steps=None, **cfg)
            for n in range(1, full.steps + 1):
                with self.subTest(world=world, steps=n):
                    opts = cfg | dict(max_train_steps=n)
                    short = self.schedule(world=world, **opts)
                    self.assertEqual(short.stop, full.ends[n-1])
                    for field in ("order", "starts", "ends", "sizes", "cycle_ends", "assets"):
                        self.assertEqual(getattr(short, field), getattr(full, field))
                    for index in short.order[:short.starts[short.stop]]:
                        self.assertEqual(short.image_digest(index), full.image_digest(index))
                    report = preflight(self.cfg | self.disk | opts | {"world_size": world}, "anima-finetune")
                    self.assertEqual(short.fingerprint, report["schedule_fingerprint"])
                    self.assertEqual(short.budget(), report["budget"])
        self.assertFalse((self.root / "cache").exists())

    def test_cold_and_warm_io_and_damaged_index(self):
        with patch.object(VisitSchedule, "_read_image", wraps=VisitSchedule._read_image) as hashed:
            cold = self.schedule(**self.disk)
            self.assertEqual(hashed.call_count, 1)
        self.assertEqual(cold.budget()["scheduled_visits"], 1)
        self.assertEqual(cold.assets, 3)
        with VisitPlan(self.manifest) as plan:
            active = plan.locate(plan[cold.order[0]])
            unused = next(i for i, v in enumerate(plan) if plan.locate(v) != active)
        self.assertEqual(cold.image_digest(cold.order[0]), sha256(active.read_bytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "outside the scheduled budget"):
            cold.image_digest(unused)
        with patch.object(Image, "open", wraps=Image.open) as opened:
            self.assertEqual(self.schedule(**self.disk).fingerprint, cold.fingerprint)
            self.assertEqual(opened.call_count, 1)
        index, = (self.root / "cache" / "headers-v1").glob("*.bin")
        good = index.read_bytes()
        index.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
        self.assertEqual(self.schedule(**self.disk).fingerprint, cold.fingerprint)
        self.assertEqual(index.read_bytes(), good)
        self.assertFalse((self.root / ".visit-latents").exists())

    def test_warm_resume_rehashes_active_bytes_even_with_same_mtime_and_size(self):
        with VisitPlan(self.manifest) as plan:
            active = plan.locate(plan[self.schedule().order[0]])
        # Fixed-length BMP data gives the two colors the same file size.
        with Image.open(active) as img:
            size = img.size
        Image.new("RGB", size, "red").save(active, format="BMP")
        before = self.schedule(**self.disk)
        state = self.root / "dts_visit_progress.json"
        state.write_text(json.dumps({"schedule": before.details}), encoding="utf-8")
        self.assertEqual(self.schedule(**self.disk, resume=self.root).fingerprint, before.fingerprint)
        stamp = active.stat()
        Image.new("RGB", size, "blue").save(active, format="BMP")
        os.utime(active, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(stamp.st_size, active.stat().st_size)
        after = self.schedule(**self.disk, resume=self.root)
        self.assertNotEqual(before.inputs_digest, after.inputs_digest)
        self.assertNotEqual(before.fingerprint, after.fingerprint)
        self.assertEqual(after.image_digest(after.order[0]), sha256(active.read_bytes()).hexdigest())

    def test_unused_image_changes_missing_paths_and_pixel_preflight(self):
        cold = self.schedule(**self.disk)
        with VisitPlan(self.manifest) as plan:
            active = plan.locate(plan[cold.order[0]])
            unused = next(plan.locate(v) for v in plan if plan.locate(v) != active)
        Image.new("RGB", (160, 64)).save(unused)
        warm = self.schedule(**self.disk)
        self.assertNotEqual(warm.sizes, cold.sizes)
        self.assertEqual(warm.sizes, self.schedule(max_train_steps=None).sizes)
        Image.new("RGB", (160, 64)).save(unused, format="JPEG")
        unused.write_bytes(unused.read_bytes()[:-40])
        with self.assertRaisesRegex(ValueError, "cannot inspect image"):
            preflight(self.cfg | self.disk, "anima-finetune")
        unused.unlink()
        with self.assertRaisesRegex(ValueError, "image missing"):
            self.schedule(**self.disk)

    def test_simultaneous_default_cache_writers(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            runs = list(pool.map(lambda _: self.schedule(cache_latents_to_disk=True), range(4)))
        self.assertEqual(len({s.fingerprint for s in runs}), 1)
        directory = self.root / ".visit-latents" / "headers-v1"
        self.assertEqual(len(list(directory.iterdir())), 1)
        with patch.object(Image, "open", wraps=Image.open) as opened:
            self.assertEqual(self.schedule(cache_latents_to_disk=True).fingerprint, runs[0].fingerprint)
            self.assertEqual(opened.call_count, 1)
