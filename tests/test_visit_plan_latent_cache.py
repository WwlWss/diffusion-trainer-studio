"""Visit Plan warm-up, integrity and compatibility tests without production weights."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from mikazuki.visit_plan import fingerprint, validate_config
from mikazuki.visit_plan_runtime import STATE_FILE, VisitRuntime
from tests.test_visit_plan import config, write
from tests.test_visit_plan_ddp import _Base
from tests.test_visit_plan_progress import AcceleratorStub


class _Info:
    def __init__(self, key, repeat, caption, reg, path):
        self.absolute_path = path
        self.caption = caption
        self.image_key = key


class _Module:
    ImageInfo = _Info
    BaseDataset = _Base

    @staticmethod
    def cache_batch_latents(model, disk, items, flip, alpha, crop):
        for info in items:
            model.calls.append(Path(info.absolute_path).name)
            w, h = info.bucket_reso
            pixels = np.zeros((4, h//8, w//8), dtype=np.float32)
            if not disk:
                info.latents = torch.from_numpy(pixels)
                continue
            target = Path(info.latents_npz)
            if len(model.calls) == getattr(model, "interrupt", None):
                target.write_bytes(b"half an archive")
                raise OSError("interrupted write")
            fields = {"latents": pixels, "original_size": info.image_size, "crop_ltrb": [0, 0, w, h]}
            if flip:
                fields["latents_flipped"] = pixels
            if alpha:
                fields["alpha_mask"] = np.ones((h, w), dtype=np.float32)
            if getattr(model, "bad", None):
                fields.update(model.bad)
            np.savez(target, **fields)


class PersistentLatents(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.shared = self.root / "共享 cache"
        for n in range(12):
            Image.new("RGB", (64, 64), (n, 0, 0)).save(self.root / f"{n}.png")
        self.records = [
            dict(cycle=1, pos=n, root="main", image=f"{n % 12}.png", caption=f"cloud, {n}")
            for n in range(30)
        ]
        self.manifest = dict(format="dts.visit_plan", version=1, roots={"main": "."},
                             source_variant="1024", cycle_counts=[30], visits="visits.jsonl")
        self.plan = write(self.root, self.records, self.manifest)
        self.model = torch.nn.Linear(1, 1)
        self.model.register_buffer("factor", torch.tensor(1.0))
        self.cfg = config(self.plan) | dict(cache_latents=True, cache_latents_to_disk=True,
                                            visit_latent_cache_dir=str(self.shared),
                                            train_batch_size=1, gradient_accumulation_steps=1)

    def runtime(self, backend="sdxl-finetune", **opts):
        rt = VisitRuntime(SimpleNamespace(**(self.cfg | opts)), backend, dataset_module=_Module)
        self.addCleanup(rt.plan.close)
        return rt

    def warm(self, expected, **opts):
        self.model.calls = []
        run = self.runtime(**opts)
        ds = run.dataset
        ds.cache_latents(self.model, opts.get("vae_batch_size", 1), True)
        self.assertEqual(ds.cache_stats["encoded"], expected)
        self.assertEqual(len(self.model.calls), expected)
        self.assertEqual(run.next_batch, ds.start_batch)
        self.assertEqual(run.global_step, 0)
        run.plan.close()
        return ds

    def test_capped_then_full_and_new_output(self):
        cold = self.warm(1, max_train_steps=1)
        self.assertEqual(cold.cache_stats, dict(assets=1, hits=0, invalid=0, encoded=1))
        again = self.warm(0, max_train_steps=1, output_dir=str(self.root / "second"))
        self.assertEqual(again.disk, cold.disk)
        self.warm(11, vae_batch_size=3)
        self.warm(0, seed=100, train_batch_size=2, gradient_accumulation_steps=3)
        self.assertEqual(len(list(self.shared.rglob("*.npz"))), 12)
        self.assertEqual(len(list(cold.disk.rglob("*.npz"))), 12)
        memory = self.runtime(cache_latents_to_disk=False, visit_latent_cache_dir=None, max_train_steps=1)
        memory.dataset.cache_latents(self.model)
        self.assertEqual(len(memory.dataset.memory), 1)

    def test_interrupted_warmup_and_damaged_files(self):
        self.model.interrupt = 4
        with self.assertRaisesRegex(RuntimeError, "interrupted write"):
            self.warm(0)
        self.assertEqual(len(list(self.shared.rglob("*.npz"))), 3)
        self.assertFalse(list(self.shared.rglob("*.part.npz")))
        self.model.interrupt = None
        ds = self.warm(9)
        paths = list(ds.disk.rglob("*.npz"))
        # Damaged payload with intact compatibility tag, cross-image copy and truncation.
        raw = paths[0].read_bytes()
        paths[0].write_bytes(raw[:100] + bytes([raw[100] ^ 1]) + raw[101:])
        paths[1].write_bytes(paths[2].read_bytes())
        paths[3].write_bytes(b"truncated")
        repaired = self.warm(3, skip_cache_check=True)
        self.assertEqual(repaired.cache_stats["invalid"], 3)
        self.warm(0)

    def test_per_image_invalidation_and_encoder_compatibility(self):
        self.warm(12)
        self.records[0]["caption"] = "other text"
        write(self.root, self.records, self.manifest)
        self.warm(0, learning_rate=0.0001, output_dir=str(self.root / "new-task"))
        Image.new("RGB", (64, 64), "red").save(self.root / "1.png")
        self.warm(1)
        self.assertEqual(self.model.calls, ["1.png"])
        for opts in (dict(resolution="96"), dict(flip_aug=True), dict(alpha_mask=True),
                     dict(resize_interpolation="lanczos")):
            with self.subTest(opts=opts):
                self.warm(12, **opts)
                self.warm(0, **opts)
        write(self.root, self.records, self.manifest | dict(source_variant="1536"))
        self.warm(12)
        self.model.factor.add_(1)
        self.warm(12)
        self.model.bfloat16()
        self.warm(12)
        self.warm(0)
        self.model.spatial_chunk_size = 16
        self.warm(12)
        self.warm(0)

    def test_source_changed_between_plan_and_cache_is_not_published(self):
        run = self.runtime(max_train_steps=1)
        chosen = run.plan[run.schedule.order[0]]
        Image.new("RGB", (64, 64), "blue").save(run.plan.locate(chosen))
        self.model.calls = []
        with self.assertRaisesRegex(RuntimeError, "source image changed"):
            run.dataset.cache_latents(self.model, 1, True)
        self.assertEqual(self.model.calls, [])
        self.assertFalse(list(self.shared.rglob("*.npz")))

    def test_resume_only_warms_remaining_windows(self):
        run = self.runtime()
        acc = AcceleratorStub()
        self.model.calls = []
        run.dataset.cache_latents(self.model, 2, True)
        while run.next_batch < 28:
            run._observed = run.next_batch + 1
            run.commit({"visit_batch": run.next_batch}, acc)
        before = run.progress()
        checkpoint = self.root / "state"
        run.save_state(acc, checkpoint)
        resumed = self.runtime(resume=str(checkpoint), visit_latent_cache_dir=str(self.root / "cold"))
        self.model.calls = []
        resumed.dataset.cache_latents(self.model, 2, True)
        expected = {run.plan[i].image for i in run.schedule.order[28:]}
        self.assertCountEqual(self.model.calls, expected)
        self.assertEqual(before, resumed.progress())
        for i in range(28, 30):
            self.assertEqual(resumed.dataset[i]["visit_ids"], [run.plan[run.schedule.order[i]].id])

    def test_sdxl_resume_requires_known_sampling_and_matching_encoder(self):
        # Prior releases wrote identical schedules for all three modes.
        acc = AcceleratorStub()
        online = dict(cache_latents=False, cache_latents_to_disk=False, visit_latent_cache_dir=None)
        memory = online | dict(cache_latents=True)
        for mode, opts in (("online", online), ("memory", memory), ("disk", {})):
            run = self.runtime(**opts)
            if mode != "online":
                self.model.calls = []
                run.dataset.cache_latents(self.model, 1, mode == "disk")
            run._observed = 1
            run.commit({"visit_batch": 0}, acc)
            folder = self.root / mode
            run.save_state(acc, folder)
            self.assertEqual(self.runtime(resume=folder, **opts).progress(), run.progress())
            incompatible = memory if mode == "online" else online
            with self.assertRaisesRegex(ValueError, "SDXL latent sampling"):
                self.runtime(resume=folder, **incompatible)
            if mode == "disk":
                resumed = self.runtime(resume=folder, **memory)
                self.model.calls = []
                self.model.factor.add_(1)
                with self.assertRaisesRegex(ValueError, "encoder changed"):
                    resumed.dataset.cache_latents(self.model)
                self.assertEqual(self.model.calls, [])
            state = folder / STATE_FILE
            record = json.loads(state.read_text(encoding="utf-8"))
            for marker in (None, "future-version"):
                record.pop("progress_sha256")
                record.pop("sdxl_latent_sampling", None)
                record.pop("sdxl_latent_encoder", None)
                if marker:
                    record["sdxl_latent_sampling"] = marker
                record["progress_sha256"] = fingerprint(record)
                state.write_text(json.dumps(record), encoding="utf-8")
                with self.subTest(mode=mode, marker=marker), patch(
                    "mikazuki.visit_plan_runtime.VisitPlan", side_effect=AssertionError("scanned the plan")
                ):
                    with self.assertRaisesRegex(ValueError, "SDXL latent sampling.*original trainer.*weights only"):
                        self.runtime(resume=folder, **opts)

    def test_legacy_flip_policy_and_unknown_versions(self):
        acc = AcceleratorStub()
        for model in ("anima", "sdxl"):
            for mode in ("online", "memory", "disk"):
                disk = mode == "disk"
                cached_sdxl = model == "sdxl" and mode != "online"
                opts = dict(backend=model + "-finetune", cache_latents=mode != "online",
                            cache_latents_to_disk=disk, visit_latent_cache_dir=None, output_dir=str(self.root))
                for flip in (False, True):
                    with self.subTest(model=model, mode=mode, flip=flip):
                        run = self.runtime(flip_aug=flip, **opts)
                        if cached_sdxl:
                            self.model.calls = []
                            run.dataset.cache_latents(self.model, 1, disk)
                        run._observed = 1
                        run.commit({"visit_batch": 0}, acc)
                        folder = self.root / f"{model}-{mode}-{flip}"
                        run.save_state(acc, folder)
                        state = folder / STATE_FILE
                        record = json.loads(state.read_text(encoding="utf-8"))
                        self.assertEqual(self.runtime(resume=folder, flip_aug=flip, **opts).progress(), run.progress())
                        if not flip:
                            self.assertNotIn("visit_flip_policy", record)
                            continue
                        self.assertEqual(record["visit_flip_policy"], model + "-flip-v1")
                        for marker in (None, "future-flip"):
                            record.pop("progress_sha256")
                            record.pop("visit_flip_policy", None)
                            if marker:
                                record["visit_flip_policy"] = marker
                            record["progress_sha256"] = fingerprint(record)
                            state.write_text(json.dumps(record), encoding="utf-8")
                            if cached_sdxl and marker is None:
                                # ad8af23 already used sdxl-flip-v1. Only normalize in memory.
                                resumed = self.runtime(resume=folder, flip_aug=True, **opts)
                                self.assertEqual(resumed.progress(), run.progress())
                                self.assertEqual(json.loads(state.read_text(encoding="utf-8")), record)
                            else:
                                with patch("mikazuki.visit_plan_runtime.VisitPlan", side_effect=AssertionError("scanned plan")):
                                    with self.assertRaisesRegex(ValueError, "horizontal flip policy.*weights only"):
                                        self.runtime(resume=folder, flip_aug=True, **opts)

    def test_malformed_encodes_never_published(self):
        for bad in (dict(latents=np.zeros((1, 8, 8), np.float32)),
                    dict(latents=np.full((4, 8, 8), np.nan, np.float32)),
                    dict(original_size=[64, 65]), dict(crop_ltrb=[0, 0, 64, 63])):
            self.model.bad = bad
            with self.assertRaisesRegex(RuntimeError, "latent cache failed"):
                self.warm(0, max_train_steps=1)
            self.assertFalse(list(self.shared.rglob("*.npz")))

    def test_explicit_directory_requires_disk_and_plan(self):
        for opts in (dict(visit_plan_config=None), dict(cache_latents_to_disk=False),
                     dict(visit_latent_cache_dir=" "), dict(visit_latent_cache_dir=1)):
            with self.assertRaisesRegex(ValueError, "visit_latent_cache_dir"):
                validate_config(self.cfg | opts, "sdxl-finetune")
        with self.assertRaisesRegex(ValueError, "visit_latent_cache_dir"):
            validate_config(self.cfg | dict(anima_latent_cache_mode="memory"), "anima-finetune")
        self.assertFalse(self.shared.exists())
