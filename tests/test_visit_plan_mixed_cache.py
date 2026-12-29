"""Disk-cache compatibility between v1 single-source caches and mixed plans.

The cache folder of a mixed plan is the smallest resolved variant identity; per-file
keys still carry each asset's own variant identity. Tested separately:
- compatible v1 1024 cache -> mixed plan with 1024+1536 roots (actual hits)
- compatible v1 1536 cache -> mixed plan whose smallest resolved variant is 1536 (actual hits)
- v1 1536 cache -> mixed plan that includes 1024 (safe rebuild, never a wrong hit)
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from mikazuki.visit_plan_runtime import VisitRuntime

PICTURES = {
    ("low", "x.png"): ((64, 64), (200, 10, 10)),
    ("low", "y.png"): ((32, 64), (210, 20, 20)),
    ("high", "x.png"): ((96, 64), (10, 10, 200)),
    ("high", "y.png"): ((64, 128), (20, 20, 210)),
}
RECORDS = [
    dict(cycle=1, pos=0, root="low", image="x.png", caption="low x one"),
    dict(cycle=1, pos=1, root="high", image="x.png", caption="high x one"),
    dict(cycle=2, pos=0, root="low", image="x.png", caption="low x two"),
    dict(cycle=2, pos=1, root="high", image="x.png", caption="high x two"),
]
V1_1024 = [
    dict(cycle=1, pos=0, root="low", image="x.png", caption="low x one"),
    dict(cycle=2, pos=0, root="low", image="x.png", caption="low x two"),
]
V1_1536 = [
    dict(cycle=1, pos=0, root="high", image="x.png", caption="high x one"),
    dict(cycle=2, pos=0, root="high", image="x.png", caption="high x two"),
]


def write(path, records, manifest):
    raw = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in records)
    path.mkdir(parents=True, exist_ok=True)
    (path / "visits.jsonl").write_bytes(raw)
    manifest["visits_sha256"] = sha256(raw).hexdigest()
    dst = path / "plan.json"
    dst.write_text(json.dumps(manifest), encoding="utf-8")
    return dst


class Info:
    def __init__(self, key, repeat, caption, reg, path):
        self.absolute_path = path
        self.caption = caption
        self.image_key = key

    def __setstate__(self, state):
        self.__dict__.update(state)


class Base:
    def __init__(self, **kwargs):
        pass

    def is_latent_cacheable(self):
        return True


def encode_batch(model, items, flip, alpha, crop):
    for info in items:
        w, h = info.bucket_reso
        iw, ih = info.image_size
        suffix = f"_{h // 8}x{w // 8}"
        ratio = iw / ih
        rw, rh = (h * ratio, h) if w / h > ratio else (w, w / ratio)
        left, top = (w - rw) // 2, (h - rh) // 2
        # Distinct value per source root so a wrong cross-variant hit is visible.
        value = 1.0 if "/low/" in Path(info.absolute_path).as_posix() else -1.0
        np.savez(info.latents_npz, **{
            "latents" + suffix: np.full((16, h // 8, w // 8), value, dtype=np.float32),
            "original_size" + suffix: np.array([iw, ih]),
            "crop_ltrb" + suffix: np.array([left, top, left + rw, top + rh])})


class Module:
    ImageInfo = Info
    BaseDataset = Base
    coder = staticmethod(encode_batch)


def make_fixture(root):
    for (name, image), ((w, h), colour) in PICTURES.items():
        (root / name).mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (w, h), colour).save(root / name / image)
    paths = {}
    paths["mixed"] = write(root / "plans" / "mixed", RECORDS,
                           dict(format="dts.visit_plan", version=2, source_variant="mixed",
                                roots={"low": "../../low", "high": "../../high"},
                                root_variants={"low": "1024", "high": "1536"},
                                cycle_counts=[2, 2], visits="visits.jsonl"))
    paths["mixed1536"] = write(root / "plans" / "mixed1536", V1_1536,
                               dict(format="dts.visit_plan", version=2, source_variant="mixed",
                                    roots={"high": "../../high"}, root_variants={"high": "1536"},
                                    cycle_counts=[1, 1], visits="visits.jsonl"))
    paths["v1_1024"] = write(root / "plans" / "v1_1024", V1_1024,
                             dict(format="dts.visit_plan", version=1, source_variant="1024",
                                  roots={"low": "../../low"}, cycle_counts=[1, 1], visits="visits.jsonl"))
    paths["v1_1536"] = write(root / "plans" / "v1_1536", V1_1536,
                             dict(format="dts.visit_plan", version=1, source_variant="1536",
                                  roots={"high": "../../high"}, cycle_counts=[1, 1], visits="visits.jsonl"))
    return paths


def make_runtime(plan_path, cache_dir, root):
    cfg = dict(visit_plan_config=str(plan_path), resolution="128,128", enable_bucket=True,
               bucket_no_upscale=True, min_bucket_reso=32, max_bucket_reso=128, bucket_reso_steps=32,
               seed=45, train_batch_size=1, gradient_accumulation_steps=1,
               cache_latents=True, cache_latents_to_disk=True,
               visit_latent_cache_dir=str(cache_dir), output_dir=str(root / "out"))
    runtime = VisitRuntime(SimpleNamespace(**cfg), "anima-finetune", dataset_module=Module)
    ds = runtime.dataset
    ds.base.set_current_strategies = lambda: None
    ds.base.latents_caching_strategy = SimpleNamespace(cache_to_disk=True, batch_size=1,
                                                       cache_batch_latents=Module.coder)
    return runtime


def warm(paths, name, cache_dir, root):
    runtime = make_runtime(paths[name], cache_dir, root)
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.zero_()
    model.register_buffer("factor", torch.tensor(1.0))
    runtime.dataset.new_cache_latents(model, SimpleNamespace())
    stats = dict(runtime.dataset.cache_stats)
    paths_to_assets = {}
    for i in range(len(runtime.plan)):
        info = runtime.dataset._info(i, runtime.plan[i])
        paths_to_assets[(runtime.plan[i].root, runtime.plan[i].image)] = info.latents_npz
    runtime.plan.close()
    return stats, paths_to_assets, runtime.dataset.disk


def value_of(npz_path):
    with np.load(npz_path, allow_pickle=False) as data:
        key = next(k for k in data.files if k.startswith("latents_"))
        return float(data[key].flat[0])


class MixedCacheCompatibility(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = make_fixture(self.root)

    def test_v1_1024_cache_reused_by_mixed(self):
        cache = self.root / "cache1024"
        s1, _, folder = warm(self.paths, "v1_1024", cache, self.root)
        self.assertEqual(s1, dict(assets=1, hits=0, encoded=1, invalid=0))
        self.assertEqual(len(list(folder.rglob("*.npz"))), 1)
        s2, assets, folder2 = warm(self.paths, "mixed", cache, self.root)
        self.assertEqual(s2, dict(assets=2, hits=1, encoded=1, invalid=0))
        self.assertEqual(folder2, folder)
        self.assertEqual(value_of(assets[("low", "x.png")]), 1.0)
        self.assertEqual(value_of(assets[("high", "x.png")]), -1.0)

    def test_v1_1536_cache_reused_when_mixed_resolves_1536(self):
        cache = self.root / "cache1536only"
        s1, _, folder = warm(self.paths, "v1_1536", cache, self.root)
        self.assertEqual(s1, dict(assets=1, hits=0, encoded=1, invalid=0))
        s2, assets, folder2 = warm(self.paths, "mixed1536", cache, self.root)
        self.assertEqual(s2, dict(assets=1, hits=1, encoded=0, invalid=0))
        self.assertEqual(folder2, folder)
        self.assertEqual(value_of(assets[("high", "x.png")]), -1.0)

    def test_v1_1536_cache_to_both_variant_mixed_is_safe_rebuild(self):
        cache = self.root / "cache1536"
        s1, cached1536, folder1536 = warm(self.paths, "v1_1536", cache, self.root)
        self.assertEqual(s1, dict(assets=1, hits=0, encoded=1, invalid=0))
        self.assertEqual(value_of(cached1536[("high", "x.png")]), -1.0)
        s2, assets, folder_mixed = warm(self.paths, "mixed", cache, self.root)
        # The mixed plan's smallest variant identity is 1024, so the old 1536 folder is
        # not touched; both assets are rebuilt in the 1024 folder with correct content.
        self.assertEqual(s2, dict(assets=2, hits=0, encoded=2, invalid=0))
        self.assertNotEqual(folder_mixed, folder1536)
        self.assertEqual(len(list(folder1536.rglob("*.npz"))), 1)
        self.assertEqual(len(list(folder_mixed.rglob("*.npz"))), 2)
        self.assertEqual(value_of(assets[("low", "x.png")]), 1.0)
        self.assertEqual(value_of(assets[("high", "x.png")]), -1.0)


if __name__ == "__main__":
    unittest.main()
