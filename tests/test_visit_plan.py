"""Portable plan contract tests. Use only temporary synthetic data."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest

from PIL import Image

from mikazuki.visit_plan import VisitPlan, VisitSchedule, preflight, validate_config
from tools.visit_plan import example


def make_plan(path, counts=(13, 9)):
    a, b = path / "两 朵", path / "other"
    a.mkdir()
    b.mkdir()
    for p, size in ((a/"a.png", (64,64)), (b/"a.png", (96,64)), (a/"z.png", (64,96)),
                    (a/"excluded.png", (64,64))):
        Image.new("RGB", size, (1, 2, 3)).save(p)
    records = []
    for c, n in enumerate(counts, 1):
        for i in range(n):
            root = "a" if i%4 else "b"
            records.append(dict(cycle=c, pos=i, root=root, image="z.png" if i == 1 else "a.png",
                                caption=" @_@, 天空, Sky, Sky  " if i in (2, 3) else f"demo, {c} / {i}"))
    manifest = dict(format="dts.visit_plan", version=1, roots={"a":a.name,"b":b.name}, source_variant="1024",
                    cycle_counts=list(counts), visits="visits.jsonl")
    return write(path, records, manifest)


def write(path, records, manifest):
    raw = b"".join((json.dumps(r, ensure_ascii=False)+"\n").encode() for r in records)
    (path / "visits.jsonl").write_bytes(raw)
    manifest["visits_sha256"] = hashlib.sha256(raw).hexdigest()
    dst = path/"plan.json"
    dst.write_text(json.dumps(manifest), encoding="utf-8")
    return dst


def config(path):
    return dict(visit_plan_config=str(path), resolution="64,64", enable_bucket=True,
                min_bucket_reso=32, max_bucket_reso=128, bucket_reso_steps=32,
                seed=45, gradient_accumulation_steps=2, train_batch_size=2)


class Contract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = make_plan(self.root)
        self.cfg = config(self.path)

    def test_demo(self):
        with VisitPlan(example(self.root/"demo")) as plan:
            self.assertEqual([v.caption for v in plan], [
                "score 8, best quality, sky, @demo", "best quality, sky",
                "score 8, best quality, sky", "best quality, sky, @demo"])
            self.assertEqual(plan.at(2,1),plan[3])

    def test_random_access(self):
        with VisitPlan(self.path) as plan:
            rows = list(plan)
            self.assertEqual(rows[2].caption, " @_@, 天空, Sky, Sky  ")
            self.assertEqual(rows[2].caption,rows[3].caption)
            self.assertNotEqual(rows[2].id,rows[3].id)
            self.assertNotEqual(plan.locate(rows[0]),plan.locate(rows[2]))
            with pickle.loads(pickle.dumps(plan)) as child:
                for v in reversed(rows):
                    self.assertEqual(child.at(*v.id),v)
            with self.assertRaises(ValueError):
                plan.at(1,-1)
            with self.assertRaises(ValueError):
                plan.at(1,13)

    def test_schema_and_paths(self):
        manifest = json.loads(self.path.read_text())
        records = [json.loads(line) for line in (self.root/"visits.jsonl").read_bytes().splitlines()]
        for change in (dict(pos=1),dict(cycle=True),dict(pos=False),dict(root="missing"),dict(caption=" "),
                       dict(caption=0),dict(image="../outside"),dict(image="folder\\..\\file"),
                       dict(image="D:relative"),dict(image="C:/bad"),dict(image="/outside"),dict(image="//server/share")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, r"\(1, 0\)"):
                VisitPlan(write(self.root,[records[0] | change]+records[1:],manifest))
        for change in (dict(version=True),dict(cycle_counts=[13]),dict(cycle_counts=[13,10]),
                       dict(source_variant=1024),dict(cycle_counts=[1.0])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                VisitPlan(write(self.root,records,manifest | change))
        write(self.root, records, manifest)
        self.path.write_text(json.dumps(manifest | dict(visits_sha256="0"*64)))
        with self.assertRaisesRegex(ValueError,"sha256"):
            VisitPlan(self.path)

    def test_link_escape(self):
        link = self.root/"other/a.png"
        link.unlink()
        try:
            link.symlink_to(self.root/"两 朵/a.png")
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaisesRegex(ValueError,r"\(1, 0\)"):
            preflight(self.cfg, "sdxl-finetune")

    def test_missing_corrupt_and_metadata(self):
        image = self.root/"other/a.png"
        image.unlink()
        result=preflight(self.cfg,"anima-finetune",inspect_images=False)
        self.assertFalse(result["images_checked"])
        for corrupt in (False, True):
            if corrupt:
                image.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, r"\(1, 0\)"):
                preflight(self.cfg,"anima-finetune")

    def test_config_conflicts(self):
        for key, value in (("in_json","0"),("dataset_config","other.toml"),("train_data_dir","x"),
                           ("caption_prefix","off"),("anima_text_encoder_cache_mode","disk"),
                           ("cache_text_encoder_outputs","false"),("cache_text_encoder_outputs_to_disk",True),
                           ("shuffle_caption",True),("dataset_repeats",2),("max_train_epochs",2),
                           ("multi_caption_config","m.json"),("caption_dropout_every_n_epochs",2),
                           ("caption_tag_dropout_rate",.1),("token_warmup_step",5),("enable_wildcard",True)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,key):
                validate_config(self.cfg|{key:value,"skip_cache_check":True},"anima-finetune")
        with self.assertRaisesRegex(ValueError,"lora"):
            validate_config(self.cfg,"sdxl-lora")
        validate_config({"shuffle_caption":True},"sdxl-lora")

    def test_schedule(self):
        with VisitPlan(self.path) as plan:
            for world in (1,2):
                for accum in (1,3):
                    cfg = self.cfg | dict(gradient_accumulation_steps=accum)
                    s = VisitSchedule(plan,cfg,"anima-finetune",world_size=world)
                    other = VisitSchedule(plan,cfg,"anima-finetune",world_size=world)
                    self.assertEqual(s.fingerprint,other.fingerprint)
                    actual=[]
                    for i in range(len(s)):
                        ids=[v for rank in range(world) for v in s.local(i,rank)]
                        self.assertTrue(ids)
                        self.assertEqual(len({plan[j].cycle for j in ids}),1)
                        self.assertEqual(len({s.buckets.select(*s.sizes[2*j:2*j+2])[0] for j in ids}),1)
                        actual.extend(ids)
                    self.assertEqual(Counter(actual), Counter(range(len(plan))))
                    self.assertEqual([plan[i].cycle for i in actual],[1]*13+[2]*9)
                    self.assertTrue(set(s.cycle_ends).issubset(s.ends))
                    self.assertEqual(s.budget()["scheduled_visits"],len(plan))
                    if world==2:
                        self.assertGreater(s.budget()["placeholders"],0)
                    short = VisitSchedule(plan,cfg | dict(max_train_steps=1),"anima-finetune",world_size=world)
                    self.assertEqual(short.stop,s.ends[0])
                    self.assertTrue(short.budget()["truncated"])
                    with self.assertRaisesRegex(ValueError,"max_train_steps"):
                        VisitSchedule(plan,cfg|dict(max_train_steps=s.steps+1),"anima-finetune",world_size=world)
