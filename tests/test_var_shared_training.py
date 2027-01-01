"""Exercise shared E in the normal Component entry and in fresh two-rank Gloo jobs."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors.torch import load_file
import toml
import torch

from mikazuki.anima_conditioning import var_features as vf
from mikazuki.anima_conditioning import var_training
from mikazuki.visit_plan import VisitPlan
from tests import test_var_train as entry
from tests.shared_e_fixture import encoder
from tests.test_visit_plan import write
from tests.var_train_fixture import make_fixture, synthetic
from tests.var_train_rank import trace
from tools.anima_var_train import preflight, run


class SharedTraining(unittest.TestCase):
    # Same exact recursive tensor/scalar comparisons as the v1 resume suite.
    assertStateEqual = entry.Entry.assertStateEqual

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Restoring the entire environment via patch.dict drops empty Git
        # configuration values in Windows child processes.
        if "ACCELERATE_USE_CPU" in os.environ:
            self.addCleanup(os.environ.__setitem__, "ACCELERATE_USE_CPU", os.environ["ACCELERATE_USE_CPU"])
        else:
            self.addCleanup(os.environ.pop, "ACCELERATE_USE_CPU", None)
        os.environ["ACCELERATE_USE_CPU"] = "true"
        torch.set_num_threads(1)

    def archives(self, path, *, reused=False):
        """A common directory may reuse rows across plans but never across layouts."""
        cfg = toml.load(path)
        directory = self.root / "shared"
        legacy, shared = directory / f"{path.stem}-v1.json", directory / f"{path.stem}-v2.json"
        enc = encoder()
        with VisitPlan(cfg["visit_plan_config"]) as plan:
            for dest, layout in ((legacy, "v1"), (shared, "shared-e")):
                report = {}
                header = vf.export_features(dest, plan, enc.tokenizer, lambda: enc,
                                            layout=layout, dtype="bf16", report=report)
                self.assertEqual(report["rows_written"], 0 if reused else header["unique"])
                self.assertEqual(report["rows_reused"], header["unique"] if reused else 0)
                if layout == "shared-e":
                    self.assertIs(report["table_reused"], reused)
            with vf.FeatureStore(legacy, plan) as old, vf.FeatureStore(shared, plan) as new:
                self.assertEqual(old.identity, new.identity)
                self.assertNotEqual(old.digest, new.digest)
                self.assertEqual(old.scan, new.scan)
                for visit in reversed(list(plan)):
                    a, b = old[visit.id], new[visit.id]
                    self.assertNotEqual(a["key"], b["key"])
                    self.assertEqual(vf._pack(a), vf._pack(b))
                    for field in ("length", "logical", "text_sha256"):
                        self.assertEqual(a[field], b[field])
        return legacy, shared

    def checkpoints(self, first, second, windows, world):
        # v1 and v2 intentionally use distinct model metadata. Compare model tensors,
        # all optimizer and scheduler values and the full RNG state of every rank.
        for step in windows:
            paths = [entry.state(p, step) for p in (first, second)]
            self.assertStateEqual(*(load_file(str(p / "model.safetensors")) for p in paths))
            for name in ("optimization.pt", *(f"rank-{r}.pt" for r in range(world))):
                self.assertStateEqual(*(torch.load(p / name, map_location="cpu", weights_only=True)
                                        for p in paths))

    def test_reordered_two_cycle_plans_and_latent_modes(self):
        for version in (1, 2):
            folder = self.root / f"plan-{version}"
            base = make_fixture(folder, mixed=version == 2, cache="off", accumulation=3, checkpoint=True)
            # Change order across cycles and reuse the previous plan's captions across
            # roots and resolutions. Preserve the default fixture in its own directory.
            cfg = toml.load(base)
            data = json.loads(Path(cfg["visit_plan_config"]).read_bytes())
            rows = [json.loads(line) for line in (folder / data["visits"]).read_bytes().splitlines()]
            cycles = [rows[:5], rows[5:10]]
            if version == 2:
                cycles[1].reverse()
            visits = [dict(row, pos=i) for cycle in cycles for i, row in enumerate(cycle)]
            plan_dir = folder / "two-cycles"
            plan_dir.mkdir()
            data.update(cycle_counts=[5, 5], roots={k: str(folder / k) for k in data["roots"]})
            plan = write(plan_dir, visits, data)
            path = entry.variant(base, f"case-{version}", visit_plan_config=str(plan))
            archives = self.archives(path, reused=version == 2)
            reference = None
            for mode in ("off", "memory", "disk"):
                options = dict(cache_latents=mode != "off", cache_latents_to_disk=mode == "disk")
                if mode == "disk":
                    options["visit_latent_cache_dir"] = str(folder / "latents")
                pair = [entry.variant(path, f"{mode}-{layout}", q35_feature_manifest=str(manifest), **options)
                        for layout, manifest in enumerate(archives, 1)]
                before, after = map(trace, pair)
                self.assertEqual(before["result"], dict(updates=2, window=2))
                self.assertEqual(after["result"], before["result"])
                self.assertEqual(after["steps"], before["steps"])
                if reference is None:
                    reference = before["steps"]
                    lengths = [[r["L"] for r in batch["rows"]] for s in reference for batch in s["rows"]]
                    self.assertTrue(any(min(batch) < 512 < max(batch) for batch in lengths))
                    self.assertEqual([s["metrics"]["count"] for s in reference], [5, 5])
                self.assertEqual(after["steps"], reference)
                self.checkpoints(*pair, (1, 2), world=1)
                if mode == "disk":
                    self.assertGreater(before["cache"][0]["encoded"], 0)
                    self.assertEqual(after["cache"][0]["encoded"], 0)
                    self.assertEqual(after["cache"][0]["hits"], before["cache"][0]["encoded"])
                    with synthetic(), patch.object(var_training.var_artifacts, "build_model",
                                                   side_effect=AssertionError):
                        done = run(["--config_file", str(pair[1]), "--resume", str(entry.state(pair[1], 2))])
                    self.assertEqual(done, dict(updates=0, window=2))
            entry.event("shared-e-single", plan=version, modes=3, cycles=2, exact=True,
                        losses=[s["metrics"]["loss"] for s in reference], rows_reused=version == 2,
                        terminal_updates=done["updates"])

    def test_native_gloo_and_same_archive_restart_only(self):
        base = make_fixture(self.root / "mixed", cache="disk", accumulation=2)
        legacy, shared = self.archives(base)
        jobs = [entry.variant(base, f"full-{i}", q35_feature_manifest=str(path))
                for i, path in enumerate((legacy, shared))]
        entry.pair(self.root / "full", *jobs)
        old, new = map(entry.ranks, jobs)
        for a, b in zip(old, new, strict=True):
            self.assertEqual(a["steps"], b["steps"])
            self.assertEqual(a["result"], b["result"])
            self.assertEqual(b["result"], dict(updates=4, window=4))
        self.checkpoints(*jobs, range(1, 5), world=2)
        self.assertEqual(sum(s["metrics"]["count"] for s in new[0]["steps"]), 20)
        rows = [r for rank in new for s in rank["steps"] for batch in s["rows"] for r in batch["rows"]]
        self.assertEqual(sum(not r["real"] for r in rows), 4)
        self.assertEqual(sorted(tuple(r["visit"]) for r in rows if r["real"]),
                         [(c, i) for c, n in enumerate((5, 5, 10), 1) for i in range(n)])
        for left, right in zip(new[0]["steps"], new[1]["steps"], strict=True):
            for field in ("gradients", "model", "cursor", "lr"):
                self.assertEqual(left[field], right[field])
            self.assertNotEqual(left["rng"], right["rng"])

        resumed = [entry.variant(path, f"restart-{i}", resume=str(entry.state(path, 1)),
                                 max_data_loader_n_workers=workers)
                   for i, (path, workers) in enumerate(zip(jobs, (0, 2), strict=True))]
        entry.pair(self.root / "restart", *resumed)
        for source, replay in zip(jobs, resumed, strict=True):
            for a, b in zip(entry.ranks(source), entry.ranks(replay), strict=True):
                self.assertEqual(b["steps"], a["steps"][1:])
                self.assertEqual(b["result"], dict(updates=3, window=4))
                self.assertEqual(b["cache"][0]["encoded"], 0)
            self.checkpoints(source, replay, range(2, 5), world=2)

        alternate = self.root / "other-table" / "features.json"
        enc = encoder(offset=1)
        with VisitPlan(toml.load(base)["visit_plan_config"]) as plan:
            other = vf.export_features(alternate, plan, enc.tokenizer, lambda: enc, layout="shared-e", dtype="bf16")
        original = json.loads(shared.read_bytes())
        self.assertEqual(original["identity"], other["identity"])
        self.assertNotEqual(original["table_id"], other["table_id"])
        with synthetic(), patch.object(var_training.var_artifacts, "build_model", side_effect=AssertionError):
            for source, target in ((jobs[0], shared), (jobs[1], legacy), (jobs[1], alternate)):
                cfg = dict(toml.load(source), q35_feature_manifest=str(target), resume=str(entry.state(source, 1)))
                with self.assertRaisesRegex(ValueError, "checkpoint identity"):
                    preflight(cfg, world_size=2)
        entry.event("shared-e-gloo", world=2, updates=4, resumed=3, placeholder=4,
                    workers=[0, 2], foreign_rejected=3, exact=True,
                    losses=[s["metrics"]["loss"] for s in new[0]["steps"]])
