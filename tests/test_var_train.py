"""End-to-end training entry. Run this suite in a fresh interpreter for runtime isolation."""
from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import toml
import torch

from mikazuki.anima_conditioning import var_training
from mikazuki.anima_conditioning.features import digest
from tests.anima_ddp_probe import run_pair
from tests.var_train_fixture import make_fixture, synthetic
from tests.var_train_rank import trace
from tools import anima_var_features, anima_var_train
from tools.anima_var_train import preflight, run


def event(case, **values):
    print("VAR_TRAIN", json.dumps(dict(case=case, **values)), flush=True)


def variant(path, name, **kwargs):
    data = toml.load(path)
    cfg = dict(data, output_name=name)
    cfg.update(kwargs)
    target = path.with_name(name + ".toml")
    target.write_text(toml.dumps(cfg), encoding="utf-8")
    return target


def state(path, step):
    return path.parent / "out" / path.stem / f"step-{step:08d}"


def ranks(path):
    return [json.loads(path.with_suffix(f".rank{i}.json").read_text(encoding="utf-8")) for i in (0, 1)]


def pair(folder, *configs):
    result = run_pair(folder, "tests.var_train_rank", list(map(str, configs)), timeout=480)
    if result != (0, 0):
        raise AssertionError([p.read_text(encoding="utf-8")[-2300:] for p in folder.glob("rank*.log")])


class Entry(unittest.TestCase):
    def assertStateEqual(self, left, right):
        self.assertIs(type(left), type(right))
        if isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assertStateEqual(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            for a, b in zip(left, right, strict=True):
                self.assertStateEqual(a, b)
        elif torch.is_tensor(left):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        else:
            self.assertEqual(left, right)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "输入 1"
        if "ACCELERATE_USE_CPU" in os.environ:
            self.addCleanup(os.environ.__setitem__, "ACCELERATE_USE_CPU", os.environ["ACCELERATE_USE_CPU"])
        else:
            self.addCleanup(os.environ.pop, "ACCELERATE_USE_CPU", None)
        os.environ["ACCELERATE_USE_CPU"] = "true"
        torch.set_num_threads(1)

    def test_empty_migration_never_runs_a_training_job(self):
        with patch.object(anima_var_train, "_context", side_effect=AssertionError), \
                patch.object(anima_var_train, "parse_config", side_effect=AssertionError), \
                patch.object(var_training, "train", side_effect=AssertionError):
            for opts in (["--migrate="], ["--migrate", ""], ["--migrate", "  \t"]):
                with self.subTest(opts=opts), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                    run(["--config_file", "unused.toml", *opts])
                self.assertEqual(err.exception.code, 2)

    def test_verify_and_preflight_report_current_subset_of_full_archive(self):
        from mikazuki.anima_conditioning.var_schedule import budget
        from mikazuki.anima_conditioning.var_scan import check_plan
        from mikazuki.visit_plan import VisitPlan
        from tests.var_feature_fixture import synthetic_encoder

        path = variant(make_fixture(self.root), "small", max_train_steps=1)
        cfg = toml.load(path)
        manifest = Path(cfg["q35_feature_manifest"])
        before = digest(manifest)
        with VisitPlan(cfg["visit_plan_config"]) as plan:
            expected = check_plan(plan, synthetic_encoder().tokenizer, required=budget(cfg))
        verified = anima_var_features.run(["verify", "--config", str(path), "--manifest", str(manifest),
                                           "--plan", cfg["visit_plan_config"]])
        with synthetic():
            report = preflight(cfg)
        self.assertEqual(report["budget"]["scheduled_visits"], 4)
        for scan in (verified, report["feature_scan"]):
            self.assertEqual(scan["full"]["visits"], 20)
            self.assertEqual(scan["archive_budget"], expected["full"])
            self.assertEqual(scan["budget"], expected["budget"])
        self.assertEqual(digest(manifest), before)

    def test_adamw_eps_must_survive_float32_before_model_load(self):
        for muon in (False, True):
            path = make_fixture(self.root / str(muon), muon=muon, short_run=True)
            cfg = toml.load(path)
            policy = json.loads(Path(cfg["parameter_policy_config"]).read_text("utf-8"))
            for eps in (0, 1e-50, 2.0**-150, 1e39):
                policy["optimizer_profiles"]["adamw"]["args"]["eps"] = eps
                with self.subTest(muon=muon, eps=eps), self.assertRaisesRegex(ValueError, "eps"):
                    preflight(cfg, policy=policy)
            self.assertFalse((path.parent / "out").exists())

    def test_nonfinite_update_cannot_publish_or_log_a_success(self):
        path = make_fixture(self.root, muon=False, cache="off", short_run=True)
        original = var_training.component

        def faulty(model, task):
            optimizer, scheduler = original(model, task)
            param = next(p for p in model.parameters() if p.requires_grad)
            step = optimizer.step

            def with_nan(*a, **kw):
                result = step(*a, **kw)
                with torch.no_grad():
                    param.view(-1)[0] = float("nan")
                return result

            optimizer.step = with_nan
            return optimizer, scheduler

        with synthetic(), patch.object(var_training, "component", faulty), \
                patch.object(var_training, "_log") as logged, \
                self.assertRaisesRegex(RuntimeError, "nonfinite parameter after optimizer step"):
            run(["--config_file", str(path)])
        logged.assert_not_called()
        self.assertFalse((path.parent / "out" / "first" / "step-00000001").exists())

    def test_tail_reaches_loss_parameters_and_startup_guard(self):
        reports = []
        for suffix in ("X", "Y"):
            path = make_fixture(self.root / suffix, suffix=suffix, short_run=True)
            with synthetic():
                cfg = toml.load(path)
                stream = io.StringIO()
                with redirect_stderr(stream):
                    report = run(["--config_file", str(path), "--preflight", "--step-costs"])
                costs = [json.loads(l) for l in stream.getvalue().splitlines() if l.startswith("{")]
                self.assertEqual([r["M"] for r in costs], [513])
                self.assertEqual(preflight(cfg), report)
                self.assertFalse((path.parent / "out").exists())
            with self.assertRaises(ValueError):
                run(["--config_file", str(path), "--q35_max_tokens", "512", "--preflight"])
            reports.append(trace(path)["steps"][0])
        x, y = reports
        for k in ("rng", "lr", "cursor"):
            self.assertEqual(x[k], y[k])
        self.assertEqual(x["rows"][0]["image"], y["rows"][0]["image"])
        for k in ("model", "gradients", "query", "source"):
            self.assertNotEqual(x[k], y[k])
        self.assertNotEqual(x["metrics"]["loss"], y["metrics"]["loss"])
        event("tail", loss=[s["metrics"]["loss"] for s in reports], different_gradients=True,
              different_projections=True, length=513)

    def test_two_plans_three_latent_modes(self):
        for mixed in (False, True):
            base = make_fixture(self.root / str(mixed), mixed=mixed, cache="off", accumulation=3,
                                muon=False, checkpoint=True, freeze=("source_proj",))
            # Run the same capped, first-long-inclusive task in each mode.
            reports = []
            for mode in ("off", "memory", "disk", "reuse"):
                overrides = dict(cache_latents=mode != "off", cache_latents_to_disk=mode in ("disk", "reuse"),
                                 max_train_steps=3)
                if overrides["cache_latents_to_disk"]:
                    overrides["visit_latent_cache_dir"] = str(base.parent / "latents")
                path = variant(base, mode, **overrides)
                reports.append(trace(path))
            a, b, c, d = reports
            self.assertGreater(c["cache"][0]["encoded"], 0)
            self.assertEqual(c["cache"][0]["encoded"], d["cache"][0]["hits"])
            self.assertEqual(0, d["cache"][0]["encoded"])
            for other in (b, c, d):
                self.assertEqual(a["steps"], other["steps"])
            rows = [r for s in a["steps"] for batch in s["rows"] for r in batch["rows"]]
            self.assertEqual({r["flip"] for r in rows}, {True, False})
            self.assertIn(513, [r["L"] for r in rows])
            self.assertEqual(1, len({s["source"] for s in a["steps"]}))
            self.assertEqual(3, len({s["query"] for s in a["steps"]}))
            event("cache", version=2 if mixed else 1, identical=True, visits=len(rows),
                  cold=c["cache"][0], warm=d["cache"][0])

    def test_resume_rejects_foreign_identity_before_weights(self):
        path = make_fixture(self.root, short_run=True)
        trace(path)
        cfg = dict(toml.load(path), resume=str(state(path.with_stem("first"), 1)))
        second = toml.load(make_fixture(self.root / "second", short_run=True, suffix="Y"))
        rejected = []
        with synthetic(), patch.object(var_training.var_artifacts, "build_model") as build:
            for key, value in (("seed", 5), ("q35_max_tokens", 1024), ("gradient_checkpointing", True),
                               ("visit_plan_config", second["visit_plan_config"]),
                               ("q35_feature_manifest", second["q35_feature_manifest"])):
                with self.assertRaises(ValueError):
                    preflight(dict(cfg, **{key:value}))
                rejected.append(key)
            with patch.object(var_training, "MASK_POLICY", "wrong"):
                with self.assertRaisesRegex(ValueError, "identity"):
                    preflight(cfg)
                rejected.append("mask_policy")
            for key in ("pretrained_model_name_or_path", "q35_adapter_manifest", "vae"):
                file = Path(cfg[key])
                original = file.read_bytes()
                file.write_bytes(original + b"!")
                with self.assertRaisesRegex(ValueError, "identity"):
                    preflight(cfg)
                file.write_bytes(original)
                rejected.append(key)
            self.assertEqual(run(["--config_file", str(path), "--resume", cfg["resume"]])["updates"], 0)
            build.assert_not_called()
        event("negative", rejected=rejected)

    def test_native_gloo_windows_relaunch(self):
        cfg = make_fixture(self.root)
        first = cfg.with_stem("first")
        extra = []
        for accum, mode, frozen in ((1, "off", ("query_proj",)), (3, "memory", ("",))):
            extra.append(make_fixture(self.root / mode, accumulation=accum, cache=mode,
                                      muon=accum == 3, freeze=frozen, checkpoint=True))
        # Windows torch FileStore does not unescape percent-encoded file:// URIs.
        # Rendezvous outside the localized training directory.
        pair(self.root.parent / "continuous", cfg, *extra)
        for path, accum in zip([cfg, *extra], [2, 1, 3]):
            left, right = ranks(path)
            self.assertEqual(sum(s["metrics"]["count"] for s in left["steps"]), 20)
            for x, y in zip(left["steps"], right["steps"], strict=True):
                for k in ("gradients", "model", "lr", "cursor"):
                    self.assertEqual(x[k], y[k])
                self.assertNotEqual(x["rng"], y["rng"])
            visits = [r for rank in (left, right) for s in rank["steps"] for b in s["rows"] for r in b["rows"]]
            real = [r for r in visits if r["real"]]
            self.assertEqual(sorted(tuple(r["visit"]) for r in real),
                             [(c, i) for c, n in enumerate([5, 5, 10], 1) for i in range(n)])
            self.assertGreater(len(visits), len(real))
            widths = [[max(r["S"] for r in b["rows"]) for s in rank["steps"] for b in s["rows"]]
                      for rank in (left, right)]
            self.assertNotEqual(*widths)
            event("gloo", accumulation=accum, steps=len(left["steps"]), visits=len(real),
                  placeholder=len(visits)-len(real), widths=widths, metrics=[s["metrics"] for s in left["steps"]])

        original = ranks(cfg)
        end = len(original[0]["steps"])
        self.assertEqual(end, 4)
        self.assertFalse(any(r["L"] > 512 for a in original for b in a["steps"][0]["rows"] for r in b["rows"]))
        self.assertTrue(any(r["L"] > 512 for a in original for b in a["steps"][1]["rows"] for r in b["rows"]))
        jobs = [variant(cfg, f"again{i}", resume=str(state(first, i)), max_data_loader_n_workers=2 if i == 1 else 0)
                for i in range(1, end+1)]
        bad = self.root / "bad"
        shutil.copytree(state(first, 1), bad)
        (bad / "rank-1.pt").write_bytes(b"corrupt")
        fault = variant(cfg, "one-fault")
        pair(self.root.parent / "restarted", *jobs, fault)
        for i, job in enumerate(jobs, 1):
            for old, resumed in zip(original, ranks(job)):
                self.assertEqual(old["steps"][i:], resumed["steps"])
                self.assertEqual(resumed["result"], dict(updates=end-i, window=end))
                if i != end:
                    self.assertEqual(resumed["cache"][0]["encoded"], 0)
            for step in range(i+1, end+1):
                for f in ("rank-0.pt", "rank-1.pt"):
                    self.assertEqual(digest(state(first, step) / f), digest(state(job, step) / f), f)
                # torch.save storage deduplication can differ after load_state_dict.
                # Compare all typed tensors and scalar state, not their zip containers.
                states = [torch.load(state(p, step) / "optimization.pt", weights_only=True, map_location="cpu")
                          for p in (first, job)]
                self.assertStateEqual(*states)
        event("restart", exact=True, steps=end, resumed=[3, 2, 1, 0], worker_change=[0, 2], corrupt_rank_rejected=True)
