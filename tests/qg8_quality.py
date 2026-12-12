"""QG-8 CPU-only quality replay with synthetic evidence and frozen-input mutations."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch

from tools import sd35_long_quality as audit


def _save(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _split(q7, train):
    train.mkdir(parents=True)
    files = []
    for i in range(8):
        photo = q7 / f"d1_{i:03d}.jpg"
        text = photo.with_suffix(".txt")
        Image.new("RGB", (512, 512), (i * 30, 64, 32)).save(photo)
        text.write_text(f"caption {i}", encoding="utf-8")
        if i < 4:
            for path in (photo, text):
                (train / path.name).write_bytes(path.read_bytes())
        with Image.open(photo) as image:
            rgb = image.convert("RGB")
        files.append(dict(subset="train" if i < 4 else "holdout", path=str(photo),
                          sha256=audit.digest(photo), caption_sha256=audit.digest(text),
                          decoded_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest()))
    with Image.open(q7 / "d1_003.jpg") as a, Image.open(q7 / "d1_004.jpg") as b:
        delta = np.asarray(a.resize((32, 32)), dtype=np.float32)/255 - np.asarray(b.resize((32, 32)), dtype=np.float32)/255
    return dict(files=files, minimum_train_holdout_rgb_mae_32x32=float(np.abs(delta).mean()))


def _trace():
    grid = []
    for i in range(4, 8):
        key = f"d1_{i:03d}"
        for seed in (71 + 100*i, 72 + 100*i):
            noise, _ = audit._noise(seed)
            for sigma in (0.25, 0.5, 0.75):
                grid.append(dict(image=key, seed=seed, sigma=sigma, noise_sha256=noise,
                                 noisy_sha256=_hash(str((key, seed, sigma))), latent_sha256=_hash(key),
                                 context_sha256=_hash(key+"c"), pooled_sha256=_hash(key+"p")))
    return grid


def _export(path, profile, head, base_hash):
    path.parent.mkdir(parents=True)
    ref, _ = audit._reference(profile, 128, reproducible=True)
    meta = dict(ss_steps="128", ss_seed="123456", ss_network_dim="4", ss_sd_scripts_commit_hash=head,
                ss_mixed_precision="bf16", ss_resolution="(512, 512)", ss_new_sd_model_hash=base_hash,
                ss_dts_parameter_policy_train_type="sd3-lora", ss_dts_parameter_policy_hash=ref["policy_hash"],
                ss_dts_parameter_policy_topology=ref["runtime_topology_fingerprint"],
                ss_dts_parameter_policy_execution_signature=ref["execution_signature"],
                ss_dts_parameter_policy_execution_identity=json.dumps(ref["execution_identity"]),
                ss_dts_parameter_policy_scheduler_signature=ref["scheduler_signature"],
                ss_dts_parameter_policy_trainable_parameter_elements="7403520",
                ss_dts_parameter_policy_trainable_parameter_tensors="526")
    save_file({"w": torch.ones(1, dtype=torch.bfloat16)}, str(path), metadata=meta)
    return audit._adapter(path, profile, head, base_hash)


class QualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        cls.q7 = root / "prior"
        cls.train = cls.q7 / "data/four/1_smoke"
        folder = cls.folder = root / "quality"
        out = cls.out = folder / "result"
        out.mkdir(parents=True)
        cls.prompts = ["tea", "fox", "lake"]
        design = cls.design = dict(
            **_split(cls.q7, cls.train), qg7=str(cls.q7), head="a"*40, tree="b"*40,
            validation=dict(noise_seeds=[71, 72], sigmas=[0.25, 0.5, 0.75],
                            mean_ratio_max=1.1, per_image_mean_ratio_max=1.25),
            sampling=dict(steps=24, prompts=[dict(id=p, seed=i) for i, p in enumerate(cls.prompts)],
                          luma_std_min=0.04, extreme_fraction_max=0.95, extreme_luma_inclusive=[0.01, 0.99],
                          pairwise_min_rgb_mae=0.04, min_changed_vs_base=2))
        assets = {k: str(cls.q7 / k) for k in audit.ASSETS}
        for k, p in assets.items():
            Path(p).write_bytes(k.encode())
        hashes = {p: audit.digest(Path(p)) for p in assets.values()}
        _save(cls.q7 / "plan.json", dict(models=assets, inputs=hashes))
        design["plan_sha256"] = audit.digest(cls.q7 / "plan.json")
        _save(cls.q7 / "environment.json", dict(gpu="gpu", torch="torch"))
        _save(folder / "prespec.json", design)
        (folder / "evaluate.py").write_bytes(b"unexecuted")
        spec_hash, script_hash = audit.digest(folder / "prespec.json"), audit.digest(folder / "evaluate.py")
        patches = patch.multiple(audit, PRESPEC_SHA256=spec_hash, EVALUATOR_SHA256=script_hash,
                                 ADAPTER_SHAPES={"w": (1,)})
        patches.start()
        cls.addClassCleanup(patches.stop)
        cls.paths = {p: root / "long" / p / "A" / f"sd35-{p.lower()}.safetensors" for p in ("R1", "R2")}
        adapters = {p: _export(path, p, design["head"], hashes[assets["pretrained_model_name_or_path"]])
                    for p, path in cls.paths.items()}
        plan = root / "long/plan.json"
        _save(plan, dict(inputs=hashes, qg7_manifest=_hash("manifest"), criteria_sha256=_hash("criteria")))
        inputs = dict(head=design["head"], tree=design["tree"], design=spec_hash, evaluator=script_hash,
                      qg7_manifest=_hash("manifest"), criteria=_hash("criteria"), long_plan=audit.digest(plan),
                      gpu="gpu", torch="torch", adapters=adapters)
        _save(out / "inputs.json", inputs)
        cls.grid = _trace()
        cls.keys = [item["image"] for item in cls.grid]
        trace = {}
        for offset, label in enumerate(audit._LABELS):
            generation = {}
            for i, name in enumerate(cls.prompts):
                noise, first = audit._noise(i)
                image = np.zeros((512, 512, 3), dtype="uint8")
                image[:256, :, i] = 200 - offset
                image[256:, :, (i+1) % 3] = 225
                path = out / f"{label}-{name}.png"
                Image.fromarray(image).save(path)
                generation[name] = dict(seed=i, steps=24, noise_sha256=noise, first_input_sha256=first,
                                        context_sha256=_hash(name), pooled_sha256=_hash(name + "p"),
                                        latent_sha256=_hash(label + name), png_sha256=audit.digest(path))
            loss = out / f"{label}.safetensors"
            save_file({f"loss_{i:02d}": torch.full(audit._LATENT, 1. - offset/8) for i in range(24)}, str(loss))
            trace[label] = dict(validation=deepcopy(cls.grid), generation=generation, errors_sha256=audit.digest(loss),
                                adapter_sha256=adapters.get(label, {}).get("sha256"))
        _save(out / "trace.json", trace)
        cls.files = {p.name: audit.digest(p) for p in out.iterdir()}
        cls.inputs, cls.trace = inputs, trace
        metrics, errors = audit._measure(out, design, cls.keys)
        cls.summary = dict(schema="dts.qg8.quality.v1", head=design["head"], tree=design["tree"],
                           files=cls.files, status="pass", errors=errors, metrics=metrics, qualification="pending",
                           promotion_eligible=False, visual_review_required=True)
        _save(out / "summary.json", cls.summary)

    def replace(self, path, data):
        self.addCleanup(path.write_bytes, path.read_bytes())
        path.write_bytes(data)

    def review(self):
        return audit.review_quality(self.folder, self.paths, self.train)

    def test_cpu_replay_does_not_release(self):
        report = self.review()
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["errors"], [])
        self.assertFalse(report["promotion_eligible"])
        self.assertTrue(report["visual_review_required"])
        self.assertEqual(report["qualification"], "pending")
        self.assertEqual(report["metrics"]["R1"]["mean_ratio"], .875)
        self.assertEqual(report["metrics"]["R2"]["per_image_ratio"], dict.fromkeys(set(self.keys), .75))
        self.assertEqual(report["metrics"]["R1"]["changed_vs_base"], 3)
        self.assertFalse(torch.cuda.is_initialized())

    def test_tampered_report(self):
        path = self.out / "summary.json"
        self.addCleanup(path.write_bytes, path.read_bytes())
        for changes in (dict(qualification="qualified"), dict(visual_review_required=False),
                        dict(promotion_eligible=0), dict(metrics={}), dict(head="x"), dict(status="fail")):
            _save(path, {**self.summary, **changes})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.review()
        path.write_text('{"metrics": {}, "metrics": {}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.review()

    def test_changed_training_data_and_holdout(self):
        for path in (self.train / "d1_000.jpg", self.q7 / "d1_004.txt", self.q7 / "d1_006.jpg"):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                try:
                    path.write_bytes(b"replaced")
                    with self.assertRaises(ValueError):
                        audit._check_split(self.design, self.train)
                finally:
                    path.write_bytes(original)

    def test_overlap(self):
        spec = deepcopy(self.design)
        original = self.q7 / "d1_006.jpg"
        self.replace(original, (self.train / "d1_002.jpg").read_bytes())
        for key in ("sha256", "decoded_rgb_sha256"):
            spec["files"][6][key] = spec["files"][2][key]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit._check_split(spec, self.train)

    def test_model_binding_and_adapters(self):
        with self.assertRaises(ValueError):
            audit.review_quality(self.folder, dict(R1=self.paths["R2"], R2=self.paths["R1"]), self.train)
        self.replace(self.q7 / "clip_g", b"changed")
        with self.assertRaisesRegex(ValueError, "encoder"):
            self.review()

    def test_changed_design_or_evaluator(self):
        self.replace(self.folder / "evaluate.py", b"other")
        with self.assertRaisesRegex(ValueError, "evaluator"):
            self.review()
        self.replace(self.folder / "prespec.json", b"{}")
        with self.assertRaisesRegex(ValueError, "design"):
            self.review()

    def test_grid_noise_and_conditioning(self):
        for change in (dict(sigma=0.75), dict(seed=True), dict(noise_sha256="a"*64), dict(image="d1_000"),
                       dict(latent_sha256=_hash("other")), dict(noisy_sha256="0"*64)):
            trace = deepcopy(self.trace)
            for v in trace.values():
                v["validation"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit._validate_trace(trace, self.inputs, self.design, self.files)
        for change in (dict(steps=23), dict(seed=False), dict(first_input_sha256=_hash("fake")),
                       dict(context_sha256=_hash("foreign")), dict(pooled_sha256=None)):
            trace = deepcopy(self.trace)
            trace["R2"]["generation"]["tea"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit._validate_trace(trace, self.inputs, self.design, self.files)

    def test_consistently_reused_conditioning(self):
        for target in ("holdout", "prompt", "cross"):
            trace = deepcopy(self.trace)
            for v in trace.values():
                val, gen = v["validation"], v["generation"]
                source = gen["tea"] if target == "prompt" else val[0]
                for row in (val[6:12] if target == "holdout" else [gen["fox"]]):
                    for key in ("context_sha256", "pooled_sha256"):
                        row[key] = source[key]
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "conditioning"):
                audit._validate_trace(trace, self.inputs, self.design, self.files)

    def test_different_prompts_cannot_share_generated_latents(self):
        for label in ("base", "R2"):
            trace = deepcopy(self.trace)
            trace[label]["generation"]["fox"]["latent_sha256"] = trace["base"]["generation"]["tea"]["latent_sha256"]
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "Reused latent"):
                audit._validate_trace(trace, self.inputs, self.design, self.files)

    def test_partial_text_overlap_and_same_prompt_across_adapters(self):
        trace = deepcopy(self.trace)
        for v in trace.values():
            for row in v["validation"]:
                row["pooled_sha256"] = _hash("shared")
            v["generation"]["fox"]["context_sha256"] = v["generation"]["tea"]["context_sha256"]
            v["generation"]["tea"]["latent_sha256"] = _hash("same-prompt")
        self.assertEqual(audit._validate_trace(trace, self.inputs, self.design, self.files), self.keys)

    def test_changed_png_rehashed_summary(self):
        path = self.out / "R1-tea.png"
        self.replace(path, (self.out / "R2-tea.png").read_bytes())
        summary = deepcopy(self.summary)
        summary["files"][path.name] = audit.digest(path)
        self.replace(self.out / "summary.json", json.dumps(summary).encode())
        with self.assertRaisesRegex(ValueError, "binding"):
            self.review()

    def test_changed_trace_adapter_or_loss_attachment(self):
        for field in ("adapter_sha256", "errors_sha256"):
            trace = deepcopy(self.trace)
            trace["R2"][field] = trace["R1"][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit._validate_trace(trace, self.inputs, self.design, self.files)

    def test_bad_error_tensor(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.safetensors"
            losses = {f"loss_{i:02d}": torch.ones(audit._LATENT) for i in range(24)}
            for bad in (torch.ones(6), torch.zeros(audit._LATENT, dtype=torch.float16),
                        torch.full(audit._LATENT, -1.), torch.full(audit._LATENT, float("nan"))):
                losses["loss_01"] = bad
                save_file(losses, str(path))
                with self.assertRaisesRegex(ValueError, "squared"):
                    audit._losses(path, self.keys)

    def test_mean_and_per_image_thresholds(self):
        path = self.out / "R1.safetensors"
        self.addCleanup(path.write_bytes, path.read_bytes())
        for first, rest, error in ((1.25, 1., []), (1.375, 1., ["R1 held-out loss exceeds per-image cap"]),
                                   (1.125, 1.125, ["R1 held-out loss exceeds overall cap"])):
            save_file({f"loss_{i:02d}": torch.full(audit._LATENT, first if i < 6 else rest)
                       for i in range(24)}, str(path))
            _, failures = audit._measure(self.out, self.design, self.keys)
            self.assertEqual(failures, error)

    def test_valid_failure_reports_collapse(self):
        trace = deepcopy(self.trace)
        for prompt in self.prompts:
            path = self.out / f"R2-{prompt}.png"
            self.addCleanup(path.write_bytes, path.read_bytes())
            Image.new("RGB", (512, 512), "black").save(path)
            trace["R2"]["generation"][prompt]["png_sha256"] = audit.digest(path)
        self.replace(self.out / "trace.json", json.dumps(trace).encode())
        files = {k: audit.digest(self.out / k) for k in self.files}
        metrics, errors = audit._measure(self.out, self.design, self.keys)
        summary = {**self.summary, "files": files, "metrics": metrics, "status": "fail", "errors": errors}
        self.replace(self.out / "summary.json", json.dumps(summary).encode())
        report = self.review()
        self.assertEqual(report["status"], "fail")
        self.assertIn("R2 cross-prompt collapse", report["errors"])
        self.assertIn("R2 tea brightness screen failed", report["errors"])

    def test_insufficient_changes(self):
        for prompt in ("tea", "fox"):
            self.replace(self.out / f"R1-{prompt}.png", (self.out / f"base-{prompt}.png").read_bytes())
        _, errors = audit._measure(self.out, self.design, self.keys)
        self.assertEqual(errors, ["R1 did not change enough outputs"])


if __name__ == "__main__":
    unittest.main()
