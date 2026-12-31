"""Offline, synthetic 0A integration. Real six-layer width and all 40 narrow image blocks."""
from pathlib import Path
import json
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from mikazuki.anima_conditioning import artifacts, probes
from mikazuki.anima_conditioning.adapter import NativeAdapter, PROJECTIONS
from mikazuki.anima_conditioning.distill import Budget, Examples, Windows, fit
from mikazuki.anima_conditioning.features import (
    FeatureStore, canonical, digest, export_features, export_native, import_split, read_json, read_split,
)
from mikazuki.anima_conditioning.local import CORE, anima
from mikazuki.anima_conditioning.losses import bridge_terms, response_terms
from tests.test_q35_runtime import narrow_image
from tools.anima_condition_distill import run


def fixture(root, model):
    native_id = dict(encoder_id="Qwen/Qwen3.5-4B-Base", revision="synthetic", layer_one_based=32,
                     normalization="post_final_norm", token_policy="raw-eos-v1", dtype="fp32", max_length=512,
                     extractor_version="q35_native_v1", padding_side="right", chat_template=False, use_cache=False,
                     batch_policy="singleton_unpadded_v1", add_special_tokens=False, eos_token_id=2, reserved_ids=[2],
                     tokenizer_sha256="a"*64, config_sha256="b"*64, weights_sha256="c"*64, extractor_sha256="a"*64)
    teacher_id = dict(schema="q35.teacher.v1", base_id="d"*64, max_length=512, padding_side="right",
                      use_cache=False, core=CORE, dtype="torch.float32", reserved_ids=[2],
                      qwen_id="a"*64, qwen_assets="a"*64, t5_assets="b"*64, extractor="e"*64)
    rows = []
    for part in ("train", "dev", "test"):
        for i in range(3 if part != "test" else 2):
            key = f"{part}-{i}"
            r = dict(key=key, split=part, caption=key, family=part, trusted=key != "dev-2")
            if i < 2:
                r.update(pair=part)
            rows.append(r)
    rows.append(dict(key="blank", caption="", family="empty", split="calibration", trusted=True))
    source = root / "approved.jsonl"
    source.write_bytes("".join(canonical(r) + "\n" for r in rows).encode())
    import_split(source, root / "split", selection_sha256=digest(source))
    split = read_split(root / "split")
    old = {}
    new = {}
    for i, r in enumerate(rows):
        n = 2 + i % 3 if r["caption"] else 1
        m = 1 + i % 2 if r["caption"] else 1
        new[r["key"]] = dict(ids=torch.tensor([10 + i]*(n-1) + [2]), e=torch.randn(n, 2560),
                             h=torch.randn(n, 2560), offsets=torch.full((n, 2), -1), truncated=False)
        x = torch.randn(m, 1024)
        with torch.no_grad():
            c = model._core(x[None], torch.randn(1, n, 1024), torch.ones(1, m, dtype=torch.bool),
                            torch.ones(1, n, dtype=torch.bool))
        old[r["key"]] = dict(t5_ids=torch.tensor([1]*(m-1) + [2]), x=x, c=c[0, :m].clone(),
                             offsets=torch.full((m, 2), -1), truncated=False)

    export_native(root / "split", root / "native", native_id, lambda batch: [new[k] for k, _ in batch])
    export_features(root / "split", root / "teacher", teacher_id, lambda batch: [old[k] for k, _ in batch],
                    kind="teacher", shard_size=4, batch_size=2)
    return split, FeatureStore(root / "native", "native", split), FeatureStore(root / "teacher", "teacher", split)


def bank_fixture(root, am, split, teacher):
    dit = narrow_image(am).requires_grad_(False).eval()
    with torch.no_grad():
        for p in dit.parameters():
            if p.ndim == 1:
                p.fill_(1.)
            else:
                p.normal_(0, .018)
    anchors = probes.anchors(split, count=16, seed=17, per_partition=1, shape=[16, 16])
    probes.export_probes(am, dit, teacher, anchors, root / "bank")
    return probes.ProbeBank(am, root / "bank", split, teacher, "cpu", expected=(32, 1024, 2, 16),
                            include_test=True)


class Objectives(unittest.TestCase):
    def test_pair_swap_floor_trust_and_teacher_detachment(self):
        t = torch.randn(3, 16, 32, requires_grad=True)
        s = t.detach().clone().requires_grad_()
        for term in response_terms(s, t, [(0, 1)]):
            self.assertEqual(term["loss"].sum().item(), 0)
        self.assertEqual(response_terms(s, t, [])[1], {})
        delta = response_terms(s[[1, 0, 2]], t, [(0, 1)])[1]
        self.assertGreater(delta["loss"].item(), 0)
        delta["loss"].sum().backward()
        self.assertIsNone(t.grad)
        self.assertGreater(s.grad.norm(), 0)
        zero = torch.zeros_like(t)
        weak = response_terms(zero, zero, [(1, 2)])[1]
        self.assertEqual(weak["weak"].item(), 1)
        self.assertEqual(weak["loss"].item(), 0)
        with self.assertRaises(ValueError):
            response_terms(s, t, [(0, 0)])

    def test_no_grid_loss_on_padding_and_unequal_windows(self):
        x = torch.randn(2, 512, 1024)
        y = x.clone()
        y[:, 2:] += 50
        r = bridge_terms(x, y, torch.ones(2, 2, dtype=torch.bool))
        self.assertLess(r["loss"].abs().max(), 1e-6)
        w = Windows([["a", "b"], ["c"]], Budget("native", 2, batch=2))
        first, second = w.next(), w.next()
        self.assertCountEqual(first + second, [["a", "b"], ["c"]])
        self.assertEqual(w.cursor(), [1, 0])
        with self.assertRaises(ValueError):
            Budget("source", 2, core_lr=1e-6)
        with patch("os.environ", dict(os.environ, WORLD_SIZE="2")), self.assertRaisesRegex(ValueError, "single-process"):
            run(["doctor"])
        for args in (["fit-source", "--steps", "0"], ["fit-native", "--pair-weight", "nan"]):
            with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "invalid"):
                for arg in ("split", "native", "teacher", "adapter"):
                    args.extend(["--" + arg, tmp])
                if args[0] == "fit-native":
                    args.extend(["--probes", tmp])
                run(args + ["--out", tmp + "-new"])


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        torch.manual_seed(1047)
        self.am = anima()
        self.model = NativeAdapter(self.am)
        self.split, self.native, self.teacher = fixture(self.d, self.model)
        self.origin = dict(sha256="7"*64, base_id=self.teacher.identity["base_id"], encoder_id=self.native.encoder_id)

    def test_pinned_latent_archive_and_no_cross_partition_assets(self):
        path = self.d / "latents.safetensors"
        records = [dict(key=k, asset_id=str(i)*64, crop=[0, 0, 128, 128], flip=False)
                   for i, k in enumerate(("train-0", "dev-0"))]
        def build():
            save_file({"train-0": torch.randn(1, 16, 16, 16), "dev-0": torch.randn(1, 16, 1, 16, 16)},
                      str(path), metadata=dict(schema="q35.latents.v1", base_id=self.origin["base_id"],
                                               vae_id="8"*64, split_id=self.split.id, records=canonical(records)))
            return probes.anchors(self.split, count=16, seed=17, per_partition=1,
                                  latents=path, latents_sha256=digest(path), base_id=self.origin["base_id"])
        self.assertEqual([r[1].shape for r in build()], [(1, 16, 1, 16, 16)]*2)
        records[0]["asset_id"] = records[1]["asset_id"]
        with self.assertRaisesRegex(ValueError, "asset crosses"):
            build()

    def test_probes_and_corruption(self):
        bank = bank_fixture(self.d, self.am, self.split, self.teacher)
        self.assertLess(bank.replay_max, 1e-5)
        self.assertEqual({k: len(v) for k, v in bank.parts.items()}, dict(train=18, dev=18, test=18))
        for i, part in enumerate(probes.LAYERS):
            self.assertEqual({r["layer"] for r, _ in bank.parts[part]}, set(probes.LAYERS[part]))
            self.assertTrue(all(pos % 3 == i for r, _ in bank.parts[part] for pos in r["positions"]))
        train_bank = probes.ProbeBank(self.am, self.d / "bank", self.split, self.teacher, "cpu",
                                      expected=(32, 1024, 2, 16))
        self.assertNotIn("test", train_bank.parts)
        path = self.d / "bank" / "manifest.json"
        info = read_json(path)
        info["items"][0]["positions"].reverse()
        path.write_text(canonical(info))
        with self.assertRaisesRegex(ValueError, "metadata"):
            probes.ProbeBank(self.am, path, self.split, self.teacher, "cpu", expected=(32, 1024, 2, 16))
        with self.assertRaisesRegex(ValueError, "replay"):
            probes._verify(torch.ones(4), torch.zeros(4))

    def test_source_and_native_resume(self):
        bank = bank_fixture(self.d, self.am, self.split, self.teacher)
        for stage in ("source", "native"):
            with self.subTest(stage=stage):
                self._resume(stage, bank if stage == "native" else None)

    def _resume(self, stage, bank):
        model, root = self.model, self.d / stage
        data = Examples(self.split, self.native, self.teacher, bank)
        initial = {k: p.detach().clone() for k, p in model.named_parameters() if k in PROJECTIONS}
        self.assertEqual(initial.keys(), PROJECTIONS)
        frozen = [(p, p._version) for k, p in model.named_parameters() if k not in initial]
        budget = Budget(stage, 3, interval=1, batch=3, micro=2, source_lr=3e-5)
        result = fit(model, self.origin, data, budget, root / "full")
        self.assertTrue(result["complete"])
        self.assertEqual((result["dev"]["trusted"], result["dev"]["excluded"]), (2, 1))
        curve = [json.loads(line) for line in (root / "full" / "curve.jsonl").read_text().splitlines()]
        self.assertEqual(curve[0]["samples"], 3)
        self.assertEqual(curve[0]["pairs"], 4 if bank else 0)
        self.assertEqual(set(curve[0]["grad"]), {"query_proj", "source_proj"} if bank else {"source_proj"})
        self.assertTrue(all(p._version == v and p.grad is None for p, v in frozen))
        for k, p in model.named_parameters():
            if k in initial:
                self.assertEqual(torch.equal(initial[k], p), k.startswith("query") and stage == "source", k)
        chk = root / "full" / "step-000001"
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in initial:
                    p.copy_(initial[k])
        torch.manual_seed(87)
        restored = fit(model, self.origin, data, budget, root / "restart", resume=chk)
        self.assertEqual(restored, result)
        replay = [json.loads(line) for line in (root / "restart" / "curve.jsonl").read_text().splitlines()]
        self.assertEqual(replay, curve[1:])
        def state(name):
            return torch.load(root / name / "step-000003" / "state.pt", weights_only=True)
        a, b = state("full"), state("restart")
        self.assertEqual(a["python"], b["python"])
        self.assertTrue(torch.equal(a["torch"], b["torch"]))
        self.assertEqual(a["optimizer"]["param_groups"], b["optimizer"]["param_groups"])
        for key, t in a["parameters"].items():
            self.assertTrue(torch.equal(t, b["parameters"][key]))
        for param, values in a["optimizer"]["state"].items():
            for key, t in values.items():
                self.assertTrue(torch.equal(t, b["optimizer"]["state"][param][key]))
        for target, field in ((self.native, "encoder_id"), (self.teacher, "id"), (self.native, "id")):
            with patch.object(target, field, "f"*64), self.assertRaisesRegex(ValueError, "incompatible"):
                fit(model, self.origin, data, budget, root / "wrong", resume=chk)
        if bank:
            with patch.object(bank, "id", "0"*64), self.assertRaisesRegex(ValueError, "incompatible"):
                fit(model, self.origin, data, budget, root / "wrong", resume=chk)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            fit(model, self.origin, data, Budget(stage, 4), root / "wrong", resume=chk)
        (chk / "state.pt").write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "digest"):
            fit(model, self.origin, data, budget, root / "broken", resume=chk)

    def test_fit_cli_cold_reload_and_no_teacher(self):
        d = self.d
        base_id = self.origin["base_id"]
        artifacts.save_adapter(self.model, d / "s0", stage="initialized", base_id=base_id,
                               encoder_id=self.native.encoder_id)
        common = ["--split", str(d / "split"), "--native", str(d / "native")]
        both = common + ["--teacher", str(d / "teacher")]
        with self.assertRaisesRegex(ValueError, "required"):
            run(["evaluate", *both, "--adapter", str(d / "s0"), "--out", str(d / "invalid")])
        with patch.object(artifacts, "read_manifest", return_value=dict(
                base_id=base_id, provenance=dict(split_id="0"*64))):
            with self.assertRaisesRegex(ValueError, "held out"):
                run(["evaluate", "--source-bridge", *both, "--adapter", str(d / "s0"), "--out", str(d / "invalid")])
        with self.assertRaisesRegex(ValueError, "input archive"):
            run(["fit-source", *both, "--adapter", str(d / "s0/adapter.safetensors"), "--out", str(d / "s0/b")])
        source = run(["fit-source", *both, "--adapter", str(d / "s0"), "--out", str(d / "b"), "--steps", "1"])
        self.assertEqual(source["adapter"]["stage"], "source_calibrated")
        init = run(["init-query", *both, "--adapter", str(d / "b/adapter"), "--disable-ridge", "--out", str(d / "q")])
        self.assertEqual(init["query"]["reason"], "disabled")
        bank_fixture(d, self.am, self.split, self.teacher)
        original = probes.ProbeBank
        with patch.object(probes, "ProbeBank", lambda *args, **kw: original(*args, expected=(32, 1024, 2, 16), **kw)):
            options = [*both, "--probes", str(d / "bank")]
            result = run(["fit-native", *options, "--adapter", str(d / "q"), "--steps", "1", "--out", str(d / "n")])
            self.assertEqual(result["adapter"]["stage"], "native_aligned")
            report = run(["evaluate", *options, "--adapter", str(d / "n/adapter"), "--partition", "test",
                          "--out", str(d / "eval")])
            self.assertEqual(report["metrics"]["pair"]["count"], 54)
        (d / "teacher").rename(d / "unavailable")
        run(["export", "--adapter", str(d / "n/adapter"), "--base-id", base_id,
             "--encoder-id", self.native.encoder_id, "--out", str(d / "export")])
        cold = run(["forward", *common, "--adapter", str(d / "export"), "--base-id", base_id, "--key", "blank"])
        self.assertEqual((cold["shape"], cold["length"]), ([1, 512, 1024], 1))
