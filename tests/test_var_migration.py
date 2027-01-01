"""B04. Run in a fresh DTS Python process with only synthetic weights."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from mikazuki.anima_conditioning import artifacts, var_artifacts, var_checkpoint
from mikazuki.anima_conditioning.adapter import NativeAdapter
from mikazuki.anima_conditioning.features import canonical, digest, fingerprint, read_json
from mikazuki.anima_conditioning.var_model import MASK_POLICY, NATIVE_VAR, VarFeatures
from mikazuki.anima_conditioning.var_tokens import stage0_identity
from tests.test_q35_runtime import narrow_image
from tests.var_feature_fixture import synthetic_encoder


def _files(directory):
    return {p.name: (p.stat().st_mtime_ns, digest(p)) for p in directory.iterdir()}


class Migration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.am = var_artifacts.staged(cls.root / "runtime")
        # Keep the real depth, adapter and loaders. Only shrink the synthetic image width.
        small = patch.object(artifacts, "base_model", narrow_image)
        small.start()
        cls.addClassCleanup(small.stop)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        torch.manual_seed(8591)
        image = narrow_image(cls.am)
        for key, param in image.named_parameters():
            if "adaln_modulation" in key:
                torch.nn.init.normal_(param, std=0.1)
        cls.base = cls.root / "base.safetensors"
        save_file(image.state_dict(), str(cls.base), metadata={"depth": "40"})
        cls.identity = synthetic_encoder().identity
        cls.base_id = digest(cls.base)
        cls.old_ids = dict(base_id=cls.base_id, encoder_id=fingerprint(stage0_identity(cls.identity)))
        cls.student = NativeAdapter(cls.am).bfloat16()
        cls.old = cls.root / "stage0"
        cls.original = artifacts.save_adapter(cls.student, cls.old, **cls.old_ids, stage="native_aligned",
                                              provenance={"fixture": "synthetic"})
        cls.proof = _files(cls.old)

    def tearDown(self):
        self.assertEqual(_files(self.old), self.proof, "migration modified a Stage 0 input")

    def migrate(self, source, dest, identity=None):
        return var_artifacts.migrate(self.am, source, dest, identity=identity or self.identity, base=self.base)

    def test_staged_revalidates_the_materialized_root_before_imports(self):
        from mikazuki import anima_runtime

        root = self.root / "runtime"
        tree = Path(self.am.__file__).resolve(strict=True).parents[1]
        if os.name == "nt":
            # A normal temporary directory and an NT extended path to the same tree.
            spelling = str(tree)
            if spelling.startswith("\\\\?\\"):
                alias = Path(spelling[4:])
            elif spelling.startswith("\\\\"):
                alias = Path("\\\\?\\UNC\\" + spelling[2:])
            else:
                alias = Path("\\\\?\\" + spelling)
        else:
            link = self.root / "runtime-alias"
            link.symlink_to(tree.parent, target_is_directory=True)
            alias = link / tree.name
        self.assertNotEqual(tree, alias)
        self.assertTrue(tree.samefile(alias))
        # Inject only the spelling returned by the materializer. Preserve the
        # already imported real modules, the regular import and its origin guard.
        with patch.object(anima_runtime, "materialize_anima_runtime_tree", return_value=alias):
            self.assertIs(var_artifacts.staged(root), self.am)
        self.assertNotIn(str(alias), sys.path)
        self.assertIs(var_artifacts.staged(root), self.am)

    def test_staged_rejects_a_different_directory_with_the_same_key(self):
        from mikazuki import anima_runtime

        tree = Path(self.am.__file__).resolve(strict=True).parents[1]
        changed = self.root / "changed"
        (changed / tree.name).mkdir(parents=True)
        before = list(sys.path)
        with patch.object(anima_runtime, "materialize_anima_runtime_tree", return_value=tree):
            with self.assertRaisesRegex(RuntimeError, "directory identity"):
                var_artifacts.staged(changed)
        self.assertEqual(sys.path, before)

    def test_staged_keeps_missing_and_foreign_modules_out(self):
        from mikazuki import anima_runtime

        tree = Path(self.am.__file__).resolve(strict=True).parents[1]
        outside = self.root / "private-foreign-file.py"
        outside.write_text("# outside the pinned runtime\n", encoding="utf-8")
        origins = [(None, "missing"), (outside, "outside"), (tree / "absent.py", "unresolved")]
        if os.name != "nt":
            link = tree / "redirect.py"
            link.symlink_to(outside)
            self.addCleanup(link.unlink)
            origins.append((link, "outside"))
        for origin, reason in origins:
            key = "library.pr79_probe"
            module = SimpleNamespace(__file__=str(origin) if origin else None)
            with self.subTest(reason=reason), patch.dict(sys.modules, {key: module}), \
                    patch.object(anima_runtime, "materialize_anima_runtime_tree", return_value=tree):
                with self.assertRaisesRegex(RuntimeError, "Conflicting sd-scripts imports") as cm:
                    var_artifacts.staged(tree.parent)
                message = str(cm.exception)
                self.assertIn("module=" + key, message)
                self.assertIn("reason=" + reason, message)
                self.assertIn("phase=before", message)
                self.assertNotIn(str(self.root), message)
                self.assertNotIn(outside.name, message)
                self.assertIs(sys.modules[key], module)

    def test_staged_checks_modules_added_during_import(self):
        import builtins

        key = "library.pr79_late"
        original = builtins.__import__

        def observe(name, *args, **kwargs):
            result = original(name, *args, **kwargs)
            if name == "library":
                sys.modules[key] = SimpleNamespace(__file__=None)
            return result

        with patch.dict(sys.modules), patch.object(builtins, "__import__", observe):
            with self.assertRaisesRegex(RuntimeError, "Conflicting sd-scripts imports") as cm:
                var_artifacts.staged(self.root / "runtime")
            self.assertIn("phase=after", str(cm.exception))
            self.assertIn("module=" + key, str(cm.exception))

    def test_lossless_aligned_handoff_and_checkpoint_reload(self):
        new = self.root / "new"
        manifest = new / "manifest.json"
        record = self.migrate(self.old / "manifest.json", new)
        self.assertEqual(record, read_json(manifest))
        self.assertEqual(record["source_manifest_sha256"], fingerprint(self.original))
        self.assertEqual(record["source_weights_sha256"], self.original["sha256"])
        self.assertEqual(record["source_encoder_id"], self.old_ids["encoder_id"])
        self.assertEqual(record["encoder_id"], fingerprint(self.identity))
        self.assertEqual(record["mask_policy"], MASK_POLICY)
        self.assertEqual(record["interface"], NATIVE_VAR)
        self.assertEqual(record["max_tokens"], 2048)
        self.assertEqual(read_json(new / "source" / "manifest.json"), self.original)
        with self.assertRaises(FileExistsError):
            self.migrate(self.old, new)
        self.assertEqual(read_json(manifest), record)
        # Old artifacts are still valid with the old validator after migration.
        legacy, _ = artifacts.load_adapter(self.am, self.old, **self.old_ids)
        loaded = var_artifacts.load_adapter(self.am, manifest, self.identity, self.base_id)
        before, after = legacy.state_dict(), loaded.state_dict()
        self.assertEqual(sum(p.numel() for p in loaded.parameters()), 107_007_488)
        self.assertEqual(len(loaded.blocks), 6)
        self.assertEqual(len(before), 119)
        self.assertEqual(before.keys(), after.keys())
        for key in before:
            self.assertEqual(before[key].dtype, torch.bfloat16)
            self.assertEqual(after[key].dtype, before[key].dtype)
            self.assertTrue(torch.equal(before[key], after[key]), key)
        del legacy, loaded, after, before

        # A real optimizer update in the new interface, then an inference-only cold reload.
        cfg = dict(q35_adapter_manifest=manifest, pretrained_model_name_or_path=self.base)
        model = var_artifacts.build_model(self.am, cfg, self.identity, self.base_id, "cpu")
        self.assertTrue(torch.equal(model.llm_adapter.rotary_emb.inv_freq,
                                    self.am.AdapterRotaryEmbedding(64).inv_freq))
        pair = VarFeatures.from_rows([tuple(torch.randn(2, n, 2560).unbind()) for n in (3, 513)])
        x, t, pad = torch.randn(2, 16, 1, 4, 4), torch.tensor([0.3, 0.6]), torch.zeros(2, 1, 4, 4)

        def velocity(m):
            return m(x, t, pair, condition_type=NATIVE_VAR, padding_mask=pad)

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        raw = velocity(model)
        raw.square().mean().backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            expected = velocity(model)
        self.assertFalse(torch.equal(raw, expected))
        checkpoint = self.root / "checkpoint"
        context = SimpleNamespace(process_index=0, num_processes=1, device=torch.device("cpu"))
        identity = dict(world_size=1, encoder_id=record["encoder_id"], interface=NATIVE_VAR,
                        mask_policy=MASK_POLICY, source=fingerprint(record))
        var_checkpoint.save(checkpoint, context, identity, 1, 1, model, optimizer, scheduler)
        with self.assertRaisesRegex(ValueError, "identity"):
            var_artifacts.reload_model(self.am, checkpoint, encoder_id=self.old_ids["encoder_id"])
        loaded_model, signature = var_artifacts.reload_model(self.am, checkpoint, encoder_id=record["encoder_id"])
        self.assertEqual(signature, identity)
        self.assertFalse(any(p.requires_grad for p in loaded_model.parameters()))
        self.assertTrue(torch.equal(model.llm_adapter.rotary_emb.inv_freq,
                                    loaded_model.llm_adapter.rotary_emb.inv_freq))
        self.assertTrue(torch.equal(velocity(loaded_model), expected))
        state = model.state_dict()
        for name, tensor in loaded_model.state_dict().items():
            self.assertTrue(torch.equal(tensor, state[name]), name)

        for key, bad in (("source_manifest_sha256", "f"*64), ("mask_policy", "all"),
                         ("max_tokens", 512), ("source_encoder_id", "wrong")):
            manifest.write_text(canonical(dict(record, **{key: bad})), encoding="utf-8")
            with self.subTest(key=key), self.assertRaises(ValueError):
                var_artifacts.load_adapter(self.am, manifest, self.identity, self.base_id)
        manifest.write_text(canonical(record), encoding="utf-8")
        with (new / "source" / "adapter.safetensors").open("r+b") as target:
            target.seek(-1, 2)
            bit = target.read(1)[0]
            target.seek(-1, 2)
            target.write(bytes([bit ^ 1]))
        with self.assertRaises(ValueError):
            var_artifacts.inspect(manifest, self.identity, self.base_id)

    def test_image_adapted_fp32(self):
        source, dest = self.root / "already-adapted", self.root / "upgrade"
        original = NativeAdapter(self.am)
        artifacts.save_adapter(original, source, **self.old_ids, stage="image_adapted")
        before = _files(source)
        self.assertEqual(self.migrate(source, dest)["stage"], "image_adapted")
        upgraded = var_artifacts.load_adapter(self.am, dest / "manifest.json", self.identity, self.base_id)
        self.assertEqual(before, _files(source))
        current = upgraded.state_dict()
        for name, value in original.state_dict().items():
            self.assertEqual(current[name].dtype, torch.float32)
            self.assertTrue(torch.equal(value, current[name]), name)

    def test_reject_unaligned_and_cross_identity(self):
        dest = self.root / "invalid"
        with self.assertRaises(ValueError):
            self.migrate(self.old, self.old / "nested")
        for stage in ("initialized", "source_calibrated"):
            source = self.root / stage
            artifacts.save_adapter(self.student, source, **self.old_ids, stage=stage)
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "aligned"):
                self.migrate(source, dest)
        for name, change in (
            ("weights_sha256", "f"*64), ("extractor_sha256", "e"*64), ("revision", "other"),
            ("eos_token_id", 0), ("tokenizer_sha256", "d"*64), ("layer_one_based", 31),
            ("normalization", "none"), ("batch_policy", "batched"), ("dtype", "fp32"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.migrate(self.old, dest, dict(self.identity, **{name: change}))
        with self.assertRaises(ValueError):
            self.migrate(self.old, dest, stage0_identity(self.identity))
        wrong = self.root / "other-base"
        artifacts.save_adapter(self.student, wrong, base_id="f"*64, encoder_id=self.old_ids["encoder_id"],
                               stage="native_aligned")
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.migrate(wrong, dest)
        with self.assertRaises((ValueError, FileNotFoundError)):
            var_checkpoint.validate_state(self.old)
        self.assertFalse(dest.exists())

    def test_reject_tampered_or_mixed_source(self):
        broken = self.root / "forged"
        broken.mkdir()
        dest = self.root / "unpublished"
        path, meta = broken / "adapter.safetensors", broken / "manifest.json"
        key = "query_proj.weight"
        for case in ("shape", "missing", "teacher", "value", "provenance", "precision"):
            state = self.student.state_dict()
            if case == "shape":
                state[key] = state[key][:-1]
            elif case == "missing":
                del state[key]
            elif case == "teacher":
                state["embed.weight"] = torch.zeros(1, 1024)
            elif case == "value":
                state[key] = state[key].clone()
                state[key][0, 0] += 1
            elif case == "precision":
                state[key] = state[key].float()
            # Recompute the outer file hash so the loader must check individual tensors.
            header = {k: v for k, v in self.original.items() if k != "sha256"}
            if case == "precision":
                header["tensors"] = {**header["tensors"], key: artifacts._tensor_record(state[key])}
            save_file(state, str(path), metadata={"manifest_sha256": fingerprint(header)})
            if case == "provenance":
                header["provenance"] = {"fixture": "altered"}
            meta.write_text(canonical(dict(header, sha256=digest(path))), encoding="utf-8")
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.migrate(broken, dest)
            self.assertFalse(dest.exists())
