"""Synthetic CPU controls for the actual six-layer adapter and the 40-layer schema."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from mikazuki.anima_conditioning import artifacts
from mikazuki.anima_conditioning.adapter import NativeAdapter, PROJECTIONS, pad_condition, source_only_probe


class Header:
    """Stand in for get_slice to exercise all 928 keys without allocating a 6 GB checkpoint."""

    def __init__(self, state):
        self.shapes = {"net." + key: list(t.shape) for key, t in state.items()}
        self.meta = {"format": "pt"}

    def keys(self):
        return list(self.shapes)

    def metadata(self):
        return self.meta

    def get_slice(self, name):
        class Slice:
            def get_shape(_):
                return self.shapes[name]

            def get_dtype(_):
                return "BF16"
        return Slice()


def small_image(am, *, use_llm_adapter):
    """Full legacy teacher and a minimal 40-block image state for the file round-trip."""
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList(torch.nn.Linear(1, 1, bias=False) for _ in range(40))
    if use_llm_adapter:
        model.llm_adapter = am.LLMAdapter(1024, 1024, 1024, self_attn=True)
    return model


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        with patch.object(sys, "path", [str(root / "sd-scripts"), *sys.path]), \
                patch("os.environ", dict(os.environ, XFORMERS_FORCE_DISABLE_TRITON="1")):
            from library import anima_models as am
        cls.am = am
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261230)
            cls.teacher = am.LLMAdapter(1024, 1024, 1024, self_attn=True).eval().requires_grad_(False)
            cls.student = NativeAdapter(am)
            cls.student.migrate(cls.teacher.state_dict())

    @classmethod
    def tearDownClass(cls):
        del cls.student, cls.teacher

    def setUp(self):
        self.student.train_inputs(query=True, source=True)

    def test_strict_migration_and_rectangular_equivalence(self):
        old = self.teacher.state_dict()
        new = self.student.state_dict()
        self.assertEqual(set(old) - new.keys(), {"embed.weight"})
        self.assertEqual(set(new) - old.keys(), PROJECTIONS)
        self.assertEqual(len(new), 119)
        self.assertEqual(sum(t.numel() for t in new.values()), 107_007_488)
        self.assertTrue(all(torch.equal(old[k], new[k]) for k in old.keys() & new.keys()))
        self.assertNotEqual(self.student.query_proj.weight.data_ptr(), self.student.source_proj.weight.data_ptr())
        self.assertFalse(torch.equal(new["query_proj.weight"], new["source_proj.weight"]))
        for bad in (
            {k: v for k, v in old.items() if k != "norm.weight"},
            {**old, "query_proj.weight": new["query_proj.weight"]},
            {**old, "embed.weight": old["embed.weight"][:-1]},
            {**old, "out_proj.bias": old["out_proj.bias"].half()},
            {**old, "norm.weight": torch.full((1024,), float("nan"))},
            {**old, "other": torch.ones(1)},
        ):
            with self.assertRaises(ValueError):
                self.student.migrate(bad)
        ids = torch.randint(0, 100, (2, 3))
        h = torch.randn(2, 5, 1024)
        mt = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        ms = torch.tensor([[1] * 5, [1, 1, 1, 0, 0]], dtype=torch.bool)
        ct = pad_condition(self.teacher(h, ids, mt, ms), mt)
        student_c = self.student._core(self.teacher.embed(ids), h, mt, ms)
        self.assertLessEqual((ct - student_c).abs().max().item(), 1e-5)

    def test_padding_and_native_gradients(self):
        mask = torch.tensor([[True, True, False], [True, False, False]])
        e = torch.randn(2, 3, 2560, requires_grad=True)
        h = torch.randn_like(e, requires_grad=True)
        c = self.student(e, h, mask)
        self.assertEqual(c.shape, (2, 512, 1024))
        self.assertFalse(c[:, 2:].any())
        self.assertFalse(c[1, 1:].any())
        with torch.no_grad():
            altered = self.student(e.masked_fill(~mask[..., None], 33), h.masked_fill(~mask[..., None], 42), mask)
            torch.testing.assert_close(c, altered)
        c[:, 0, 0].sum().backward()
        self.assertIsNone(e.grad)
        self.assertIsNone(h.grad)
        self.check_gradients(PROJECTIONS)

    def check_gradients(self, expected):
        grads = {k: p.grad for k, p in self.student.named_parameters() if p.grad is not None}
        self.assertEqual(grads.keys(), expected)
        self.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in grads.values()))
        self.assertFalse(any(p.grad is not None for p in self.teacher.parameters()))

    def test_bridge_uses_source_only(self):
        self.student.train_inputs(query=False, source=True)
        x = torch.randn(1, 4, 1024, requires_grad=True)
        mt = torch.tensor([[True, True, True, False]])
        with torch.inference_mode():
            h = torch.randn(1, 2, 2560, dtype=torch.bfloat16)
            ms = torch.tensor([[True, True]])
        c = source_only_probe(self.student, x, mt, h, ms)
        self.assertFalse(c[:, 3:].any())
        c[0, 0, 1].backward()
        self.assertIsNone(x.grad)
        self.check_gradients({"source_proj.weight"})

    def test_bad_sequences(self):
        e = torch.randn(1, 3, 2560)
        mask = torch.ones(1, 3, dtype=torch.bool)
        for args in (
            (e, e, mask.float()), (e, e, ~mask), (e, e, torch.tensor([[True, False, True]])),
            (e, e[:, :2], mask), (e, e[..., :-1], mask), (e, e.long(), mask), (e, e.half(), mask),
            (e, e * float("nan"), mask), (e[:, :0], e[:, :0], mask[:, :0]),
            (e.repeat(1, 171, 1), e.repeat(1, 171, 1), mask.repeat(1, 171)),
        ):
            with self.assertRaises(ValueError):
                self.student(*args)

    def test_full_meta_schema_and_block_distinction(self):
        with torch.device("meta"):
            base = artifacts.base_model(self.am)
            image = artifacts.base_model(self.am, use_llm_adapter=False)
        self.assertEqual(sum(t.numel() for t in image.parameters()), 2_786_883_584)
        header = Header(base.state_dict())
        bare = Header(image.state_dict())
        self.assertEqual(len(header.keys()), 928)
        self.assertEqual(len(bare.keys()), 810)
        check = artifacts._base_header
        self.assertTrue(check(self.am, header, False)["has_legacy"])
        self.assertFalse(check(self.am, bare, True)["has_legacy"])
        with self.assertRaises(ValueError):
            check(self.am, bare, False)
        for depth in (28, 48):
            header.meta["num_blocks"] = str(depth)
            with self.assertRaises(ValueError):
                check(self.am, header, False)
        header.meta.clear()
        with patch.dict(header.shapes, {"net.blocks.40.x": [1]}), self.assertRaises(ValueError):
            check(self.am, header, False)
        with patch.dict(header.shapes, {"net.llm_adapter.source_proj.weight": [1]}), self.assertRaises(ValueError):
            check(self.am, header, True)
        with patch.dict(header.shapes, {"net.llm_adapter.norm.weight": [2]}), self.assertRaises(ValueError):
            check(self.am, header, False)
        with patch.dict(header.shapes, {"llm_adapter.norm.weight": [1024]}), self.assertRaises(ValueError):
            check(self.am, header, False)
        # Adapter block 0 cannot stand in for a missing image block 0.
        header.shapes = {k: v for k, v in header.shapes.items() if not k.startswith("net.blocks.0.")}
        with self.assertRaisesRegex(ValueError, "contiguous"):
            check(self.am, header, False)

    def test_file_conversion_cold_load_and_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "base.safetensors"
            out = Path(temp) / "out"
            student = Path(temp) / "export"
            prefix = "model.diffusion_model."
            tensors = {prefix + "llm_adapter." + k: t.bfloat16() for k, t in self.teacher.state_dict().items()}
            for i in range(40):
                tensors[f"{prefix}blocks.{i}.weight"] = torch.ones(1, 1)
            save_file(tensors, str(base))
            del tensors
            with patch.object(artifacts, "base_model", small_image):
                info = artifacts.inspect_base(self.am, base)
                self.assertEqual(info["prefix"], prefix)
                ids = dict(encoder_id="a" * 64, base_id=info["sha256"])
                with self.assertRaises(ValueError):
                    artifacts.convert(self.am, base, out, encoder_id=ids["encoder_id"], base_id="0" * 64)
                self.assertFalse(out.exists())
                seed_state = torch.get_rng_state()
                data = artifacts.convert(self.am, base, out, **ids)
                self.assertTrue(torch.equal(seed_state, torch.get_rng_state()))
                self.assertEqual(len(data["provenance"]["casts"]), 117)
                self.assertEqual(len(data["tensors"]), 119)
                self.assertEqual(data["stage"], "initialized")
                with self.assertRaises(FileExistsError):
                    artifacts.convert(self.am, base, out, **ids)
            base.unlink()
            with self.assertRaisesRegex(ValueError, "unaligned"):
                artifacts.load_adapter(self.am, out, **ids)
            with self.assertRaisesRegex(ValueError, "identity"):
                artifacts.load_adapter(self.am, out, allow_unaligned=True, **{**ids, "encoder_id": "b" * 64})
            model, manifest = artifacts.load_adapter(self.am, out / "manifest.json", allow_unaligned=True, **ids)
            self.assertEqual(manifest, data)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            self.assertTrue(torch.equal(model.norm.weight, self.teacher.norm.weight.bfloat16().float()))
            features = (torch.randn(1, 2, 2560), torch.randn(1, 2, 2560), torch.tensor([[True, True]]))
            expected = model(*features)
            # Exercise the aligned manifest for I/O only. No fitting is implied.
            artifacts.save_adapter(model, student, stage="native_aligned", **ids)
            del model
            with patch.dict(sys.modules, {"transformers": None, "library.anima_utils": None}):
                restored, _ = artifacts.load_adapter(self.am, student / "adapter.safetensors", **ids)
                torch.testing.assert_close(expected, restored(*features), rtol=0, atol=0)
            manifest["stage"] = "native_aligned"
            (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata"):
                artifacts.load_adapter(self.am, out, **ids)
            with (student / "adapter.safetensors").open("r+b") as stream:
                stream.seek(-1, 2)
                value = stream.read(1)[0]
                stream.seek(-1, 2)
                stream.write(bytes([value ^ 1]))
            with self.assertRaisesRegex(ValueError, "hash"):
                artifacts.load_adapter(self.am, student, **ids)


if __name__ == "__main__":
    unittest.main()
