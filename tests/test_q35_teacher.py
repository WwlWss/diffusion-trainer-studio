"""No model downloads. Use the actual old tokenizers and six-layer legacy adapter."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from mikazuki.anima_conditioning import features, teacher
from mikazuki.anima_conditioning.adapter import NativeAdapter
from mikazuki.anima_conditioning.local import SD, anima


def short_qwen():
    """Use a real Qwen3 block with a synthetic, broadcast vocabulary for CPU tests."""
    from transformers import Qwen3Config, Qwen3Model

    config = Qwen3Config.from_pretrained(SD / "configs" / "qwen3_06b", local_files_only=True)
    config.num_hidden_layers, config.intermediate_size, config.vocab_size = 1, 64, 1
    config.use_cache = False
    model = Qwen3Model(config)
    table = torch.sin(torch.arange(151936, dtype=torch.float32)[:, None]).expand(-1, 1024)
    model.embed_tokens = torch.nn.Embedding.from_pretrained(table)
    return model.eval().requires_grad_(False)


class TeacherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("os.environ", dict(os.environ, XFORMERS_FORCE_DISABLE_TRITON="1")):
            cls.am = anima()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        d = cls.root = Path(tmp.name)
        cls.base_id = "a" * 64
        cls.q = d / "tower.safetensors"
        save_file({"incomplete": torch.ones(1)}, str(cls.q))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261230)
            state = cls.am.LLMAdapter(1024, 1024, 1024, self_attn=True).state_dict()
            tower = short_qwen()
        with patch.object(teacher, "legacy_state", return_value=state), \
                patch.object(teacher, "_load_qwen", return_value=tower):
            cls.model = teacher.Teacher(cls.am, d / "base", cls.q, base_id=cls.base_id,
                                        qwen_id=features.digest(cls.q))

    @classmethod
    def tearDownClass(cls):
        del cls.model

    def test_legacy_identity_and_weights(self):
        identity = self.model.identity
        self.assertTrue({0, 1, 2} <= set(identity["reserved_ids"]))
        teacher.check_teacher(identity, base_id=self.base_id)
        with self.assertRaises(ValueError):
            teacher.check_teacher(identity, base_id="b" * 64)
        with self.assertRaises(ValueError):
            teacher.check_teacher(dict(identity, reserved_ids=[]), base_id=self.base_id)
        with self.assertRaisesRegex(ValueError, "identity"):
            teacher.Teacher(self.am, "not-used", self.q, base_id=self.base_id, qwen_id="0" * 64)
        with self.assertRaisesRegex(ValueError, "complete"):
            teacher._load_qwen(self.q, SD / "configs" / "qwen3_06b", "cpu", torch.float32)

    def test_real_tokenizer_offsets_and_truncation(self):
        tok = self.model.t5

        def spans(text, truncated=False):
            row, flag = teacher._tokens(tok, text, offsets=True)
            self.assertEqual(truncated, flag)
            return teacher._safe_offsets(tok, row, text, flag)

        self.assertEqual(spans("red ribbon, blue")[:5].tolist(), [[0, 3], [4, 10], [10, 11], [12, 16], [-1, -1]])
        self.assertTrue((spans("  padded  word!") == -1).all())
        self.assertTrue((spans("\u4eba\u7c7b") == -1).all())
        self.assertTrue((spans("red " * 520, True) == -1).all())
        # T5's standalone whitespace marker overlaps the digits in this input.
        self.assertTrue((spans("ABC 123")[1:] == -1).all())

    def test_local_qwen_strict_load_and_rotary_buffer(self):
        from transformers import Qwen3Config, Qwen3Model

        # Exercise the full file loader, changing only the size of the instantiated fixture.
        def build(config):
            config.num_hidden_layers, config.intermediate_size, config.vocab_size = 1, 64, 8
            return Qwen3Model(config)

        config_dir = SD / "configs" / "qwen3_06b"
        tower = build(Qwen3Config.from_pretrained(config_dir, local_files_only=True)).eval()
        path = self.root / "short.safetensors"
        state = {"model." + k: t for k, t in tower.state_dict().items()}
        save_file(state, str(path))
        with patch("transformers.Qwen3Model", build):
            loaded = teacher._load_qwen(path, config_dir, "cpu", torch.float32)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            self.assertFalse(any(b.is_meta for b in loaded.buffers()))
            inputs = dict(input_ids=torch.tensor([[1, 3, 5]]), use_cache=False)
            with torch.no_grad():
                torch.testing.assert_close(loaded(**inputs).last_hidden_state, tower(**inputs).last_hidden_state)
            state["model.norm.weight"][0] = float("nan")
            save_file(state, str(path))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                teacher._load_qwen(path, config_dir, "cpu", torch.float32)

    def selection(self, name):
        rows = [
            dict(key="blank", family="blank", caption="", trusted=True, split="calibration"),
            dict(key="red", family="red", caption="red ribbon, blue", trusted=True, split="train"),
            dict(key="translation", family="red", caption="translation", teacher="red ribbon, blue",
                 trusted=True, split="train"),
            dict(key="new", family="new", caption="new concept", trusted=False, split="dev"),
        ]
        src, split = self.root / f"{name}.jsonl", self.root / name
        src.write_text("".join(features.canonical(r) + "\n" for r in rows), encoding="utf8")
        features.import_split(src, split, selection_sha256=features.digest(src))
        return split

    def test_empty_prompt_and_hidden_reconstruction(self):
        split = self.selection("approved")
        out = self.root / "archive"
        data = teacher.export_teacher(self.model, split, out, keep_hidden=1, shard_size=1)
        self.assertEqual((data["rows"], data["unique"], len(data["files"])), (3, 2, 2))
        store = features.FeatureStore(out, "teacher", features.read_split(split))
        self.assertNotIn("new", store.index)
        self.assertEqual(store.info["truncation"], {"qwen3": 0, "t5": 0})
        self.assertEqual(store.index["red"]["ref"], store.index["translation"]["ref"])
        self.assertEqual(store["blank"]["t5_ids"].tolist(), [1])
        self.assertNotIn("h", store["blank"])
        self.assertTrue(torch.isfinite(store["blank"]["c"]).all())
        q, _ = teacher._tokens(self.model.qwen, "")
        self.assertEqual(q["attention_mask"].sum(), 0)
        row = store["red"]
        self.assertEqual((len(row["h"]), len(row["x"])), (4, 5))
        self.assertTrue(torch.equal(row["x"], self.model.adapter.embed(row["t5_ids"])))
        student = NativeAdapter(self.am)
        student.migrate(self.model.adapter.state_dict())
        c = student._core(row["x"][None], row["h"][None], torch.ones(1, 5, dtype=torch.bool),
                          torch.ones(1, 4, dtype=torch.bool))
        self.assertLessEqual((c[0, :5] - row["c"]).abs().max().item(), 1e-5)
        self.assertFalse(c[0, 5:].any())
        self.assertFalse(any(p.requires_grad for p in self.model.adapter.parameters()))

    def test_failure_has_key_and_no_partial_output(self):
        split = self.selection("failure")
        bad = SimpleNamespace(last_hidden_state=torch.full((1, 512, 1024), float("nan")))
        out = self.root / "incomplete"
        with patch.object(self.model.tower, "forward", return_value=bad), \
                self.assertRaisesRegex(ValueError, "blank: .*non-finite"):
            teacher.export_teacher(self.model, split, out)
        self.assertFalse(out.exists())
        with self.assertRaises(ValueError):
            teacher.export_teacher(self.model, split, out, keep_hidden=-1)


if __name__ == "__main__":
    unittest.main()
