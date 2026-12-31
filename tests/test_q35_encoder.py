"""Synthetic offline contracts. No original model, teacher files or GPU required."""
from __future__ import annotations

import importlib.util
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
import torch
from torch import nn

from mikazuki.anima_conditioning.encoder import NativeEncoder, validate_tokens
from mikazuki.anima_conditioning import features, qwen_loader
from tools import anima_q35_extract as cli


def tokenizer():
    chars = sorted(set("!@_ abcdefg,.-é紅蓝红裙少女拿着伞日語。"))
    tokenizer = Tokenizer(models.WordLevel({"<e>": 0, "<unk>": 1, **{c: i+2 for i, c in enumerate(chars)}},
                                          unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.add_special_tokens(["<e>", "<unk>"])
    return tokenizer


class Rotary(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("freq", torch.ones(1), persistent=False)


class Tower(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.embed_tokens = nn.Embedding(64, width)
        self.layers = nn.ModuleList([nn.Tanh(), nn.Tanh()])
        self.norm = nn.LayerNorm(width)
        self.config = None
        self.rotary_emb = Rotary(None)
        self.calls = []
        self.fault = None

    def forward(self, input_ids, inputs_embeds, attention_mask, position_ids,
                use_cache, output_hidden_states, return_dict):
        if use_cache or output_hidden_states or not return_dict or self.training or torch.is_grad_enabled():
            raise AssertionError("unexpected model mode")
        self.calls.append(input_ids is not None)
        x = self.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
        x = x + position_ids.unsqueeze(-1)
        for block in self.layers:
            x = block(x)
        h = self.norm(x)
        if self.fault == "padding" and not attention_mask.all():
            h = h + 1
        if self.fault == "ids" and input_ids is not None:
            h = h + 1
        return SimpleNamespace(last_hidden_state=h)


def native(tower=None, layer=2, norm="post_final_norm"):
    return NativeEncoder(tower or Tower(), tokenizer(), dict(
        eos_token_id=0, pad_token_id=0, reserved_ids=[0, 1], layer_one_based=layer, normalization=norm,
    ))


class Tokens(unittest.TestCase):
    def test_exact_caption_lengths_special_and_tail(self):
        enc = native()
        for n in (0, 1, 511, 512, 800):
            t = enc.tokenize("a"*n)
            self.assertEqual(len(t.ids), min(511, n)+1)
            self.assertEqual(t.truncated, n > 511)
            self.assertEqual(t.ids[-1], 0)
            self.assertEqual(t.offsets[-1], (-1, -1))
        for text in ("@_@, abc  ", "-bad, !", "日語。", "é"):
            t = enc.tokenize(text)
            self.assertEqual(len(t.ids), len(text)+1)
            self.assertEqual(t.offsets[0], (0, 1))
        self.assertNotIn(enc.tokenize("@").ids[0], enc.tokenize("a"*511 + "@abc").ids)
        for bad in ("<e>", "a"*512 + "<e>", "<unk>"):
            with self.assertRaisesRegex(ValueError, "sample-key"):
                enc.encode(bad, key="sample-key")

    def test_ambiguous_offsets_and_wrong_mask(self):
        enc = native()
        enc.tokenizer = SimpleNamespace(
            encode=lambda *a, **k: SimpleNamespace(ids=[2, 2, 2], offsets=[(0, 1), (0, 1), (1, 2)]),
            decode=lambda *a, **k: "a",
        )
        self.assertEqual(enc.tokenize("ab").offsets, [(-1, -1)]*4)
        for ids, mask in (([0, 0], [0, 0]), ([2, 0, 0], [1, 0, 1]), ([0, 0], [1, 1]),
                          ([2], [1]), ([2, 0, 64], [1, 1, 0]), ([-1, 0], [1, 1])):
            with self.assertRaises(ValueError):
                validate_tokens(torch.tensor([ids]), torch.tensor([mask], dtype=torch.bool), **enc.policy)

    def test_paths_freeze_binding_and_projection_gradient(self):
        enc = native()
        with torch.inference_mode():
            blank, red, blue = enc.extract([("empty", ""), ("red", "红裙少女拿着蓝伞"), ("blue", "蓝裙少女拿着红伞")])
        self.assertEqual(blank["ids"].tolist(), [0])
        self.assertFalse(torch.equal(red["ids"], blue["ids"]))
        self.assertFalse(torch.equal(red["h"], blue["h"]))
        self.assertEqual(enc.tower.calls[:2], [False, True])
        self.assertEqual(enc.diagnostics["ids_max_abs"], 0.)
        self.assertEqual(enc.diagnostics["padding_max_abs"], 0.)
        self.assertFalse(enc.diagnostics["equal_length_fallback"])
        self.assertTrue(all(not p.requires_grad for p in enc.tower.parameters()))
        projection = nn.Linear(8, 2)
        projection(red["e"] + red["h"]).sum().backward()
        self.assertGreater(float(projection.weight.grad.norm()), 0.)

    def test_one_based_hook_and_fallback(self):
        tower = Tower()
        for norm in ("pre_final_norm", "post_final_norm"):
            enc = native(tower, 1, norm)
            r = enc.encode("ab")
            expected = (r["e"] + torch.arange(3)[:, None]).tanh()
            if norm == "post_final_norm":
                expected = tower.norm(expected)
            torch.testing.assert_close(r["h"], expected)
            self.assertFalse(tower.layers[0]._forward_hooks)
        tower.fault = "padding"
        inputs = [("a", "aa"), ("b", ""), ("c", "bb")]
        enc = native(tower)
        rows = enc.extract(inputs)
        self.assertTrue(enc.diagnostics["equal_length_fallback"])
        for row, (_, text) in zip(rows, inputs):
            torch.testing.assert_close(row["h"], enc.encode(text)["h"])
        tower.fault = "ids"
        with self.assertRaisesRegex(ValueError, "disagree"):
            native(tower).encode("a")
        self.assertFalse(tower.embed_tokens._forward_hooks)
        tower.embed_tokens.weight[0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "broken"):
            native(tower).encode("", key="broken")


class BatchShape(unittest.TestCase):
    """Make a shape-dependent perturbation reproducible even on CPU."""

    @staticmethod
    def instrument(enc, delta, last_only=False):
        original = enc._batch
        calls = []

        def forward(rows):
            result = original(rows)
            calls.append(len(rows))
            for i, value in enumerate(result):
                value["h"].zero_()
                if len(rows) > 1 and (not last_only or i == len(rows) - 1):
                    value["h"][-1, 0] = delta
            return result

        enc._batch = forward
        return calls

    def test_equal_length_drift_and_late_bad_row(self):
        enc = native()
        calls = self.instrument(enc, 1., last_only=True)
        out = enc.extract([("a", "ab"), ("b", "cd")])
        self.assertEqual(calls, [1, 1, 2])
        self.assertEqual(enc.diagnostics["checked_equal_samples"], 2)
        self.assertEqual(enc.diagnostics["batch_mismatches"], 1)
        self.assertTrue(enc.diagnostics["single_fallback"])
        self.assertEqual(enc.diagnostics["equal_max_abs"], 1.)
        self.assertEqual(out[-1]["h"][-1, 0], 0.)
        enc.extract([("c", ""), ("d", "cd")])
        self.assertEqual(calls, [1, 1, 2, 1, 1])

    def test_mixed_failure_bypasses_equal_length_groups(self):
        enc = native()
        calls = self.instrument(enc, 1.)
        batch = [("a", "aa"), ("b", ""), ("c", "bb")]
        result = enc.extract(batch)
        self.assertTrue(enc.diagnostics["single_fallback"])
        self.assertTrue(enc.diagnostics["equal_length_fallback"])
        self.assertEqual(enc.diagnostics["checked_mixed_samples"], 3)
        self.assertEqual([len(r["ids"]) for r in result], [3, 1, 3])
        result += enc.extract([batch[2], batch[0]])
        self.assertTrue(all(r["h"][-1, 0] == 0. for r in result))
        self.assertEqual(calls, [1, 1, 1, 3, 1, 1])
        self.assertEqual(enc.diagnostics["bypassed_batch_samples"], 2)
        self.assertEqual(enc.diagnostics["samples"], 5)

    def test_swaps_duplicates_truncation_and_blank(self):
        enc = native()
        texts = ["a"*511, "b"*512, "a"*511, "", "abc", "abc"]
        refs = [enc.encode(t) for t in texts]
        batch = list(enumerate(texts))
        for group in (batch[:3], batch[::-1], batch[4:]):
            for (i, _), value in zip(group, enc.extract(group), strict=True):
                for field in ("e", "h", "ids", "offsets"):
                    self.assertTrue(torch.equal(value[field], refs[i][field]))
                self.assertEqual(value["truncated"], refs[i]["truncated"])

    def test_relative_tolerance_uses_single_as_reference(self):
        enc = native(Tower().bfloat16())
        value = 0.0322265625  # BF16, passes the reversed comparison only.
        self.instrument(enc, value)
        a, b = torch.tensor([value]), torch.tensor([0.])
        self.assertTrue(torch.allclose(b, a, atol=.03125, rtol=.03125))
        self.assertFalse(torch.allclose(a, b, atol=.03125, rtol=.03125))
        enc.extract([("a", "aa"), ("b", "bb")])
        self.assertEqual(enc.diagnostics["batch_mismatches"], 2)

    def test_close_difference_always_publishes_single(self):
        enc = native(Tower().bfloat16())
        calls = self.instrument(enc, .015625)
        for _ in range(2):
            rows = enc.extract([("a", "a"), ("b", "b")])
            self.assertTrue(all(r["h"][-1, 0] == 0. for r in rows))
        self.assertEqual(enc.diagnostics["batch_close_not_exact"], 4)
        self.assertFalse(enc.diagnostics["single_fallback"])
        self.assertEqual(calls, [1, 1, 2]*2)

    def test_batch_errors_are_not_silently_accepted(self):
        enc = native()
        original = enc._hidden

        def broken(mask, **kw):
            h = original(mask, **kw)
            return h if h.size(0) == 1 else h * torch.nan

        enc._hidden = broken
        with self.assertRaisesRegex(ValueError, "invalid Qwen"):
            enc.extract([("a", "a"), ("b", "b")])
        self.assertFalse(enc.diagnostics["single_fallback"])


class Snapshot(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "local"
        self.model.mkdir()
        config = dict(model_type="qwen3_5_text", hidden_size=2560, num_hidden_layers=32, vocab_size=248320,
                      eos_token_id=0, pad_token_id=0)
        (self.model / "config.json").write_text(json.dumps(dict(text_config=config)))
        tok = tokenizer()
        tok.enable_padding(length=10)
        tok.enable_truncation(max_length=2)
        tok.save(str(self.model / "tokenizer.json"))
        (self.model / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="<e>")))
        self.state = {"model.language_model." + k: v for k, v in Tower(2560).state_dict().items()}
        self.state["model.visual.ignored"] = torch.tensor([0])
        self.state["lm_head.weight"] = torch.tensor([0])
        self.path = self.model / "model.safetensors"
        save_file(self.state, str(self.path))

    @staticmethod
    def make(_config):
        with torch.device("meta"):
            model = Tower(2560)
            model.layers.extend(nn.Tanh() for _ in range(30))
            return model

    def load(self, **kwargs):
        with patch.object(qwen_loader, "_make_model", self.make):
            return NativeEncoder.from_local(self.model, revision="local-fixture", device="cpu", **kwargs)

    def test_archives_require_single_policy(self):
        from mikazuki.anima_conditioning.local import check_native
        identity = dict(self.load().identity)
        check_native(identity)
        self.assertEqual(identity.pop("batch_policy"), "singleton_unpadded_v1")
        for legacy in (identity, dict(identity, batch_policy="unverified")):
            with self.assertRaisesRegex(ValueError, "batch policy"):
                check_native(legacy)
            with self.assertRaisesRegex(ValueError, "identity"):
                self.load(expected_identity=legacy)

    def test_export_cli_single_default_and_grouping_invariance(self):
        selection = self.root / "selection.jsonl"
        texts = ["aa", "bb", "a", "abc", "bb"]
        selection.write_text("\n".join(json.dumps(dict(key=str(i), caption=t, family="f",
                                                      split="dev", trusted=False))
                                       for i, t in enumerate(texts)))
        split = self.root / "split"
        features.import_split(selection, split, selection_sha256=features.digest(selection))
        previous = None
        for i, flags in enumerate(([], ["--batch-size", "2"], ["--batch-size", "8", "--shard-size", "3"])):
            out = self.root / f"output-{i}"
            args = ["--split", str(split), "--out", str(out), "--model", str(self.model),
                    "--revision", "fixture", "--device", "cpu", "--dtype", "fp32", *flags]
            enc = self.load(dtype="fp32")
            calls = BatchShape.instrument(enc, 1.)
            with patch.object(NativeEncoder, "from_local", return_value=enc):
                summary = cli.run(args)
            self.assertEqual(summary["diagnostics"]["single_fallback"], bool(flags))
            self.assertEqual(calls.count(1), 4)
            if not flags:
                self.assertEqual(calls, [1]*4)
            store = features.FeatureStore(out, "native", features.read_split(split))
            if previous is not None:
                self.assertEqual(store.encoder_id, previous.encoder_id)
                for k in map(str, range(len(texts))):
                    for field in ("ids", "offsets", "e", "h"):
                        self.assertTrue(torch.equal(store[k][field], previous[k][field]))
            previous = store

    def test_frozen_local_strict_weights_and_identity(self):
        enc = self.load()
        self.assertEqual(enc.encode("aaa")["e"].dtype, torch.bfloat16)
        self.assertEqual(enc.encode("aaa")["ids"].shape, (4,))
        self.assertNotIn(str(self.root), json.dumps(enc.identity))
        self.load(expected_identity=enc.identity)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.load(expected_identity=enc.identity, encoder_id="Qwen/Qwen3.5-4B")
        (self.model / "merges.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.load(expected_identity=enc.identity)
        for override in ({"model.language_model.bad": torch.ones(1)},
                         {"model.language_model.norm.weight": torch.ones(2)}):
            save_file({**self.state, **override}, str(self.path))
            with self.assertRaises(ValueError):
                self.load()
        self.state.pop("model.language_model.norm.weight")
        save_file(self.state, str(self.path))
        with self.assertRaisesRegex(ValueError, "missing text"):
            self.load()

    @staticmethod
    def added(content, special):
        return dict(content=content, single_word=False, lstrip=False, rstrip=False, normalized=False,
                    special=special)

    def configured(self, extra):
        cfg = json.loads((self.model / "config.json").read_text())
        (self.model / "tokenizer_config.json").write_text(json.dumps(
            dict(eos_token="<e>", added_tokens_decoder=extra)))
        return qwen_loader._tokenizer(self.model, cfg, cfg["text_config"])

    def test_config_only_suffix_preserves_ids_and_special_flags(self):
        base = tokenizer()
        n = base.get_vocab_size()
        tok, policy = self.configured({str(n + 1): self.added("<audio>", True),
                                       str(n): self.added("<think>", False)})
        self.assertEqual(tok.encode("a<think><audio>", add_special_tokens=False).ids,
                         [base.token_to_id("a"), n, n + 1])
        self.assertEqual(set(policy["reserved_ids"]), {0, 1, n + 1})
        self.assertEqual(policy["eos_token_id"], 0)
        for text, token in base.get_vocab().items():
            self.assertEqual(tok.token_to_id(text), token)

    def test_instruct_eos_only_for_the_explicit_known_pair(self):
        # Model the two real special IDs without allocating the full vocabulary.
        ids = {"<|im_end|>": 248046, "<|endoftext|>": 248044}
        tokens = {v: k for k, v in ids.items()}
        tokenizer_stub = SimpleNamespace(
            no_padding=lambda: None, no_truncation=lambda: None, token_to_id=ids.get, id_to_token=tokens.get,
            get_added_tokens_decoder=lambda: {n: SimpleNamespace(special=True) for n in tokens})
        text = dict(vocab_size=248320, eos_token_id=248044)
        tc = dict(eos_token="<|im_end|>", pad_token="<|endoftext|>")
        (self.model / "tokenizer_config.json").write_text(json.dumps(tc))
        with patch("tokenizers.Tokenizer", SimpleNamespace(from_file=lambda _: tokenizer_stub)):
            def load(encoder_id, **overrides):
                return qwen_loader._tokenizer(self.model, {}, dict(text, **overrides), encoder_id=encoder_id)[1]
            base, instruct = qwen_loader.ENCODERS
            policy = load(instruct)
            self.assertEqual(policy["eos_token_id"], 248046)
            self.assertEqual(policy["model_eos_token_id"], 248044)
            self.assertEqual(policy["pad_token_id"], 248044)
            self.assertEqual(policy["reserved_ids"], [248044, 248046])
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                load(base)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                load(instruct, eos_token_id=248045)
            (self.model / "special_tokens_map.json").write_text(json.dumps(dict(eos_token="<|endoftext|>")))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                load(instruct)

    def test_malformed_config_only_suffix_rejected(self):
        n = tokenizer().get_vocab_size()
        normal, special = self.added("<think>", False), self.added("<audio>", True)
        for extra in ({str(n + 1): normal}, {str(n): self.added("a", False)},
                      {"0": self.added("<e>", False)}, {"01": special},
                      {str(n): dict(normal, lstrip=1)}, {str(n): normal, str(n+1): normal},
                      {"0": special}, {"248320": special}, {str(n): {"content": "<bad>"}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.configured(extra)

    def test_contradictory_tokenizer_and_preflight(self):
        (self.model / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="<unk>")))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.load()
        argv = ["--split", str(self.root / "split"), "--out", str(self.root / "out"),
                "--model", str(self.model), "--revision", "local-fixture"]
        for flags in (["--batch-size", "0"], ["--layer", "31"], []):
            error = io.StringIO()
            with patch.object(NativeEncoder, "from_local") as load, redirect_stderr(error):
                self.assertEqual(cli.main(argv + flags), 2)
            self.assertFalse(json.loads(error.getvalue())["ok"])
            load.assert_not_called()
            self.assertFalse((self.root / "out").exists())

    def test_sharded_weight_index_and_cli(self):
        self.path.unlink()
        index = self.model / "model.safetensors.index.json"
        mapping = {}
        for i, (key, value) in enumerate(self.state.items()):
            name = f"{i}.safetensors"
            save_file({key: value}, str(self.model / name))
            mapping[key] = name
        index.write_text(json.dumps(dict(weight_map=mapping)))
        selection = self.root / "selection.jsonl"
        selection.write_text("\n".join(json.dumps(dict(key=key, caption=text, family=key,
                                                      split="train", trusted=True))
                                       for key, text in [("a", "abc"), ("b", "a"), ("c", "abc")]))
        split, out = self.root / "split", self.root / "features"
        features.import_split(selection, split, selection_sha256=features.digest(selection))
        argv = ["--split", str(split), "--out", str(out), "--model", str(self.model),
                "--revision", "local-fixture", "--device", "cpu", "--dtype", "fp32"]
        with patch.object(qwen_loader, "_make_model", self.make):
            result = cli.run(argv)
        self.assertEqual((result["rows"], result["unique"]), (3, 2))
        store = features.FeatureStore(out, "native", features.read_split(split))
        torch.testing.assert_close(store["a"]["e"], self.load(dtype="fp32").encode("abc")["e"])
        with self.assertRaises(FileExistsError):
            cli.run(argv)
        mapping["extra"] = "../unknown.safetensors"
        index.write_text(json.dumps(dict(weight_map=mapping)))
        with self.assertRaisesRegex(ValueError, "shard"):
            self.load()


@unittest.skipUnless(importlib.util.find_spec("transformers.models.qwen3_5"), "isolated Qwen runtime only")
class HFSmall(unittest.TestCase):
    def test_4b_structure_on_meta(self):
        tower = qwen_loader._make_model(dict(
            model_type="qwen3_5_text", vocab_size=248320, hidden_size=2560, intermediate_size=9216,
            num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4, head_dim=256,
            rope_parameters=dict(rope_type="default", rope_theta=10000000., partial_rotary_factor=.25,
                                 mrope_interleaved=True, mrope_section=[11, 11, 10]),
        ))
        self.assertEqual(sum(p.numel() for p in tower.parameters()), 4_205_751_296)
        self.assertEqual(len(tower.state_dict()), 426)
        self.assertTrue(all(p.is_meta for p in tower.parameters()))

    def test_real_native_small_architecture(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel
        cfg = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=256, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
            rope_parameters=dict(rope_type="default", rope_theta=10000000., partial_rotary_factor=.25,
                                 mrope_interleaved=True, mrope_section=[11, 11, 10]),
        )
        cfg._attn_implementation = "sdpa"
        tower = Qwen3_5TextModel(cfg)
        enc = native(tower, layer=4)
        result = enc.extract([("a", "abc"), ("b", "")])
        self.assertEqual(result[0]["h"].shape, (4, 128))
        self.assertEqual(enc.diagnostics["ids_max_abs"], 0.)
        self.assertEqual(enc.diagnostics["checked_mixed_samples"], 2)
        torch.testing.assert_close(result[0]["h"], enc.encode("abc")["h"], atol=1e-5, rtol=1e-4)
        self.assertFalse(torch.equal(result[0]["h"], native(tower, layer=2).encode("abc")["h"]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_file({"model.language_model." + k: v for k, v in tower.state_dict().items()}, str(path))
            for dtype in (torch.float32, torch.bfloat16):
                with torch.device("meta"):
                    restored = Qwen3_5TextModel(cfg)
                qwen_loader._load_weights(restored, [path], None, dtype=dtype, device="cpu", embedding_device="cpu")
                self.assertTrue(all(not b.is_meta for b in restored.buffers()))
                self.assertTrue(all(p.dtype == dtype for p in restored.parameters()))
                self.assertEqual(restored.rotary_emb.inv_freq.dtype, torch.float32)
                check = native(restored, layer=4)
                actual = check.extract([("a", "abc"), ("b", "")])
                self.assertEqual(check.diagnostics["ids_max_abs"], 0.)
                self.assertEqual(actual[0]["h"].dtype, dtype)
                if dtype == torch.float32:
                    torch.testing.assert_close(result[0]["h"], actual[0]["h"], atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
