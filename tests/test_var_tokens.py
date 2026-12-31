"""Full caption boundaries and actual singleton forwards, without external files."""
import importlib.util
from types import SimpleNamespace
import unittest

import torch

from mikazuki.anima_conditioning import var_tokens as vt
from tests.test_q35_encoder import Tower, native


def wrapped(tower=None, layer=2, cap=2048):
    frozen = native(tower, layer)
    tokenizer = vt.CaptionTokenizer(frozen.tokenizer, cap, **frozen.policy)
    return vt.VariableEncoder(frozen, tokenizer, {})


class VariableTokens(unittest.TestCase):
    def test_full_body_boundaries(self):
        tokenizer = wrapped().tokenizer
        for n in (0, 1, 117, 510, 511, 512, 513, 767, 768, 1023, 1024, 1535, 1536, 1789, 2046, 2047):
            text = "a" * n
            row = tokenizer.tokenize(text)
            self.assertEqual((row.length, row.logical), (n + 1, max(n + 1, 512)))
            self.assertEqual(row.ids, (tokenizer.tokenizer.token_to_id("a"),) * n + (0,))
            self.assertEqual(row.offsets[-1], (-1, -1))
        for cap in (512, 1024, 2048):
            tok = wrapped(cap=cap).tokenizer
            self.assertEqual(tok.tokenize("a" * (cap-1)).length, cap)
            for n in (cap, cap + 1):
                with self.assertRaises(vt.CaptionError) as ex:
                    tok.tokenize("a" * n, key=(1, 7))
                self.assertEqual((ex.exception.key, ex.exception.body, ex.exception.reason), ((1, 7), n, "overflow"))
        for illegal in (-1, 0, 511, 2049, None, True, "2048", 1024.0):
            with self.assertRaises(ValueError):
                wrapped(cap=illegal)

    def test_reserved_suffix_precedes_overflow(self):
        tok = wrapped().tokenizer
        for n in (0, 511, 512, 2047, 2048):
            for marker in ("<e>", "<unk>"):
                with self.assertRaisesRegex(vt.CaptionError, "reserved"):
                    tok.tokenize("a" * n + marker)
        for invalid in (-1, vt.VOCAB, 248319, True, 2.0):
            fake = SimpleNamespace(encode=lambda *args, **kwargs: SimpleNamespace(ids=[123] * 2048 + [invalid]))
            with self.assertRaisesRegex(vt.CaptionError, "invalid ID"):
                vt.CaptionTokenizer(fake).tokenize("x")

    def test_unicode_offsets_and_text_identity(self):
        enc = wrapped()
        for text in ("  abc  ", "红裙少女日語", "a,a,a,@_@", " é "):
            self.assertEqual(enc.tokenizer.tokenize(text).ids, tuple(enc.native.tokenize(text).ids))
        fake = SimpleNamespace(
            encode=lambda *a, **k: SimpleNamespace(ids=[2, 3], offsets=[(0, 1), (0, 1)]),
            decode=lambda *a, **k: "é",
        )
        tok = vt.CaptionTokenizer(fake)
        first, second = [tok.tokenize(text) for text in ("e\u0301\n", "é\n")]
        self.assertEqual(first.offsets, ((-1, -1),) * 3)
        self.assertNotEqual(first.text_sha256, second.text_sha256)
        self.assertEqual(first.ids_sha256, second.ids_sha256)
        a, b = [enc.tokenizer.tokenize("a" * 512 + t) for t in "bc"]
        self.assertNotEqual(a.ids_sha256, b.ids_sha256)
        self.assertNotEqual(a.text_sha256, b.text_sha256)

    def test_stage0_unchanged_before_and_after_long_prompt(self):
        var = wrapped()
        old = var.native
        before = old.encode("a" * 117)
        self.assertTrue(old.tokenize("a" * 512).truncated)
        self.assertEqual(var.encode("a" * 512)["h"].shape, (513, 8))
        for row in (var.encode("a" * 117), old.encode("a" * 117)):
            for k in ("ids", "offsets", "e", "h"):
                self.assertTrue(torch.equal(row[k], before[k]), k)
        self.assertEqual(len(old.encode("a" * 512)["ids"]), 512)
        var.native.tower.norm.bias.data[0] = torch.inf
        with self.assertRaisesRegex(ValueError, "invalid frozen"):
            var.encode("a")

    def test_strict_identity_upgrade_and_reversal(self):
        old = dict(vt._legacy_policy(), dtype="bf16", torch="test", tokenizers="test", transformers="test")
        upgraded = vt.variable_identity(old, 1024)
        self.assertEqual(vt.stage0_identity(upgraded), old)
        vt.check_identity(upgraded, 1024)
        for name, value in (
                ("token_policy", "raw-eos-v1"), ("batch_policy", "batched"), ("max_length", 4096),
                ("tokenizer_size", 248320), ("encoder_id", "Qwen/Qwen3.5-4B"), ("eos_token_id", 248046),
                ("revision", "other"), ("layer_one_based", 24), ("layer_one_based", 32.0),
                ("use_cache", 0), ("normalization", "pre_final_norm"), ("overflow", "truncate"),
                ("extractor_sha256", "0"*64), ("weights_sha256", "0"*64), ("tokenizer_sha256", "0"*64)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                vt.check_identity(dict(upgraded, **{name: value}))
        with self.assertRaises(ValueError):
            vt.check_identity(old)
        with self.assertRaises(ValueError):
            vt.check_identity(upgraded, 2048)
        with self.assertRaises(ValueError):
            vt.variable_identity(dict(old, extractor_sha256="0"*64))

    def test_no_padding_or_extra_equal_batch_call(self):
        tower = Tower()
        var = wrapped(tower)
        for n in (1, 118, 512, 513, 1790, 2048):
            text = "a" * (n - 1)
            rows = var.extract([("a", text), ("dup", text)])
            self.assertEqual(rows[0]["h"].shape[0], n)
            self.assertTrue(torch.equal(rows[0]["h"], rows[1]["h"]))
        self.assertEqual(tower.calls, [False] * 6)


@unittest.skipUnless(importlib.util.find_spec("transformers.models.qwen3_5"), "requires isolated Qwen3.5")
class SmallNative(unittest.TestCase):
    def test_verified_singleton_forwards(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

        cfg = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=256, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
            rope_parameters=dict(rope_type="default", rope_theta=10000000., partial_rotary_factor=.25,
                                 mrope_interleaved=True, mrope_section=[11, 11, 10]),
        )
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(982)
        tower = Qwen3_5TextModel(cfg)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        calls = []

        def observe(m, args, kwargs):
            mask, pos = kwargs["attention_mask"], kwargs["position_ids"]
            self.assertFalse(m.training or kwargs["use_cache"] or torch.is_grad_enabled())
            self.assertTrue(mask.all())
            self.assertEqual(mask.shape, (1, kwargs["inputs_embeds"].shape[1]))
            self.assertTrue(torch.equal(pos.cpu(), torch.arange(mask.size(1))[None]))
            calls.append(mask.size(1))

        hook = tower.register_forward_pre_hook(observe, with_kwargs=True)
        samples = ["a", "c", "abc", "", "a" * 512 + "b"]
        references = {}
        for placement in ("cpu", "same"):
            tower.to(device)
            if placement == "cpu":
                tower.embed_tokens.to("cpu")
            var = wrapped(tower, layer=4)
            self.assertFalse(any(p.requires_grad for p in tower.parameters()))
            for keys in (samples, samples[:2], samples[::-1] + samples[:1]):
                calls.clear()
                rows = var.extract(list(enumerate(keys)))
                self.assertEqual(calls, [len(text) + 1 for text in dict.fromkeys(keys)])
                for text, row in zip(keys, rows):
                    for key in ("ids", "e", "h"):
                        reference = references.setdefault((text, key), row[key])
                        self.assertTrue(torch.equal(row[key], reference))
            hook.remove()
            for text in samples[:-1]:
                old = var.native.encode(text)
                self.assertTrue(torch.equal(references[text, "h"], old["h"]))
            hook = tower.register_forward_pre_hook(observe, with_kwargs=True)
        hook.remove()
