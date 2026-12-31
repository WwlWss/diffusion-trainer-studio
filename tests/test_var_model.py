"""Synthetic CPU checks on the generated 40-block Anima runtime.

Run in a clean process: python -B -m unittest tests.test_var_model -v
For a real, randomly initialized small Qwen3.5 producer, use the independent
Qwen Python instead: python -B -m tests.test_var_model --bridge DTS_PYTHON
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from mikazuki.anima_conditioning.adapter import NativeAdapter
from mikazuki.anima_conditioning.var_model import (
    MASK_POLICY, NATIVE_VAR, VarCondition, VarFeatures, VariableAdapter, attach_variable,
)
from mikazuki.anima_runtime import materialize_anima_runtime_tree
from tests.test_q35_runtime import narrow_image
from tools.apply_anima_var_patch import patch_anima_models

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (1, 118, 512, 513, 1790, 2048)


def _report(case, **values):
    print("VAR_MODEL " + json.dumps(dict(case=case, **values), allow_nan=False), flush=True)


def _compare(value, ref):
    a, b = value.detach(), ref.detach()
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    delta = a - b
    assert torch.isfinite(delta).all()
    return dict(max_abs=delta.abs().max().item(), relative_l2=(delta.norm() / b.norm().clamp(min=1e-12)).item(),
                nonfinite=0)


def _build(tmp):
    tree = materialize_anima_runtime_tree((NATIVE_VAR,), source_dir=ROOT / "sd-scripts", cache_root=tmp)
    sys.path.insert(0, str(tree))
    try:
        from library import anima_models as am
    finally:
        sys.path.pop(0)
    if not Path(am.__file__).resolve().is_relative_to(tree):
        raise RuntimeError("run variable model tests in a fresh process")
    torch.set_num_threads(2)
    torch.manual_seed(735)
    image = narrow_image(am).train().requires_grad_(False)
    for name, p in image.named_parameters():
        if "adaln_modulation" in name:
            # Closed residual gates would hide every conditioning error.
            torch.nn.init.normal_(p, std=0.1)
    image.blocks[0].cross_attn.k_proj.requires_grad_(True)
    adapter = VariableAdapter(am)
    assert len(adapter.state_dict()) == 119
    assert sum(p.numel() for p in adapter.parameters()) == 107_007_488
    assert len(adapter.blocks) == 6
    return am, attach_variable(image, adapter)


def _run(image, x, t, rows):
    return image(x, t, VarFeatures.from_rows(rows), condition_type=NATIVE_VAR,
                 padding_mask=torch.zeros(x.size(0), 1, 4, 4))


def _tail(image, x, t, row, changed, truncated):
    """Require both projected tail activations to contribute to the final velocity."""
    image.zero_grad(set_to_none=True)
    adapter = image.llm_adapter
    projections, contexts, positions = [], [], []
    layers = [0] * 6
    widths = []

    def projection(_, args, value):
        if value.requires_grad:
            value.retain_grad()
            projections.append(value)

    def core(block, args, value):
        layers[list(adapter.blocks).index(block)] += 1

    def rope(_, args):
        positions.append(args[1].clone())

    def see_context(_, args, output):
        contexts.append(output.values.detach().clone())

    def cross(_, args):
        widths.append(args[2].size(1))

    hooks = [m.register_forward_hook(projection) for m in (adapter.query_proj, adapter.source_proj)]
    hooks += [m.register_forward_hook(core) for m in adapter.blocks]
    hooks += [adapter.register_forward_hook(see_context), adapter.rotary_emb.register_forward_pre_hook(rope)]
    hooks += [b.cross_attn.register_forward_pre_hook(cross) for b in image.blocks]
    try:
        y = _run(image, x, t, [row])
        y.square().mean().backward()
        n = len(row[0])
        assert widths == [n] * 40 and layers == [1] * 6
        assert len(positions) == 1 and torch.equal(positions[0], torch.arange(n)[None])
        assert len(projections) == 2
        norms = [p.grad[0, -2].norm().item() for p in projections]
        assert all(0 < v < float("inf") for v in norms)
        with torch.no_grad():
            b, c = [_run(image, x, t, [other]) for other in (changed, truncated)]
        diffs = [(y.detach() - other).abs().max().item() for other in (b, c)]
        assert all(1e-6 < d < float("inf") for d in diffs)
        tail_c = (contexts[0] - contexts[1]).abs().max().item()
        assert tail_c > 1e-5
        return dict(length=n, blocks=40, adapter_depth=6, tail_grad_l2=norms, tail_condition_max_abs=tail_c,
                    changed_tail_velocity_max_abs=diffs[0], truncated_velocity_max_abs=diffs[1])
    finally:
        for hook in hooks:
            hook.remove()
        image.zero_grad(set_to_none=True)


class VariableModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.am, cls.model = _build(tmp.name)
        cls.adapter = cls.model.llm_adapter
        cls.x = torch.randn(1, 16, 1, 4, 4)
        cls.t = torch.tensor([0.7])
        cls.rows = {n: tuple(torch.randn(2, n, 2560).unbind()) for n in LENGTHS}

    def tearDown(self):
        self.model.disable_gradient_checkpointing()
        self.model.zero_grad(set_to_none=True)

    def forward_rows(self, lengths):
        return _run(self.model, self.x.repeat(len(lengths), 1, 1, 1, 1), self.t.repeat(len(lengths)),
                    [self.rows[n] for n in lengths])

    @torch.no_grad()
    def test_short_compatibility_and_bad_denominators(self):
        with torch.device("meta"):
            old = NativeAdapter(self.am)
        old.load_state_dict(self.adapter.state_dict(), assign=True)
        old.rotary_emb = self.am.AdapterRotaryEmbedding(64)
        f = VarFeatures.from_rows([self.rows[n] for n in (1, 118, 512)])
        before = old(f.e, f.h, f.mask)
        short = self.adapter(f.e, f.h, f.mask)
        self.assertTrue(torch.equal(short.values, before))
        self.assertEqual(short.metadata(), dict(interface=NATIVE_VAR, mask_policy=MASK_POLICY, lengths=[1, 118, 512],
                                                slots=[512] * 3, physical_width=512))
        for i, n in enumerate(short.lengths):
            self.assertEqual(short.values[i, n:].count_nonzero(), 0)
        long = VarFeatures.from_rows([self.rows[513]])
        with self.assertRaises(ValueError):
            old(long.e, long.h, long.mask)
        self.assertEqual(self.adapter(long.e, long.h, long.mask).slots, (513,))
        self.assertTrue(torch.equal(before, old(f.e, f.h, f.mask)))
        correct = self.forward_rows([118])
        diffs = {}
        for width in (118, 1790):
            def wrong(_, args):
                q, params, keys = args
                self.assertEqual(keys.size(1), 512)
                return q, params, torch.nn.functional.pad(keys, (0, 0, 0, width - 512))

            hooks = [b.cross_attn.register_forward_pre_hook(wrong) for b in self.model.blocks]
            try:
                diffs[width] = (correct - self.forward_rows([118])).abs().max().item()
                self.assertGreater(diffs[width], 1e-5)
            finally:
                for hook in hooks:
                    hook.remove()
        self.assertTrue(torch.equal(self.forward_rows([118]), correct))
        _report("short_legacy", exact=True, wrong_denominator_max_abs=diffs)

    def test_tail_gradient_and_long_boundary(self):
        n = 2048
        row = self.rows[n]
        changed = tuple(a.clone() for a in row)
        for a in changed:
            a[-2].neg_()
        truncated = tuple(torch.cat((a[:511], a[-1:])) for a in row)
        _report("boundary", **_tail(self.model, self.x, self.t, row, changed, truncated))

    @torch.no_grad()
    def test_mixed_cfg_reorder_extreme_padding_and_all_blocks(self):
        solo = torch.cat([self.forward_rows([n]) for n in LENGTHS])
        image_calls = [[] for _ in self.model.blocks]
        cross_calls = [[] for _ in self.model.blocks]
        core_lengths = []

        def inspect(bucket):
            def watch(_, args):
                bucket.append((args[0].shape[0], args[2].shape[1] if args[2] is not None else args[0].shape[1]))
                self.assertIsNone(args[1].attention_mask)
            return watch

        hooks = []
        for i, b in enumerate(self.model.blocks):
            hooks += [b.self_attn.register_forward_pre_hook(inspect(image_calls[i])),
                      b.cross_attn.register_forward_pre_hook(inspect(cross_calls[i]))]
        hooks.append(self.adapter.blocks[0].register_forward_pre_hook(
            lambda _, args: core_lengths.append((args[0].size(1), args[1].size(1)))))
        try:
            packed = self.forward_rows(LENGTHS)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(image_calls, [[(6, 4)]] * 40)
        self.assertEqual(cross_calls, [[(3, 512), (1, 513), (1, 1790), (1, 2048)]] * 40)
        self.assertEqual(core_lengths, [(n, n) for n in LENGTHS])
        out = _compare(packed, solo)
        rev = _compare(self.forward_rows(LENGTHS[::-1]).flip(0), solo)

        def contaminate(_, args, output):
            for i, s in enumerate(output.slots):
                output.values[i, s:] = 1e30

        hook = self.adapter.register_forward_hook(contaminate)
        try:
            batch = VarFeatures.from_rows([self.rows[n] for n in LENGTHS])
            batch.e[~batch.mask] = 1e30
            batch.h[~batch.mask] = -1e30
            dirty = self.model(self.x.repeat(6, 1, 1, 1, 1), self.t.repeat(6), batch, condition_type=NATIVE_VAR,
                               padding_mask=torch.zeros(6, 1, 4, 4))
            self.assertTrue(torch.equal(dirty, packed))
        finally:
            hook.remove()
        cfg = []
        for pos, neg in ((1790, 118), (118, 1790), (513, 1)):
            pair = self.forward_rows([pos, neg])
            serial = solo[[LENGTHS.index(pos), LENGTHS.index(neg)]]
            cfg.append(_compare(torch.lerp(pair[1], pair[0], 3.), torch.lerp(serial[1], serial[0], 3.)))
        _report("mixed", lengths=LENGTHS, physical_width=2048, cross_calls=cross_calls[0], blocks=40,
                dirty_padding_exact=True, velocity=out, reverse=rev, cfg=cfg)

    def test_short_gradients_and_checkpoint_recompute(self):
        def run(lengths, checkpoint=False):
            self.model.zero_grad(set_to_none=True)
            if checkpoint:
                self.model.enable_gradient_checkpointing()
            calls = [[] for _ in self.model.blocks]
            hooks = [block.cross_attn.register_forward_pre_hook(
                lambda m, args, target=row: target.append(args[2].size(1)))
                for block, row in zip(self.model.blocks, calls)]
            try:
                x = self.x.repeat(len(lengths), 1, 1, 1, 1).requires_grad_(True)
                y = _run(self.model, x, self.t.repeat(len(lengths)), [self.rows[n] for n in lengths])
                i = lengths.index(118)
                # Isolate only the short row in this objective; long partners must not change its gradient.
                y[i].square().mean().backward()
                other = [j for j in range(len(lengths)) if i != j]
                self.assertEqual(x.grad[other].count_nonzero(), 0)
                grads = dict(image_input=x.grad[i], image_key=self.model.blocks[0].cross_attn.k_proj.weight.grad,
                             query=self.adapter.query_proj.weight.grad, source=self.adapter.source_proj.weight.grad)
                self.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in grads.values()))
                widths = list(dict.fromkeys(max(512, n) for n in lengths))
                self.assertEqual(calls, [widths * (2 if checkpoint else 1)] * 40)
                return dict(velocity=y[i].detach(), **grads)
            finally:
                for hook in hooks:
                    hook.remove()
                self.model.disable_gradient_checkpointing()

        single = run([118])
        cases = {}
        for lengths, checkpoint in [([118, 513], False), ([1790, 118], False), ([1790, 118], True)]:
            values = run(lengths, checkpoint)
            cases[f"{max(lengths)}-checkpoint-{checkpoint}"] = {
                k: _compare(v, single[k]) for k, v in values.items()
            }
        _report("short_gradients", **cases)

    def test_reject_bad_inputs_and_incompatible_runtime(self):
        e, h = self.rows[118]
        mask = torch.ones(1, len(e), dtype=torch.bool)
        hole = mask.clone()
        hole[0, 3] = False
        for m in (torch.zeros_like(mask), mask.long(), mask[:, :1], hole):
            with self.assertRaises(ValueError):
                self.adapter(e[None], h[None], m)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.adapter(e[None], h[None] * value, mask)
        for ee, hh in ((e.long(), h), (e, h.half()), (e, h[:-1]), (e[:, :4], h[:, :4])):
            with self.assertRaises(ValueError):
                VarFeatures.from_rows([(ee, hh)])
        f = VarFeatures(e[None], h[None], mask)
        with self.assertRaises(ValueError):
            VarFeatures.from_rows([self.rows[513]], cap=512)
        c = torch.zeros(1, 512, 1024)
        for widths in ((-1,), (0,), (513,), (118.0,), (117,), (), (118, 118)):
            with self.assertRaises(ValueError):
                VarCondition(c, widths).validate((118,))
        c[0, 511] = 1.
        with self.assertRaises(ValueError):
            VarCondition(c, (118,)).validate((118,))
        for fn in (self.model, self.model.forward_mini_train_dit):
            for context, version, args in [
                (VarFeatures(e[None], h[None], mask, "legacy"), NATIVE_VAR, {}),
                (f, "q35_native_v1", {}), (f, "legacy", {}), (c, "precomputed_final", {}),
                (c, NATIVE_VAR, {}), (f, NATIVE_VAR, dict(t5_input_ids=torch.ones(1, 1))),
                (f, NATIVE_VAR, dict(source_attention_mask=mask)),
            ]:
                with self.assertRaises(ValueError):
                    fn(self.x, self.t, context, condition_type=version, **args)
        for name, value in (("attn_mode", "flash"), ("split_attn", True), ("blocks_to_swap", 2)):
            original = getattr(self.model, name)
            try:
                setattr(self.model, name, value)
                with self.assertRaises(ValueError):
                    self.forward_rows([118])
            finally:
                setattr(self.model, name, original)
        self.model.enable_gradient_checkpointing(cpu_offload=True)
        with self.assertRaises(ValueError):
            self.forward_rows([118])
        original = (ROOT / "sd-scripts/library/anima_models.py").read_text("utf-8")
        with self.assertRaises(RuntimeError):
            patch_anima_models(original + "    LATENT_CHANNELS = 16\n")


def _bridge(dts_python):
    """A real small Qwen3.5 instance with 2560-wide output and tiny inner projections."""
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel
    from tests.test_var_tokens import wrapped

    cfg = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=2560, intermediate_size=256, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=256, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32,
        rope_parameters=dict(rope_type="default", rope_theta=10000000., partial_rotary_factor=.25,
                             mrope_interleaved=True, mrope_section=[11, 11, 10]),
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(482)
    enc = wrapped(Qwen3_5TextModel(cfg), layer=4)
    texts = ["a" * 512 + suffix for suffix in "bc"] + ["a" * 511]
    rows = enc.extract(list(enumerate(texts)))
    assert [row["length"] for row in rows] == [514, 514, 512]
    assert torch.equal(rows[0]["ids"][:-2], rows[1]["ids"][:-2])
    assert rows[0]["ids"][-2] != rows[1]["ids"][-2] and rows[0]["ids"][-1] == rows[1]["ids"][-1]
    assert all(not row[k].requires_grad for row in rows for k in ("e", "h"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bridge.safetensors"
        save_file({f"{i}.{k}": row[k] for i, row in enumerate(rows) for k in ("e", "h")}, str(path))
        subprocess.run([dts_python, "-B", "-m", "tests.test_var_model", "--consume", str(path)],
                       check=True, timeout=240, cwd=ROOT)


def _consume(path):
    from safetensors.torch import load_file

    features = load_file(str(path), device="cpu")
    rows = [tuple(features[f"{i}.{k}"] for k in ("e", "h")) for i in range(3)]
    with tempfile.TemporaryDirectory() as tmp:
        _, image = _build(tmp)
        result = _tail(image, torch.randn(1, 16, 1, 4, 4), torch.tensor([0.7]), *rows)
        _report("small_qwen_bridge", **result)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--bridge"]:
        _bridge(sys.argv[2])
    elif sys.argv[1:2] == ["--consume"]:
        _consume(sys.argv[2])
    else:
        unittest.main()
