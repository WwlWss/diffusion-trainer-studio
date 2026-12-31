"""Stage 0 runs on the actual generated Anima entry, with no tokenizer assets."""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mikazuki.anima_conditioning.contract import NATIVE
from mikazuki.anima_runtime import _is_valid_materialized_tree, materialize_anima_runtime_tree
from mikazuki.training_config import prepare_training_config
from tools.anima_visit_plan import runtime_features
from tools.apply_anima_q35_patch import patch_anima_models


ROOT = Path(__file__).resolve().parents[1]


def narrow_image(am, *, use_llm_adapter=False):
    """40 real image blocks at reduced width, full-width text and cross-attention inputs."""
    return am.Anima(
        max_img_h=16, max_img_w=16, max_frames=4, in_channels=16, out_channels=16, patch_spatial=2,
        patch_temporal=1, model_channels=32, num_blocks=40, num_heads=2, mlp_ratio=2.0, pos_emb_cls="rope3d",
        use_adaln_lora=True, adaln_lora_dim=8, rope_enable_fps_modulation=False, use_llm_adapter=use_llm_adapter,
    )


def _check_routes(check, model):
    from mikazuki.parameter_policy_editor import parameter_policy_editor_metadata
    from mikazuki.parameter_policy_schema import parameter_policy_schema_fragment
    from mikazuki.parameter_routing import scan_parameter_roots, build_parameter_routing_plan

    backend = "anima-finetune"
    query, source = "dit.llm_adapter.query_proj", "dit.llm_adapter.source_proj"
    rows = parameter_policy_editor_metadata(backend, condition_type=NATIVE)["components"]
    components = {r["id"]: {"train": False} for r in rows}
    check.assertNotIn("qwen3", components)
    for key in [query, source]:
        check.assertIn(key, components)
        check.assertIn(key, parameter_policy_schema_fragment(backend, condition_type=NATIVE))
        check.assertNotIn(key, parameter_policy_schema_fragment(backend))
    components[query] = dict(train=True, optimizer_profile="adam", learning_rate=1e-4)
    components[source] = dict(train=True, optimizer_profile="adam", learning_rate=3e-5)
    policy = dict(version=1, optimizer_profiles={"adam": dict(type="AdamW", args={})}, components=components)
    descriptors = scan_parameter_roots({"dit": model})

    def route(config):
        return build_parameter_routing_plan(policy, train_type=backend, effective_config=config, descriptors=descriptors)

    cfg = dict(condition_type=NATIVE)
    plan = route(cfg)
    check.assertTrue(plan.is_valid, plan.issues)
    by_parameter = {a.parameter_id: a for a in plan.assignments}
    check.assertEqual(len(by_parameter), len(descriptors))
    for name, p in model.named_parameters():
        item = by_parameter[id(p)]
        if name in {"llm_adapter.query_proj.weight", "llm_adapter.source_proj.weight"}:
            check.assertEqual(item.component_id, "dit." + name.removesuffix(".weight"))
            check.assertEqual(item.optimizer_profile, "adam")
            check.assertEqual(item.learning_rate, components[item.component_id]["learning_rate"])
        else:
            check.assertEqual(item.route_kind, "frozen")
            if name.startswith("llm_adapter."):
                check.assertEqual(item.component_id, "dit.llm_adapter")
            elif ".cross_attn." in name:
                check.assertEqual(item.component_id, "dit.cross_attention")
    check.assertFalse(route({}).is_valid)
    with check.assertRaisesRegex(ValueError, "joint"):
        route(dict(cfg, train_qwen3_text_encoder=True))
    del components[query]
    check.assertTrue(any(i.code == "missing_component_policy" and i.component_id == query for i in route(cfg).issues))


def _exercise(tmp):
    import torch
    from safetensors.torch import save_file
    from mikazuki.anima_conditioning import artifacts
    from mikazuki.anima_conditioning.adapter import NativeAdapter
    from mikazuki.anima_conditioning.features import digest
    from mikazuki.anima_conditioning.runtime import (
        NativeFeatures, attach_native, image_model, staged_trainer,
    )

    check = unittest.TestCase()
    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(20261230)
    trainer = staged_trainer(cache_root=tmp)
    am = trainer.anima_models
    check.assertFalse(Path(trainer.__file__).with_name("configs").exists())
    with check.assertRaisesRegex(ValueError, "disabled"):
        trainer.train(None)
    with check.assertRaisesRegex(ValueError, "40"):
        am.Anima(16, 16, 4, 16, 16, 2, 1, num_blocks=48)
    raw = narrow_image(am)
    for name, p in raw.named_parameters():
        if "adaln_modulation" in name:
            # Initialization zeros every residual gate. Open the gates to test real gradients.
            torch.nn.init.normal_(p, std=0.2)
    base = Path(tmp) / "image.safetensors"
    save_file({"net." + k: v for k, v in raw.state_dict().items()}, str(base), metadata={"depth": "40"})
    with patch.object(artifacts, "base_model", narrow_image):
        with check.assertRaisesRegex(ValueError, "identified"):
            image_model(am, base, base_id="a" * 64, device="cpu", dtype=torch.float32)
        model = image_model(am, base, base_id=digest(base), device="cpu", dtype=torch.float32)
    check.assertFalse(hasattr(model, "llm_adapter"))
    check.assertFalse(any(p.requires_grad for p in model.parameters()))
    student = NativeAdapter(am)
    attach_native(model, student)
    _check_routes(check, model)
    inputs = NativeFeatures(torch.randn(1, 3, 2560), torch.randn(1, 3, 2560), torch.tensor([[True, True, False]]))
    x, t, padding = torch.randn(1, 16, 1, 4, 4), torch.rand(1), torch.zeros(1, 1, 4, 4)
    calls, shapes, captured = [], [], []
    student.register_forward_hook(lambda *args: calls.append(1))

    def see_context(module, args):
        shapes.append(tuple(args[2].shape))
        if not captured:
            captured.append(args[2].detach().clone())

    hooks = [b.cross_attn.register_forward_pre_hook(see_context) for b in model.blocks]
    y = trainer.stage0_forward(model, x, t, inputs, condition_type=NATIVE, padding_mask=padding)
    check.assertEqual(len(calls), 1)
    check.assertEqual(shapes, [(1, 512, 1024)] * 40)
    check.assertEqual(int(captured[0][:, 2:].count_nonzero()), 0)
    for hook in hooks:
        hook.remove()
    check.assertEqual(y.shape, x.shape)
    y.square().mean().backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    check.assertEqual(grads.keys(), {"llm_adapter.query_proj.weight", "llm_adapter.source_proj.weight"})
    check.assertTrue(all(torch.isfinite(g).all() and g.norm() > 0 for g in grads.values()))
    with torch.no_grad():
        direct = model.forward_mini_train_dit(x, t, inputs, condition_type=NATIVE, padding_mask=padding)
        torch.testing.assert_close(direct, y, rtol=0, atol=0)
        check.assertEqual(len(calls), 2)
    for fn in (model, model.forward_mini_train_dit):
        for typ, context, kwargs in [
            ("precomputed_final", captured[0], {}), ("legacy", inputs, {}), (NATIVE, None, {}),
            (NATIVE, captured[0], {}), (NATIVE, NativeFeatures(inputs.e, inputs.h, inputs.mask, "old"), {}),
            (NATIVE, inputs, dict(t5_input_ids=torch.ones(1, 2))), (None, inputs, {}),
            (NATIVE, inputs, dict(source_attention_mask=inputs.mask)),
        ]:
            with check.assertRaises(ValueError):
                fn(x, t, context, condition_type=typ, padding_mask=padding, **kwargs)
        with check.assertRaises(TypeError):
            fn(x, t, inputs, padding_mask=padding)
    student.requires_grad_(False)
    with torch.no_grad():
        replay = model(x, t, captured[0], condition_type="precomputed_final", padding_mask=padding)
        torch.testing.assert_close(replay, y, rtol=0, atol=0)
    for context in (captured[0][:, :2], captured[0].requires_grad_()):
        with check.assertRaises(ValueError):
            model(x, t, context, condition_type="precomputed_final", padding_mask=padding)
    check.assertEqual(len(calls), 2)
    # Legacy empty source still uses a T5 EOS query. The old adapter sees no native data.
    raw.llm_adapter = am.LLMAdapter(1024, 1024, 1024, self_attn=True)
    raw.use_llm_adapter = True
    raw.requires_grad_(False).eval()
    source, ids, target, empty = torch.zeros(1, 2, 1024), torch.tensor([[1]]), torch.ones(1, 1), torch.zeros(1, 2)
    legacy = raw(x, t, source, condition_type="legacy", target_input_ids=ids, target_attention_mask=target,
                 source_attention_mask=empty, padding_mask=padding)
    mini = raw.forward_mini_train_dit(x, t, source, condition_type="legacy", t5_input_ids=ids, t5_attn_mask=target,
                                      source_attention_mask=empty, padding_mask=padding)
    torch.testing.assert_close(legacy, mini, rtol=0, atol=0)


class NativeRuntimeTests(unittest.TestCase):
    def test_generated_entry_in_clean_cpu_process(self):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1",
                   XFORMERS_FORCE_DISABLE_TRITON="1")
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, "-B", "-m", "tests.test_q35_runtime", "--exercise", tmp],
                                    cwd=ROOT, env=env, capture_output=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace")[-3000:])

    def test_feature_composition_and_stale_cache(self):
        for feature in ("visit_plan", "qwen3_joint", "multi_caption", "parameter_policy_runtime"):
            with self.assertRaisesRegex(ValueError, "standalone"):
                materialize_anima_runtime_tree((NATIVE, feature))
        original = (ROOT / "sd-scripts/library/anima_models.py").read_text(encoding="utf8")
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            patch_anima_models(original + "    LATENT_CHANNELS = 16\n")
        with tempfile.TemporaryDirectory() as tmp:
            tree = materialize_anima_runtime_tree((NATIVE,), cache_root=tmp)
            self.assertFalse((tree / "configs").exists())
            (tree / "library/anima_models.py").write_text(original, encoding="utf8")
            self.assertFalse(_is_valid_materialized_tree(tree, (NATIVE,)))
            self.assertEqual(tree, materialize_anima_runtime_tree((NATIVE,), cache_root=tmp))
            self.assertIn("route_condition", (tree / "library/anima_models.py").read_text(encoding="utf8"))

    def test_native_requests_never_start_legacy_training(self):
        with self.assertRaisesRegex(ValueError, "Stage 0"):
            runtime_features(["--condition_type", NATIVE])
        with tempfile.TemporaryDirectory() as tmp:
            toml = Path(tmp) / "train.toml"
            toml.write_text('[student]\ninterface="q35_native_v1"\n', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Stage 0"):
                runtime_features(["--config_file", str(toml)])
        for page in ("anima-finetune", "anima-lora"):
            for raw in ({"condition_type": NATIVE}, {"ui_custom_params": 'condition_type="precomputed_final"'},
                        {"anima_q35_model": "unused"}, {"student": {"interface": NATIVE}}):
                with self.subTest(page=page, raw=raw), self.assertRaisesRegex(ValueError, "Stage 0"):
                    prepare_training_config(raw, page_train_type=page, resolve_backend=lambda cfg, p: (p, "ignored"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--exercise"]:
        _exercise(sys.argv[2])
    else:
        unittest.main()
