"""Trace a migrated BF16 Adapter through an FP32 image update, cold reload and terminal resume."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import os
import unittest
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import toml
import torch
from torch import nn
from safetensors.torch import save_file

from mikazuki.anima_conditioning import artifacts, var_artifacts, var_checkpoint, var_training
from mikazuki.anima_conditioning.adapter import NativeAdapter
from mikazuki.anima_conditioning.features import digest, fingerprint
from mikazuki.anima_conditioning.var_model import NATIVE_VAR, VariableAdapter, VarFeatures
from mikazuki.anima_conditioning.var_tokens import stage0_identity
from tests.test_q35_runtime import narrow_image
from tests.var_feature_fixture import synthetic_encoder
from tests.var_train_fixture import Encoder, make_fixture
from tools.anima_var_train import run


def experiment(root, am):
    start = monotonic()
    config = make_fixture(root / "case", muon=False, cache="disk", accumulation=1,
                          checkpoint=True, short_run=True, freeze=("",))
    cfg = toml.load(config)
    torch.manual_seed(927)
    image = narrow_image(am)
    for name, value in image.named_parameters():
        if "adaln_modulation" in name:
            nn.init.normal_(value, std=0.1)
    base = root / "random.safetensors"
    save_file(image.state_dict(), str(base), metadata={"depth": "40"})
    base_id = digest(base)
    identity = synthetic_encoder().identity
    student = NativeAdapter(am).bfloat16()
    old = root / "stage0"
    old_ids = dict(base_id=base_id, encoder_id=fingerprint(stage0_identity(identity)))
    original = artifacts.save_adapter(student, old, stage="native_aligned",
                                      provenance={"fixture": "synthetic"}, **old_ids)
    old_manifest = old / "manifest.json"
    old_digest = digest(old_manifest)
    cfg.update(pretrained_model_name_or_path=str(base), q35_adapter_manifest=str(root / "native" / "manifest.json"))
    config.write_text(toml.dumps(cfg), encoding="utf-8")
    cli = ["--config_file", str(config)]
    record = run([*cli, "--migrate", str(old_manifest)])
    assert record["source_weights_sha256"] == original["sha256"]
    assert record["source_manifest_sha256"] == fingerprint(original)
    assert record["encoder_id"] == fingerprint(identity)
    preflight = run([*cli, "--preflight"])
    assert preflight["total_visits"] == 2
    assert preflight["step_costs"]["long_windows"] == 1
    traced = {}
    cross, core = [[] for _ in range(40)], [[] for _ in range(6)]
    tail_grad, grads = {}, {}
    handles = []

    def hook(name):
        def out(_, args, output):
            if output.shape[1] == 513 and output.requires_grad:
                def tail(g):
                    tail_grad[name] = g[0, -2].float().norm().item()
                handles.append(output.register_hook(tail))
        return out

    def param_grad(name):
        def collect(g):
            grads[name] = g.float().norm().item()
        return collect

    def first(module, args):
        if not isinstance(module, am.Anima):
            return
        assert "image" not in traced
        x, t, f = args
        assert x.shape == (2, 16, 1, 4, 4) and not x.is_cuda and x.dtype == torch.float32
        assert isinstance(f, VarFeatures) and sorted(f.mask.sum(1).tolist()) == [6, 513]
        assert isinstance(module.llm_adapter, VariableAdapter)
        traced.update(image=module, inputs=args)
        handles.append(module.register_forward_hook(
            lambda _, args, result: traced.update(velocity=result.detach().clone())))
        for calls, block in zip(cross, module.blocks, strict=True):
            handles.append(block.cross_attn.register_forward_pre_hook(
                lambda _, args, calls=calls: calls.append(args[2].size(1))))
        adapter = module.llm_adapter
        assert sum(p.numel() for p in adapter.parameters()) == 107_007_488
        for calls, block in zip(core, adapter.blocks, strict=True):
            handles.append(block.register_forward_pre_hook(
                lambda _, args, calls=calls: calls.append(args[0].size(1))))
        before, initial = student.state_dict(), adapter.state_dict()
        assert len(before) == 119 and before.keys() == initial.keys()
        assert all(torch.equal(t.float(), initial[k]) for k, t in before.items())
        for name in ("query_proj", "source_proj"):
            layer = getattr(adapter, name)
            assert layer.weight.requires_grad
            handles.append(layer.register_forward_hook(hook(name)))
            handles.append(layer.weight.register_hook(param_grad(name)))
        assert {n for n, p in adapter.named_parameters() if p.requires_grad} == {
            "query_proj.weight", "source_proj.weight"}

    handles.append(nn.modules.module.register_module_forward_pre_hook(first))
    output = StringIO()
    try:
        with redirect_stdout(output):
            result = run(cli)
    finally:
        for handle in handles:
            handle.remove()
    assert result == {"updates": 1, "window": 1}, result
    metrics, = [json.loads(row) for row in output.getvalue().splitlines() if row.startswith('{"step":')]
    assert metrics["count"] == 2 and metrics["loss"] > 0 and metrics["grad_norm"] > 0
    assert all(sorted(c) == [6, 513] for c in core), core
    assert all(sorted(c) == [512, 512, 513, 513] for c in cross), cross
    assert tail_grad.keys() == grads.keys() == {"query_proj", "source_proj"}
    assert all(0 < value < float("inf") for value in [*tail_grad.values(), *grads.values()])
    model = traced["image"].eval()
    before, trained = student.state_dict(), model.llm_adapter.state_dict()
    changed = {n: (t.float() - trained[n]).abs().max().item()
               for n, t in before.items() if not torch.equal(t.float(), trained[n])}
    assert changed.keys() == {"query_proj.weight", "source_proj.weight"}
    assert all(0 < d < float("inf") for d in changed.values())
    image_updated = sum(not torch.equal(t, model.state_dict()[k]) for k, t in image.state_dict().items())
    assert image_updated > 0
    checkpoint = Path(cfg["output_dir"]) / cfg["output_name"] / "step-00000001"
    saved = var_checkpoint.validate_state(checkpoint)
    assert saved["window"] == saved["next_batch"] == 1
    loaded, signature = var_artifacts.reload_model(am, checkpoint, encoder_id=record["encoder_id"])
    assert signature == saved["identity"]
    a, b = model.state_dict(), loaded.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert not any(p.requires_grad for p in loaded.parameters())
    with torch.no_grad():
        x, t, f = traced["inputs"]
        def velocity(m):
            return m(x, t, f, condition_type=NATIVE_VAR, padding_mask=torch.zeros(2, 1, 4, 4))
        observed, reloaded = velocity(model), velocity(loaded)
    assert torch.equal(observed, reloaded)
    delta = (traced["velocity"] - observed).abs().max().item()
    assert 0 < delta < float("inf")
    assert digest(old_manifest) == old_digest and digest(old / "adapter.safetensors") == original["sha256"]
    assert digest(base) == base_id
    terminal = run([*cli, "--resume", str(checkpoint)])
    assert terminal == {"updates": 0, "window": 1}
    return dict(synthetic=True, torch=str(torch.__version__), device="cpu", training="fp32",
                old_adapter="bf16", feature_encoder="synthetic", vae="synthetic", image_channels=32,
                seed=cfg["seed"], batch_lengths=f.mask.sum(1).tolist(), checkpointing=True,
                adapter_parameters=107_007_488, migrated_tensors_exact=119, unchanged_adapter_core_tensors=117,
                adapter_input_widths_per_layer=core, cross_key_widths_including_recompute=cross,
                steps=result, optimizer="AdamW", metrics=metrics, grad_l2=grads, last_body_grad_l2=tail_grad,
                projection_update_max_abs=changed, updated_image_tensors=image_updated,
                velocity_change_max_abs=delta, reload_exact_tensors=len(a), reload_velocity_max_abs=0,
                terminal_resume=terminal, inputs_unchanged=True, runtime_seconds=round(monotonic()-start, 2))


class Integration(unittest.TestCase):
    def test_full_width_adapter_cli_update_and_reload(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, ACCELERATE_USE_CPU="true"):
            root = Path(tmp)
            staged = var_artifacts.staged
            am = staged(root / "runtime")
            with patch.object(artifacts, "base_model", narrow_image), \
                    patch.object(var_training, "_load_vae", lambda args: Encoder()), \
                    patch.object(var_artifacts, "staged", lambda _: staged(root / "runtime")):
                report = experiment(root, am)
        print("VAR_INTEGRATION", json.dumps(report, allow_nan=False), flush=True)
