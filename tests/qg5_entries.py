"""CPU regression for Component entry points, including the actual Anima staging output."""

from __future__ import annotations

import argparse
import ast
import builtins
from functools import lru_cache
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import torch

from mikazuki.anima_runtime import materialize_anima_runtime_tree
from mikazuki.direct_trainer_admission_intent import DirectTrainerAdmissionIntent
from mikazuki.model_component_profiles import get_model_component_profile
from mikazuki.parameter_policy_admission import (
    DirectTrainerAdmissionSnapshot, fingerprint_effective_training_config,
)
from mikazuki.parameter_policy_trainer import ParameterPolicyTrainerRuntimeError
from mikazuki.parameter_routing import ADAPTER_TARGET_MARKER_ATTR
from tests.test_parameter_policy_anima_runtime_smoke import TinyAnima, TinyQwen
from tests.test_parameter_policy_full_runtime_smoke import (
    TinyDreamUNet, TinyFlux, TinySDXLTextEncoder, TinyTextEncoder,
)


ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "sd-dreambooth": "text_encoder",
    "sdxl-finetune": "text_encoder_1",
    "flux-finetune": "transformer.double_stream",
    "anima-lora": "dit.self_attention.adapter",
    "anima-finetune": "dit.self_attention",
}


def write_policy(path, backend, lr=1e-4):
    components = {key: {"train": False} for key in get_model_component_profile(backend).components}
    components[TARGETS[backend]] = {"train": True, "optimizer_profile": "main", "learning_rate": lr}
    path.write_text(json.dumps({
        "version": 1,
        "optimizer_profiles": {"main": {"type": "AdamW", "args": {}}},
        "components": components,
    }), encoding="utf-8")


@lru_cache(maxsize=16)
def function_code(path, name):
    # Run the whole function, keeping sd-scripts' top-level hardware initialization out of the test.
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node, = (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[node], type_ignores=[])
    return compile(module, str(path), "exec")


def function(path, name, globals_):
    exec(function_code(path, name), globals_)
    return globals_[name]


class ReachedSession(Exception):
    """Stop the trainer after constructing the real session, before the training loop."""


class Entry:
    def __init__(self, path, backend, policy):
        write_policy(policy, backend)
        self.args = argparse.Namespace(
            parameter_policy_config=str(policy), mixed_precision="bf16", full_bf16=False,
            caption_extention=None, resolution="512", face_crop_aug_range=None, skip_image_resolution=None,
            gradient_checkpointing=False, gradient_accumulation_steps=1, seed=None, no_token_padding=False,
            cache_latents=False, cache_text_encoder_outputs=False, cache_text_encoder_outputs_to_disk=False,
            dataset_class="cpu_test", dataset_config=None, in_json=None, multi_caption_config=None,
            max_data_loader_n_workers=0, debug_dataset=False, pretrained_model_name_or_path="cpu_test",
            weighted_captions=False, train_text_encoder=backend == "sdxl-finetune", block_lr=None,
            save_model_as=None, use_safetensors=True, no_half_vae=False, diffusers_xformers=False, mem_eff_attn=False,
            xformers=False, sdpa=True, skip_cache_check=False, skip_latents_validity_check=True,
            cpu_offload_checkpointing=False, unsloth_offload_checkpointing=False, blocks_to_swap=0,
            t5xxl_max_token_length=None, clip_l=None, t5xxl=None, disable_mmap_load_safetensors=False,
            apply_t5_attn_mask=False, qwen3=None, t5_tokenizer_path=None, qwen3_max_token_length=32,
            t5_max_token_length=32, split_attn=False, attn_mode="torch", train_qwen3_text_encoder=False,
            network_train_unet_only=True, network_train_text_encoder_only=False, base_weights=None,
            network_args=None, dim_from_weights=False, network_dropout=None, network_dim=4, network_alpha=1,
            network_weights=None, scale_weight_norms=None, fp8_base=False, fp8_base_unet=False, compile=False,
        )
        if backend == "anima-lora":
            self.args.network_module = "networks.lora_anima"
        library = path.parent / "library"
        spec = importlib.util.spec_from_file_location("bridge", library / "dts_parameter_policy_bridge.py")
        self.bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.bridge)
        create = self.bridge.create_parameter_policy_session

        def capture(**kwargs):
            raise ReachedSession(create(**kwargs))

        self.bridge.create_parameter_policy_session = Mock(side_effect=capture)
        self.import_bridge = Mock(return_value=SimpleNamespace(dts_parameter_policy_bridge=self.bridge))

        def local_import(name, *args):
            return self.import_bridge() if name == "library" else builtins.__import__(name, *args)

        self.util = MagicMock()
        self.util.load_arbitrary_dataset.return_value.__len__.return_value = 1
        self.util.prepare_dtype.return_value = (torch.bfloat16, None)
        self.util.load_target_model.return_value = (TinyTextEncoder(), Mock(), TinyDreamUNet(), True)
        setup = "accelerator_setup.py" if backend.startswith("anima-") else "train_util.py"
        self.util.prepare_dataset_args = function(library / setup, "prepare_dataset_args", {"argparse": argparse})
        xl, flux, anima = MagicMock(), MagicMock(), MagicMock()
        xl.load_tokenizers.return_value = (Mock(), Mock())
        xl.load_target_model.return_value = (True, TinySDXLTextEncoder(), TinySDXLTextEncoder(),
                                             Mock(), TinyDreamUNet(), None, None)
        flux.analyze_checkpoint_state.return_value = (None, False, None, None)
        flux.load_flow_model.return_value = (None, TinyFlux())
        anima.load_qwen3_text_encoder.return_value = (TinyQwen(), Mock())
        anima.load_anima_model.return_value = TinyAnima()
        self.network = torch.nn.Module()
        self.network.adapter = torch.nn.Module()
        self.network.adapter.lora_down = torch.nn.Linear(4, 4, bias=False)
        setattr(self.network.adapter, ADAPTER_TARGET_MARKER_ATTR,
                ("dit", "blocks.0.self_attn.qkv", "torch.nn.modules.linear.Linear"))
        self.network.apply_to = Mock()
        imports = Mock()
        imports.import_module.return_value.create_network.return_value = self.network
        context = dict(
            __builtins__={**vars(builtins), "__import__": local_import},
            __file__=str(path), os=os, sys=Mock(), importlib=imports, time=time, random=random,
            Value=Mock(), logger=Mock(), setup_logging=Mock(), set_seed=Mock(), torch=torch, itertools=itertools,
            train_util=self.util, args_util=self.util, accelerator_setup=self.util, dataset_util=self.util,
            deepspeed_utils=Mock(), sdxl_train_util=xl, flux_utils=flux, flux_train_utils=Mock(),
            anima_utils=anima, anima_train_utils=Mock(), strategy_base=Mock(), strategy_flux=Mock(),
            strategy_anima=Mock(),
        )
        self.train = function(path, "train", context)
        if backend == "anima-lora":
            trainer = Mock()
            trainer.load_target_model.return_value = ("anima", Mock(), Mock(), Mock())
            family = path.parent / "anima_train_network.py"
            for name in ("get_parameter_policy_train_type", "assert_extra_args"):
                setattr(trainer, name, function(family, name, context).__get__(trainer))
            self.train = self.train.__get__(trainer)


class EntryAdmissionTests(unittest.TestCase):
    features = ("parameter_policy_metadata", "parameter_policy_runtime")

    @classmethod
    def setUpClass(cls):
        # The staged bridge resolves the project root by walking its parents.
        cache = tempfile.TemporaryDirectory(dir=ROOT, prefix="qg5-")
        cls.addClassCleanup(cache.cleanup)
        cls.policy = Path(cache.name) / "policy.json"
        staged = materialize_anima_runtime_tree(
            cls.features,
            source_dir=ROOT / "sd-scripts", cache_root=cache.name,
        )
        cls.entries = {
            "sd-dreambooth": ROOT / "scripts/stable/train_db.py",
            "sdxl-finetune": ROOT / "scripts/stable/sdxl_train.py",
            "flux-finetune": ROOT / "scripts/dev/flux_train.py",
            "anima-lora": staged / "train_network.py",
            "anima-finetune": staged / "anima_train.py",
        }

    def test_mixed_precision_creates_real_cpu_sessions(self):
        for backend, path in self.entries.items():
            with self.subTest(backend=backend):
                entry = Entry(path, backend, self.policy)
                with self.assertRaises(ReachedSession) as called:
                    entry.train(entry.args)
                session, = called.exception.args
                self.assertTrue(session.trains_component(TARGETS[backend]))
                kwargs = entry.bridge.create_parameter_policy_session.call_args.kwargs
                self.assertIs(type(kwargs["admission_intent"]), DirectTrainerAdmissionIntent)
                snapshot = kwargs["admission_snapshot"]
                self.assertIs(type(snapshot), DirectTrainerAdmissionSnapshot)
                self.assertEqual(snapshot.admission.status, "inactive")
                self.assertEqual(snapshot.train_type, backend)
                self.assertFalse(snapshot.experimental_ack)
                self.assertEqual(entry.args.resolution, (512, 512))
                self.assertEqual(snapshot.effective_config_fingerprint,
                                 fingerprint_effective_training_config(vars(entry.args)))
                controls = {"admission_snapshot", "admission_intent", "experimental_full_bf16_ack"}
                self.assertFalse(controls.intersection(vars(entry.args)))

    def test_stale_anima_session_call_forces_cache_rebuild(self):
        for backend in ("anima-lora", "anima-finetune"):
            with self.subTest(backend=backend):
                path = self.entries[backend]
                source = path.read_text(encoding="utf-8")
                key = "admission_snapshot=admission_snapshot,"
                self.assertIn(key, source)
                path.write_text(source.replace(key, ""), encoding="utf-8")
                staged = materialize_anima_runtime_tree(
                    self.features, source_dir=ROOT / "sd-scripts", cache_root=self.policy.parent,
                )
                self.assertEqual((staged / path.name).read_text(encoding="utf-8"), source)

    def test_standard_skips_bridge(self):
        for backend, path in self.entries.items():
            with self.subTest(backend=backend):
                entry = Entry(path, backend, self.policy)
                entry.args.parameter_policy_config = None
                entry.util.verify_training_args.side_effect = StopIteration
                with self.assertRaises(StopIteration):
                    entry.train(entry.args)
                entry.import_bridge.assert_not_called()

    def test_held_or_injected_controls_fail_before_verification(self):
        for backend, path in self.entries.items():
            for override in (
                {"full_bf16": True}, {"full_bf16": "false"},
                {"experimental_full_bf16_ack": True}, {"experimental_full_bf16_ack": False},
                {"admission_intent": {"experimental_full_bf16_ack": True}},
            ):
                with self.subTest(backend=backend, override=override):
                    entry = Entry(path, backend, self.policy)
                    vars(entry.args).update(override)
                    with self.assertRaises(ValueError):
                        entry.train(entry.args)
                    entry.util.verify_training_args.assert_not_called()
                    entry.bridge.create_parameter_policy_session.assert_not_called()

    def test_changed_sidecar_during_normalization_is_rejected(self):
        for backend, path in self.entries.items():
            with self.subTest(backend=backend):
                entry = Entry(path, backend, self.policy)
                entry.util.verify_training_args.side_effect = lambda *a, **kw: write_policy(self.policy, backend, 2e-4)
                with self.assertRaisesRegex(ValueError, "changed"):
                    entry.train(entry.args)
                entry.util.prepare_accelerator.assert_not_called()

    def test_late_drift_rejected_before_scan_or_adapter_mutation(self):
        def change_config(args):
            args.resolution = (640, 512)
            return Mock()

        for backend, path in self.entries.items():
            with self.subTest(backend=backend):
                entry = Entry(path, backend, self.policy)
                entry.util.prepare_accelerator.side_effect = change_config
                with patch("mikazuki.parameter_policy_trainer.scan_parameter_roots") as scan:
                    with self.assertRaisesRegex((ValueError, ParameterPolicyTrainerRuntimeError), "identity mismatch"):
                        entry.train(entry.args)
                    scan.assert_not_called()
                entry.network.apply_to.assert_not_called()


if __name__ == "__main__":
    unittest.main()
