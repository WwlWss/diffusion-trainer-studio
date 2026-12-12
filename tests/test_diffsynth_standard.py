"""Check the real DTS request flow without loading model weights or spawning a job."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import toml

from mikazuki.app import training_api as api
from mikazuki import training_launcher
from mikazuki.diffsynth_standard import TRAINER, TRAIN_TYPES, prepare_standard, standard_config
from mikazuki.training_config import PAGE_BACKEND_MAP
from mikazuki.training_request import prepare_request_config
from mikazuki.training_validation import validate_prepared_config


def request(mode, config, **extras):
    payload = {"train_type": mode, "config": config, **extras}
    return Mock(body=AsyncMock(return_value=json.dumps(payload).encode()))


def fixture(root):
    files = {}
    for key, name in (("pretrained_model_name_or_path", "raw"), ("text_encoder", "text"), ("vae", "vae")):
        path = root / f"{name}.safetensors"
        path.touch()
        files[key] = str(path)
    (root / "tokenizer.json").write_text("{}")
    (root / "image.png").touch()
    (root / "image.txt").write_text("中文 caption", encoding="utf-8")
    return dict(files, tokenizer_path=str(root), train_data_dir=str(root), output_dir=str(root / "runs"))


class DiffSynthStandardTests(unittest.TestCase):
    def test_round_trip_uses_same_page_and_never_reads_assets(self):
        for mode in TRAIN_TYPES:
            with self.subTest(mode=mode):
                self.assertEqual(PAGE_BACKEND_MAP[mode], mode)
                values = {"learning_rate": 5e-7, "gradient_checkpointing": False, "gpu_ids": ["0"]}
                preview = asyncio.run(api.preview_training_config(request(mode, values)))
                self.assertEqual(preview.status, "success", preview.message)
                self.assertEqual(preview.data["trainer"], TRAINER)
                self.assertNotIn("admission", preview.data)
                self.assertFalse(preview.data["sidecars"])
                exported = asyncio.run(api.export_training_config(request(mode, values)))
                self.assertEqual(exported.data, preview.data)
                exported_config = toml.loads(exported.data["toml"])
                self.assertEqual(exported_config["model_train_type"], mode)
                self.assertEqual("network_dim" in exported_config, mode.endswith("-lora"))
                self.assertNotIn("gpu_ids", exported_config)
                for imported in (json.loads(exported.data["bundle"]), exported_config):
                    hydrated = asyncio.run(api.rehydrate_training_config(request(mode, imported)))
                    self.assertEqual(hydrated.status, "success", hydrated.message)
                    prepared = prepare_request_config(hydrated.data["gui_state"], mode)
                    self.assertEqual(prepared.config, exported_config)
                    other = "krea2-lora" if mode.startswith("moss") else "moss-image-lora"
                    self.assertEqual(asyncio.run(api.rehydrate_training_config(request(other, imported))).status, "fail")

    def test_no_custom_trainer_or_component_or_mode_switch(self):
        for field, value in (
            ("optimization_mode", "component"), ("parameter_policy_config", "policy.json"),
            ("caption_mode", "multi"), ("full_bf16", True), ("ui_custom_params", "network_dim = 1"),
            ("sd3_reproducible", True), ("trainer_file", "other.py"), ("python", "other.exe"),
            ("network_dim", 4), ("model_train_type", "moss-image-lora"),
            ("model_type", "anima"), ("gpu_ids", [0, 1]), ("gpu_ids", ["-1"]),
        ):
            with self.subTest(key=field), self.assertRaises(ValueError):
                prepare_request_config({field: value}, "krea2-finetune")
        result = asyncio.run(api.create_toml_file(request("krea2-lora", {}, experimental_full_bf16_ack=True)))
        self.assertEqual(result.status, "fail")
        self.assertIn("Component", result.message)

    def test_strict_config_validation(self):
        for key, value in (
            ("resolution", 513), ("network_dim", True), ("network_dim", 0), ("max_train_epochs", -1),
            ("learning_rate", float("nan")), ("learning_rate", float("inf")), ("learning_rate", False),
            ("gradient_checkpointing", "true"), ("gradient_accumulation_steps", 1.5),
            ("output_name", "../run"), ("output_name", "aux"), ("output_name", "x\\file"),
            ("output_name", "a:b"), ("output_name", "."), ("pretrained_model_name_or_path", "turbo.safetensors"),
            ("tokenizer_path", "https://example.invalid"), ("text_encoder", None),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                standard_config({key: value}, "krea2-lora")
        self.assertEqual(prepare_standard({"optimization_mode": "standard", "gpu_ids": [0]}, "krea2-lora")[1], [0])

    def test_start_read_only_on_invalid_inputs_and_missing_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = fixture(root)
            prepared = prepare_request_config(raw, "krea2-lora", launch=True)
            with patch.dict(os.environ, DTS_DIFFSYNTH_PYTHON=str(root / "missing")):
                with self.assertRaisesRegex(ValueError, "install_diffsynth"):
                    validate_prepared_config(prepared, True)
            self.assertFalse((root / "runs").exists())
            (root / "runs/krea2-lora").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "output_name"):
                validate_prepared_config(prepared, True)
            (root / "image.txt").unlink()
            with patch.object(api, "_write_text_atomic") as write, patch.object(api, "run_prepared_train") as launch:
                result = asyncio.run(api.create_toml_file(request("krea2-lora", raw)))
                self.assertEqual(result.status, "fail")
                write.assert_not_called()
                launch.assert_not_called()

    def test_actual_start_constructs_isolated_single_gpu_command(self):
        async def start(mode, raw):
            with patch.object(api, "_write_text_atomic") as write, patch.object(
                training_launcher, "validate_cuda_training_runtime", return_value=(["1"], ["test GPU"]),
            ) as gpu, patch.object(training_launcher.tm, "create_task", return_value=None) as task:
                await api.create_toml_file(request(mode, raw))
                gpu.assert_called_once_with(["1"])
                task.assert_called_once()
                args, env = task.call_args.args
                path, content = write.call_args.args
                self.assertEqual(args, [str(Path(sys.executable).absolute()), "-I", "-u", "-X", "utf8", TRAINER,
                                        "--train_type", mode, "--config_file", path])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
                self.assertEqual(toml.loads(content), standard_config({k:v for k,v in raw.items() if k != "gpu_ids"}, mode))

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, DTS_DIFFSYNTH_PYTHON=sys.executable):
            raw = dict(fixture(Path(tmp)), gpu_ids=["1"])
            for mode in TRAIN_TYPES:
                with self.subTest(mode=mode):
                    asyncio.run(start(mode, raw))
