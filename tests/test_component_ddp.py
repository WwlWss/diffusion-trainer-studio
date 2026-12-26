"""Host, launcher and trainer boundaries for the SDXL LoRA DDP experiment."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import tomllib
import unittest
from unittest.mock import AsyncMock, patch

from mikazuki import component_ddp as ddp
from mikazuki.direct_trainer_admission_intent import DirectTrainerAdmissionIntent
from mikazuki.parameter_policy_admission import prepare_direct_trainer_admission
from mikazuki.parameter_policy_matrix import parameter_policy_gpu_selection_blockers
from tests.test_parameter_policy_qg2b4l1_launcher_red import _LauncherCase
from tests.test_parameter_policy_request_contract import _real_prepare_request


ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "config/presets/component-sdxl-lora-ddp.toml"


def _config(*ids):
    data = tomllib.loads(PRESET.read_text(encoding="utf-8"))["data"]
    return dict(data, gpu_ids=list(ids))


class ComponentDDPTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {ddp.OPT_IN: "1", "WORLD_SIZE": "1"}))
        os.environ.pop(ddp.EXPECTED_WORLD, None)
        self.prepare = _real_prepare_request(gpu_blockers=parameter_policy_gpu_selection_blockers)

    def test_default_stays_single_gpu_and_opt_in_does_not_change_single_gpu(self):
        for setting in ("", "true", "0", "1"):
            with self.subTest(setting=setting), patch.dict(os.environ, {ddp.OPT_IN: setting}):
                single = self.prepare(_config(0), "sdxl-lora", launch=True)
                self.assertEqual(single.runtime_blockers, [])
                self.assertNotIn(ddp.WARNING, single.warnings)
                if setting != "1":
                    self.assertTrue(self.prepare(_config(0, 1), "sdxl-lora").runtime_blockers)
                    with self.assertRaisesRegex(ValueError, "多 GPU"):
                        self.prepare(_config(0, 1), "sdxl-lora", launch=True)

    def test_preview_export_and_start_use_same_config_and_no_persistent_opt_in(self):
        for ids in ((0, 1), ("3", "2", "1", "0")):
            for purpose in ("preview", "export", "start"):
                with self.subTest(ids=ids, purpose=purpose):
                    job = self.prepare(_config(*ids), "sdxl-lora", launch=purpose == "start",
                                       admission_purpose=purpose)
                    self.assertEqual(job.runtime_blockers, [])
                    self.assertIn(ddp.WARNING, job.warnings)
                    self.assertNotIn("gpu_ids", job.config)
                    self.assertNotIn(ddp.OPT_IN, json.dumps([job.config, job.sidecars]))
                    policy = json.loads(job.sidecars[job.config["parameter_policy_config"]])
                    routes = policy["components"]
                    self.assertEqual(routes["unet.attention.adapter"]["optimizer_profile"], "muon")
                    self.assertEqual(routes["unet.attention.adapter"]["fallback_optimizer_profile"], "adamw")
                    self.assertEqual(routes["unet.feed_forward.adapter"]["optimizer_profile"], "adamw")

    def test_unsafe_options_block_start_before_materialization(self):
        for key, value in (
            ("save_state", True), ("save_state_on_train_end", True), ("resume", "state"),
            ("gradient_checkpointing", True), ("network_args", ["module_dropout=0.1"]),
            ("ddp_static_graph", True), ("sample_every_n_steps", 2), ("mixed_precision", "fp16"),
            ("cache_info", True), ("seed", -1), ("cache_text_encoder_outputs_to_disk", True),
            ("ui_custom_params", "save_state = true"),
        ):
            with self.subTest(key=key):
                job = dict(_config(0, 1), **{key: value})
                preview = self.prepare(deepcopy(job), "sdxl-lora")
                self.assertIn("Component DDP", " ".join(preview.runtime_blockers))
                with self.assertRaises(ValueError):
                    self.prepare(job, "sdxl-lora", launch=True, materialize=True)

    def test_direct_trainer_rechecks_policy_and_world(self):
        job = self.prepare(_config(0, 1), "sdxl-lora")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            path.write_text(job.sidecars[job.config["parameter_policy_config"]], encoding="utf-8")

            def admit(**overrides):
                return prepare_direct_trainer_admission(
                    path, train_type="sdxl-lora", effective_config=dict(job.config, **overrides),
                    admission_intent=DirectTrainerAdmissionIntent(),
                )

            with patch.dict(os.environ, {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"}):
                self.assertEqual(admit().admission.status, "inactive")
                for field in ("full_bf16", "full_fp16", "deepspeed", "torch_compile",
                              "network_train_text_encoder_only", "multi_caption_config", "save_state"):
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        admit(**{field: True})
                with patch.dict(os.environ, {ddp.OPT_IN: "0"}), self.assertRaisesRegex(ValueError, ddp.OPT_IN):
                    admit()
                with patch.dict(os.environ, {"LOCAL_WORLD_SIZE": "1"}), self.assertRaisesRegex(ValueError, "single host"):
                    admit()
                with patch.dict(os.environ, {ddp.EXPECTED_WORLD: "4"}), self.assertRaisesRegex(ValueError, "WORLD_SIZE"):
                    admit()
                with self.assertRaisesRegex(ValueError, "process count"):
                    ddp.validate_accelerator(SimpleNamespace(num_processes=1), args=None, train_type="sdxl-lora")

    def test_direct_scope_does_not_expand_other_backends_or_unrelated_optimizers(self):
        job = self.prepare(_config(0, 1), "sdxl-lora")
        policy = json.loads(job.sidecars[job.config["parameter_policy_config"]])
        for backend in ("sd-lora", "sd3-lora", "sdxl-finetune", "flux-lora", "anima-lora"):
            self.assertTrue(ddp.config_blockers(backend, policy, job.config))
        policy["optimizer_profiles"]["adamw"]["type"] = "AdamW8bit"
        self.assertTrue(ddp.config_blockers("sdxl-lora", policy, job.config))
        policy["optimizer_profiles"]["adamw"]["type"] = "AdamW"
        policy["optimizer_profiles"]["muon"]["type"] = "AdamW"
        self.assertEqual(ddp.config_blockers("sdxl-lora", policy, job.config), [])

    def test_indices_and_visible_device_mask(self):
        for ids in (("0", "00"), ("1", ""), ("0", "-1"), ("0", "a")):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.prepare(_config(*ids), "sdxl-lora", launch=True)
        with self.assertRaises(ValueError):
            ddp.visible_devices(["0", "2"], "4,6")
        self.assertEqual(ddp.visible_devices(["1", "0"], "GPU-123,GPU-456"), "GPU-456,GPU-123")

    def test_real_launcher_preserves_logical_order_and_limits_world_size(self):
        for platform in ("win32", "linux"):
            with self.subTest(platform=platform):
                case = _LauncherCase(platform=platform)
                case.os.environ.update({ddp.OPT_IN: "1", "CUDA_VISIBLE_DEVICES": "2,4,6,7"})
                response = case.fn("job.toml", "sdxl_train_network.py", ["2", "0"],
                                   page_train_type="sdxl-lora", component_ddp=True)
                self.assertEqual(response.status, "success")
                command, env, _ = case.submissions[0]
                self.assertIn("--multi_gpu", command)
                self.assertEqual(command[command.index("--num_processes") + 1], "2")
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "6,2")
                self.assertEqual(env[ddp.EXPECTED_WORLD], "2")
                self.assertEqual("--rdzv_backend" in command, platform == "win32")
                self.assertEqual("store_type=file" in command, platform == "win32")
                if platform == "win32":
                    self.assertEqual(env["TORCH_DISABLE_SHARE_RDZV_TCP_STORE"], "1")
                    self.assertEqual(env["USE_LIBUV"], "0")
                self.assertNotIn(ddp.EXPECTED_WORLD, case.os.environ)

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "requires the DTS host environment")
    def test_webui_preview_and_insufficient_gpu_start_do_not_write_files(self):
        from mikazuki.app import training_api as api

        body = json.dumps({"train_type": "sdxl-lora", "config": _config("0", "1")}).encode()
        request = SimpleNamespace(body=AsyncMock(return_value=body))
        with patch.object(api, "materialize_sidecars") as save, patch.object(api, "_write_text_atomic") as write:
            result = asyncio.run(api.preview_training_config(request))
            self.assertTrue(result.data["runtime_ready"], result)
            self.assertIn(ddp.WARNING, result.data["warnings"])
            with patch.object(api, "validate_prepared_config"), patch(
                "mikazuki.gpu_runtime.validate_cuda_training_runtime", side_effect=RuntimeError("missing GPU 1")
            ), patch.object(api, "run_prepared_train") as launch:
                result = asyncio.run(api.create_toml_file(request))
                self.assertIn("missing GPU 1", result.message)
                launch.assert_not_called()
            save.assert_not_called()
            write.assert_not_called()
