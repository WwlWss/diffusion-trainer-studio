"""Model-free Anima Component DDP checks. No spawned trainer or GPU."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import toml

from mikazuki.app import training_api as api
from mikazuki.app.models import APIResponseSuccess
from mikazuki import training_launcher
from mikazuki.anima_ddp_admission import anima_ddp_blockers
from mikazuki.parameter_policy_matrix import parameter_policy_gpu_selection_blockers
from tests.anima_ddp_cases import LOSS_CASES
from tests.test_visit_plan_gui_api import form_values, request, write_plan
from tests.test_visit_plan_mixed_webui import MIXED_BUCKET, ROOT, write_mixed_plan

BACKEND = "anima-finetune"


def component(manifest, **options):
    preset = toml.load(ROOT / "config/presets/component-anima-finetune-muon.toml")["data"]
    raw = form_values(BACKEND, visit_plan_config=manifest, gpu_ids=["GPU 3: test", "GPU 1: test"],
                      train_batch_size=1, gradient_accumulation_steps=2, **MIXED_BUCKET)
    raw.update(preset)
    raw["parameter_policy_components"]["dit.llm_adapter"] = {"train": False}
    raw["parameter_policy_components"]["dit.self_attention"]["fallback_learning_rate"] = "3e-6"
    return {**raw, **options}


def cli_check(root, bundle, world_size):
    config = root / "train.toml"
    config.write_text(bundle["toml"], encoding="utf-8")
    for path, content in bundle["sidecars"].items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode())
    plan = toml.loads(bundle["toml"])["visit_plan_config"]
    return subprocess.run(
        [sys.executable, "-m", "tools.visit_plan", "check", plan, "--config", str(config),
         "--world-size", str(world_size), "--backend", BACKEND],
        cwd=root, env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1"),
        text=True, encoding="utf-8", capture_output=True, timeout=60,
    )


class HostDDP(unittest.TestCase):
    def success(self, handler, raw):
        result = request(handler, BACKEND, raw)
        self.assertEqual(result.status, "success", result.message)
        return result.data

    def test_topology_and_precisions_are_checked_on_effective_config(self):
        self.assertTrue(parameter_policy_gpu_selection_blockers([1, 3]))
        for value in ([1, 1], ["", "0"], ["0", "01"], [0, -1], ["GPU 0: a", 0],
                      ["fake GPU 3: x", 1], [True, 0], "0,1"):
            with self.subTest(gpus=value):
                self.assertEqual(request(api.preview_training_config, BACKEND,
                                         component("missing.json", gpu_ids=value)).status, "fail")
        for world in (2, 4, 8):
            for mode in ("fp32", "mixed_bf16"):
                raw = component("unmounted.json", gpu_ids=list(range(world)), anima_precision_mode=mode)
                # A registered but unused optimizer must not change admission.
                raw["parameter_policy_profiles"]["unused"] = {"type": "AdamW8bit"}
                p = self.success(api.preview_training_config, raw)
                self.assertTrue(p["runtime_ready"], p["runtime_blockers"])
                summary = p["visit_plan"]
                self.assertEqual(summary["world_size"], world)
                self.assertEqual(summary["nominal_effective_batch"], world * 2)
                self.assertIsNone(summary["budget"])
                self.assertFalse(summary["component_ddp"]["runtime_verified"])
                self.assertIsNone(summary["component_ddp"]["parameter_counts"])
                self.assertNotIn("gpu_ids", p["toml"])

    def test_unsupported_combinations_never_reach_launch_or_inspection(self):
        with patch.object(api, "run_prepared_train") as run, patch.object(api, "prepare_runtime_trainer") as stage, \
                patch.object(api, "materialize_sidecars") as stage_files, patch.object(api, "validate_prepared_config") as assets:
            for key, value in (
                ("train_qwen3_text_encoder", True), ("anima_precision_mode", "full_bf16"),
                ("anima_precision_mode", "mixed_fp16"), ("anima_checkpoint_mode", "cpu"),
                ("anima_checkpoint_mode", "unsloth"), ("blocks_to_swap", 2), ("fused_backward_pass", True),
                ("deepspeed", True), ("compile", True), ("fp8_base", True),
                ("ui_custom_params", "use_fsdp=true"), ("ui_custom_params", "world_size=1"),
                ("__ui_custom_overrides", {"num_machines": 2}),
            ):
                with self.subTest(field=key, value=value):
                    assets.reset_mock()
                    raw = component("missing.json", **{key: value})
                    self.assertEqual(request(api.create_toml_file, BACKEND, raw).status, "fail")
                    assets.assert_not_called()
            raw = component("missing.json", dataset_source="standard")
            self.assertFalse(self.success(api.preview_training_config, raw)["runtime_ready"])
            self.assertEqual(request(api.create_toml_file, BACKEND, raw).status, "fail")
            run.assert_not_called()
            stage.assert_not_called()
            stage_files.assert_not_called()

    def test_profile_and_fallback_matrix(self):
        raw = component("missing.json")
        summary = self.success(api.preview_training_config, raw)
        policy = json.loads(summary["sidecars"][0]["content"])
        cfg = {**summary["effective_config"], "parameter_policy_config": "custom.json"}

        def check():
            return anima_ddp_blockers(policy, train_type=BACKEND, effective_config=cfg, world_size=2)

        self.assertFalse(check())
        with patch.dict(cfg, anima_text_encoder_cache_mode="off"):
            self.assertFalse(check())
        with patch.dict(policy["optimizer_profiles"]["adamw"]["args"], fused=True):
            self.assertIn("adamw.args.fused", " ".join(check()))
        for key, value in (("anima_precision_mode", "full_bf16"), ("anima_checkpoint_mode", "cpu"),
                           ("fp8_scaled", True), ("ddp_static_graph", "false"),
                           ("lr_scheduler_type", "StepLR"), ("lr_scheduler", "adafactor"),
                           ("train_qwen3", True), ("qwen3_gradient_checkpointing", True)):
            with self.subTest(option=key), patch.dict(cfg, {key: value}):
                self.assertIn(key, " ".join(check()))
        for key, value in (("ACCELERATE_USE_FSDP", "true"), ("ACCELERATE_USE_TP", "true"),
                           ("ACCELERATE_USE_DEEPSPEED", "true"), ("ACCELERATE_USE_MEGATRON_LM", "true"),
                           ("ACCELERATE_DYNAMO_BACKEND", "inductor"),
                           ("ACCELERATE_GRADIENT_ACCUMULATION_STEPS", "3")):
            with self.subTest(env=key), patch.dict(os.environ, {key: value}):
                self.assertIn(key, " ".join(check()))
        route = policy["components"]["dit.self_attention"]
        route.pop("fallback_optimizer_profile")
        route.pop("fallback_learning_rate")
        self.assertIn("fallback_optimizer_profile", " ".join(check()))
        route["optimizer_profile"] = "adamw"
        self.assertFalse(check())
        policy["optimizer_profiles"]["adamw"] = {"type": "AdamW8bit", "args": {}}
        self.assertIn("AdamW8bit", " ".join(check()))
        policy["components"]["qwen3"] = route
        self.assertIn("qwen3.train", " ".join(check()))

    def test_portable_policy_and_cli_budgets(self):
        with TemporaryDirectory() as tmp, patch.object(api, "materialize_sidecars"):
            root = Path(tmp)
            for fixture in (write_plan, write_mixed_plan):
                raw = component(fixture(root / fixture.__name__), max_train_steps=1)
                exported = self.success(api.export_training_config, raw)
                bundle = json.loads(exported["bundle"])
                config = exported["effective_config"]
                path = config["parameter_policy_config"]
                self.assertEqual(Path(path).stem, sha256(bundle["sidecars"][path].encode()).hexdigest()[:24])
                gui = self.success(api.rehydrate_training_config, bundle)["gui_state"]
                self.assertNotIn("gpu_ids", gui)
                pre = self.success(api.preflight_visit_plan, dict(gui, gpu_ids=[3, 1]))
                self.assertEqual(pre["effective_config"], config)
                self.assertEqual(pre["parameter_policy_preview"], exported["parameter_policy_preview"])
                budget = pre["visit_plan"]["budget"]
                self.assertEqual(budget["nominal_effective_batch"], 4)
                self.assertEqual(budget["cycles"][1]["scheduled_visits"], 0)
                self.assertEqual(budget["cycles"][0]["sync_batches"], 2)
                self.assertEqual(budget["cycles"][1]["optimizer_steps"], 0)
                self.assertEqual(budget["cycles"][0]["placeholders"], budget["placeholders"])
                self.assertEqual(budget["cycles"][1]["total_visits"], budget["remaining_visits"])
                proc = cli_check(root, bundle, 2)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                report = json.loads(proc.stdout)
                self.assertEqual(report["admission"], "component_ddp_config_only")
                self.assertEqual(report["budget"], budget)
                self.assertFalse(report["runtime_verified"])
                empty = {**bundle, "sidecars": {}}
                self.assertEqual(request(api.rehydrate_training_config, BACKEND, empty).status, "fail")
                orphan = {**bundle, "toml": toml.dumps({k: v for k, v in config.items() if k != "parameter_policy_config"})}
                self.assertEqual(request(api.rehydrate_training_config, BACKEND, orphan).status, "fail")
                altered = bundle["sidecars"][path].replace("3e-06", "4e-06")
                self.assertNotEqual(altered, bundle["sidecars"][path])
                bundle["sidecars"][path] = altered
                self.assertEqual(request(api.rehydrate_training_config, BACKEND, bundle).status, "fail")
                proc = cli_check(root, bundle, 2)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("hash", proc.stderr)

    def test_cli_check_never_claims_runtime_admission(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = component(write_mixed_plan(root))
            preview = self.success(api.preview_training_config, raw)
            bundle = json.loads(preview["bundle"])
            for key, value in (("world_size", 1), ("lr_scheduler_type", "StepLR"),
                               ("train_qwen3_text_encoder", True), ("fp8_scaled", True)):
                with self.subTest(field=key):
                    cfg = dict(preview["effective_config"], **{key: value})
                    proc = cli_check(root, {**bundle, "toml": toml.dumps(cfg)}, 2)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(key, proc.stderr)
            cfg = dict(preview["effective_config"])
            del cfg["parameter_policy_config"]
            proc = cli_check(root, {"toml": toml.dumps(cfg), "sidecars": {}}, 2)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(proc.stdout)
            self.assertEqual(result["admission"], "data_only")
            self.assertFalse(result["runtime_verified"])
            self.assertFalse(result["training_run"])

    def test_constant_huber_bad_threshold_stops_preflight(self):
        with TemporaryDirectory() as tmp, patch.object(api, "run_prepared_train") as launch:
            root = Path(tmp)
            plan = write_mixed_plan(root)
            for loss, field, value in (("huber", "huber_c", 0.0), ("smooth_l1", "huber_scale", -1.0)):
                opts = {"loss_type": loss, "huber_schedule": "constant", field: value}
                raw = component(plan, qwen3=tmp, vae=tmp, ui_custom_params=toml.dumps(opts))
                preview = self.success(api.preview_training_config, raw)
                self.assertFalse(preview["runtime_ready"])
                self.assertIn(field, " ".join(preview["runtime_blockers"]))
                pre = request(api.preflight_visit_plan, BACKEND, raw)
                self.assertEqual(pre.status, "fail")
                self.assertIn(field, pre.message)
                cli = cli_check(root, json.loads(preview["bundle"]), 2)
                self.assertNotEqual(cli.returncode, 0)
                self.assertIn(field, cli.stderr)
            launch.assert_not_called()

    def test_loss_options_survive_import_and_gate_all_ddp_launch_paths(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(api.train_utils, "validate_model", return_value=(True, "")) as model,
            patch.object(api, "materialize_sidecars"),
            patch.object(api, "prepare_runtime_trainer") as stage,
            patch.object(api, "materialize_anima_launch_side_effects"),
            patch.object(api, "_write_text_atomic") as write,
            patch.object(api, "run_prepared_train", return_value=APIResponseSuccess(message="mock", data={})) as launch,
        ):
            root = Path(tmp)
            plan = write_mixed_plan(root)
            for loss, schedule, allowed in LOSS_CASES:
                with self.subTest(loss=loss, schedule=schedule):
                    options = {"loss_type": loss}
                    if schedule:
                        options["huber_schedule"] = schedule
                    raw = component(plan, qwen3=tmp, vae=tmp, ui_custom_params=toml.dumps(options))
                    preview = self.success(api.preview_training_config, raw)
                    bundle = json.loads(preview["bundle"])
                    cfg = toml.loads(bundle["toml"])
                    self.assertEqual((cfg["loss_type"], cfg.get("huber_schedule")), (loss, schedule))
                    gui = self.success(api.rehydrate_training_config, bundle)["gui_state"]
                    restored = dict(gui, gpu_ids=[3, 1])
                    self.assertEqual(self.success(api.preview_training_config, restored)["effective_config"], cfg)
                    pre = request(api.preflight_visit_plan, BACKEND, restored)
                    cli = cli_check(root, bundle, 2)
                    for mock in (model, stage, write, launch):
                        mock.reset_mock()
                    start = request(api.create_toml_file, BACKEND, restored)
                    self.assertEqual(preview["runtime_ready"], allowed)
                    if allowed:
                        self.assertEqual(pre.status, "success", pre.message)
                        self.assertEqual(cli.returncode, 0, cli.stderr)
                        self.assertEqual(json.loads(cli.stdout)["budget"], pre.data["visit_plan"]["budget"])
                        self.assertEqual(start.status, "success", start.message)
                        launch.assert_called_once()
                        self.assertEqual(toml.loads(write.call_args.args[1]), cfg)
                    else:
                        self.assertEqual(pre.status, "fail")
                        self.assertNotEqual(cli.returncode, 0)
                        self.assertEqual(start.status, "fail")
                        for message in (" ".join(preview["runtime_blockers"]), pre.message, cli.stderr, start.message):
                            self.assertIn("huber_schedule", message)
                            self.assertIn("constant", message)
                        for mock in (model, stage, write, launch):
                            mock.assert_not_called()
                        # The restriction is specific to Component DDP.
                        single = self.success(api.preview_training_config, dict(gui, gpu_ids=[3]))
                        self.assertTrue(single["runtime_ready"])
                        standard = form_values(BACKEND, visit_plan_config=plan, gpu_ids=[3, 1], **MIXED_BUCKET, **options)
                        self.success(api.preflight_visit_plan, standard)

    def test_start_uses_selected_order_once_and_rejects_bad_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = component(write_mixed_plan(root), qwen3=tmp, vae=tmp)
            expected = self.success(api.preview_training_config, raw)["effective_config"]
            with patch.object(api.train_utils, "validate_model", return_value=(True, "")), \
                    patch.object(api, "prepare_runtime_trainer") as stage, \
                    patch.object(api, "materialize_anima_launch_side_effects"), \
                    patch.object(api, "materialize_sidecars"), patch.object(api, "_write_text_atomic") as write, \
                    patch.object(training_launcher, "validate_cuda_training_runtime", return_value=(["3", "1"], ["a", "b"])) as gpu, \
                    patch.object(training_launcher.tm, "create_task") as task, patch.object(training_launcher, "asyncio"), \
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,4,5,7"):
                invalid = request(api.create_toml_file, BACKEND, dict(raw, bucket_no_upscale=False))
                self.assertEqual(invalid.status, "fail")
                self.assertIn("bucket_no_upscale", invalid.message)
                stage.assert_not_called()
                task.assert_not_called()
                self.success(api.create_toml_file, raw)
                gpu.assert_called_once_with(["3", "1"])
                task.assert_called_once()
                args, env = task.call_args.args
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "7,4")
                self.assertEqual(env["DTS_ANIMA_DDP_WORLD_SIZE"], "2")
                self.assertIn("--multi_gpu", args)
                self.assertEqual(args[args.index("--num_processes") + 1], "2")
                self.assertEqual(args[-1], write.call_args.args[0])
                self.assertEqual(toml.loads(write.call_args.args[1]), expected)
