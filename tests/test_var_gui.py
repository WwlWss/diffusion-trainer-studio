"""Variable Anima host contracts. No model, process, GPU or config writes."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import toml

from mikazuki.anima_var_config import MANIFESTS, TRAINER, VAR_FIELDS, VAR_TYPE, normalize_var_config
from mikazuki.app import training_api as api
from mikazuki.app.models import APIResponseSuccess
from mikazuki.training_request import decode_training_request
from mikazuki.visit_plan import preflight, validate_config
from tests.test_anima_ddp_host import BACKEND, component, request, write_mixed_plan
from tests.test_visit_plan_gui_api import write_plan
from tools import anima_var_train, anima_visit_plan


def variable(manifest="未挂载 测试/plan.json", **kwargs):
    raw = component(manifest, condition_type=VAR_TYPE, q35_adapter_manifest="迁移 清单/manifest.json",
                    q35_feature_manifest="特征 目录/index.json")
    del raw["qwen3"]
    rows = raw["parameter_policy_components"]
    del rows["qwen3"]
    for name in ("query_proj", "source_proj"):
        rows[f"dit.llm_adapter.{name}"] = dict(train=True, learning_rate="1e-5", optimizer_profile="adamw")
    return {**raw, **kwargs}


def host_inspection(config, *, policy, world_size):
    """Keep the real schedule and HTTP flow, substitute the feature artifacts."""
    report = preflight(dict(config, world_size=world_size), BACKEND)
    return dict(report, schedule_fingerprint="synthetic", features_checked=True,
                step_costs=dict(per_rank=[dict(max_M=513)] * world_size, long_windows=1))


class VariableHost(unittest.TestCase):
    def success(self, handler, raw):
        result = request(handler, BACKEND, raw)
        self.assertEqual(result.status, "success", result.message)
        return result.data

    def test_real_preflight_cli_and_web_match_schedule_identity_and_costs(self):
        from tests.var_train_fixture import make_fixture, synthetic

        with TemporaryDirectory() as tmp, synthetic(), patch.object(api, "materialize_sidecars"), \
                patch.object(api, "run_prepared_train") as launch:
            for world in (1, 2):
                path = make_fixture(Path(tmp) / f"训练 {world}", mixed=world == 2)
                config = toml.load(path)
                config.update(train_qwen3_text_encoder=False, train_text_encoder=False, color_aug=False)
                path.write_text(toml.dumps(config), encoding="utf8")
                files = set(path.parent.rglob("*"))
                cli = anima_var_train.run(["--config_file", str(path), "--preflight", "--world-size", str(world)])
                gui = self.success(api.rehydrate_training_config, config)["gui_state"]
                web = self.success(api.preflight_visit_plan, dict(gui, gpu_ids=[3, 1][:world]))
                for key, value in cli.items():
                    self.assertEqual(web["visit_plan"][key], value, key)
                self.assertTrue(cli["features_checked"])
                self.assertFalse(cli["weights_loaded"])
                self.assertEqual(cli["identity"]["world_size"], world)
                self.assertGreater(cli["step_costs"]["long_windows"], 0)
                self.assertEqual(files, set(path.parent.rglob("*")))
            launch.assert_not_called()

    def test_effective_toml_bundle_cli_round_trip_and_detached_gpu_selection(self):
        with TemporaryDirectory() as tmp, patch.object(api, "materialize_sidecars"), \
                patch.object(api, "run_prepared_train") as launch, patch.object(anima_var_train, "preflight") as check:
            for cap in (None, 512, 513, 2048):
                raw = variable(**({} if cap is None else {"q35_max_tokens": cap}))
                preview = self.success(api.preview_training_config, raw)
                exported = self.success(api.export_training_config, raw)
                self.assertEqual(preview["trainer"], TRAINER)
                self.assertEqual(preview["bundle"], exported["bundle"])
                self.assertTrue(preview["runtime_ready"], preview["runtime_blockers"])
                cfg = preview["effective_config"]
                self.assertEqual((cfg["q35_max_tokens"], cfg["q35_overflow"]), (cap or 2048, "error"))
                self.assertEqual(preview["visit_plan"]["token_lengths"], {"Qwen3.5": cap or 2048})
                self.assertFalse({"gpu_ids", "world_size", "qwen3", "t5_tokenizer_path"} & cfg.keys())
                path = Path(tmp) / "图文 训练.toml"
                path.write_text(exported["toml"], encoding="utf-8")
                parsed = anima_var_train.parse_config(path, {"q35_max_tokens": cap or 2048})
                self.assertEqual(normalize_var_config(parsed), cfg)
                with self.assertRaises(ValueError):
                    anima_var_train.parse_config(path, {"q35_max_tokens": 601})
                gui = self.success(api.rehydrate_training_config, json.loads(exported["bundle"]))["gui_state"]
                restored = self.success(api.preview_training_config, gui)
                self.assertEqual(restored["sidecars"], exported["sidecars"])
                self.assertEqual(restored["effective_config"], cfg)
            launch.assert_not_called()
            check.assert_not_called()

    def test_wrong_types_extremes_and_incompatible_fields_fail_before_normalization(self):
        bad = {
            "q35_max_tokens": [True, None, "513", 512.0, 511, 2049],
            "q35_overflow": [False, "truncate", "skip"], "q35_adapter_manifest": [False, "", " "],
            "q35_feature_manifest": ["", 3], "q35_legacy": [True], "t5_tokenizer_path": ["t5"],
            "qwen3": ["qwen"], "anima_text_encoder_cache_mode": ["disk"], "cache_text_encoder_outputs": [True],
            "condition_type": ["legacy", "q35_native_v1", "unknown"], "max_token_length": [512],
            "attn_mode": ["xformers", "flash"], "anima_model_variant": ["1b"], "full_bf16": [True],
            "train_vae": [True], "train_qwen3": [True], "visit_plan_config": [""], "dataset_source": ["standard"],
            "optimization_mode": ["standard"], "multi_caption_config": ["old"], "ddp_static_graph": [True, 0],
            "max_data_loader_n_workers": [-1, True, 1.2], "seed": [True, -1, 2**32],
            "max_grad_norm": [True, -1, float("inf")], "timestep_sampling": ["unsupported"],
            "timestep_sampling_offset": [1, "0"], "weighting_scheme": ["unsupported"],
            "lr_scheduler": ["custom"], "lr_scheduler_args": [False, ["missing_value"]],
            "save_every_n_epochs": [2], "device": ["cuda:0"], "ddp_unknown_flag": [True],
            "loss_type": ["huber", "smooth_l1", "mse"], "log_with": ["wandb"], "save_precision": ["fp16"],
            "ui_custom_params": ['condition_type = "legacy"', 'q35_max_tokens = 512', "train_vae = true"],
        }
        raw = variable()
        with patch.object(api, "materialize_sidecars") as files, patch.object(api, "run_prepared_train") as launch:
            for field, values in bad.items():
                for value in values:
                    with self.subTest(field=field, value=value):
                        data = dict(raw, **{field: value})
                        self.assertEqual(request(api.preview_training_config, BACKEND, data).status, "fail")
            for page in ("anima-lora", "sdxl-full"):
                self.assertEqual(request(api.preview_training_config, page, raw).status, "fail")
            files.assert_not_called()
            launch.assert_not_called()

    def test_attached_policy_must_match_mode_and_duplicates_fail_closed(self):
        old = self.success(api.preview_training_config, component("old.json"))
        self.assertFalse(VAR_FIELDS.intersection(old["effective_config"]))
        self.assertNotEqual(old["trainer"], TRAINER)
        with patch.object(api, "materialize_sidecars") as files:
            bundle = json.loads(old["bundle"])
            misplaced = dict(bundle, q35_max_tokens=512)
            self.assertEqual(request(api.rehydrate_training_config, BACKEND, misplaced).status, "fail")
            cfg = dict(old["effective_config"])
            cfg.pop("qwen3")
            cfg.update({k: v for k, v in variable().items() if k in VAR_FIELDS})
            rejected = request(api.rehydrate_training_config, BACKEND, dict(bundle, toml=toml.dumps(cfg)))
            self.assertEqual(rejected.status, "fail")
            self.assertIn("query_proj", rejected.message)
            for kind, text, message in (
                ("toml", toml.dumps(cfg) + "\nq35_max_tokens=512.0", "整数"),
                ("json", '{"condition_type":"legacy","condition_type":"legacy"}', "重复"),
            ):
                source = dict(format="dts-training-text-v1", kind=kind, text=text)
                rejected = request(api.rehydrate_training_config, BACKEND, source)
                self.assertEqual(rejected.status, "fail")
                self.assertIn(message, rejected.message)
            files.assert_not_called()
        for envelope in (b'{"config":{"q35_max_tokens":513,"q35_max_tokens":1024}}',
                         b'{"config":{},"q35_max_tokens":512}'):
            with self.assertRaises(ValueError):
                decode_training_request(envelope)
            with self.assertRaises(ValueError):
                api._decode_training_admission_request(envelope, purpose="preview")

    def test_old_trainer_sdxl_and_foreign_policies_cannot_reinterpret_native_jobs(self):
        preview = self.success(api.preview_training_config, variable())
        cfg = preview["effective_config"]
        with self.assertRaises(ValueError):
            validate_config(cfg, "sdxl-finetune")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "variable.toml"
            path.write_text(preview["toml"], encoding="utf-8")
            with self.assertRaises(ValueError):
                anima_visit_plan.runtime_features(["--config_file", str(path)])
        bundle = json.loads(preview["bundle"])
        legacy = {k: v for k, v in cfg.items() if k not in VAR_FIELDS}
        with patch.object(api, "materialize_sidecars") as files:
            response = request(api.rehydrate_training_config, BACKEND, dict(bundle, toml=toml.dumps(legacy)))
            self.assertEqual(response.status, "fail")
            self.assertIn("query_proj", response.message)
            files.assert_not_called()

    def test_bootstrap_uses_projection_rows_and_preserves_explicit_training_options(self):
        raw = variable(optimization_mode="standard", gpu_ids=[])
        del raw["parameter_policy_profiles"], raw["parameter_policy_components"]
        state = self.success(api.bootstrap_parameter_policy, raw)["gui_state"]
        rows = state["parameter_policy_components"]
        self.assertNotIn("qwen3", rows)
        for part in ("query_proj", "source_proj"):
            self.assertFalse(rows[f"dit.llm_adapter.{part}"]["train"])
        custom = 'huber_schedule = "constant"\nmax_data_loader_n_workers = 0'
        raw.update(state, loss_type="huber", ui_custom_params=custom, weighting_scheme="logit_normal", timestep_sampling="sigma",
                   logit_mean="-0.2", logit_std="1.0")
        cfg = self.success(api.preview_training_config, raw)["effective_config"]
        self.assertEqual((cfg["loss_type"], cfg["huber_schedule"]), ("huber", "constant"))
        self.assertEqual((cfg["logit_mean"], cfg["logit_std"], cfg["max_data_loader_n_workers"]), (-0.2, 1., 0))

    def test_preflight_and_launch_use_current_sidecar_and_world_size(self):
        with TemporaryDirectory() as temp, patch.object(api.train_utils, "validate_model", return_value=(True, "")), \
                patch.object(api, "prepare_runtime_trainer") as legacy, patch.object(api, "materialize_sidecars"), \
                patch.object(api, "materialize_anima_launch_side_effects"), patch.object(api, "_write_text_atomic") as write, \
                patch.object(api, "run_prepared_train", return_value=APIResponseSuccess()) as launch, \
                patch.object(anima_var_train, "preflight", side_effect=host_inspection) as check:
            root = Path(temp)
            for world, writer in ((1, write_plan), (2, write_mixed_plan)):
                raw = variable(writer(root / f"测试 {world}"), gpu_ids=[3, 1][:world], output_dir=temp)
                for key in (*MANIFESTS, "vae"):
                    path = root / f"{key}.fake"
                    path.touch()
                    raw[key] = path.as_posix()
                data = self.success(api.preflight_visit_plan, raw)
                cfg = data["effective_config"]
                policy = json.loads(data["sidecars"][0]["content"])
                check.assert_called_once_with(cfg, policy=policy, world_size=world)
                self.assertEqual(data["visit_plan"]["world_size"], world)
                self.assertIn("调度指纹 synthetic", data["visit_plan"]["summary"])
                launch.assert_not_called()
                write.assert_not_called()
                check.reset_mock()
                self.success(api.create_toml_file, raw)
                check.assert_called_once_with(cfg, policy=policy, world_size=world)
                self.assertEqual(toml.loads(write.call_args.args[1]), cfg)
                self.assertEqual(launch.call_args.args[1], TRAINER)
                self.assertEqual(launch.call_args.kwargs.get("anima_ddp_world_size", 1), world)
                check.reset_mock()
                write.reset_mock()
                launch.reset_mock()
            legacy.assert_not_called()
            check.side_effect = ValueError("incompatible features")
            self.assertEqual(request(api.create_toml_file, BACKEND, raw).status, "fail")
            write.assert_not_called()
            launch.assert_not_called()
