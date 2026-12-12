"""Scope, one-shot consent and asset boundaries for the ordinary SD3 Trainer."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mikazuki import sd3_full_bf16_scope as scope
from mikazuki.direct_trainer_admission_intent import DirectTrainerAdmissionIntent
from mikazuki.parameter_policy import serialize_parameter_policy
from mikazuki.parameter_policy_admission import prepare_direct_trainer_admission
from mikazuki.parameter_policy_execution import FULL_BF16_BACKEND_QUALIFICATIONS
from mikazuki.training_config import RequestAdmissionIntent
from tests.test_parameter_policy_request_contract import _real_prepare_request
from tests.test_sd3_full_bf16_scope import config, make_policy, r2_policy, shape_fixture


class SD35ExperimentalAdmissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "sd35-medium.safetensors"
        self.model.touch()
        self.intent = RequestAdmissionIntent(True, "webui_start")

    def _ui(self, policy, accumulation):
        return dict(
            config(self.model, accumulation=accumulation),
            optimization_mode="component", sd3_lora_target="mmdit",
            parameter_policy_profiles=policy["optimizer_profiles"],
            parameter_policy_components=policy["components"],
            train_data_dir=str(self.root), max_train_steps=2,
        )

    def _direct(self, policy, accumulation, ack, **changes):
        sidecar = self.root / "policy.json"
        sidecar.write_text(serialize_parameter_policy(policy)[1], encoding="utf-8")
        args = config(self.model, accumulation=accumulation)
        args.update(parameter_policy_config=str(sidecar), resolution=(512, 512))
        args.update(changes)
        return prepare_direct_trainer_admission(
            sidecar, train_type="sd3-lora", effective_config=args,
            admission_intent=DirectTrainerAdmissionIntent(ack),
        )

    def test_preview_and_export_require_fresh_ack_without_asset_reads(self):
        prepare = _real_prepare_request()
        with patch.object(scope, "_read_safetensors_shape_index", side_effect=AssertionError):
            for purpose in ("preview", "export"):
                for i, policy in enumerate((make_policy(), r2_policy()), 1):
                    with self.subTest(purpose=purpose, case=i):
                        job = prepare(self._ui(policy, i), "sd3-lora", admission_purpose=purpose)
                        self.assertEqual(job.admission.status, "ack_required")
                        self.assertTrue(job.admission.requires_experimental_ack)
                        self.assertEqual(job.runtime_blockers, list(job.admission.runtime_blockers))
                        self.assertFalse(job.admission_intent.experimental_full_bf16_ack)
                        self.assertEqual(job.admission.readiness.evidence_tier, "unverified")

    def test_only_confirmed_start_reaches_candidate_with_assets(self):
        prepare = _real_prepare_request()
        for i, policy in enumerate((make_policy(), r2_policy()), 1):
            with self.subTest(case=i), patch.object(
                scope, "_read_safetensors_shape_index", return_value=shape_fixture()
            ) as read:
                job = prepare(self._ui(policy, i), "sd3-lora", launch=True,
                              admission_intent=self.intent)
                read.assert_called_with(self.model)
                self.assertEqual(job.admission.status, "experimental_host_candidate")
                self.assertEqual(job.runtime_blockers, [])
                self.assertIs(job.admission_intent, self.intent)
                self.assertNotIn("experimental_full_bf16_ack", repr((job.config, job.sidecars)))
                with self.assertRaisesRegex(ValueError, "per-job"):
                    prepare(self._ui(policy, i), "sd3-lora", launch=True)
        self.assertEqual(FULL_BF16_BACKEND_QUALIFICATIONS["sd3-lora"].status, "pending")

    def test_production_tuple_uses_same_scope_for_direct_r1_r2(self):
        for i, policy in enumerate((make_policy(), r2_policy()), 1):
            with self.subTest(case=i), patch.object(
                scope, "_read_safetensors_shape_index", return_value=shape_fixture()
            ) as read:
                self.assertEqual(self._direct(policy, i, False).admission.status, "ack_required")
                self.assertEqual(self._direct(policy, i, True).admission.status,
                                 "experimental_host_candidate")
                read.assert_called_with(self.model)
                self.assertEqual(self._direct(policy, i, True, resolution=[512, 512]).admission.status,
                                 "blocked")

    def test_missing_model_fails_before_materialization_and_direct_allocation(self):
        self.model.unlink()
        writes = []
        prepare = _real_prepare_request(materialize_sidecars=writes.append)
        with self.assertRaisesRegex(ValueError, "existing absolute local"):
            prepare(self._ui(make_policy(), 1), "sd3-lora", launch=True, materialize=True,
                    toml_path=str(self.root / "never.toml"), admission_intent=self.intent)
        self.assertEqual(writes, [])
        with self.assertRaisesRegex(ValueError, "existing absolute local"):
            self._direct(make_policy(), 1, True)

    def test_ack_does_not_override_unsafe_flags_or_invalid_optimizer_layout(self):
        bad = r2_policy()
        bad["components"]["mmdit.mlp.adapter"].pop("fallback_optimizer_profile")
        bad["components"]["mmdit.mlp.adapter"].pop("fallback_learning_rate")
        with patch.object(scope, "_read_safetensors_shape_index", side_effect=AssertionError):
            for changed in (dict(fp8_base=True), dict(full_fp16=True), dict(enable_bucket=True),
                            dict(mixed_precision="fp16"), dict(num_processes=2),
                            dict(gradient_checkpointing=True), dict(network_dim=8)):
                with self.subTest(changed=changed):
                    self.assertEqual(self._direct(make_policy(), 1, True, **changed).admission.status,
                                     "blocked")
            self.assertEqual(self._direct(bad, 2, True).admission.status, "blocked")
