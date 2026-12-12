"""SD3.5 opt-in mode must agree at admission, resume and physical checkpoint load."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from mikazuki import sd3_full_bf16_scope as scope
from mikazuki.parameter_policy_execution import (
    build_parameter_policy_execution_contract, parameter_policy_execution_blockers,
)
from mikazuki.sd3_full_bf16_order import (
    ORDER_FILE, bind_order, read_order, register_order_hooks, resolve_order_seed,
)
from tests import qg5_sd35, test_parameter_policy_qg3_sd35 as qg3
from tests.test_sd3_forward_contract import _load_contract, _model
from tests.test_sd3_full_bf16_scope import config, make_policy, r2_policy
from tests.test_sd3_resume_cursor import Accelerator


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _save(self, enabled):
        group = qg5_sd35.TestSD35Order.group(["a", "b", "c", "d"])
        order = bind_order(group, seed=7, accumulation=2, resume=None, reproducible=enabled)
        accelerator = Accelerator()
        accelerator.gradient_accumulation_steps = 2
        register_order_hooks(accelerator, group, order)
        accelerator.save_hooks[0]([], [], self.root)
        return accelerator, order

    def test_default_keeps_qg6_signature_and_math_is_distinct(self):
        def contract(**updates):
            return build_parameter_policy_execution_contract(
                train_type="sd3-lora",
                effective_config=dict(full_bf16=True, mixed_precision="bf16", **updates),
            )

        previous = contract()
        self.assertEqual(previous.execution_signature(),
                         "713b9ecbee4e1a6c195119b67ad881053d564ed8bf4cb7492243943b7115fafe")
        self.assertEqual(contract(sd3_reproducible=False), previous)
        math = contract(sd3_reproducible=True)
        self.assertEqual(math.execution_identity()["features"]["sd3_reproducible"], {"mmdit_sdpa": "math"})
        self.assertNotEqual(math.execution_signature(), previous.execution_signature())

    def test_other_direct_readers_cannot_silently_discard_toml_opt_in(self):
        from tests.qg2mr_sr1_contract import _parser, _reader

        path = self.root / "training.toml"
        with patch.object(sys, "argv", ["train.py", "--config_file", str(path)]):
            for family in ("dev", "stable"):
                reader = _reader(f"scripts/{family}/library/train_util.py")
                parser = _parser()
                for prefix, value in (("", "true"), ("", '"false"'), ("", "0"), ("[training]\n", "true")):
                    path.write_text(f"{prefix}sd3_reproducible = {value}\n", encoding="utf8")
                    with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                        reader(parser.parse_args(), parser)
                path.write_text("sd3_reproducible = false\n", encoding="utf8")
                self.assertIs(reader(parser.parse_args(), parser).sd3_reproducible, False)

    def test_strict_opt_in_unsupported_modes_fail_before_contract(self):
        base = config(self.root / "model.safetensors")
        for backend, change in (
            ("sd-lora", {}), ("sdxl-lora", {}), ("sd3-lora", {"full_bf16": False}),
            ("sd3-lora", {"xformers": True}), ("sd3-lora", {"mem_eff_attn": True}),
            *(("sd3-lora", {"sd3_reproducible": v}) for v in (0, 1, None, "true", "false", [], {})),
        ):
            job = {**base, "sd3_reproducible": True, **change}
            with self.subTest(backend=backend, change=change):
                with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                    build_parameter_policy_execution_contract(train_type=backend, effective_config=job)
                self.assertIn("sd3_reproducible", " ".join(parameter_policy_execution_blockers(
                    make_policy(), train_type=backend, effective_config=job, require_assets=False,
                )))

    def test_resume_rejects_both_directions_before_model_reads(self):
        prepare = qg3._real_prepare_request()
        entry = qg3.SD35ExperimentalAdmissionTests()
        entry.setUp()
        self.addCleanup(entry.doCleanups)
        with patch.object(scope, "_read_safetensors_shape_index", side_effect=AssertionError("asset read")):
            for enabled in (False, True):
                self._save(enabled)
                for acc, policy in enumerate((make_policy(), r2_policy()), 1):
                    progress = dict(schema="dts.sd3.resume-progress", version=1, current_epoch=1,
                                    completed_optimizer_steps=1, dataloader_batches=acc,
                                    gradient_accumulation_steps=acc, num_processes=1)
                    (self.root / "dts_sd3_resume_progress.json").write_text(json.dumps(progress), encoding="utf8")
                    (self.root / "train_state.json").write_text(
                        json.dumps(dict(current_step=1, current_epoch=1)), encoding="utf8")
                    change = dict(resume=str(self.root), sd3_reproducible=not enabled)
                    with self.subTest(enabled=enabled, case=acc):
                        with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                            entry._direct(policy, acc, True, **change)
                        for purpose in ("preview", "export", "start"):
                            with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                                prepare({**entry._ui(policy, acc), **change}, "sd3-lora", launch=purpose == "start",
                                        admission_purpose=purpose, admission_intent=entry.intent)

    def test_same_mode_loads_opposite_and_tampered_modes_fail(self):
        for enabled in (False, True):
            accelerator, order = self._save(enabled)
            self.assertEqual(order["schema"], "dts.sd3.bucket-order.v2" if enabled else "dts.sd3.bucket-order.v1")
            self.assertEqual("sd3_reproducible" in order, enabled)
            self.assertEqual(resolve_order_seed(None, self.root, reproducible=enabled), 7)
            self.assertEqual(read_order(self.root, reproducible=enabled), order)
            accelerator.load_hooks[0]([], self.root)
            self.assertEqual(bind_order(qg5_sd35.TestSD35Order.group(["a", "b", "c", "d"]),
                                        seed=7, accumulation=2, resume=self.root, reproducible=enabled), order)
            with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                resolve_order_seed(None, self.root, reproducible=not enabled)
            for bad in (None, 1, 0, "true", False, not enabled):
                (self.root / ORDER_FILE).write_text(json.dumps(dict(order, sd3_reproducible=bad)), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                    accelerator.load_hooks[0]([], self.root)
            self._save(not enabled)
            with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                accelerator.load_hooks[0]([], self.root)

    def test_forward_identity_from_live_blocks_prevents_standard_resume(self):
        hooks = _load_contract()
        model = _model()
        default = hooks.forward_semantics_for_mmdit(model)
        self.assertEqual(default["version"], 1)
        self.assertNotIn("mmdit_sdpa", default)
        model.joint_blocks[0].sd3_reproducible = True
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            hooks.forward_semantics_for_mmdit(model)
        for block in model.joint_blocks:
            block.sd3_reproducible = True
        math = hooks.forward_semantics_for_mmdit(model)
        self.assertEqual(math, dict(default, version=2, mmdit_sdpa="math"))
        for saved, other in ((default, math), (math, default)):
            (self.root / hooks.SD3_FORWARD_SEMANTICS_FILE).write_text(json.dumps(saved), encoding="utf8")
            hooks.validate_sd3_forward_checkpoint(self.root, saved)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                hooks.validate_sd3_forward_checkpoint(self.root, other)


if __name__ == "__main__":
    unittest.main()
