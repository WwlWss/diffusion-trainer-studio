"""CPU checks for QG-6 physical state inspection, independent of local training assets."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from tools import sd35_stability_state as audit


class StateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "sd35-r2-step00000002-state"
        self.folder.mkdir()

    def test_reference_routes(self):
        r1, adam = audit._reference("R1", 2)
        r2, split = audit._reference("R2", 2)
        self.assertEqual(len(audit.MODULES), 263)
        self.assertEqual(len(adam["baseline"]), 526)
        self.assertEqual(sum(math.prod(audit.ADAPTER_SHAPES[k]) for k in adam["baseline"]), 7403520)
        self.assertEqual(sorted(split["adamw_fallback"] + split["muon_primary"]), adam["baseline"])
        self.assertEqual(len(split["adamw_fallback"]), 96)
        self.assertTrue(all("adaLN_modulation" in k for k in split["adamw_fallback"]))
        # Known fingerprints also guard against accidentally using the wrong sorted parameter order.
        self.assertEqual(r1["runtime_topology_fingerprint"], "493c76666196793bc748135d314da6cbeb2947158340833989a4e1ba2058a1cf")
        self.assertEqual(r2["runtime_topology_fingerprint"], "dd1c42676d5f6a537c0aa3c6b7e8f515b1d5eca33bb8c1a521f3346e00821061")

    def test_invalid_geometry_and_parent_fail_before_loading(self):
        args = dict(profile="R2", step=2, epoch=2, batches=2, seed=7, policy_hash="0"*64, parent_id=None)
        for bad in (dict(batches=3), dict(epoch=True), dict(seed=True), dict(seed=2**32), dict(step=2.0),
                    dict(step=1), dict(profile="R0"), dict(parent_id="bad")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.inspect_state(self.folder, **{**args, **bad})

    def test_duplicate_sidecar_keys(self):
        path = self.folder / "train_state.json"
        path.write_text('{"current_step":1,"current_step":2}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit._read(path)

    def test_export_bits_dtype_and_finiteness(self):
        path = self.folder.parent / "sd35-r2-step00000002.safetensors"
        with patch.object(audit, "ADAPTER_SHAPES", {"w": (1,)}):
            for value, dtype in ((-0.0, torch.bfloat16), (float("nan"), torch.bfloat16), (0, torch.float32)):
                save_file({"w": torch.tensor([value], dtype=dtype)}, str(self.folder / "model.safetensors"))
                save_file({"w": torch.zeros(1, dtype=torch.bfloat16)}, str(path))
                with self.subTest(value=value, dtype=dtype), self.assertRaisesRegex(ValueError, "w"):
                    audit._model(self.folder, {}, {}, 2, 2, "sd35-r2", False)

    def test_physical_optimizer_and_scheduler(self):
        manifest, routes = audit._reference("R2", 2)
        routes = {k: v[:1] for k, v in routes.items()}
        header = dict(version=1, topology_fingerprint=manifest["runtime_topology_fingerprint"])
        opt = dict(**header, kind="dts_parameter_policy_composite_optimizer", children={})
        sched = dict(**header, kind="dts_parameter_policy_composite_scheduler", children={}, last_epoch=2, step_count=3)
        for item in manifest["optimizers"]:
            name = item["profile_name"]
            child = {k: v for k, v in item.items() if k != "profile_name"}
            group = dict(params=[0], lr=1e-4, initial_lr=1e-4)
            t = torch.zeros(audit.ADAPTER_SHAPES[routes[name][0]], dtype=torch.bfloat16)
            if name == "adamw_fallback":
                group.update(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False, maximize=False,
                             foreach=None, capturable=False, differentiable=False, fused=None, decoupled_weight_decay=True)
                adam = row = dict(step=torch.tensor(2.), exp_avg=t, exp_avg_sq=t.clone())
            else:
                group.update(use_muon=True, step=2, momentum=0.95, nesterov=True, weight_decay=0.0, ns_steps=5,
                             ns_coeffs=[(3.4445, -4.775, 2.0315)], use_adjusted_lr=False, weight_decouple=True)
                muon = group
                row = dict(momentum_buffer=t)
            opt["children"][name] = dict(**child, state_dict=dict(state={0: row}, param_groups=[group]))
            clock = dict(base_lrs=[1e-4], last_epoch=2, _step_count=3, _get_lr_called_within_step=False,
                         _last_lr=[1e-4], lr_lambdas=[None])
            sched["children"][name] = dict(**child, mode="external", scheduler_type="torch.optim.lr_scheduler.LambdaLR",
                                           state_dict=clock)

        def check():
            torch.save(opt, self.folder / "optimizer.bin")
            torch.save(sched, self.folder / "scheduler.bin")
            audit._physical_state(self.folder, manifest, routes, 2)

        check()
        for obj, bad in ((adam, dict(step=torch.tensor(1.))), (adam, dict(exp_avg=adam["exp_avg"].float())),
                         (adam, dict(exp_avg_sq=adam["exp_avg_sq"] - 1)),
                         (adam, dict(exp_avg=adam["exp_avg"] + float("nan"))), (muon, dict(step=1)),
                         (muon, dict(momentum=0.9)), (clock, dict(_step_count=2)), (sched, dict(last_epoch=True))):
            with self.subTest(field=next(iter(bad))), patch.dict(obj, bad), self.assertRaises(ValueError):
                check()


if __name__ == "__main__":
    unittest.main()
