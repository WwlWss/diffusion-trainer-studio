"""Small CPU checkpoints for python -B -m unittest tests.qg6_metrics."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from tools import sd35_stability_metrics as metrics


class StabilityMetricsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.modules = {"m1": "attention", "m2": "mlp", "m3": "modulation_norm"}
        shapes = {key: tuple(t.shape) for key, t in self.weights(1).items()}
        for name, value in (("MODULES", self.modules), ("ADAPTER_SHAPES", shapes)):
            override = patch.object(metrics, name, value)
            override.start()
            self.addCleanup(override.stop)
        self.parent = self.write("parent", 1)
        self.a = self.write("A", 3)
        self.c = self.write("C", 4)
        self.runs = {"C": (self.parent, self.c), "A": (self.parent, self.a)}

    def weights(self, x):
        result = {}
        for name in self.modules:
            # The dense product is [[x*x, x+1], [0, 1]].
            result[name + ".lora_up.weight"] = torch.tensor([[x, 1, 0, 0], [0, 1, 0, 0]], dtype=torch.bfloat16)
            result[name + ".lora_down.weight"] = torch.tensor([[x, 1], [0, 1], [0, 0], [0, 0]], dtype=torch.bfloat16)
            result[name + ".alpha"] = torch.tensor(4, dtype=torch.bfloat16)
        return result

    def write(self, name, x):
        path = self.root / name
        path.mkdir()
        save_file(self.weights(x), str(path / "model.safetensors"))
        torch.save({"state": {0: [torch.tensor(x, dtype=torch.bfloat16)]}}, path / "optimizer.bin")
        torch.save({"last_epoch": 1 if x < 3 else 2}, path / "scheduler.bin")
        return path

    def test_common_reference_for_all_six_pairs_and_both_parents(self):
        self.runs.update(D=(self.parent, self.write("D", 4)), B=(self.write("parent_B", 2), self.write("B", 6)))
        report = metrics.compare_runs(self.runs)
        json.dumps(report, allow_nan=False)
        self.assertEqual(list(report["pairs"]), ["AB", "AC", "AD", "BC", "BD", "CD"])
        self.assertEqual(report["updates"]["B"]["weight_ratio"], 2)
        self.assertEqual(report["parent_AB"]["weight_ratio"], 0.5)
        self.assertAlmostEqual(report["parent_AB"]["effective_ratio"], math.sqrt(10 / 68))
        ac = report["pairs"]["AC"]
        self.assertAlmostEqual(ac["weight_l2"], math.sqrt(6))
        self.assertAlmostEqual(ac["effective_frobenius"], math.sqrt(150))
        self.assertEqual(ac["weight_ratio"], 0.5)
        self.assertAlmostEqual(ac["effective_ratio"], math.sqrt(50 / 68))
        self.assertEqual(ac["effective_modules_changed"], 3)
        self.assertFalse(ac["optimizer_equal"])
        self.assertTrue(ac["scheduler_equal"])
        cd = report["pairs"]["CD"]
        self.assertEqual(cd["effective_ratio"], 0)
        for key in ("weights_equal", "optimizer_equal", "scheduler_equal"):
            self.assertTrue(cd[key])

    def test_exact_comparison_preserves_dtype_scalar_types_and_signed_zero(self):
        weights = self.weights(3)
        weights["m1.lora_up.weight"][0, 2] = -0.0
        save_file(weights, str(self.c / "model.safetensors"))
        torch.save({"state": {0: [torch.tensor(3, dtype=torch.float32)]}}, self.c / "optimizer.bin")
        torch.save({"last_epoch": 2.0}, self.c / "scheduler.bin")
        report = metrics.compare_runs(self.runs)
        self.assertIsNone(report["parent_AB"])
        self.assertEqual(list(report["pairs"]), ["AC"])
        ac = report["pairs"]["AC"]
        self.assertEqual(ac["weight_ratio"], 0)
        self.assertEqual(ac["bitwise_different_elements"], 1)
        for key in ("weights_equal", "optimizer_equal", "scheduler_equal"):
            self.assertFalse(ac[key])

    def test_missing_component_update_or_pure_factor_rescaling_fails(self):
        for scale in (1, 2):
            weights = self.weights(4)
            for part, factor in (("up", scale), ("down", 1 / scale)):
                key = f"m2.lora_{part}.weight"
                weights[key] = self.weights(1)[key] * factor
            save_file(weights, str(self.c / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "no effective update for mlp"):
                metrics.compare_runs(self.runs)

    def test_invalid_adapter_and_decoded_state_rejected(self):
        key = "m1.lora_up.weight"
        valid = self.weights(4)[key]
        for bad in (None, valid.T.contiguous(), valid.float(), torch.full_like(valid, math.nan)):
            weights = self.weights(4)
            if bad is None:
                del weights[key]
            else:
                weights[key] = bad
            save_file(weights, str(self.c / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "adapter tensor"):
                metrics.compare_runs(self.runs)
        save_file(self.weights(4), str(self.c / "model.safetensors"))
        torch.save({"state": {0: [torch.tensor(math.inf)]}}, self.c / "optimizer.bin")
        with self.assertRaisesRegex(ValueError, "invalid state tensor"):
            metrics.compare_runs(self.runs)

    def test_reject_wrong_parent_and_incomplete_pair_set(self):
        with self.assertRaisesRegex(ValueError, "expected A's parent"):
            metrics.compare_runs(dict(self.runs, C=(self.a, self.c)))
        with self.assertRaisesRegex(ValueError, "expected runs"):
            metrics.compare_runs(dict(self.runs, D=(self.parent, self.c)))
