"""CPU regression checks for two synthetic GPU matrix optimizer paths."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from mikazuki import parameter_policy_torch as runtime
from tools import run_parameter_policy_gpu_matrix as matrix


class BaselineOptimizerTests(unittest.TestCase):
    def test_sgd8bit_requires_constructor_lr_and_preserves_group_rates(self):
        # The pinned bitsandbytes API requires lr even with explicit group rates.
        class SGD8bit(torch.optim.SGD):
            def __init__(self, params, lr, **kwargs):
                super().__init__(params, lr=lr, **kwargs)

        first, second = (torch.nn.Parameter(torch.ones(4, 4)) for _ in range(2))
        a = matrix._optimizer_spec("sgd", "SGDNesterov8bit", first, lr=0.002)
        b = matrix._optimizer_spec("sgd", "SGDNesterov8bit", second, lr=0.009)
        spec = replace(a, groups=a.groups + b.groups)
        dependency = SimpleNamespace(optim=SimpleNamespace(SGD8bit=SGD8bit))
        with patch.object(runtime, "_import_dependency", return_value=dependency):
            child = runtime.build_child_optimizer(spec)
        self.assertEqual(child.defaults["lr"], 0.002)
        self.assertEqual([g["lr"] for g in child.param_groups], [0.002, 0.009])
        self.assertTrue(all(g["nesterov"] and g["momentum"] == 0.9 for g in child.param_groups))

    def _radam_case(self):
        def cpu_spec(types):
            parameter = torch.nn.Parameter(torch.full((4, 4), 0.25))
            profile = matrix._optimizer_spec("radam", types[0], parameter)
            spec = matrix.ParameterPolicyRuntimeSpec(
                version=1, optimizers=(profile,), topology_fingerprint="radam-cpu"
            )
            return spec, [parameter]

        with patch.object(matrix, "_runtime_spec", side_effect=cpu_spec), \
                patch.object(torch.cuda, "synchronize"):
            return matrix._run_optimizer_case(["RAdamScheduleFree"], "fp32")

    def test_radam_checks_actual_change_after_silent_steps(self):
        result = self._radam_case()
        self.assertEqual(result["steps_before_reload"], 8)
        self.assertEqual(result["state_children"], ["radam"])

    def test_radam_cannot_pass_without_parameter_updates(self):
        with patch.object(runtime.CompositeOptimizer, "step", return_value=None):
            with self.assertRaisesRegex(AssertionError, "did not update"):
                self._radam_case()
