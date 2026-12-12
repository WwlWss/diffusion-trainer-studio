"""Run with python -B -m tests.qg5_optimizer --device cpu|cuda on the pinned stack."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import io
import json
import unittest
from unittest.mock import patch

import bitsandbytes as bnb
import torch

from mikazuki import parameter_policy_torch as runtime
from mikazuki.optimizer_profiles import normalize_optimizer_profile
from mikazuki.parameter_policy_runtime import (
    OptimizerGroupSpec, OptimizerInstanceSpec, ParameterPolicyRuntimeSpec, RuntimeParameterSpec,
)


DEVICE = "cpu"
RATES = (0.1, 0.025)
GRADIENTS = (1.0, -0.25)
TOLERANCE = 2e-6
KIND = "SGDNesterov8bit"
REPORT = {}


def _profile(params, kind=KIND, name="main", **kwargs):
    groups = []
    for i, (p, rate) in enumerate(zip(params, RATES)):
        item = RuntimeParameterSpec(
            parameter=p, parameter_id=id(p), canonical_name=f"{name}.{i}.weight",
            shape=tuple(p.shape), numel=p.numel(), component_id=name,
            route_kind="primary", parameter_class="matrix_weight",
        )
        groups.append(OptimizerGroupSpec(learning_rate=rate, parameters=(item,)))
    return OptimizerInstanceSpec(
        profile_name=name, optimizer_type=kind, optimizer_arguments_json=json.dumps(kwargs),
        supports_group_lr=True, uses_external_scheduler=True, lr_semantics="normal",
        groups=tuple(groups), topology_fingerprint=f"probe-{name}-{kind}",
    )


def _build(*profiles):
    return runtime.build_parameter_policy_optimizer(ParameterPolicyRuntimeSpec(
        version=1, optimizers=profiles, topology_fingerprint="nesterov-probe",
    ))


def _params():
    return [torch.nn.Parameter(torch.ones(128, 64, device=DEVICE)) for _ in RATES]


def _advance(opt, params, gradient):
    opt.zero_grad(set_to_none=True)
    sum(p.sum() * gradient for p in params).backward()
    opt.step()
    return torch.stack([p.detach() for p in params])


def _control(enabled):
    params = _params()
    groups = [{"params": [p], "lr": lr} for p, lr in zip(params, RATES)]
    opt = torch.optim.SGD(groups, lr=RATES[0], momentum=0.9, nesterov=enabled)
    return [_advance(opt, params, g) for g in GRADIENTS]


class ComponentNesterovTests(unittest.TestCase):
    def setUp(self):
        # The 0.46.0 base step synchronizes CUDA even for CPU tensors.
        # CPU probes still run the real blockwise quantize/dequantize kernels.
        self.enterContext(
            patch.object(torch.cuda, "synchronize") if DEVICE == "cpu" else nullcontext()
        )

    def test_two_steps_and_reload(self):
        nesterov, plain = _control(True), _control(False)
        expected = ((0.81, 0.9525), (0.7765, 0.944125))
        params, native = _params(), _params()
        opt = _build(_profile(params))
        reference = _build(_profile(native, "SGDNesterov"))
        child = opt.child_optimizers[0]
        self.assertIsInstance(child, bnb.optim.SGD8bit)
        self.assertEqual([g["lr"] for g in child.param_groups], list(RATES))
        rows = []
        for i, gradient in enumerate(GRADIENTS):
            predicted = torch.tensor(expected[i], device=DEVICE).reshape(2, 1, 1)
            torch.testing.assert_close(nesterov[i], predicted.expand_as(nesterov[i]), atol=TOLERANCE, rtol=0)
            torch.testing.assert_close(_advance(reference, native, gradient), nesterov[i], atol=TOLERANCE, rtol=0)
            actual = _advance(opt, params, gradient)
            torch.testing.assert_close(actual, nesterov[i], atol=TOLERANCE, rtol=0)
            diff = (actual - plain[i]).abs().max().item()
            self.assertGreater(diff, 0.03)
            for p in params:
                self.assertEqual(child.state[p]["step"], i + 1)
                self.assertEqual(child.state[p]["state1"].dtype, torch.uint8)
                self.assertEqual(child.state[p]["state1"].shape, p.shape)
                self.assertEqual(child.state[p]["absmax1"].numel(), 32)
                torch.testing.assert_close(p.grad, torch.full_like(p, gradient))
            rows.append({
                "step": i + 1, "state1": str(child.state[params[0]]["state1"].dtype),
                "min": actual.flatten(1).amin(1).tolist(), "max": actual.flatten(1).amax(1).tolist(),
                "max_abs_vs_torch_nesterov": (actual - nesterov[i]).abs().max().item(),
                "max_abs_vs_torch_momentum": diff,
            })
            if i == 0:
                checkpoint = io.BytesIO()
                torch.save(opt.state_dict(), checkpoint)
                checkpoint.seek(0)
                restored = [torch.nn.Parameter(p.detach().clone()) for p in params]
                resumed = _build(_profile(restored))
                resumed.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
                for p in restored:
                    state = resumed.child_optimizers[0].state[p]
                    self.assertEqual(state["state1"].dtype, torch.uint8)
                    self.assertEqual(state["state1"].device, p.device)
                    self.assertEqual(state["step"], 1)
            else:
                second = _advance(resumed, restored, gradient)
                torch.testing.assert_close(second, actual, atol=0, rtol=0)
                rows[-1]["max_abs_vs_reloaded"] = (second - actual).abs().max().item()
        REPORT["two_steps"] = rows

    def test_nonuniform_quantized_velocity_and_small_parameter(self):
        params = [torch.nn.Parameter(torch.linspace(-1, 1, n, device=DEVICE)) for n in (8193, 31)]
        opt = _build(_profile(params, momentum=0.75, weight_decay=0.05))
        child = opt.child_optimizers[0]
        for p in params:
            p.grad = torch.linspace(-0.3, 0.9, p.numel(), device=DEVICE)
        opt.step()
        big, small = (child.state[p] for p in params)
        self.assertEqual(big["state1"].dtype, torch.uint8)
        self.assertEqual(small["state1"].dtype, torch.float32)
        self.assertEqual(big["absmax1"].numel(), 33)
        # Decode the stored dynamic map independently of the optimizer.
        old = big["qmap1"][big["state1"].long()] * big["absmax1"].repeat_interleave(256)[:8193]
        expected = []
        for p, group, previous in zip(params, opt.param_groups, (old, small["state1"])):
            group["lr"] *= 0.4
            p.grad = torch.full_like(p, -0.2)
            grad = p.grad + 0.05 * p.detach()
            velocity = previous * 0.75 + grad
            expected.append(p.detach() - group["lr"] * (grad + 0.75 * velocity))
        opt.step()
        torch.testing.assert_close(params, expected, rtol=0, atol=TOLERANCE)

    def test_legacy_checkpoint_rejected_before_loading_any_child(self):
        other = _profile(_params(), "AdamW", name="first")
        opt = _build(other, _profile(_params()))
        payload = opt.state_dict()
        legacy = payload["children"]["main"]["state_dict"]
        for group in legacy["param_groups"]:
            del group["dts_nesterov_format"]
        with patch.object(opt.child_optimizers[0], "load_state_dict") as load_first:
            with self.assertRaisesRegex(ValueError, "plain momentum"):
                opt.load_state_dict(payload)
            load_first.assert_not_called()
        with self.assertRaisesRegex(ValueError, "plain momentum"):
            opt.child_optimizers[-1].load_state_dict(legacy)

    def test_unsupported_configurations_fail_closed(self):
        spec = _profile(_params())
        for args in (
            {"nesterov": False}, {"momentum": 0}, {"dampening": 0.2}, {"block_wise": False},
            {"percentile_clipping": 95}, {"min_8bit_size": -1}, {"args": {}},
        ):
            with self.subTest(args=args):
                with self.assertRaisesRegex(ValueError, KIND):
                    normalize_optimizer_profile({"type": KIND, "args": args})
                with self.assertRaisesRegex((ValueError, runtime.ParameterPolicyTorchRuntimeError), KIND):
                    _build(replace(spec, optimizer_arguments_json=json.dumps(args)))
        with patch.object(bnb, "__version__", "unknown"):
            with self.assertRaisesRegex(runtime.ParameterPolicyTorchRuntimeError, "0.46.0"):
                _build(spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    DEVICE = parser.parse_args().device
    torch.set_num_threads(1)
    if DEVICE == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    result = unittest.main(argv=[__file__], verbosity=2, exit=False).result
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
    print(json.dumps({
        "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        "torch": torch.__version__, "bitsandbytes": bnb.__version__, "tests": result.testsRun,
        "shape": [128, 64], "rates": RATES, "gradients": GRADIENTS, "momentum": 0.9,
        "atol": TOLERANCE, **REPORT,
    }, indent=2, allow_nan=False))
