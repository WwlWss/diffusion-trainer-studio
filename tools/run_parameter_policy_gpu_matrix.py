#!/usr/bin/env python3
"""Real-CUDA Parameter Policy optimizer/runtime qualification matrix.

This probe intentionally uses tiny synthetic CUDA tensors. It qualifies the
shared Component optimizer facade, precision/autocast-scaler behavior,
supported optimizer implementations, mixed optimizer children, and optimizer
state_dict reload without requiring model checkpoints or datasets.

It also includes minimal single-process Accelerator.prepare qualification for
the Parameter Policy device audit and the SD3 one-live/one-frozen CLIP
co-residency seam. It does not claim to qualify scheduler construction,
gradient accumulation, trainer checkpoint hooks, distributed execution, or
full model-family training.

Backend/model-family smoke is a separate release axis documented in
docs/parameter-policy-step6f-plan.md.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]


class ParameterPolicyGpuMatrixBootstrapError(RuntimeError):
    pass


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except subprocess.CalledProcessError as exc:
        raise ParameterPolicyGpuMatrixBootstrapError(
            f"git {' '.join(args)} failed: {exc.output.strip()}"
        ) from exc


def _strict_expected_commit_from_argv(argv: list[str]) -> str | None:
    for index, value in enumerate(argv):
        if value == "--expected-commit":
            if index + 1 >= len(argv):
                raise ParameterPolicyGpuMatrixBootstrapError(
                    "--expected-commit requires a non-empty value."
                )
            expected = argv[index + 1].strip()
            if not expected:
                raise ParameterPolicyGpuMatrixBootstrapError(
                    "--expected-commit requires a non-empty value."
                )
            return expected
        if value.startswith("--expected-commit="):
            expected = value.split("=", 1)[1].strip()
            if not expected:
                raise ParameterPolicyGpuMatrixBootstrapError(
                    "--expected-commit requires a non-empty value."
                )
            return expected
    return None


def _assert_exact_clean_head(expected_commit: str) -> str:
    actual = _git("rev-parse", "HEAD")
    expected = str(expected_commit or "").strip()
    if not expected:
        raise ParameterPolicyGpuMatrixBootstrapError(
            "--expected-commit must be non-empty when strict qualification mode is used."
        )
    if actual != expected:
        raise ParameterPolicyGpuMatrixBootstrapError(
            "Parameter Policy GPU qualification must run on the requested exact head: "
            f"expected={expected}, actual={actual}."
        )
    status = _git("status", "--porcelain=v1", "--untracked-files=all")
    if status:
        preview = "\n".join(status.splitlines()[:12])
        raise ParameterPolicyGpuMatrixBootstrapError(
            "Parameter Policy GPU qualification requires a completely clean workspace, "
            "including untracked files. Remove or move evidence outputs outside "
            f"the repository before running. git status:\n{preview}"
        )
    return actual


def _output_from_argv(argv: list[str], *, default: str) -> str:
    output = default
    for index, value in enumerate(argv):
        if value == "--output":
            if index + 1 >= len(argv):
                raise ParameterPolicyGpuMatrixBootstrapError(
                    "--output requires a non-empty value."
                )
            candidate = argv[index + 1].strip()
            if not candidate:
                raise ParameterPolicyGpuMatrixBootstrapError(
                    "--output requires a non-empty value."
                )
            output = candidate
        elif value.startswith("--output="):
            candidate = value.split("=", 1)[1].strip()
            if not candidate:
                raise ParameterPolicyGpuMatrixBootstrapError(
                    "--output requires a non-empty value."
                )
            output = candidate
    return output


def _assert_output_outside_repo(output: str) -> Path:
    resolved = Path(output).expanduser().resolve(strict=False)
    try:
        resolved.relative_to(REPO_ROOT.resolve(strict=False))
    except ValueError:
        return resolved
    raise ParameterPolicyGpuMatrixBootstrapError(
        "Strict Parameter Policy GPU qualification requires --output outside "
        f"the repository; received {resolved}."
    )


_STRICT_EXPECTED_COMMIT = _strict_expected_commit_from_argv(sys.argv[1:])
_STRICT_COMMIT = (
    _assert_exact_clean_head(_STRICT_EXPECTED_COMMIT)
    if _STRICT_EXPECTED_COMMIT is not None
    else None
)
_STRICT_OUTPUT = (
    _assert_output_outside_repo(
        _output_from_argv(
            sys.argv[1:],
            default="parameter-policy-gpu-matrix.json",
        )
    )
    if _STRICT_EXPECTED_COMMIT is not None
    else None
)


import torch
from accelerate import Accelerator


if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mikazuki.optimizer_profiles import list_optimizer_capabilities
from mikazuki.parameter_policy_runtime import (
    OptimizerGroupSpec,
    OptimizerInstanceSpec,
    ParameterPolicyRuntimeSpec,
    RuntimeParameterSpec,
)
from mikazuki.parameter_policy_torch import build_parameter_policy_optimizer
from mikazuki.parameter_policy_trainer import create_parameter_policy_session
from mikazuki.direct_trainer_admission_intent import DirectTrainerAdmissionIntent
from mikazuki.parameter_policy_admission import prepare_direct_trainer_admission


def _git_sha() -> str | None:
    if _STRICT_COMMIT is not None:
        return _STRICT_COMMIT
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _runtime_parameter(parameter: torch.nn.Parameter, name: str, component: str):
    return RuntimeParameterSpec(
        parameter=parameter,
        parameter_id=id(parameter),
        canonical_name=name,
        shape=tuple(parameter.shape),
        numel=parameter.numel(),
        component_id=component,
        route_kind="primary",
        parameter_class="matrix_weight",
    )


def _optimizer_spec(
    profile: str,
    optimizer_type: str,
    parameter: torch.nn.Parameter,
    *,
    lr: float = 1e-3,
):
    item = _runtime_parameter(parameter, f"{profile}.weight", profile)
    group = OptimizerGroupSpec(learning_rate=lr, parameters=(item,))
    managed = optimizer_type in {
        "RAdamScheduleFree",
        "AdamWScheduleFree",
        "SGDScheduleFree",
    }
    return OptimizerInstanceSpec(
        profile_name=profile,
        optimizer_type=optimizer_type,
        optimizer_arguments_json="{}",
        supports_group_lr=True,
        uses_external_scheduler=not managed,
        lr_semantics="optimizer_managed" if managed else "normal",
        groups=(group,),
        topology_fingerprint=f"gpu-matrix:{profile}:{optimizer_type}",
    )


def _runtime_spec(types: list[str]):
    parameters = [
        torch.nn.Parameter(torch.randn(64, 64, device="cuda", dtype=torch.float32))
        for _ in types
    ]
    optimizers = tuple(
        _optimizer_spec(f"profile_{index}", optimizer_type, parameter)
        for index, (optimizer_type, parameter) in enumerate(zip(types, parameters))
    )
    spec = ParameterPolicyRuntimeSpec(
        version=1,
        optimizers=optimizers,
        topology_fingerprint="gpu-matrix:" + "+".join(types),
    )
    return spec, parameters


def _run_optimizer_case(types: list[str], precision: str) -> dict:
    spec, parameters = _runtime_spec(types)
    optimizer = build_parameter_policy_optimizer(spec)
    before = [parameter.detach().clone() for parameter in parameters]

    if precision == "fp16":
        dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    elif precision == "bf16":
        dtype = torch.bfloat16
        scaler = None
    elif precision == "fp32":
        dtype = torch.float32
        scaler = None
    else:
        raise ValueError(f"unknown precision {precision!r}")

    optimizer.train()
    # schedulefree 1.4 defaults to a silent SGD phase for RAdam. Use
    # the same window as the CPU smoke, retaining the actual update check.
    steps = 8 if "RAdamScheduleFree" in types else 1
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda",
            dtype=dtype,
            enabled=precision in {"fp16", "bf16"},
        ):
            loss = sum((parameter @ parameter.transpose(0, 1)).square().mean() for parameter in parameters)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    torch.cuda.synchronize()
    changed = [not torch.equal(old, parameter.detach()) for old, parameter in zip(before, parameters)]
    if not all(changed):
        raise AssertionError(f"optimizer did not update all owned tensors: {changed}")

    state = optimizer.state_dict()

    resumed_spec, resumed_parameters = _runtime_spec(types)
    resumed = build_parameter_policy_optimizer(resumed_spec)
    resumed.load_state_dict(state)
    resumed.train()
    resumed.zero_grad(set_to_none=True)
    resume_loss = sum(parameter.square().mean() for parameter in resumed_parameters)
    resume_loss.backward()
    resumed.step()
    torch.cuda.synchronize()

    return {
        "loss": float(loss.detach().float().cpu()),
        "resume_loss": float(resume_loss.detach().float().cpu()),
        "steps_before_reload": steps,
        "profiles": len(types),
        "state_children": sorted(state["children"]),
    }



class _TinyFlux(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.double_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    def forward(self, value):
        return self.double_blocks[0](value)


def _accelerator_device_audit() -> dict:
    policy = {
        "version": 1,
        "optimizer_profiles": {
            "main": {"type": "AdamW", "args": {}},
        },
        "components": {
            "transformer.double_stream": {
                "train": True,
                "optimizer_profile": "main",
                "learning_rate": 1e-3,
            },
        },
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        policy_path = Path(temp_dir) / "policy.json"
        policy_path.write_text(
            json.dumps(policy, sort_keys=True),
            encoding="utf-8",
        )
        args = SimpleNamespace(parameter_policy_config=str(policy_path))
        model = _TinyFlux()
        intent = DirectTrainerAdmissionIntent(False)
        admission_snapshot = prepare_direct_trainer_admission(
            str(policy_path),
            train_type="flux-finetune",
            effective_config=vars(args),
            admission_intent=intent,
        )
        if admission_snapshot.admission.status != "inactive":
            raise AssertionError(
                "Ordinary GPU device audit must remain an inactive real Admission."
            )
        session = create_parameter_policy_session(
            args=args,
            train_type="flux-finetune",
            roots={"transformer": model},
            admission_snapshot=admission_snapshot,
            admission_intent=intent,
        )

        accelerator = Accelerator()
        try:
            accelerator_device = torch.device(accelerator.device)
            if accelerator.num_processes != 1:
                raise AssertionError(
                    "Accelerator device-audit regression case requires exactly "
                    "one process; "
                    f"got num_processes={accelerator.num_processes}."
                )
            if (
                accelerator_device.type != "cuda"
                or accelerator_device.index is not None
            ):
                raise AssertionError(
                    "Accelerator device-audit regression case requires an "
                    "implicit CUDA device; "
                    f"got accelerator.device={accelerator_device}."
                )

            model, optimizer = accelerator.prepare(model, session.optimizer)
            current_cuda_device = int(torch.cuda.current_device())
            parameter_devices = sorted(
                {str(parameter.device) for parameter in session.trainable_parameters}
            )
            expected_parameter_devices = [f"cuda:{current_cuda_device}"]
            if parameter_devices != expected_parameter_devices:
                raise AssertionError(
                    "Accelerator.prepare() did not produce the explicit logical "
                    "CUDA parameter device required by this regression case; "
                    f"expected={expected_parameter_devices!r}, "
                    f"actual={parameter_devices!r}."
                )

            session.finalize_after_prepare(
                accelerator=accelerator,
                optimizer=optimizer,
                scheduler=None,
            )
            return {
                "accelerator_device": str(accelerator_device),
                "accelerator_device_index": accelerator_device.index,
                "accelerator_num_processes": int(accelerator.num_processes),
                "accelerator_distributed_type": str(accelerator.distributed_type),
                "current_cuda_device": current_cuda_device,
                "trainable_parameter_devices": parameter_devices,
            }
        finally:
            accelerator.end_training()


def _sd3_clip_pair_prepare() -> dict:
    """Real-CUDA qualification for both one-live/one-frozen SD3 CLIP routes."""

    accelerator = Accelerator()
    try:
        if accelerator.num_processes != 1:
            raise AssertionError(
                "SD3 CLIP co-residency case requires exactly one process."
            )
        device = torch.device(accelerator.device)
        if device.type != "cuda":
            raise AssertionError(
                f"SD3 CLIP co-residency case requires CUDA; got {device}."
            )

        routes = []
        for train_side in ("clip_l", "clip_g"):
            clip_l = torch.nn.Linear(4, 4).to(device)
            clip_g = torch.nn.Linear(4, 4).to(device)
            if train_side == "clip_l":
                clip_g.requires_grad_(False)
                clip_l = accelerator.prepare(clip_l)
            else:
                clip_l.requires_grad_(False)
                clip_g = accelerator.prepare(clip_g)

            l_device = next(clip_l.parameters()).device
            g_device = next(clip_g.parameters()).device
            if l_device != g_device:
                raise AssertionError(
                    "SD3 CLIP pair split across devices after prepare: "
                    f"route={train_side}, clip_l={l_device}, clip_g={g_device}."
                )

            value = torch.randn(2, 4, device=l_device)
            l_out = clip_l(value)
            g_out = clip_g(value.to(g_device))
            combined = torch.cat((l_out, g_out.to(l_device)), dim=-1)
            routes.append(
                {
                    "train_side": train_side,
                    "clip_l_device": str(l_device),
                    "clip_g_device": str(g_device),
                    "combined_shape": list(combined.shape),
                }
            )

        torch.cuda.synchronize()
        return {
            "accelerator_device": str(device),
            "routes": routes,
        }
    finally:
        accelerator.end_training()

def _supported_optimizer_types() -> list[str]:
    return [
        capability.name
        for capability in list_optimizer_capabilities()
        if capability.component_support == "supported"
    ]


def _cases() -> list[tuple[str, list[str], str]]:
    supported = _supported_optimizer_types()
    cases = [(f"optimizer:{name}", [name], "fp32") for name in supported]
    cases.extend(
        [
            ("runtime:accelerator-device-audit", ["AdamW"], "fp32"),
            ("runtime:sd3-clip-pair-prepare", ["AdamW"], "fp32"),
            ("precision:adamw-fp16", ["AdamW"], "fp16"),
            ("precision:adamw-bf16", ["AdamW"], "bf16"),
            ("mixed:adamw-schedulefree", ["AdamW", "AdamWScheduleFree"], "fp32"),
            ("mixed:muon-adamw", ["Muon", "AdamW"], "fp32"),
        ]
    )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expected-commit",
        default=None,
        help=(
            "Enable strict qualification provenance: require this exact HEAD and "
            "a completely clean workspace before importing CUDA/runtime modules."
        ),
    )
    parser.add_argument("--output", default="parameter-policy-gpu-matrix.json")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise SystemExit("Parameter Policy GPU matrix requires a real CUDA device.")

    selected = set(args.case)
    cases = [
        case for case in _cases()
        if not selected or case[0] in selected
    ]
    if selected and len(cases) != len(selected):
        known = {case[0] for case in _cases()}
        unknown = sorted(selected - known)
        raise SystemExit("Unknown matrix case(s): " + ", ".join(unknown))

    evidence = {
        "schema_version": 1,
        "commit": _git_sha(),
        "expected_commit": args.expected_commit,
        "strict_exact_head": args.expected_commit is not None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "packages": {
            name: _package_version(name)
            for name in (
                "accelerate",
                "bitsandbytes",
                "lion-pytorch",
                "schedulefree",
                "pytorch-optimizer",
            )
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cases": [],
    }

    failed = False
    for name, optimizer_types, precision in cases:
        started = time.time()
        row = {
            "name": name,
            "optimizer_types": optimizer_types,
            "precision": precision,
        }
        try:
            if name == "runtime:accelerator-device-audit":
                row["details"] = _accelerator_device_audit()
            elif name == "runtime:sd3-clip-pair-prepare":
                row["details"] = _sd3_clip_pair_prepare()
            else:
                row["details"] = _run_optimizer_case(optimizer_types, precision)
            row["status"] = "pass"
        except Exception as exc:
            failed = True
            row["status"] = "fail"
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["traceback"] = traceback.format_exc()
        row["duration_seconds"] = round(time.time() - started, 4)
        evidence["cases"].append(row)
        print(f"{row['status'].upper():4} {name}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
