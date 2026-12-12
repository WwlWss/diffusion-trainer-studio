"""Physical optimizer state required for the SD3.5 R1 and R2 profiles."""
from collections.abc import Mapping


def checked_sd3_step_values(child_state, spec) -> list[int]:
    """Verify each physical clock and every BF16 state tensor for R1/R2."""
    import torch

    def fail(reason):
        raise ValueError(f"SD3 optimizer {spec.profile_name!r} has invalid {reason}.")

    adam = spec.optimizer_type == "AdamW"
    if not adam and spec.optimizer_type != "Muon":
        fail("optimizer type")
    groups = child_state.get("param_groups")
    states = child_state.get("state")
    if not isinstance(groups, list) or not groups or len(groups) != len(spec.groups):
        fail("parameter groups")
    if not isinstance(states, Mapping) or any(type(i) is not int for i in states):
        fail("state keys")

    seen = set()
    clocks = set()
    for group, expected in zip(groups, spec.groups):
        if not isinstance(group, Mapping):
            fail("parameter group")
        ids = group.get("params")
        if not isinstance(ids, list) or not ids or len(ids) != len(expected.parameters):
            fail("parameter count")
        for field in ("lr", "initial_lr"):
            if type(group.get(field)) is not float or group[field] != expected.learning_rate:
                fail(field)
        if not adam:
            if group.get("use_muon") is not True:
                fail("Muon parameter group")
            step = group.get("step")
            if type(step) is not int or step <= 0:
                fail("Muon group step")
            clocks.add(step)
        for idx, param in zip(ids, expected.parameters):
            if type(idx) is not int or idx in seen or idx not in states:
                fail("missing or duplicated parameter state")
            seen.add(idx)
            row = states[idx]
            if not isinstance(row, Mapping):
                fail("parameter state")
            if adam:
                step = row.get("step")
                if not isinstance(step, torch.Tensor) or step.ndim != 0 or step.dtype != torch.float32:
                    fail("AdamW step tensor")
                value = step.item()
                if not value.is_integer() or value <= 0:
                    fail("AdamW step value")
                clocks.add(int(value))
            fields = ("exp_avg", "exp_avg_sq") if adam else ("momentum_buffer",)
            for field in fields:
                tensor = row.get(field)
                if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16
                        or tuple(tensor.shape) != param.shape):
                    fail(field)
    if seen != set(states):
        fail("extra parameter states")
    if len(clocks) != 1:
        fail("inconsistent physical steps")
    return sorted(clocks)


def validate_saved_adapter(directory, network):
    """Check raw tensors before Accelerate can cast or copy them into the live LoRA."""
    from pathlib import Path
    import torch
    from safetensors import safe_open

    path = Path(directory) / "model.safetensors"
    if not path.is_file():
        raise ValueError("SD3 Full-BF16 resume requires model.safetensors.")
    expected = network.state_dict()
    with safe_open(path, framework="pt", device="cpu") as saved:
        if not expected or set(saved.keys()) != set(expected):
            raise ValueError("SD3 checkpoint adapter keys differ from the active LoRA.")
        for name, current in expected.items():
            tensor = saved.get_tensor(name)
            if (tensor.shape != current.shape or tensor.dtype != torch.bfloat16
                    or not torch.isfinite(tensor).all()):
                raise ValueError(f"Invalid SD3 Full-BF16 adapter tensor {name!r}.")
            if name.endswith(".alpha") and (tensor.ndim != 0 or tensor.item() != 4):
                raise ValueError(f"SD3 checkpoint {name!r} must have alpha=4.")


def validate_saved_children(directory, composite, progress):
    """Inspect disk state before Torch can cast tensors or fill missing fields."""
    from pathlib import Path
    import torch

    def read(name):
        data = torch.load(Path(directory) / name, map_location="cpu", weights_only=True)
        if not isinstance(data, Mapping) or not isinstance(data.get("children"), Mapping):
            raise ValueError(f"Invalid SD3 {name} state.")
        return data

    opt, sch = read("optimizer.bin"), read("scheduler.bin")
    expected = composite.state_dict()["children"]
    step = progress["scheduler"]["last_epoch"]
    if set(opt["children"]) != set(expected) or set(sch["children"]) != set(expected):
        raise ValueError("SD3 checkpoint optimizer and scheduler profiles changed.")
    for spec in composite.runtime_spec.optimizers:
        name = spec.profile_name
        saved = opt["children"][name]["state_dict"]
        if checked_sd3_step_values(saved, spec) != [step]:
            raise ValueError("SD3 optimizer checkpoint step changed.")
        previous = saved["param_groups"]
        current = expected[name]["state_dict"]["param_groups"]
        for old, new in zip(previous, current, strict=True):
            # The Muon clock is dynamic. All other options and the ordered
            # parameter IDs must agree with the freshly built child.
            omit = {"step"} if spec.optimizer_type == "Muon" else set()
            if {k: v for k, v in old.items() if k not in omit} != {
                k: v for k, v in new.items() if k not in omit
            }:
                raise ValueError(f"SD3 optimizer {name!r} parameter group changed.")
        for row in saved["state"].values():
            if any(not torch.isfinite(t).all() for t in row.values() if isinstance(t, torch.Tensor)):
                raise ValueError(f"SD3 optimizer {name!r} contains a nonfinite buffer.")
            if spec.optimizer_type == "AdamW" and (row["exp_avg_sq"] < 0).any():
                raise ValueError(f"SD3 AdamW {name!r} contains a negative second moment (exp_avg_sq).")
        state = sch["children"][name]["state_dict"]
        rates = [g.learning_rate for g in spec.groups]
        if (not isinstance(state, Mapping)
                or type(state.get("_step_count")) is not int or state["_step_count"] != step + 1
                or type(state.get("last_epoch")) is not int or state["last_epoch"] != step
                or state.get("base_lrs") != rates or state.get("_last_lr") != rates
                or state.get("lr_lambdas") != [None] * len(rates)):
            raise ValueError(f"SD3 scheduler {name!r} clock or constant learning rates changed.")


def read_rng_state(directory):
    """Accelerate treats missing RNG files as optional. R1/R2 require them."""
    from pathlib import Path
    from accelerate.utils import load

    path = Path(directory) / "random_states_0.pkl"
    if not path.is_file():
        raise ValueError("SD3 Full-BF16 resume requires random_states_0.pkl.")
    data = load(path, map_location="cpu", weights_only=True)
    required = {"random_state", "numpy_random_seed", "torch_manual_seed", "torch_cuda_manual_seed"}
    if (not isinstance(data, Mapping) or not required.issubset(data)
            or type(data.get("step")) is not int or data["step"] != 0):
        raise ValueError("SD3 resume requires complete RNG state at an epoch boundary.")
    return data


def verify_restored_rng(accelerator, expected):
    import random
    import numpy as np
    import torch

    old, now = expected["numpy_random_seed"], np.random.get_state()
    devices = torch.cuda.get_rng_state_all()
    saved = expected["torch_cuda_manual_seed"]
    # Rich file-link logging consumes Python random numbers after
    # Accelerate sets the stream. Reapply the saved stream after that log.
    random.setstate(expected["random_state"])
    checks = {
        "accumulation clock": accelerator.step == 0,
        "Python": random.getstate() == expected["random_state"],
        "NumPy": old[0] == now[0] and np.array_equal(old[1], now[1]) and old[2:] == now[2:],
        "Torch CPU": torch.equal(expected["torch_manual_seed"], torch.get_rng_state()),
        "Torch CUDA": len(devices) == len(saved) and all(torch.equal(a, b) for a, b in zip(devices, saved)),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("SD3 Full-BF16 failed to restore " + ", ".join(failed))
