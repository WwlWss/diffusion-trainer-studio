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
