"""Additional integrity checks for replicated Anima Component checkpoints.

The existing Visit Plan writer still owns publication, hashes and per-rank RNG
files. These hooks run *locally* inside that transaction: no extra barriers.
"""
from __future__ import annotations

import math
from pathlib import Path
import random

import numpy as np
import torch


def _check(ok, why):
    if not ok:
        raise ValueError(f"Anima Component checkpoint: {why}")


def _fixed_groups(groups):
    # Include the ordered positional IDs: Torch remaps saved state by position.
    return [{k: v for k, v in g.items() if k not in ("step", "lr")} for g in groups]


def validate_children(children, specs, fixed, scheduler, updates):
    """Check actual Adam clocks and Muon group clocks, not just the facade."""
    _check(list(children) == [s.profile_name for s in specs], "missing or reordered optimizer profiles")
    _check(scheduler["last_epoch"] == updates and scheduler["step_count"] == updates + 1,
           "scheduler clock does not match committed progress")
    _check(list(scheduler["children"]) == list(children), "scheduler profile order changed")
    for spec in specs:
        name = spec.profile_name
        child = children[name]["state_dict"]
        groups = child["param_groups"]
        _check(_fixed_groups(groups) == fixed[name], f"{name} group hyperparameters or order changed")
        scheduled = scheduler["children"][name]["state_dict"]
        rates = [g["lr"] for g in groups]
        _check(all(math.isfinite(x) for x in rates) and rates == scheduled["_last_lr"]
               and scheduled["base_lrs"] == [g.learning_rate for g in spec.groups]
               and scheduled["last_epoch"] == updates and scheduled["_step_count"] == updates + 1,
               f"{name} child scheduler or rates differ from optimizer")
        if not updates:
            _check(not child["state"], f"{name} has state before the first update")
            continue
        state = child["state"]
        adam = spec.optimizer_type == "AdamW"
        expected = set()
        buffers = []
        for group, declared in zip(groups, spec.groups, strict=True):
            if not adam:
                _check(type(group.get("step")) is int and group["step"] == updates,
                       f"{name} Muon group step mismatch")
            for idx, item in zip(group["params"], declared.parameters, strict=True):
                _check(idx in state and idx not in expected, f"{name} missing or duplicate {item.canonical_name}")
                expected.add(idx)
                values = state[idx]
                if adam:
                    clock = values.get("step")
                    _check(isinstance(clock, torch.Tensor) and clock.ndim == 0 and clock.item() == updates,
                           f"{name} AdamW parameter step mismatch")
                    fields = ["exp_avg", "exp_avg_sq"]
                    if group.get("amsgrad"):
                        fields.append("max_exp_avg_sq")
                else:
                    fields = ["momentum_buffer"]
                for field in fields:
                    t = values.get(field)
                    _check(isinstance(t, torch.Tensor) and t.dtype == item.parameter.dtype
                           and tuple(t.shape) == item.shape, f"invalid {name} {item.canonical_name} {field}")
                    buffers.append(t)
        _check(set(state) == expected, f"{name} unexpected parameter states")
        _check(torch.isfinite(torch.stack(torch._foreach_norm(buffers, float("inf")))).all().item(),
               f"{name} nonfinite optimizer state")


def install_hooks(visit, accelerator, session, scheduler):
    composite = session.optimizer
    specs = session.runtime_spec.optimizers
    fixed = {e.profile_name: _fixed_groups(e.optimizer.state_dict()["param_groups"]) for e in composite.entries}

    def before_save(models, weights, output_dir):
        _check(not getattr(visit, "component_update_pending", False), "partial optimizer update")
        _check(visit.global_step == visit.consumed_windows, "skipped update")
        validate_children(composite.state_dict()["children"], specs, fixed, scheduler.state_dict(), visit.global_step)

    def before_load(models, input_dir):
        from accelerate.utils import OPTIMIZER_NAME, SCHEDULER_NAME
        # Validate the raw serialized order and dtypes before Torch casts or
        # remaps. mmap avoids materializing another full optimizer in RAM.
        opt = torch.load(Path(input_dir) / f"{OPTIMIZER_NAME}.bin", map_location="cpu", mmap=True, weights_only=True)
        sch = torch.load(Path(input_dir) / f"{SCHEDULER_NAME}.bin", map_location="cpu", weights_only=True)
        _check(visit.global_step == visit.consumed_windows, "skipped update")
        validate_children(opt["children"], specs, fixed, sch, visit.global_step)

    accelerator.register_save_state_pre_hook(before_save)
    accelerator.register_load_state_pre_hook(before_load)


def save_rank_state(accelerator, directory):
    """Make logging during save invisible to both the live and the saved stream.

    Rich can generate random link IDs both before and after Accelerate writes
    the RNG file. Each process owns its own file in the unpublished directory.
    """
    from accelerate.utils import load

    before = random.getstate()
    try:
        accelerator.save_state(str(directory))
        path = Path(directory) / f"random_states_{accelerator.process_index}.pkl"
        state = load(path, map_location="cpu", weights_only=True)
        if state["random_state"] != before:
            state["random_state"] = before
            torch.save(state, path)
    finally:
        random.setstate(before)


def verify_restored_rng(accelerator, directory):
    """Accelerate tolerates RNG read errors. Exact continuation cannot."""
    from accelerate.utils import load

    path = Path(directory) / f"random_states_{accelerator.process_index}.pkl"
    state = load(path, map_location="cpu", weights_only=True)
    # Some logging handlers consume Python RNG after Accelerator.load_state.
    random.setstate(state["random_state"])
    old, actual = state["numpy_random_seed"], np.random.get_state()
    _check(old[0] == actual[0] and np.array_equal(old[1], actual[1]) and old[2:] == actual[2:],
           "NumPy RNG not restored")
    _check(accelerator.step == state["step"] and torch.equal(torch.get_rng_state(), state["torch_manual_seed"]),
           "accumulation clock or CPU RNG not restored")
    if accelerator.device.type == "cuda":
        saved = state["torch_cuda_manual_seed"]
        actual = torch.cuda.get_rng_state_all()
        _check(len(saved) == len(actual) and all(torch.equal(x, y) for x, y in zip(saved, actual)),
               "CUDA RNG not restored")
