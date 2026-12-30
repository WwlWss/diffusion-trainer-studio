"""Synthetic policy variants for Anima Component DDP. Nothing here is a training preset."""

import tomllib
from pathlib import Path

from mikazuki.parameter_policy import canonicalize_parameter_policy
from mikazuki.parameter_policy_editor import normalize_parameter_policy_editor_state

# Omit the schedule to exercise the real Anima parser default.
LOSS_CASES = (
    ("l2", None, True),
    ("huber", None, False),
    ("huber", "exponential", False),
    ("huber", "constant", True),
    ("smooth_l1", None, False),
    ("smooth_l1", "exponential", False),
    ("smooth_l1", "constant", True),
)


def policy_for(group: str) -> dict:
    preset = Path(__file__).resolve().parents[1] / "config/presets/component-anima-finetune-muon.toml"
    data = tomllib.loads(preset.read_text(encoding="utf-8"))["data"]
    profiles = data["parameter_policy_profiles"]
    components = data["parameter_policy_components"]
    if group in ("A", "B"):
        components["dit.base_other"] = {"train": False}
        if group == "A":
            components["dit.llm_adapter"] = {"train": False}
        for i, name in enumerate(("dit.self_attention", "dit.cross_attention", "dit.mlp"), 1):
            components[name].update(learning_rate=f"{i}e-4", fallback_learning_rate=f"{i}e-5")
    elif group == "D":
        del profiles["muon"]
        for name in ("dit.self_attention", "dit.cross_attention", "dit.mlp"):
            components[name] = {"train": True, "optimizer_profile": "adamw", "learning_rate": "1e-4"}
    elif group != "C":
        raise ValueError(group)
    normalize_parameter_policy_editor_state(data)
    return canonicalize_parameter_policy({
        "optimizer_profiles": data["parameter_policy_profiles"],
        "components": data["parameter_policy_components"],
    })
