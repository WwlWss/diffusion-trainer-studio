"""Host-side mode checks. This module must work without torch or transformers."""

from collections.abc import Mapping


NATIVE = "q35_native_v1"


def validate_legacy_config(config: Mapping) -> None:
    """Reject experimental fields before a legacy launch can ignore them."""
    selectors = {
        "condition_type", "conditioning_type", "condition_interface", "conditioning_interface",
        "conditioning_mode", "conditioning_version", "interface", "conditioning",
    }
    for name, value in config.items():
        key = str(name).lower().replace("-", "_").removeprefix("anima_")
        if (key.startswith(("q35", "qwen35", "qwen3_5"))
                or (key in selectors and value not in (None, "", "legacy"))
                or (key == "schema" and value == "anima_condition_distill_v1")
                or key in {"adapter_manifest", "encoder_manifest", "feature_manifest", "adapter_init"}
                or (key == "student" and isinstance(value, Mapping) and "interface" in value)):
            raise ValueError(f"{name}: q35_native_v1 is restricted to the independent Stage 0 tools")
