"""SD3.5 Medium Component reference cases shared by Host and offline review.

These IDs describe the two production MATH reference shapes. There is no
release row here, no evidence path in the request and no artifact reader.
The offline verifier checks the checkpoint and asset identities separately.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from mikazuki.sd3_full_bf16_scope import sd3_full_bf16_config_blockers


@dataclass(frozen=True, slots=True)
class SD35Reference:
    profile: str
    case_id: str
    accumulation: int
    optimizer_parameters: tuple[tuple[str, int], ...]


R1 = SD35Reference(
    "R1", "backend:sd3-lora:sd35-medium:full-bf16:math:adamw:v1",
    1, (("baseline", 526),),
)
R2 = SD35Reference(
    "R2", "backend:sd3-lora:sd35-medium:full-bf16:math:muon-adamw-fallback:v1",
    2, (("muon_primary", 430), ("adamw_fallback", 96)),
)


def match_sd35_reproducible_reference(
    policy: Mapping[str, Any], config: Mapping[str, Any],
) -> SD35Reference | None:
    """Return only a shape match. The default SDPA path has no reference ID."""
    if (
        config.get("sd3_reproducible") is not True
        or config.get("full_bf16") is not True
        or config.get("mixed_precision") != "bf16"
        or type(config.get("num_processes", 1)) is not int
        or config.get("num_processes", 1) != 1
        or config.get("distributed_type") not in (None, "NO")
        or sd3_full_bf16_config_blockers(policy, config)
    ):
        return None
    # The scope validator pairs accumulation with the exact optimizer routes.
    return next((case for case in (R1, R2)
                 if case.accumulation == config["gradient_accumulation_steps"]), None)
