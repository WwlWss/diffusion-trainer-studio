"""Host-side execution-feature qualification for Parameter Policy.

This module is intentionally dormant unless an execution feature is explicitly
active in the effective trainer configuration.  It is torch-free, model-free,
I/O-free, and must not mutate policy/config state.

Phase A introduced fail-closed qualification for Component full BF16. Phase B
then added a deterministic execution contract/identity ABI, physical runtime
audits, and checkpoint/metadata persistence while keeping this host module
torch-free. Backend qualifications and non-released optimizer families remain
fail-closed; D0 binds the AdamW/Muon candidate rows to exact-head CUDA evidence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Literal

from mikazuki.optimizer_profiles import get_optimizer_capability


QualificationStatus = Literal["pending", "qualified", "unsupported"]


PARAMETER_POLICY_EXECUTION_IDENTITY_SCHEMA = "dts.parameter-policy.execution-identity"
PARAMETER_POLICY_EXECUTION_IDENTITY_VERSION = 1


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ParameterPolicyExecutionContract:
    """Immutable host-side execution semantics for one Parameter Policy job.

    Runtime-enforcement fields are intentionally broader than the serialized
    execution identity.  Checkpoint compatibility must depend only on stable
    execution semantics, not on the mechanism DTS currently uses to audit them.
    """

    train_type: str
    features: tuple[str, ...]
    mixed_precision: str
    expected_trainable_parameter_dtype: str
    require_live_root_identity: bool
    sd3_reproducible: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.train_type, str):
            raise ValueError(
                "Parameter Policy execution contract requires train_type to be a string."
            )
        normalized_train_type = self.train_type.strip().lower()
        if not normalized_train_type:
            raise ValueError(
                "Parameter Policy execution contract requires a non-empty train_type."
            )

        if self.features != ("full_bf16",):
            raise ValueError(
                "Parameter Policy execution contract has no schema for feature "
                f"combination {self.features!r}."
            )

        if not isinstance(self.mixed_precision, str):
            raise ValueError(
                "full_bf16 execution contract requires mixed_precision='bf16'."
            )
        normalized_mixed_precision = self.mixed_precision.strip().lower()
        if normalized_mixed_precision != "bf16":
            raise ValueError(
                "full_bf16 execution contract requires mixed_precision='bf16'."
            )

        if not isinstance(self.expected_trainable_parameter_dtype, str):
            raise ValueError(
                "full_bf16 execution contract requires trainable parameter dtype "
                "'bfloat16'."
            )
        normalized_dtype = self.expected_trainable_parameter_dtype.strip().lower()
        if normalized_dtype != "bfloat16":
            raise ValueError(
                "full_bf16 execution contract requires trainable parameter dtype "
                "'bfloat16'."
            )

        if self.require_live_root_identity is not True:
            raise ValueError(
                "full_bf16 execution contract requires live-root identity auditing."
            )

        if type(self.sd3_reproducible) is not bool or (self.sd3_reproducible and normalized_train_type != "sd3-lora"):
            raise ValueError("sd3_reproducible requires an SD3 Full-BF16 execution contract.")
        object.__setattr__(self, "train_type", normalized_train_type)
        object.__setattr__(self, "mixed_precision", normalized_mixed_precision)
        object.__setattr__(
            self,
            "expected_trainable_parameter_dtype",
            normalized_dtype,
        )

    def execution_identity(self) -> dict[str, Any]:
        if self.features != ("full_bf16",):
            raise ValueError(
                "Parameter Policy execution identity has no schema for feature "
                f"combination {self.features!r}."
            )
        if self.mixed_precision != "bf16":
            raise ValueError(
                "full_bf16 execution identity requires mixed_precision='bf16'."
            )
        if self.expected_trainable_parameter_dtype != "bfloat16":
            raise ValueError(
                "full_bf16 execution identity requires trainable parameter dtype "
                "'bfloat16'."
            )
        normalized_train_type = str(self.train_type or "").strip().lower()
        if not normalized_train_type:
            raise ValueError(
                "Parameter Policy execution identity requires a non-empty train_type."
            )

        identity = {
            "schema": PARAMETER_POLICY_EXECUTION_IDENTITY_SCHEMA,
            "version": PARAMETER_POLICY_EXECUTION_IDENTITY_VERSION,
            "train_type": normalized_train_type,
            "features": {
                "full_bf16": {
                    "mixed_precision": "bf16",
                    "trainable_parameter_dtype": "bfloat16",
                }
            },
        }

        # Preserve the exact pre-QG7 identity and signature for default execution.
        if self.sd3_reproducible:
            identity["features"]["sd3_reproducible"] = {"mmdit_sdpa": "math"}
        return identity

    def execution_signature(self) -> str:
        return _sha256_json(self.execution_identity())


@dataclass(frozen=True)
class ExecutionFeatureQualification:
    status: QualificationStatus
    reason: str
    evidence_case_id: str | None = None


FULL_BF16_SHARED_OPTIMIZER_EVIDENCE_ID = (
    "phase-d0:shared-adamw-muon-full-bf16:v1"
)

FULL_BF16_SD_LORA_EVIDENCE_ID = (
    "phase-d1:backend:sd-lora-sd1:full-bf16:v2"
)
FULL_BF16_SDXL_LORA_EVIDENCE_ID = (
    "phase-d1:backend:sdxl-base-lora:full-bf16:v1"
)


FULL_BF16_BACKEND_QUALIFICATIONS: dict[str, ExecutionFeatureQualification] = {
    "sd-lora": ExecutionFeatureQualification(
        "qualified",
        "SD1.x LoRA true-BF16 Parameter Policy execution is qualified by the D1 exact-head production-backend CUDA gate; SD2.x remains pending.",
        FULL_BF16_SD_LORA_EVIDENCE_ID,
    ),
    "sdxl-lora": ExecutionFeatureQualification(
        "qualified",
        "SDXL Base stock LoRA true-BF16 Component execution requires its own D1 exact-head CUDA gate; "
        "gradient checkpointing with trainable Text Encoder adapters remains unqualified.",
        FULL_BF16_SDXL_LORA_EVIDENCE_ID,
    ),
    "sd-dreambooth": ExecutionFeatureQualification(
        "unsupported",
        "SD DreamBooth does not currently expose an equivalent full-BF16 training-model cast contract.",
    ),
    "sdxl-finetune": ExecutionFeatureQualification(
        "pending",
        "SDXL Full full BF16 has not completed Component exact-head CUDA qualification.",
    ),
    "sd3-lora": ExecutionFeatureQualification(
        "pending",
        "SD3 LoRA full BF16 has not completed Component exact-head CUDA qualification.",
    ),
    "flux-lora": ExecutionFeatureQualification(
        "pending",
        "Flux LoRA full BF16 has not completed Component exact-head CUDA qualification.",
    ),
    "chroma-lora": ExecutionFeatureQualification(
        "pending",
        "Chroma LoRA full BF16 has not completed Component exact-head CUDA qualification.",
    ),
    "flux-finetune": ExecutionFeatureQualification(
        "pending",
        "Flux Full full BF16 has not completed Component exact-head CUDA qualification.",
    ),
    "anima-lora": ExecutionFeatureQualification(
        "pending",
        "Anima LoRA full BF16 has not completed Component exact-head CUDA qualification.",
    ),
    "anima-finetune": ExecutionFeatureQualification(
        "pending",
        "Anima Full full BF16 has not completed Component exact-head CUDA qualification.",
    ),
}


FULL_BF16_OPTIMIZER_QUALIFICATIONS: dict[str, ExecutionFeatureQualification] = {
    "AdamW": ExecutionFeatureQualification(
        "qualified",
        "AdamW true-BF16 Parameter Policy execution is qualified by the D0 shared exact-head CUDA gate.",
        FULL_BF16_SHARED_OPTIMIZER_EVIDENCE_ID,
    ),
    "AdamW8bit": ExecutionFeatureQualification(
        "pending",
        "AdamW8bit true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "PagedAdamW8bit": ExecutionFeatureQualification(
        "pending",
        "PagedAdamW8bit true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "PagedAdamW": ExecutionFeatureQualification(
        "pending",
        "PagedAdamW true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "PagedAdamW32bit": ExecutionFeatureQualification(
        "pending",
        "PagedAdamW32bit true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "Lion": ExecutionFeatureQualification(
        "pending",
        "Lion true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "Lion8bit": ExecutionFeatureQualification(
        "pending",
        "Lion8bit true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "PagedLion8bit": ExecutionFeatureQualification(
        "pending",
        "PagedLion8bit true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "SGDNesterov": ExecutionFeatureQualification(
        "pending",
        "SGDNesterov true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "SGDNesterov8bit": ExecutionFeatureQualification(
        "pending",
        "SGDNesterov8bit true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "RAdamScheduleFree": ExecutionFeatureQualification(
        "pending",
        "RAdamScheduleFree true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "AdamWScheduleFree": ExecutionFeatureQualification(
        "pending",
        "AdamWScheduleFree true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "SGDScheduleFree": ExecutionFeatureQualification(
        "pending",
        "SGDScheduleFree true-BF16 Parameter Policy execution has not completed shared CUDA qualification.",
    ),
    "Muon": ExecutionFeatureQualification(
        "qualified",
        "Muon true-BF16 Parameter Policy execution is qualified by the D0 shared exact-head CUDA gate.",
        FULL_BF16_SHARED_OPTIMIZER_EVIDENCE_ID,
    ),
}


_FULL_BF16_ADAMW_ARGUMENTS = frozenset({"betas", "eps", "weight_decay"})


def _strict_bool(value: object, *, field: str) -> bool:
    # Keep this compatibility entrypoint, but forbid strings that the stock
    # trainer would treat as True despite a text parser reporting False.
    from mikazuki.parameter_policy_runtime_bools import (
        strict_component_runtime_bool,
    )

    return strict_component_runtime_bool(value, field=field)


def active_parameter_policy_execution_features(
    effective_config: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return the explicitly active Parameter Policy execution features."""

    if not isinstance(effective_config, Mapping):
        raise ValueError("Parameter Policy execution: effective_config must be a mapping.")

    if _strict_bool(effective_config.get("full_bf16"), field="full_bf16"):
        return ("full_bf16",)
    return ()


def _full_bf16_mixed_precision(
    effective_config: Mapping[str, Any],
) -> str:
    mixed_precision = str(
        effective_config.get("mixed_precision") or "no"
    ).strip().lower()
    if mixed_precision != "bf16":
        raise ValueError(
            "Component full_bf16 requires mixed_precision='bf16'; "
            f"received {mixed_precision!r}."
        )
    return mixed_precision


def build_parameter_policy_execution_contract(
    *,
    train_type: str,
    effective_config: Mapping[str, Any],
) -> ParameterPolicyExecutionContract | None:
    """Compile active execution semantics without consulting release qualification.

    Inactive execution features are a strict no-op.  Qualification metadata is
    deliberately not part of contract construction so promoting a backend or
    optimizer from pending to qualified cannot change checkpoint identity.
    """

    features = active_parameter_policy_execution_features(effective_config)
    normalized_train_type = str(train_type or "").strip().lower()
    if "sd3_reproducible" in effective_config:
        from mikazuki.sd3_full_bf16_scope import sd3_reproducible_blockers

        blockers = sd3_reproducible_blockers(effective_config, train_type=normalized_train_type, component=True)
        if blockers:
            raise ValueError(blockers[0])
    if not features:
        return None

    if features != ("full_bf16",):
        raise ValueError(
            "Parameter Policy execution has no runtime contract for feature "
            f"combination {features!r}."
        )

    if not normalized_train_type:
        raise ValueError(
            "Parameter Policy execution contract requires a non-empty train_type."
        )

    mixed_precision = _full_bf16_mixed_precision(effective_config)
    return ParameterPolicyExecutionContract(
        train_type=normalized_train_type,
        features=("full_bf16",),
        mixed_precision=mixed_precision,
        expected_trainable_parameter_dtype="bfloat16",
        require_live_root_identity=True,
        sd3_reproducible=effective_config.get("sd3_reproducible", False),
    )


def parameter_policy_execution_environment_blockers(
    contract: ParameterPolicyExecutionContract,
    *,
    num_processes: int,
    distributed_type: str,
) -> list[str]:
    """Return runtime-environment blockers for an active execution contract.

    This remains host-side and deliberately accepts normalized runtime facts
    instead of importing Accelerate or reading launcher environment variables.
    """

    if not isinstance(contract, ParameterPolicyExecutionContract):
        raise ValueError(
            "Parameter Policy execution environment requires an execution contract."
        )
    if isinstance(num_processes, bool) or not isinstance(num_processes, int):
        raise ValueError(
            "Parameter Policy execution environment requires num_processes "
            "to be a positive integer."
        )
    if num_processes < 1:
        raise ValueError(
            "Parameter Policy execution environment requires num_processes "
            "to be a positive integer."
        )
    if not isinstance(distributed_type, str) or not distributed_type.strip():
        raise ValueError(
            "Parameter Policy execution environment requires distributed_type "
            "to be a non-empty string."
        )
    normalized_distributed_type = distributed_type.strip().upper()

    blockers: list[str] = []
    if contract.features == ("full_bf16",) and num_processes != 1:
        blockers.append(
            "Parameter Policy full_bf16 execution is currently qualified only "
            "for single-process runtime; multi-process/DDP requires separate "
            f"exact-head CUDA qualification (num_processes={num_processes})."
        )
    if (
        contract.features == ("full_bf16",)
        and normalized_distributed_type != "NO"
    ):
        blockers.append(
            "Parameter Policy full_bf16 execution is currently qualified only "
            "for Accelerate distributed_type=NO; distributed runtimes require "
            "separate exact-head CUDA qualification "
            f"(distributed_type={normalized_distributed_type})."
        )
    return blockers


def _qualification_is_released(
    qualification: ExecutionFeatureQualification | None,
) -> bool:
    return bool(
        qualification is not None
        and qualification.status == "qualified"
        and str(qualification.evidence_case_id or "").strip()
    )


def _qualification_blocker(
    *,
    subject: str,
    qualification: ExecutionFeatureQualification | None,
) -> str | None:
    if qualification is None:
        return f"{subject} has no qualification record; execution remains fail-closed."
    if _qualification_is_released(qualification):
        return None
    if qualification.status == "qualified":
        return (
            f"{subject} is marked qualified but has no evidence_case_id; "
            "execution remains fail-closed."
        )
    return f"{subject} is {qualification.status}: {qualification.reason}"


def _referenced_optimizer_profiles(
    canonical_policy: Mapping[str, Any],
) -> tuple[str, ...]:
    components = canonical_policy.get("components")
    profiles = canonical_policy.get("optimizer_profiles")
    if not isinstance(components, Mapping) or not isinstance(profiles, Mapping):
        raise ValueError(
            "Parameter Policy execution requires a canonical policy with components "
            "and optimizer_profiles mappings."
        )

    referenced: set[str] = set()
    for route in components.values():
        if not isinstance(route, Mapping) or not bool(route.get("train")):
            continue
        primary = route.get("optimizer_profile")
        if primary not in (None, ""):
            referenced.add(str(primary))
        fallback = route.get("fallback_optimizer_profile")
        if fallback not in (None, ""):
            referenced.add(str(fallback))
    return tuple(sorted(referenced, key=str.casefold))


def _full_bf16_optimizer_variant_blocker(
    *,
    optimizer_type: str,
    arguments: Mapping[str, Any],
) -> str | None:
    if optimizer_type != "AdamW":
        return None

    unsupported = sorted(set(arguments).difference(_FULL_BF16_ADAMW_ARGUMENTS))
    if not unsupported:
        return None
    return (
        "Optimizer AdamW full-BF16 qualification does not cover explicit "
        "execution/state variants in args: "
        + ", ".join(unsupported)
        + "."
    )


def parameter_policy_execution_blockers(
    canonical_policy: Mapping[str, Any],
    *,
    train_type: str,
    effective_config: Mapping[str, Any],
    require_assets: bool = True,
    sd3_admission=None,
) -> list[str]:
    """Return execution-feature blockers for one canonical Component policy.

    Inactive features are a strict no-op: when full_bf16 is not enabled, this
    function returns before consulting backend/optimizer qualification metadata.
    """

    try:
        features = active_parameter_policy_execution_features(effective_config)
    except ValueError as exc:
        # Preview/Start must report an actionable blocker, not a crashed API.
        # The direct contract builder still fails closed with ValueError.
        return [str(exc)]
    if "sd3_reproducible" in effective_config:
        from mikazuki.sd3_full_bf16_scope import sd3_reproducible_blockers

        blockers = sd3_reproducible_blockers(
            effective_config, train_type=str(train_type or "").strip().lower(), component=True,
        )
        if blockers:
            return list(blockers)
    if "full_bf16" not in features:
        return []

    try:
        _full_bf16_mixed_precision(effective_config)
    except ValueError as exc:
        return [str(exc)]

    normalized_train_type = str(train_type or "").strip().lower()
    if normalized_train_type == "sd-lora":
        try:
            sd_v2 = _strict_bool(effective_config.get("v2"), field="v2")
        except ValueError as exc:
            return [str(exc)]
        if sd_v2:
            return [
                "SD LoRA full-BF16 D1 qualification currently covers SD1.x only; "
                "SD2.x (--v2) remains pending exact-head CUDA qualification."
            ]

    if normalized_train_type == "sdxl-lora":
        try:
            sdxl_grad_ckpt = _strict_bool(
                effective_config.get("gradient_checkpointing"),
                field="gradient_checkpointing",
            )
        except ValueError as exc:
            return [str(exc)]
        if sdxl_grad_ckpt:
            return [
                "SDXL LoRA Component full-BF16 gradient checkpointing is not "
                "qualified: the inherited trainer may enable base Text Encoder "
                "embeddings outside Parameter Policy ownership."
            ]

    backend_qualification = FULL_BF16_BACKEND_QUALIFICATIONS.get(
        normalized_train_type
    )
    backend_blocker = _qualification_blocker(
        subject=f"backend={normalized_train_type!r} full_bf16",
        qualification=backend_qualification,
    )
    if sd3_admission is not None:
        from mikazuki.parameter_policy_admission import (
            ComponentAdmission, assess_component_training_admission,
        )

        # Only the missing SD3 backend release is advisory for this experiment.
        # Recompute source eligibility. Never trust a caller's status alone.
        if not (
            normalized_train_type == "sd3-lora"
            and require_assets is True
            and type(sd3_admission) is ComponentAdmission
            and sd3_admission.purpose in ("start", "direct_trainer")
            and sd3_admission.status == "experimental_host_candidate"
            and sd3_admission == assess_component_training_admission(
                canonical_policy, train_type=normalized_train_type,
                effective_config=effective_config, purpose=sd3_admission.purpose,
                experimental_ack=True,
            )
        ):
            return ["Invalid experimental SD3 Full-BF16 admission."]
    elif backend_blocker is not None:
        return [backend_blocker]

    if normalized_train_type == "sd3-lora":
        # Always apply model, target and optimizer scope to a live job.
        from mikazuki.sd3_full_bf16_scope import sd3_full_bf16_scope_blockers

        sd3_scope_blockers = sd3_full_bf16_scope_blockers(
            canonical_policy, effective_config, require_assets=require_assets,
        )
        if sd3_scope_blockers:
            return sd3_scope_blockers

    profiles = canonical_policy.get("optimizer_profiles")
    if not isinstance(profiles, Mapping):
        raise ValueError(
            "Parameter Policy execution requires optimizer_profiles to be a mapping."
        )

    blockers: list[str] = []
    for profile_name in _referenced_optimizer_profiles(canonical_policy):
        profile = profiles.get(profile_name)
        if not isinstance(profile, Mapping):
            raise ValueError(
                f"Parameter Policy execution referenced missing/invalid Optimizer "
                f"Profile {profile_name!r}."
            )

        capability = get_optimizer_capability(str(profile.get("type") or ""))
        if capability.component_support != "supported":
            # Baseline Component support owns this blocker.  Do not emit a
            # second feature-specific message for an already-unrunnable profile.
            continue

        qualification = FULL_BF16_OPTIMIZER_QUALIFICATIONS.get(capability.name)
        blocker = _qualification_blocker(
            subject=f"optimizer={capability.name!r} full_bf16",
            qualification=qualification,
        )
        if blocker is not None:
            blockers.append(blocker)
            continue

        arguments = profile.get("args") or {}
        if not isinstance(arguments, Mapping):
            raise ValueError(
                f"Parameter Policy execution Optimizer Profile {profile_name!r}.args "
                "must be a mapping."
            )
        variant_blocker = _full_bf16_optimizer_variant_blocker(
            optimizer_type=capability.name,
            arguments=arguments,
        )
        if variant_blocker is not None:
            blockers.append(variant_blocker)

    return list(dict.fromkeys(blockers))


__all__ = [
    "ExecutionFeatureQualification",
    "PARAMETER_POLICY_EXECUTION_IDENTITY_SCHEMA",
    "PARAMETER_POLICY_EXECUTION_IDENTITY_VERSION",
    "ParameterPolicyExecutionContract",
    "FULL_BF16_BACKEND_QUALIFICATIONS",
    "FULL_BF16_OPTIMIZER_QUALIFICATIONS",
    "FULL_BF16_SD_LORA_EVIDENCE_ID",
    "FULL_BF16_SDXL_LORA_EVIDENCE_ID",
    "FULL_BF16_SHARED_OPTIMIZER_EVIDENCE_ID",
    "active_parameter_policy_execution_features",
    "build_parameter_policy_execution_contract",
    "parameter_policy_execution_blockers",
    "parameter_policy_execution_environment_blockers",
]
