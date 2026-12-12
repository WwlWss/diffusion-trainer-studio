"""Host guards for the full trainers and staged Anima, without an experimental CLI."""

from __future__ import annotations

from mikazuki.direct_trainer_admission_intent import (
    DirectTrainerAdmissionIntent,
    extract_direct_trainer_admission_intent,
)
from mikazuki.parameter_policy_admission import (
    DirectTrainerAdmissionSnapshot,
    prepare_direct_trainer_admission,
)
from mikazuki.parameter_policy_runtime_bools import require_component_runtime_booleans


def _check(args, train_type: str, intent: DirectTrainerAdmissionIntent) -> DirectTrainerAdmissionSnapshot:
    config = vars(args)
    if {"admission", "admission_intent", "admission_snapshot"}.intersection(config):
        raise ValueError("Admission controls cannot be supplied in trainer configuration.")
    snapshot = prepare_direct_trainer_admission(
        args.parameter_policy_config,
        train_type=train_type,
        effective_config=config,
        admission_intent=intent,
    )
    if snapshot.experimental_ack or snapshot.admission.status not in ("inactive", "legacy_approved"):
        raise ValueError(
            "Direct Trainer Admission is held: " + snapshot.admission.status
            + "; " + "; ".join(snapshot.admission.runtime_blockers)
        )
    return snapshot


def begin(args, *, train_type: str) -> tuple[DirectTrainerAdmissionIntent, DirectTrainerAdmissionSnapshot]:
    """Capture the invocation once, before dataset, tokenizer or model work."""
    intent = extract_direct_trainer_admission_intent(args)
    return intent, _check(args, train_type, intent)


def after_normalization(
    args, initial: DirectTrainerAdmissionSnapshot, intent: DirectTrainerAdmissionIntent,
) -> DirectTrainerAdmissionSnapshot:
    """Bind the effective args after stock resolution, seed and cache normalization."""
    require_component_runtime_booleans(vars(args), train_type=initial.train_type)
    snapshot = _check(args, initial.train_type, intent)
    if (snapshot.policy_hash != initial.policy_hash
            or snapshot.experimental_ack != initial.experimental_ack
            or snapshot.admission != initial.admission):
        raise ValueError("Direct Trainer Admission changed during argument normalization.")
    return snapshot


def verify_before_apply(
    args, snapshot: DirectTrainerAdmissionSnapshot, intent: DirectTrainerAdmissionIntent,
) -> None:
    """Check all frozen fields again before attaching Anima adapters to the model."""
    if _check(args, snapshot.train_type, intent) != snapshot:
        raise ValueError("Direct Trainer Pre-Apply Admission snapshot identity mismatch.")
