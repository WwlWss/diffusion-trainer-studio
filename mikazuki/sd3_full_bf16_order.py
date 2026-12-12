"""Resume contract for the single-process SD3 Component Full-BF16 experiment."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import secrets


ORDER_FILE = "dts_sd3_data_order.json"


def resolve_order_seed(seed: int | None, resume: str | None) -> int:
    """Choose the seed before cache generation. Never guess a legacy resume order."""
    if resume:
        saved = read_order(resume)
        if seed is not None and seed != saved["seed"]:
            raise ValueError("SD3 Full-BF16 resume seed does not match the checkpoint.")
        return saved["seed"]
    return secrets.randbits(32) if seed is None else seed


def read_order(directory) -> dict:
    try:
        value = json.loads((Path(directory) / ORDER_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"SD3 Full-BF16 resume requires a valid {ORDER_FILE}. "
            "Start a new run for checkpoints without a verified data order."
        ) from exc
    if (not isinstance(value, dict) or value.get("schema") != "dts.sd3.bucket-order.v1"
            or type(value.get("seed")) is not int or not 0 <= value["seed"] < 2**32):
        raise ValueError("Invalid SD3 Full-BF16 checkpoint data order.")
    return value


def check_accumulation(batches: int, accumulation: int) -> None:
    if (type(batches) is not int or batches <= 0 or type(accumulation) is not int
            or accumulation not in (1, 2) or batches % accumulation):
        raise ValueError(
            f"SD3 Full-BF16 requires complete accumulation groups, got "
            f"{batches} batches with gradient_accumulation_steps={accumulation}."
        )


def bind_order(group, *, seed: int, accumulation: int, resume: str | None) -> dict:
    """Bind the ordered, repeated bucket keys and captions before the first shuffle.

    The dataset builder already created the epoch-zero buckets. Digest the
    actual index layout as well as the samples, independently of RNG calls
    made by logging or dataset construction.
    """
    check_accumulation(len(group), accumulation)
    if len(group.datasets) != 1:
        raise ValueError("SD3 Full-BF16 requires one fixed-resolution training dataset.")
    dataset = group.datasets[0]
    if dataset.current_epoch != 0:
        raise ValueError("SD3 Full-BF16 requires an unconsumed training dataset.")
    dataset.set_seed(seed)
    digest = hashlib.sha256()
    for index in dataset.buckets_indices:
        if index.bucket_batch_size != 1:
            raise ValueError("SD3 Full-BF16 requires dataset batch size 1.")
        key = dataset.bucket_manager.buckets[index.bucket_index][index.batch_index]
        info = dataset.image_data[key]
        # Keep paths out of the sidecar. This binds sampling order, not model
        # or image contents, which the qualification manifest hashes separately.
        row = [index.bucket_index, index.batch_index, str(key), info.caption]
        digest.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    contract = {
        "schema": "dts.sd3.bucket-order.v1",
        "seed": seed,
        "batches": len(group),
        "accumulation": accumulation,
        "order_sha256": digest.hexdigest(),
    }
    if resume and read_order(resume) != contract:
        raise ValueError("SD3 Full-BF16 resume dataset order, captions or geometry changed.")
    return contract


def check_accelerator(accelerator, contract: dict) -> None:
    # Accelerate can override the requested value via the process environment.
    if (accelerator.num_processes != 1
            or accelerator.gradient_accumulation_steps != contract["accumulation"]):
        raise ValueError("SD3 Full-BF16 effective process count or gradient accumulation changed.")


def register_order_hooks(accelerator, dataloader, contract: dict) -> None:
    check_accelerator(accelerator, contract)
    check_accumulation(len(dataloader), contract["accumulation"])
    if len(dataloader) != contract["batches"]:
        raise ValueError("SD3 Full-BF16 prepared dataloader geometry changed.")

    def save_hook(models, weights, output_dir):
        path = Path(output_dir) / ORDER_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(contract, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def load_hook(models, input_dir):
        if read_order(input_dir) != contract:
            raise ValueError("SD3 Full-BF16 data order changed before checkpoint load.")

    accelerator.register_save_state_pre_hook(save_hook)
    accelerator.register_load_state_pre_hook(load_hook)


def validate_progress(directory, progress: dict) -> None:
    """Check both independent state records before Accelerate loads tensors."""
    try:
        cursor = json.loads((Path(directory) / "dts_sd3_resume_progress.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("Missing or malformed SD3 progress.") from exc
    step = cursor.get("completed_optimizer_steps") if isinstance(cursor, dict) else None
    if type(step) is not int or step < 1:
        raise ValueError("SD3 completed optimizer steps must be a positive integer.")
    profiles = progress.get("optimizer_profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("Missing SD3 optimizer progress.")
    for name, profile in profiles.items():
        steps = profile.get("step_values") if isinstance(profile, dict) else None
        if steps != [step] or type(steps[0]) is not int:
            raise ValueError(f"SD3 optimizer {name} progress disagrees with the training cursor.")
    check_scheduler_clock(progress.get("scheduler"), step)


def check_scheduler_clock(clock, step: int) -> None:
    # LambdaLR performs its initialization step when constructed.
    if (not isinstance(clock, dict)
            or type(clock.get("step_count")) is not int
            or type(clock.get("last_epoch")) is not int
            or clock["step_count"] != step + 1 or clock["last_epoch"] != step):
        raise ValueError("SD3 scheduler progress disagrees with completed optimizer steps.")
