"""Request-level helpers shared by preview, export, rehydrate and launch."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import mikazuki.app.api as legacy_api
from mikazuki.multi_caption_config import build_multi_caption_sidecar
from mikazuki.parameter_policy import build_parameter_policy_sidecar, parameter_policy_runtime_blockers
from mikazuki.parameter_policy_admission import (
    ComponentAdmission, assess_component_training_admission,
)
from mikazuki.parameter_policy_editor import normalize_parameter_policy_editor_state
from mikazuki.parameter_policy_matrix import (
    PARAMETER_POLICY_RUNTIME_TRAIN_TYPES,
    parameter_policy_gpu_selection_blockers,
)
from mikazuki.training_config import (
    PAGE_BACKEND_MAP, RequestAdmissionIntent, prepare_training_config,
)
from mikazuki.training_gui_args import parse_ui_custom_params
from mikazuki.training_validation import validate_prepared_config
from mikazuki.utils import train_utils


_PROMPT_DIR = Path("config") / "autosave" / "prompts"
_HOST_PROMPT_KEYS = {
    "positive_prompts", "negative_prompts", "sample_width", "sample_height",
    "sample_cfg", "sample_seed", "sample_steps", "randomly_choice_prompt",
    "prompt_file", "sample_flow_shift",
}
_PROMPT_FLAGS = ("--n", "--s", "--l", "--d", "--w", "--h")

# Step 6F owns the opened backend allow-list in parameter_policy_matrix.py.
# Feature-specific compatibility checks remain fail-closed after this global
# backend gate opens.


def decode_training_json(body: bytes):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"重复的训练配置字段 {key}。")
            obj[key] = value
        return obj

    return json.loads(body.decode("utf-8"), object_pairs_hook=unique)


def decode_training_request(body: bytes) -> tuple[str | None, dict]:
    payload = decode_training_json(body)
    if not isinstance(payload, dict):
        raise ValueError("训练配置必须是 JSON object。")
    if isinstance(payload.get("config"), dict):
        from mikazuki.anima_var_config import VAR_FIELDS
        if VAR_FIELDS.intersection(payload):
            raise ValueError("Qwen3.5 参数只能填写在 config 内。")
        return payload.get("train_type"), dict(payload["config"])
    return None, dict(payload)


def _page_backend(page_type: str | None, config: dict) -> str:
    return str(PAGE_BACKEND_MAP.get(page_type or "", page_type) or config.get("model_train_type") or "sd-lora")


def _content_addressed_prompt_path(content: str) -> str:
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:24]
    return (_PROMPT_DIR / f"{digest}.txt").as_posix()


def _stage_prompt(content: str, sidecars: dict[str, str]) -> str:
    if not content.endswith("\n"):
        content += "\n"
    path = _content_addressed_prompt_path(content)
    sidecars[path] = content
    return path


def _apply_flow_shift(content: str, flow_shift: object) -> str:
    if flow_shift in (None, ""):
        return content
    try:
        value = float(flow_shift)
    except (TypeError, ValueError) as exc:
        raise ValueError("Anima: sample_flow_shift 必须是有效数字。") from exc
    rewritten: list[str] = []
    for line in content.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        newline = line[len(stripped):]
        if stripped and not stripped.lstrip().startswith("#") and " --fs " not in stripped:
            stripped = f"{stripped} --fs {value:g}"
        rewritten.append(stripped + newline)
    return "".join(rewritten) if rewritten else content


def _choose_random_prompt(config: dict) -> str:
    train_data_dir = str(config.get("train_data_dir") or "").strip()
    if not train_data_dir:
        raise ValueError("随机预览 Prompt 需要 train_data_dir；dataset_config 模式请使用 Prompt 文件或固定 Prompt。")
    root = Path(train_data_dir)
    if not root.is_dir():
        raise ValueError(f"随机预览 Prompt 的训练目录不存在: {train_data_dir}")
    subdirs = sorted(path for path in root.iterdir() if path.is_dir())
    if len(subdirs) != 1:
        raise ValueError("随机预览 Prompt 要求 train_data_dir 下恰好一个数据子目录。")
    txt_files = sorted(subdirs[0].glob("*.txt"))
    if not txt_files:
        raise ValueError("随机预览 Prompt 找不到 caption txt 文件。")
    try:
        seed = int(config.get("sample_seed", 2333))
    except (TypeError, ValueError):
        seed = 2333
    return random.Random(seed).choice(txt_files).read_text(encoding="utf-8")


def prepare_prompt_fields(config: dict, page_type: str | None) -> tuple[dict[str, str], list[str]]:
    """Compile host prompt controls into a stable logical trainer prompt file.

    Preview never writes. Export/Start later materialize the same content-addressed
    sidecar, so all surfaces expose an identical ``sample_prompts`` value.
    """
    sidecars: dict[str, str] = {}
    warnings: list[str] = []
    raw_preview = config.pop("enable_preview", False)
    preview_enabled = raw_preview.strip().lower() in {"1", "true", "yes", "on"} if isinstance(raw_preview, str) else bool(raw_preview)
    backend = _page_backend(page_type, config)
    is_anima = backend in {"anima-lora", "anima-finetune"}
    flow_shift = config.get("sample_flow_shift") if is_anima else None
    prompt_file = str(config.get("prompt_file") or "").strip()

    if not preview_enabled and not prompt_file and "sample_prompts" not in config:
        for key in _HOST_PROMPT_KEYS:
            config.pop(key, None)
        return sidecars, warnings

    if prompt_file:
        config.pop("prompt_file", None)
        config.pop("sample_flow_shift", None)
        if flow_shift not in (None, "") and prompt_file.lower().endswith(".txt"):
            if os.path.isfile(prompt_file):
                content = _apply_flow_shift(Path(prompt_file).read_text(encoding="utf-8"), flow_shift)
                config["sample_prompts"] = _stage_prompt(content, sidecars)
            else:
                config["sample_prompts"] = prompt_file
                warnings.append("Prompt 文件尚不存在；Anima Flow Shift 会在文件可读取后编译到派生 Prompt。")
        else:
            config["sample_prompts"] = prompt_file
        for key in _HOST_PROMPT_KEYS - {"prompt_file", "sample_flow_shift"}:
            config.pop(key, None)
        return sidecars, warnings

    # Legacy basic-LoRA stores either an inline prompt line or a file path in
    # sample_prompts. Inline text must become a real sidecar because trainers
    # interpret sample_prompts as a filename.
    if "positive_prompts" not in config and "sample_prompts" in config:
        raw = config.get("sample_prompts")
        config.pop("sample_flow_shift", None)
        if isinstance(raw, str) and any(flag in raw for flag in _PROMPT_FLAGS):
            content = _apply_flow_shift(raw, flow_shift) if is_anima else raw
            config["sample_prompts"] = _stage_prompt(content, sidecars)
        return sidecars, warnings

    if not any(key in config for key in _HOST_PROMPT_KEYS - {"prompt_file"}):
        config.pop("sample_flow_shift", None)
        return sidecars, warnings

    positive = config.get("positive_prompts")
    if config.get("randomly_choice_prompt"):
        positive = _choose_random_prompt(config)
    positive = "" if positive is None else positive
    negative = config.get("negative_prompts", "")
    width = config.get("sample_width", 512)
    height = config.get("sample_height", 512)
    cfg = config.get("sample_cfg", 7)
    seed = config.get("sample_seed", 2333)
    steps = config.get("sample_steps", 24)
    content = f"{positive} --n {negative}  --w {width} --h {height} --l {cfg} --s {steps} --d {seed}"
    if is_anima and flow_shift not in (None, ""):
        content = _apply_flow_shift(content, flow_shift)
    config["sample_prompts"] = _stage_prompt(content, sidecars)
    for key in _HOST_PROMPT_KEYS:
        config.pop(key, None)
    return sidecars, warnings


def materialize_sidecars(sidecars: dict[str, str]) -> None:
    for raw_path, content in sidecars.items():
        path = Path(raw_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)


def prepare_request_config(
    config: dict,
    page_type: str | None,
    stamp: str | None = None,
    launch: bool = False,
    toml_path: str | None = None,
    *,
    materialize: bool = False,
    admission_intent: RequestAdmissionIntent | None = None,
    admission_purpose: str | None = None,
):
    """Compile effective Trainer config and request-scoped Host admission.

    Only a per-job SD3 experiment may proceed through the independent
    scope, asset and runtime guards with explicit Start consent.
    """
    del stamp
    if not isinstance(config, dict):
        raise ValueError("Request training config must be a dictionary.")
    if type(launch) is not bool:
        raise ValueError("Request launch must be a real boolean.")
    if type(materialize) is not bool:
        raise ValueError("Request materialize must be a real boolean.")
    if admission_purpose is None:
        admission_purpose = "start" if launch else "preview"
    if (
        type(admission_purpose) is not str
        or admission_purpose not in {"preview", "export", "start"}
        or (admission_purpose == "start") != launch
    ):
        raise ValueError("Request admission purpose does not match launch intent.")
    # Legacy Start and explicit Export may deliberately write sidecars.
    # Preview is strictly model-free and MUST reject a write instruction
    # before config normalization or any Standard launch preparation.
    if admission_purpose == "preview" and materialize:
        raise ValueError("Preview cannot materialize sidecars.")
    if admission_intent is None:
        admission_intent = RequestAdmissionIntent()
    elif type(admission_intent) is not RequestAdmissionIntent:
        raise ValueError("Request admission intent must be a typed, per-job intent.")

    # An acknowledgement must come from the future, dedicated control plane,
    # never from Trainer arguments, raw GUI data or custom TOML overrides.
    # Perform this inspection before any launch-time normalization or staging.
    reserved = frozenset((
        "experimental_full_bf16_ack", "admission_intent", "admission",
    ))
    custom_overrides = parse_ui_custom_params(config.get("ui_custom_params"))
    nested_overrides = config.get("__ui_custom_overrides")
    from mikazuki.anima_var_config import validate_condition_request

    validate_condition_request(config, _page_backend(page_type, config), custom_overrides)
    if nested_overrides is not None:
        if not isinstance(nested_overrides, dict):
            raise ValueError("__ui_custom_overrides 必须为 object。")
        validate_condition_request(config, _page_backend(page_type, config), nested_overrides)
    if (
        reserved.intersection(config)
        or reserved.intersection(custom_overrides)
        or (isinstance(nested_overrides, dict)
            and reserved.intersection(nested_overrides))
    ):
        raise ValueError(
            "experimental_full_bf16_ack / admission_intent are Host-owned "
            "per-job controls; Trainer config and ui_custom_params cannot set them."
        )

    from mikazuki.diffsynth_standard import TRAIN_TYPES as DIFFSYNTH_TYPES

    # Validate before any legacy editor, prompt or custom override can discard fields.
    if (page_type or config.get("model_train_type")) in DIFFSYNTH_TYPES:
        if admission_intent.experimental_full_bf16_ack:
            raise ValueError("Experimental Full-BF16 acknowledgement requires Component mode.")
        prepared = prepare_training_config(
            config, page_train_type=page_type, resolve_backend=legacy_api.resolve_training_backend,
        )
        prepared.admission_intent = RequestAdmissionIntent()
        return prepared

    train_utils.fix_config_types(config)
    using_plan = config.get("dataset_source") == "visit_plan" or (
        not config.get("dataset_source") and "visit_plan_config" in config
    )
    if using_plan:
        if str(config.get("caption_mode") or "standard").lower() not in {"standard", "off"}:
            raise ValueError("Visit Plan 不支持 caption_mode=multi，请关闭 Multi-Caption。")
        if config.get("enable_preview") and config.get("randomly_choice_prompt"):
            raise ValueError("Visit Plan 不能通过 randomly_choice_prompt 抽取目录 TXT，请改用固定预览 Prompt。")
    normalize_parameter_policy_editor_state(config)
    policy_path, policy_sidecars, policy = build_parameter_policy_sidecar(config, page_type)
    if policy is None and admission_intent.experimental_full_bf16_ack:
        # Standard Start can already have launch-time staging in its compiler.
        # Reject inappropriate consent *before* invoking that compiler.
        raise ValueError("Experimental Full-BF16 acknowledgement requires Component mode.")
    multi_path, multi_sidecars, _multi_policy = build_multi_caption_sidecar(config, page_type)
    # Inspect Trainer tables after extracting editor dictionaries. Optimizer
    # profile names can legitimately match a Trainer option. Reject Standard
    # opt-ins before launch can stage files, respecting custom TOML precedence.
    from mikazuki.training_rehydrate import check_component_trainer_tables, checked_sd3_overrides

    overrides = checked_sd3_overrides(config, custom_overrides, component=policy is not None)
    if policy is None and overrides.get("sd3_reproducible", config.get("sd3_reproducible")) is True:
        raise ValueError("sd3_reproducible requires SD3.5 Medium Component Full-BF16.")
    sidecars, prompt_warnings = prepare_prompt_fields(config, page_type)

    # Component requests intentionally stay side-effect free here even for
    # Start. Step 6F evaluates all runtime blockers first; launch-only Anima
    # materialization/finalization happens later in the API after read-only
    # asset validation succeeds.
    effective_launch = launch and policy is None and not using_plan
    prepared = prepare_training_config(
        config,
        page_train_type=page_type,
        resolve_backend=legacy_api.resolve_training_backend,
        launch=effective_launch,
        toml_path=toml_path,
    )
    if "sd3_reproducible" in prepared.config:
        from mikazuki.sd3_full_bf16_scope import sd3_reproducible_blockers

        problems = sd3_reproducible_blockers(
            prepared.config, train_type=prepared.train_type, component=policy is not None,
        )
        if problems:
            raise ValueError(problems[0])
    # A TOML section can shadow any value used for admission once the
    # Trainer flattens it, even when reproducible mode is off or absent.
    if policy is not None:
        check_component_trainer_tables(prepared.config)

    effective_policy_path = prepared.config.get("parameter_policy_config")
    if policy_path is None and effective_policy_path not in (None, ""):
        raise ValueError("parameter_policy_config 是 DTS 托管字段，不能通过 ui_custom_params 手工注入。")
    if policy_path is not None and effective_policy_path != policy_path:
        raise ValueError("parameter_policy_config 是 DTS 托管字段，不能通过 ui_custom_params 覆盖。")

    effective_multi_path = prepared.config.get("multi_caption_config")
    if multi_path is None and effective_multi_path not in (None, ""):
        raise ValueError("multi_caption_config 是 DTS 托管字段，不能通过 ui_custom_params 手工注入。")
    if multi_path is not None and effective_multi_path != multi_path:
        raise ValueError("multi_caption_config 是 DTS 托管字段，不能通过 ui_custom_params 覆盖。")
    if reserved.intersection(prepared.config):
        raise ValueError(
            "experimental_full_bf16_ack / admission_intent cannot appear in "
            "the normalized Trainer config."
        )

    prepared.sidecars.update(policy_sidecars)
    prepared.sidecars.update(multi_sidecars)
    prepared.sidecars.update(sidecars)
    prepared.warnings.extend(prompt_warnings)

    # Every invocation begins with a *new* neutral intent. Preview/Export may
    # be given a UI intent by a future caller, but MUST NOT consume or retain
    # its positive acknowledgement, including in any portable sidecar.
    prepared.admission_intent = RequestAdmissionIntent()
    if policy is not None:
        explicit_start_ack = (
            launch and admission_purpose == "start"
            and admission_intent.experimental_full_bf16_ack
        )
        admission = assess_component_training_admission(
            policy,
            train_type=prepared.train_type,
            effective_config=prepared.config,
            purpose=admission_purpose,
            experimental_ack=explicit_start_ack,
        )
        if type(admission) is not ComponentAdmission:
            raise ValueError(
                "Request requires a first-party typed ComponentAdmission "
                "diagnostic, never None or a caller-provided permission."
            )
        prepared.admission = admission
        if explicit_start_ack:
            if admission.status in {"inactive", "legacy_approved"}:
                raise ValueError(
                    "Experimental Full-BF16 acknowledgement is only valid "
                    "for a nonqualified, source-audited Component candidate."
                )
            # Preserve genuine per-request acknowledgement only for the
            # audited *candidate* state. Never carry consent when blocked.
            if admission.status == "experimental_host_candidate":
                prepared.admission_intent = admission_intent

        # Step 6F recomputes eligibility independently of the UI classification.
        sd3_experiment = (
            prepared.train_type == "sd3-lora" and explicit_start_ack
            and admission.status == "experimental_host_candidate"
        )
        legacy_blockers = parameter_policy_runtime_blockers(
            policy,
            train_type=prepared.train_type,
            effective_config=prepared.config,
            integrated_train_types=PARAMETER_POLICY_RUNTIME_TRAIN_TYPES,
            # Preview/Export are model-free; Start uses the original launch
            # intent (effective_launch is deliberately false for Components).
            require_assets=launch,
            **({"experimental_ack": True} if sd3_experiment else {}),
        )
        if (prepared.train_type == "anima-finetune" and isinstance(prepared.gpu_ids, (list, tuple))
                and len(prepared.gpu_ids) > 1):
            gpu_blockers = parameter_policy_gpu_selection_blockers(
                prepared.gpu_ids, train_type=prepared.train_type,
                policy=policy, effective_config=prepared.config,
            )
        else:
            gpu_blockers = parameter_policy_gpu_selection_blockers(prepared.gpu_ids)
        # Typed source errors must also appear in Preview's comprehensive
        # runtime diagnostics. Preserve all old diagnostic ordering and
        # de-duplicate by exact text, never by searching for "pending".
        blockers = list(dict.fromkeys(
            [*legacy_blockers, *gpu_blockers, *admission.runtime_blockers]
        ))
        prepared.runtime_blockers.extend(blockers)
        if launch:
            if admission.status in {"blocked", "ack_required"}:
                # Reject independently of legacy Step 6F, but preserve its
                # existing user-visible first error whenever it is present
                # (including historical full_bf16 pending diagnostics).
                # If the old gate ever omits the error, the first-party
                # typed reason still fails the request closed.
                raise ValueError(
                    legacy_blockers[0] if legacy_blockers
                    else admission.runtime_blockers[0]
                )
            if admission.status == "experimental_host_candidate" and not sd3_experiment:
                raise ValueError(
                    "QG-2-A2 and QG-2-B admission transport and Direct "
                    "Trainer verification are still HOLD; experimental "
                    "Host candidacy cannot authorize Start."
                )
        # Preserve the exact historical Step 6F early-Start gate after the
        # new independent typed decision. Old B904 source/ordering contract
        # explicitly checks this guard appears before sidecar materialization.
        if launch and blockers:
            raise ValueError(blockers[0])
    if materialize:
        materialize_sidecars(prepared.sidecars)
    return prepared


__all__ = [
    "decode_training_request", "materialize_sidecars", "prepare_prompt_fields",
    "prepare_request_config",
    "validate_prepared_config",
]
