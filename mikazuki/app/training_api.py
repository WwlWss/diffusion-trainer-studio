"""Unified training preview/export/import/launch endpoints."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Literal

import toml
from fastapi import Request
from fastapi.concurrency import run_in_threadpool

import mikazuki.app.api as legacy_api
from mikazuki.anima_effective_config import materialize_anima_launch_side_effects
from mikazuki.anima_runtime import prepare_runtime_trainer
from mikazuki.anima_var_config import VAR_TYPE, VAR_FIELDS, TRAINER as VAR_TRAINER
from mikazuki.app.models import APIResponseFail, APIResponseSuccess
from mikazuki.frontend_training_patch import install_frontend_training_patch
from mikazuki.log import log
from mikazuki.parameter_policy_editor import (
    bootstrap_parameter_policy_editor,
    parameter_policy_editor_metadata,
    parameter_policy_editor_preview,
)
from mikazuki.parameter_policy_admission import ComponentAdmission
from mikazuki.training_config import (
    PAGE_BACKEND_MAP,
    RequestAdmissionIntent,
)
from mikazuki.training_launcher import run_prepared_train
from mikazuki.training_rehydrate import rehydrate_trainer_config
from mikazuki.training_request import (
    decode_training_json,
    decode_training_request,
    materialize_sidecars,
    prepare_request_config,
    validate_prepared_config,
)
from mikazuki.training_schema_overrides import fixed_flux_family_schema, fixed_sd_schema, override_raw_schema
from mikazuki.training_validation import validate_prepared_trainer
from mikazuki.utils import train_utils

install_frontend_training_patch()
legacy_api._fixed_sd_schema = fixed_sd_schema
legacy_api._fixed_flux_family_schema = fixed_flux_family_schema
_original_append_schema = legacy_api._append_schema


def _append_overridden_schema(name, content, lambda_hash):
    return _original_append_schema(name, override_raw_schema(name, content), lambda_hash)


legacy_api._append_schema = _append_overridden_schema
router = legacy_api.router
router.routes[:] = [
    route
    for route in router.routes
    if not (
        getattr(route, "path", None) in {
            "/run", "/training/preview", "/training/export", "/training/rehydrate", "/training/visit-plan/preflight",
        }
        and "POST" in getattr(route, "methods", set())
    )
]


@router.get("/diffsynth/status")
def diffsynth_status(refresh: bool = False) -> APIResponseSuccess:
    # A synchronous FastAPI route runs the isolated probe off the event loop.
    from mikazuki.diffsynth_environment import environment_status

    return APIResponseSuccess(data=environment_status(refresh=refresh))


def _decode_training_admission_request(
    body: bytes,
    *,
    purpose: Literal["preview", "export", "start"],
) -> tuple[str | None, dict, RequestAdmissionIntent]:
    """Decode a nested API envelope and its transient, one-job Start intent.

    The acknowledgement is deliberately outside Trainer config. Only the
    server assigns its origin; Preview/Export always receive a neutral intent.
    Legacy flat and nested payloads remain supported when no control is sent.
    """
    if type(purpose) is not str or purpose not in {"preview", "export", "start"}:
        raise ValueError("Unknown training Admission request purpose.")
    try:
        payload = decode_training_json(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Training request must contain valid UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("训练配置必须是 JSON object。")

    if "config" not in payload or not isinstance(payload.get("config"), dict):
        if "experimental_full_bf16_ack" in payload:
            raise ValueError(
                "Experimental acknowledgement is only accepted as a "
                "top-level field in a nested training request."
            )
        # Preserve the old decoder's flat-payload fallback when a legacy
        # Trainer option happens to be named 'config' but is not an object.
        # An explicit train_type marks the nested API envelope, where a
        # non-object config is malformed and must fail closed.
        if "config" in payload and "train_type" in payload:
            raise ValueError("Nested training request config must be a JSON object.")
        return None, dict(payload), RequestAdmissionIntent()

    raw_config = payload["config"]
    if VAR_FIELDS.intersection(payload):
        raise ValueError("Qwen3.5 参数只能填写在 config 内。")
    if "sd3_reproducible" in payload:
        raise ValueError("sd3_reproducible belongs inside the training config.")
    if {"experimental_full_bf16_ack", "admission_intent", "admission"}.intersection(raw_config):
        raise ValueError(
            "Admission controls are API-owned and cannot be supplied as Trainer config."
        )
    if {"admission_intent", "admission"}.intersection(payload):
        raise ValueError("Admission diagnostics and intent are server-owned fields.")

    page_type = payload.get("train_type")
    if page_type is not None and type(page_type) is not str:
        raise ValueError("Training request train_type must be a string.")

    supplied_ack = payload.get("experimental_full_bf16_ack", False)
    if type(supplied_ack) is not bool:
        raise ValueError("experimental_full_bf16_ack must be a strict boolean.")

    # Preview and Export are intentionally incapable of consuming consent.
    # The positive bit is ignored and not copied into any returned config.
    if purpose != "start" or not supplied_ack:
        intent = RequestAdmissionIntent()
    else:
        intent = RequestAdmissionIntent(True, "webui_start")

    return page_type, dict(raw_config), intent


def _prepared_parameter_policy_preview(prepared) -> dict | None:
    path = prepared.config.get("parameter_policy_config")
    if not path:
        return None

    content = prepared.sidecars.get(str(path))
    if content is None:
        raise RuntimeError(
            "Prepared Component request is missing its host-owned Parameter Policy sidecar."
        )
    try:
        policy = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Prepared Component request contains an invalid Parameter Policy sidecar."
        ) from exc

    return parameter_policy_editor_preview(
        policy,
        prepared.train_type,
        prepared.runtime_blockers,
        **({"condition_type": VAR_TYPE} if prepared.config.get("condition_type") == VAR_TYPE else {}),
    )


def _feature_storage_summary(storage: dict) -> str:
    """Display alternate scopes of the same archive, never add them together."""
    def size(value):
        for unit in ("B", "KiB", "MiB", "GiB"):
            if value < 1024:
                return f"{value:.2f} {unit}"
            value /= 1024
        return f"{value:.2f} TiB"

    archive = storage.get("archive_budget", storage["budget"])
    lines = [f"特征布局 {storage['layout']} · {storage['dtype'].upper()} · 复用已发布清单"]
    if storage["table_verified"]:
        lines.append(f"共享词表已校验 · 每个范围均只计一份 {size(archive['table_bytes'])}")
    scope = " · ".join(
        f"{label} {row['visits']} 次 / {size(row['steady_bytes'])}"
        for label, row in (("完整计划", storage["full"]), ("当前预算", storage["budget"]), ("已有归档", archive))
    )
    lines.append(f"容量估算（各范围独立） · {scope}")
    lines.append(
        f"已有归档去重后 {archive['unique']} 条 · {archive['unique_positions']} 个有效位置"
        f" · H {size(archive['h_bytes'])} · ID、偏移和索引 {size(archive['ids_offsets_and_index'])}"
    )
    if storage["layout"] == "shared-e":
        delta = archive["saved_bytes"]
        lines.append(f"含共享词表，较同范围新建 v1 预计{'节省' if delta >= 0 else '增加'} {size(abs(delta))}")
    else:
        lines[-1] += f" · E {size(archive['e_bytes'])}"
    lines.append(
        f"重建该归档另估临时空间 {size(archive['temporary_bytes'])} · 余量 {size(archive['reserve_bytes'])}"
    )
    return "\n".join(lines)


def _visit_plan_preview(prepared, inspection: dict | None = None) -> dict:
    """Summarize effective options. Only explicit preflight reads the plan."""
    config = prepared.config
    variable = config.get("condition_type") == VAR_TYPE
    if prepared.train_type == "sdxl-finetune":
        tokens = config.get("max_token_length") or 75
        lengths = {"CLIP-L": tokens, "CLIP-bigG": tokens}
        tokenizer = f"CLIP-L / CLIP-bigG 各 {tokens} 个内容 token（{tokens // 75} × 77）"
    elif variable:
        lengths = {"Qwen3.5": config["q35_max_tokens"]}
        tokenizer = f"Qwen3.5 上限 {config['q35_max_tokens']}（含 EOS），短文本保留 512 槽位，超限拒绝"
    else:
        lengths = {"Qwen3": config.get("qwen3_max_token_length", 512), "T5": config.get("t5_max_token_length", 512)}
        tokenizer = f"Qwen3 {lengths['Qwen3']} / T5 {lengths['T5']}"
    latent = "disk" if config.get("cache_latents_to_disk") else "memory" if config.get("cache_latents") else "off"
    cache_dir = None
    cache_summary = f"VAE latent 缓存 {latent}"
    if latent != "off":
        cache_summary += " · 仅缓存本次预算内剩余训练步用到的图像"
    if latent == "disk":
        # Display the parent without resolving or creating an unmounted path.
        cache_dir = config.get("visit_latent_cache_dir") or (
            Path(config.get("output_dir") or ".") / ".visit-latents"
        ).as_posix()
        cache_summary += f"\n缓存目录 {cache_dir} · 训练时检查兼容性，通过后复用"
    values = {
        "train_type": prepared.train_type, "visit_plan_config": config["visit_plan_config"],
        "token_lengths": lengths, "text_encoder_cache": "singleton_unpadded_v1" if variable else "off",
        "latent_cache": latent,
        "latent_cache_scope": "remaining_windows" if latent != "off" else None,
        "visit_latent_cache_dir": cache_dir,
        "train_batch_size": config.get("train_batch_size", 1), "world_size": len(prepared.gpu_ids or []) or 1,
        "gradient_accumulation_steps": config.get("gradient_accumulation_steps", 1),
        "max_train_steps": config.get("max_train_steps"), "checked": inspection is not None,
        "fingerprint": None, "cycle_counts": None, "source_variant": None, "total_visits": None, "budget": None,
        "root_variants": None, "mixed": None,
        **(inspection or {}),
    }
    counts = values["cycle_counts"]
    values["nominal_effective_batch"] = (
        values["world_size"] * values["train_batch_size"] * values["gradient_accumulation_steps"]
    )
    component_ddp = bool(config.get("parameter_policy_config") and values["world_size"] > 1)
    admission = ""
    if component_ddp:
        values["component_ddp"] = {
            "config_supported": not prepared.runtime_blockers,
            "runtime_verified": False,
            "parameter_counts": None,
        }
        support = "配置可用" if not prepared.runtime_blockers else "配置不可用"
        assets = "已核对计划图片" if inspection else "未核对资产"
        admission = f"\nComponent DDP · {support} · {assets} · 参数归属、元素数与进程拓扑待运行时验证"
    cycles = "、".join(f"第 {i} 轮 {n}" for i, n in enumerate(counts, 1)) if counts else "未检查"
    limit = f"上限 {values['max_train_steps']} 步" if values["max_train_steps"] else "遍历一次"
    budget = values["budget"]
    budget_text = "分桶后预算 未检查"
    if budget:
        budget_text = (
            f"每卡 {budget['planned_batches_per_rank']} 批 · 占位 {budget['placeholders']} · "
            f"优化步 {budget['optimizer_steps']} / {budget['full_optimizer_steps']}\n"
            f"有效展示 {budget['scheduled_visits']} / {budget['total_visits']}"
        )
        if budget["truncated"]:
            budget_text += f" · 将提前结束，剩余 {budget['remaining_visits']} 次展示"
        for row in budget["cycles"]:
            budget_text += (
                f"\n第 {row['cycle']} 轮 · 有效展示 {row['scheduled_visits']} / {row['total_visits']}"
                f" · 同步批次 {row['sync_batches']} / {row['full_sync_batches']}"
                f" · 更新窗口 {row['optimizer_steps']} / {row['full_optimizer_steps']}"
                f" · 空 rank 占位 {row['placeholders']}"
            )
    source_line = f"源图版本 {values['source_variant'] or '未检查'} · 展示数 {cycles}"
    mixed = values.get("mixed")
    if mixed:
        lines = []
        root_variants = values.get("root_variants") or {}
        if root_variants:
            lines.append("根版本 " + "，".join(f"{k}={v}" for k, v in root_variants.items()))
        for variant, row in sorted(mixed.get("variants", {}).items()):
            cycle_text = "、".join(f"第 {i} 轮 {n}" for i, n in enumerate(row.get("cycle_visits", []), 1))
            line = f"{variant} 档 · {row.get('visits')} 次（{cycle_text}）"
            if row.get("assets") is None:
                line += " · 唯一资产/桶分布/放大与缩减统计 未核对"
            elif row["assets"] == 0:
                line += " · 唯一资产 0 · 该档没有展示"
            else:
                dims = row.get("bucket_dims_assets") or {}
                top = sorted(dims.items(), key=lambda item: (-item[1], item[0]))[:6]
                dims_text = "、".join(f"{k}×{v}张" for k, v in top) if top else "无"
                line += (
                    f" · 唯一资产 {row['assets']}\n"
                    f"  桶轴 {row.get('bucket_axis_min')}–{row.get('bucket_axis_max')} · 短边最小 "
                    f"{row.get('bucket_short_min')} · 宽高比最大 {row.get('bucket_aspect_max')} · "
                    f"桶面积/文件面积 {row.get('asset_area_ratio')}\n"
                    f"  桶分布（种类 {len(dims)}，前 {len(top)}）{dims_text}\n"
                    f"  二次缩放后放大的资产 {row.get('asset_resized_gt_file')}（{row.get('visit_resized_gt_file')} 次）"
                    f"；桶尺寸改变资产 {row.get('asset_bucket_changed')}；面积缩减>10% 资产 "
                    f"{row.get('asset_area_lt90pct')}（{row.get('visit_area_lt90pct')} 次）"
                )
            lines.append(line)
        for warning in mixed.get("warnings", []):
            lines.append(f"⚠ {warning}")
        if mixed.get("note"):
            lines.append(mixed["note"])
        source_line += "\n" + "\n".join(lines)
    text_features = "冻结塔单条特征 E/H" if variable else "文本缓存 off"
    if variable and inspection:
        costs = inspection["step_costs"]
        maxima = "、".join(str(r["max_M"]) for r in costs["per_rank"])
        text_features += (
            f" 已校验 · 含长文本的更新窗口 {costs['long_windows']} · 各卡最大宽度 {maxima}"
            f"\n调度指纹 {inspection['schedule_fingerprint']} · 实际训练与显存未核验"
        )
        if "feature_storage" in inspection:
            text_features += "\n" + _feature_storage_summary(inspection["feature_storage"])
    values["summary"] = "\n".join((
        f"Visit Plan · {prepared.train_type} · 使用计划原文，不额外抽选、丢词或重复",
        f"计划指纹 {values['fingerprint'] or '未检查'}",
        source_line,
        f"分词长度 {tokenizer} · {text_features} · {cache_summary}",
        f"1 epoch 包含全部轮次 · {limit} · 每卡 batch {values['train_batch_size']} × "
        f"{values['world_size']} 卡 · 梯度累积 {values['gradient_accumulation_steps']}"
        f" · 名义有效 batch {values['nominal_effective_batch']}{admission}",
        budget_text,
    ))
    return values


def _prepared_payload(prepared) -> dict:
    toml_text = toml.dumps(prepared.config)
    if prepared.config.get("visit_plan_config"):
        toml_text = "# Visit Plan · 1 epoch 遍历全部 cycle 一次，max_train_steps 只能限制步数，不能重放。\n" + toml_text
    sidecars = [{"path": path, "content": content} for path, content in prepared.sidecars.items()]
    bundle = {
        "format": "dts-training-bundle-v1",
        "train_type": prepared.train_type,
        "toml": toml_text,
        "sidecars": {path: content for path, content in prepared.sidecars.items()},
    }
    payload = {
        "train_type": prepared.train_type,
        "trainer": prepared.trainer_file,
        "effective_config": prepared.config,
        "toml": toml_text,
        "warnings": prepared.warnings,
        "sidecars": sidecars,
        "bundle": json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
    }
    if prepared.config.get("visit_plan_config"):
        payload["visit_plan"] = _visit_plan_preview(prepared)
    policy_preview = _prepared_parameter_policy_preview(prepared)
    admission = prepared.admission
    if policy_preview is not None:
        if type(admission) is not ComponentAdmission:
            raise RuntimeError(
                "Prepared Component payload requires a first-party typed Admission diagnostic."
            )
        readiness = admission.readiness
        payload["admission"] = {
            "status": admission.status,
            "purpose": admission.purpose,
            "requires_experimental_ack": admission.requires_experimental_ack,
            "host_admissible": admission.host_admissible,
            "evidence_tier": readiness.evidence_tier if readiness is not None else None,
            "warnings": list(admission.warnings),
            "runtime_blockers": list(admission.runtime_blockers),
        }
        payload["runtime_ready"] = policy_preview["runtime_ready"]
        payload["runtime_blockers"] = list(policy_preview["runtime_blockers"])
        payload["parameter_policy_preview"] = {
            "version": policy_preview["version"],
            "train_type": policy_preview["train_type"],
            "profiles": policy_preview["profiles"],
            "components": policy_preview["components"],
        }
    elif admission is not None:
        raise RuntimeError(
            "Standard payload cannot carry a caller-provided Admission diagnostic."
        )
    return payload


def _write_text_atomic(path: str, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, target)


_ALLOWED_BUNDLE_SIDECAR_ROOTS = (
    (Path("config") / "autosave" / "multi-caption").as_posix() + "/",
    (Path("config") / "autosave" / "parameter-policy").as_posix() + "/",
    (Path("config") / "autosave" / "prompts").as_posix() + "/",
)


def _validated_bundle_sidecars(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("Training bundle sidecars 必须是 object。")
    sidecars: dict[str, str] = {}
    for raw_path, raw_content in raw.items():
        path = str(raw_path).replace("\\", "/")
        pure = Path(path)
        if pure.is_absolute() or ".." in pure.parts:
            raise ValueError(f"Training bundle sidecar 路径不安全: {raw_path!r}")
        if not any(path.startswith(prefix) for prefix in _ALLOWED_BUNDLE_SIDECAR_ROOTS):
            raise ValueError(f"Training bundle sidecar 路径不属于 DTS 托管目录: {raw_path!r}")
        if not isinstance(raw_content, str):
            raise ValueError(f"Training bundle sidecar 内容必须是文本: {raw_path!r}")
        expected = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()[:24]
        if pure.stem != expected:
            raise ValueError(
                f"Training bundle sidecar 内容 hash 与路径不匹配: {raw_path!r}"
            )
        sidecars[path] = raw_content
    return sidecars


@router.get("/training/parameter-policy/metadata")
async def parameter_policy_metadata(request: Request):
    try:
        train_type = request.query_params.get("train_type")
        if not train_type:
            raise ValueError("Parameter Policy metadata requires train_type.")
        condition = request.query_params.get("condition_type", "legacy")
        data = parameter_policy_editor_metadata(str(train_type), condition_type=condition)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        return APIResponseFail(message=str(exc), data={"stage": "parameter-policy-metadata"})
    return APIResponseSuccess(message="parameter policy metadata ready", data=data)


@router.post("/training/parameter-policy/bootstrap")
async def bootstrap_parameter_policy(request: Request):
    try:
        page_type, config = decode_training_request(await request.body())
        if not page_type:
            raise ValueError("Parameter Policy bootstrap requires train_type.")
        gui_state = bootstrap_parameter_policy_editor(config, str(page_type))
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        return APIResponseFail(message=str(exc), data={"stage": "parameter-policy-bootstrap"})
    return APIResponseSuccess(
        message="parameter policy bootstrap ready",
        data={"gui_state": gui_state},
    )


@router.post("/training/preview")
async def preview_training_config(request: Request):
    try:
        page_type, config, admission_intent = _decode_training_admission_request(
            await request.body(), purpose="preview",
        )
        prepared = prepare_request_config(
            config, page_type, launch=False,
            admission_intent=admission_intent,
            admission_purpose="preview",
        )
        validate_prepared_config(prepared, False)
        payload = _prepared_payload(prepared)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        return APIResponseFail(message=str(exc), data={"stage": "prepare"})
    return APIResponseSuccess(message="preview ready", data=payload)


@router.post("/training/visit-plan/preflight")
async def preflight_visit_plan(request: Request):
    """Check plan data and configuration without loading models or opening CUDA."""
    try:
        page_type, config, _ = _decode_training_admission_request(await request.body(), purpose="preview")
        prepared = prepare_request_config(config, page_type, launch=False)
        validate_prepared_config(prepared, False)
        if not prepared.config.get("visit_plan_config"):
            raise ValueError("请先选择 Visit Plan 并填写 visit_plan_config。")
        variable = prepared.config.get("condition_type") == VAR_TYPE
        if prepared.runtime_blockers and (variable or len(prepared.gpu_ids or []) > 1):
            raise ValueError("\n".join(prepared.runtime_blockers))
        from mikazuki.visit_plan import preflight

        payload = _prepared_payload(prepared)
        inputs = dict(prepared.config, world_size=payload["visit_plan"]["world_size"])
        if variable:
            inspection = await _variable_preflight(prepared)
        else:
            inspection = await run_in_threadpool(preflight, inputs, prepared.train_type, inspect_images=True)
        payload["visit_plan"] = _visit_plan_preview(prepared, inspection)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return APIResponseFail(message=str(exc), data={"stage": "visit-plan-preflight"})
    return APIResponseSuccess(message="Visit Plan 预检完成", data=payload)


async def _variable_preflight(prepared) -> dict:
    """Use the trainer's read-only checks with the exact unsaved GUI policy."""
    from tools.anima_var_train import preflight

    if prepared.trainer_file != VAR_TRAINER or prepared.train_type != "anima-finetune":
        raise ValueError("可变长度模式必须使用 Anima 专用训练入口。")
    path = prepared.config["parameter_policy_config"]
    return await run_in_threadpool(
        preflight, prepared.config, policy=json.loads(prepared.sidecars[path]),
        world_size=len(prepared.gpu_ids or []) or 1,
    )


@router.post("/training/export")
async def export_training_config(request: Request):
    try:
        page_type, config, admission_intent = _decode_training_admission_request(
            await request.body(), purpose="export",
        )
        prepared = prepare_request_config(
            config, page_type, launch=False,
            admission_intent=admission_intent,
            admission_purpose="export",
        )
        validate_prepared_config(prepared, False)
        payload = _prepared_payload(prepared)
        materialize_sidecars(prepared.sidecars)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return APIResponseFail(message=str(exc), data={"stage": "export"})
    return APIResponseSuccess(message="export ready", data=payload)


@router.post("/training/rehydrate")
async def rehydrate_training_config(request: Request):
    try:
        page_type, effective = decode_training_request(await request.body())
        if not page_type:
            raise ValueError("导入 Trainer TOML 时必须提供当前页面 train_type。")
        if effective.get("format") == "dts-training-text-v1":
            if (set(effective) != {"format", "kind", "text"} or not isinstance(effective["text"], str)
                    or effective["kind"] not in ("json", "toml")):
                raise ValueError("训练配置需要完整的 TOML 或 JSON 文件内容。")
            text = effective["text"].removeprefix("\ufeff")
            effective = decode_training_json(text.encode()) if effective["kind"] == "json" else toml.loads(text)
            if not isinstance(effective, dict):
                raise ValueError("导入的训练配置必须为 object。")
        sidecars = None
        if effective.get("format") == "dts-training-bundle-v1":
            bundle = effective
            if VAR_FIELDS.intersection(bundle):
                raise ValueError("训练包内的 Qwen3.5 参数只能保存在 Trainer TOML 中。")
            bundle_train_type = str(bundle.get("train_type") or "")
            bundle_backend = str(PAGE_BACKEND_MAP.get(bundle_train_type, bundle_train_type))
            page_backend = str(PAGE_BACKEND_MAP.get(str(page_type), str(page_type)))
            if bundle_backend and bundle_backend != page_backend:
                raise ValueError(
                    f"Training bundle backend={bundle_backend!r}，不能导入当前 backend={page_backend!r} 页面。"
                )
            toml_text = bundle.get("toml")
            if not isinstance(toml_text, str):
                raise ValueError("Training bundle 缺少 toml 文本。")
            sidecars = _validated_bundle_sidecars(bundle.get("sidecars", {}))
            effective = toml.loads(toml_text)
            if page_backend == "anima-finetune" and effective.get("visit_plan_config"):
                # A portable bundle must not silently fall back to a policy
                # from another local task, or drop an orphaned sidecar.
                policy_files = {key for key in sidecars if key.startswith("config/autosave/parameter-policy/")}
                referenced = effective.get("parameter_policy_config")
                if policy_files != ({referenced} if referenced else set()):
                    raise ValueError("Visit Plan bundle 中的 parameter_policy_config 必须引用唯一匹配的策略文件。")
        gui_state = rehydrate_trainer_config(effective, str(page_type), sidecars=sidecars)
        if sidecars is not None:
            # Import is the one place where unpacking a portable bundle is an
            # explicit user action. Materialize only validated DTS-owned
            # content-addressed paths so generated prompt sidecars are portable
            # too; Preview remains side-effect free.
            materialize_sidecars(sidecars)
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        return APIResponseFail(message=str(exc), data={"stage": "rehydrate"})
    return APIResponseSuccess(message="rehydrate ready", data={"gui_state": gui_state})


@router.post("/run")
async def create_toml_file(request: Request):
    run_id = uuid.uuid4().hex
    toml_path = os.path.join(os.getcwd(), "config", "autosave", f"{run_id}.toml")
    try:
        page_type, config, admission_intent = _decode_training_admission_request(
            await request.body(), purpose="start",
        )
        prepared = prepare_request_config(
            config, page_type, launch=True, toml_path=toml_path,
            admission_intent=admission_intent,
            admission_purpose="start",
        )
        # Both features can require a staged Anima runtime. Do not create
        # the runtime or output folders until asset checks have succeeded.
        component_start = bool(prepared.config.get("parameter_policy_config") or prepared.config.get("visit_plan_config"))
        launch_options = {}
        if component_start:
            validate_prepared_config(prepared, True, check_trainer=False)
            multi = (prepared.train_type == "anima-finetune" and prepared.config.get("parameter_policy_config")
                     and prepared.config.get("visit_plan_config") and len(prepared.gpu_ids or []) > 1)
            if multi:
                launch_options["anima_ddp_world_size"] = len(prepared.gpu_ids)
            if prepared.config.get("condition_type") == VAR_TYPE:
                await _variable_preflight(prepared)
            else:
                if multi:
                    from mikazuki.visit_plan import preflight

                    await run_in_threadpool(preflight, prepared.config, prepared.train_type, inspect_images=False)
                prepare_runtime_trainer(prepared)
            validate_prepared_trainer(prepared)
            materialize_anima_launch_side_effects(prepared.config, prepared.train_type)
        else:
            # Preserve the Standard-mode launch ordering.
            prepare_runtime_trainer(prepared)
            validate_prepared_config(prepared, True)
        materialize_sidecars(prepared.sidecars)
        _write_text_atomic(toml_path, toml.dumps(prepared.config))
    except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
        log.error(f"Training config preparation failed: {exc}")
        return APIResponseFail(message=str(exc))

    train_dir = prepared.config.get("train_data_dir")
    threads = 8 if train_dir and len(train_utils.get_total_images(train_dir)) > 200 else 2
    result = run_prepared_train(
        toml_path,
        prepared.trainer_file,
        prepared.gpu_ids,
        threads,
        page_train_type=str(page_type or prepared.train_type),
        run_id=run_id,
        admission_intent=prepared.admission_intent,
        **launch_options,
    )
    if result.status == "success" and prepared.warnings:
        result.data = dict(result.data or {})
        result.data["warnings"] = prepared.warnings
    return result
