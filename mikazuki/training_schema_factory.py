"""Pure schema specialization helpers for backend-specific training pages.

The shipped frontend is an old prebuilt VuePress/Schemastery application. Its
form state is reused while navigating between training pages. Backend selector
fields therefore must not remain in the rendered schema: a stale value from the
previous page can make Schemastery reject the new page before the request ever
reaches the Python backend.

The helpers below use fixed discriminator values only while pruning conditional
unions. They then remove those discriminator fields entirely. The page's outer
``train_type`` is the routing source of truth, and the backend materializes any
trainer values (such as Flux ``model_type``) into the final effective config.

One important subtlety: a union branch can be constrained both by a page routing
key and by a second, user-controlled guard. For example an Anima full page may
contain a branch guarded by ``model_type=anima`` *and*
``train_qwen3_text_encoder=true``. Specialization may reject branches that
conflict with the page, but it must not turn that second guard into an
unconditional requirement by discarding the union fallback.
"""

from __future__ import annotations

import json
from typing import Any


def diffsynth_schema(train_type: str) -> str:
    """Emit just the controls consumed by the fixed image training entry point."""
    model, _, mode = train_type.rpartition("-")
    if model not in {"moss-image", "krea2"} or mode not in {"lora", "finetune"}:
        raise ValueError(f"Unsupported DiffSynth training page: {train_type}")
    if model == "moss-image":
        dit = "MOSS-Image Base 或 SFT 的 transformer 目录"
        encoder = "MOSS-Image 的 text_encoder 目录（Qwen3.5）"
        tokenizer = "MOSS-Image 的 tokenizer 目录"
        vae = "MOSS-Image 的 FLUX.2 VAE"
    else:
        dit = "Krea 2 RAW 的 raw.safetensors"
        encoder = "Qwen3-VL-4B-Instruct 权重目录"
        tokenizer = "Qwen3-VL-4B-Instruct 分词器目录"
        vae = "Qwen-Image 的 VAE"

    rank = ""
    if mode == "lora":
        rank = 'network_dim: Schema.number().min(1).max(512).step(1).default(32).description("LoRA 秩（rank）"),'
    rate = "0.0001" if mode == "lora" else "0.00001"
    cpu_text = "true" if train_type == "moss-image-lora" else "false"
    return f"""Schema.intersect([
    Schema.object({{
        pretrained_model_name_or_path: Schema.string().role("filepicker", {{ type: "model-file" }}).description("DiT 底模，填写 {dit}"),
        text_encoder: Schema.string().role("filepicker", {{ type: "model-file" }}).description("文本编码器，填写 {encoder}"),
        tokenizer_path: Schema.string().role("filepicker", {{ type: "folder", internal: "tokenizer-dir" }}).description("{tokenizer}，须含 tokenizer.json"),
        vae: Schema.string().role("filepicker", {{ type: "model-file" }}).description("{vae} 权重文件（.safetensors）"),
    }}).description("本地模型（DiT 和文本编码器可选 .safetensors 单文件、任一分片或填入分片目录）"),
    Schema.object({{
        train_data_dir: Schema.string().role("filepicker", {{ type: "folder", internal: "train-dir" }}).description("训练图片目录，每张图片需配同名 UTF-8 .txt 标注。一级子目录如 3_cat 会重复训练 3 次"),
        resolution: Schema.number().min(256).max(2048).step(32).default(512).description("正方形训练边长（像素），须为 32 的倍数"),
    }}).description("训练数据"),
    Schema.object({{
        max_train_epochs: Schema.number().min(1).max(10000).step(1).default(1).description("训练轮数"),
        learning_rate: Schema.number().min(Number.MIN_VALUE).max(1).default({rate}).description("学习率，须大于 0"),
        {rank}
        text_encoder_cpu: Schema.boolean().default({cpu_text}).description("在 CPU 运行冻结的文本编码器以节省显存，训练速度会降低"),
        gradient_accumulation_steps: Schema.number().min(1).max(1024).step(1).default(1).description("梯度累积步数"),
        gradient_checkpointing: Schema.boolean().default(true).description("启用梯度检查点以节省显存"),
    }}).description("训练设置"),
    Schema.object({{
        output_dir: Schema.string().role("filepicker", {{ type: "folder", internal: "output-dir" }}).default("./output").description("输出目录"),
        output_name: Schema.string().default("{train_type}").description("新建训练子目录，请填写未使用过的名称"),
    }}).description("保存设置"),
])"""


def _runtime_specialized_schema(
    template: str,
    fixed: dict[str, Any],
    *,
    drop_keys: tuple[str, ...] = (),
    hidden_defaults: dict[str, Any] | None = None,
) -> str:
    """Return a Schemastery expression specialized to ``fixed`` values.

    ``fixed`` keys drive union pruning and are removed from the rendered form.
    ``drop_keys`` remove page-irrelevant controls without influencing branch
    selection. ``hidden_defaults`` are also removed from the form; the backend
    applies those page-forced values to the effective trainer config.
    """

    hidden_defaults = hidden_defaults or {}
    fixed_json = json.dumps(fixed, ensure_ascii=True, separators=(",", ":"))
    drop_json = json.dumps(list(drop_keys), ensure_ascii=True, separators=(",", ":"))
    hidden_json = json.dumps(hidden_defaults, ensure_ascii=True, separators=(",", ":"))

    template_expression = template.strip()
    if template_expression.endswith(";"):
        template_expression = template_expression[:-1].rstrip()

    return f"""(() => {{
    const __fixed = {fixed_json};
    const __dropKeys = new Set({drop_json});
    const __forcedBackendValues = {hidden_json};
    const __fixedKeys = Object.keys(__fixed);
    const __fixedKeySet = new Set(__fixedKeys);
    const __forcedKeys = new Set(Object.keys(__forcedBackendValues));
    const __source = ({template_expression});

    // 0 = this schema does not constrain the key, 1 = accepts the fixed value,
    // -1 = explicitly rejects it.
    const __fieldConstraint = (field, value) => {{
        if (!field) return 0;
        if (field.type === \"const\") return field.value === value ? 1 : -1;
        if (field.type === \"union\" && field.list && field.list.length && field.list.every((item) => item.type === \"const\")) {{
            return field.list.some((item) => item.value === value) ? 1 : -1;
        }}
        return 0;
    }};

    const __constraint = (schema, key) => {{
        if (!schema) return 0;
        if (schema.type === \"object\" && schema.dict) {{
            return __fieldConstraint(schema.dict[key], __fixed[key]);
        }}
        if (schema.type === \"intersect\" && schema.list) {{
            let accepted = false;
            for (const child of schema.list) {{
                const state = __constraint(child, key);
                if (state < 0) return -1;
                if (state > 0) accepted = true;
            }}
            return accepted ? 1 : 0;
        }}
        return 0;
    }};

    const __branchState = (schema) => {{
        let constrained = false;
        for (const key of __fixedKeys) {{
            const state = __constraint(schema, key);
            if (state < 0) return {{ constrained: true, matches: false }};
            if (state > 0) constrained = true;
        }}
        return {{ constrained, matches: true }};
    }};

    // A matched page branch may still be conditional on a user-controlled
    // const/enum guard (v2=true, train_qwen3_text_encoder=true, optimizer=...).
    // If so, the union fallback must survive specialization; otherwise removing
    // the page routing keys would make that nested condition unconditionally
    // required and Schemastery would throw "missing required value".
    const __hasRuntimeGuard = (schema) => {{
        if (!schema) return false;
        if (schema.type === \"object\" && schema.dict) {{
            for (const [key, field] of Object.entries(schema.dict)) {{
                if (__fixedKeySet.has(key) || !field || !field.meta || !field.meta.required) continue;
                if (field.type === \"const\") return true;
                if (field.type === \"union\" && field.list && field.list.length && field.list.every((item) => item.type === \"const\")) return true;
            }}
            return false;
        }}
        if (schema.type === \"intersect\" && schema.list) {{
            return schema.list.some(__hasRuntimeGuard);
        }}
        return false;
    }};

    const __walk = (schema) => {{
        if (!schema) return schema;

        if (schema.type === \"union\" && schema.list) {{
            const states = schema.list.map(__branchState);
            if (states.some((state) => state.constrained)) {{
                const matched = schema.list.filter((_, index) => states[index].constrained && states[index].matches);
                const fallback = schema.list.filter((_, index) => !states[index].constrained);

                if (matched.length > 0) {{
                    const guarded = matched.some(__hasRuntimeGuard);
                    if (matched.length === 1 && !guarded) return __walk(matched[0]);

                    // Keep unconstrained fallback branches only when the matched
                    // branch still has a runtime guard. Matched branches remain
                    // first so an explicitly enabled guard wins before fallback.
                    schema.list = [...matched, ...(guarded ? fallback : [])].map(__walk);
                    return schema;
                }}

                if (fallback.length === 1) return __walk(fallback[0]);
                schema.list = fallback.map(__walk);
                return schema;
            }}

            schema.list = schema.list.map(__walk);
            return schema;
        }}

        if (schema.type === \"intersect\" && schema.list) {{
            schema.list = schema.list.map(__walk);
            return schema;
        }}

        if (schema.type === \"object\" && schema.dict) {{
            for (const key of __fixedKeys) delete schema.dict[key];
            for (const key of __dropKeys) delete schema.dict[key];
            for (const key of __forcedKeys) delete schema.dict[key];
            for (const key of Object.keys(schema.dict)) schema.dict[key] = __walk(schema.dict[key]);
            return schema;
        }}

        if ((schema.type === \"array\" || schema.type === \"dict\" || schema.type === \"transform\") && schema.inner) {{
            schema.inner = __walk(schema.inner);
        }}
        if (schema.type === \"tuple\" && schema.list) schema.list = schema.list.map(__walk);
        return schema;
    }};

    return __walk(__source);
}})()"""


def fixed_sd_schema(template: str, train_type: str) -> str:
    """Build a real fixed SD/SDXL page from the historical shared template."""
    if train_type not in {"sd-lora", "sdxl-lora", "sd-dreambooth", "sdxl-finetune"}:
        raise ValueError(f"Unsupported SD schema backend: {train_type}")
    return _runtime_specialized_schema(template, {"model_train_type": train_type})


def fixed_flux_family_schema(
    template: str,
    model_type: str,
    train_type: str,
    anima_mode: str | None = None,
) -> str:
    """Build one concrete Flux/Chroma/Anima schema with foreign branches pruned."""
    if model_type not in {"flux", "chroma", "anima"}:
        raise ValueError(f"Unsupported Flux-family model type: {model_type}")

    fixed: dict[str, Any] = {
        "model_type": model_type,
        "model_train_type": train_type,
    }
    if model_type == "anima":
        if anima_mode not in {"lora", "finetune"}:
            raise ValueError("Anima schema requires anima_mode=lora or finetune")
        fixed["anima_training_mode"] = anima_mode
    elif anima_mode is not None:
        raise ValueError("anima_mode is only valid for Anima schemas")

    if model_type == "chroma":
        return _runtime_specialized_schema(
            template,
            fixed,
            drop_keys=("clip_l",),
            hidden_defaults={"apply_t5_attn_mask": True},
        )

    return _runtime_specialized_schema(template, fixed)
