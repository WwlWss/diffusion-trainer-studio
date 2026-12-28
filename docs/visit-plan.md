# Visit Plan 逐次展示训练

适用于 Anima 2.9B、SDXL 全参微调，默认关闭。按权重随机选一条文本时继续使用 Multi-Caption。若预先排好了每张图片展示几次、每次用哪一条完整文本，选择 Visit Plan。计划外的图片不补抽。

## 生成合成样例与离线预检

在 DTS 主环境、仓库根目录运行。第一条命令会创建一个新目录，里面有一张合成图片、一份故意不匹配的 TXT、两轮共四次展示的清单和 JSONL。后两条命令无需模型或 GPU。示例配置见 [visit-plan.toml](../examples/visit-plan.toml)。

```bash
python -m tools.visit_plan example demo-visits
python -m tools.visit_plan check demo-visits/plan.json --config examples/visit-plan.toml
python -m tools.visit_plan check demo-visits/plan.json --config examples/visit-plan.toml --backend sdxl-finetune --world-size 2
```

`check` 默认对每个不同的图片资产解码一次，检查截断文件并计算分桶预算。数据量大时，可先用 `--metadata-only` 检查清单、记录、ID 和摘要。该选项不检查图片内容、图片软链接或步数。`--out 新文件.json` 可保存报告。`--config` 接收生效的训练器 TOML，工作目录要与启动时一致。

## 清单格式

`plan.json` 使用 UTF-8。下列摘要占位符应替换为实际文件的 SHA-256。生成命令已提供可校验的配套文件。

```json
{
  "format": "dts.visit_plan",
  "version": 1,
  "source_variant": "1024",
  "roots": {"main": "./images"},
  "cycle_counts": [2, 2],
  "visits": "visits.jsonl",
  "visits_sha256": "<64 lowercase hex digits>"
}
```

`visits.jsonl` 每行记录一次展示。`cycle` 从 1 开始，`pos` 每轮从 0 开始，按顺序写入。即使图片和文字完全相同，不同 ID 也会独立参与训练。

```jsonl
{"cycle":1,"pos":0,"root":"main","image":"a.png","caption":"score 8, best quality, sky, @demo"}
{"cycle":1,"pos":1,"root":"main","image":"a.png","caption":"best quality, sky"}
{"cycle":2,"pos":0,"root":"main","image":"a.png","caption":"score 8, best quality, sky"}
{"cycle":2,"pos":1,"root":"main","image":"a.png","caption":"best quality, sky, @demo"}
```

- 每轮数量与 `cycle_counts` 一致。caption 不能为空，保留 Unicode、原顺序、大小写、空格及重复标签。训练器不会从图片旁的 TXT 或缓存重建文本。
- 根目录可用绝对路径或相对清单目录的路径，支持多个根。`visits` 位于清单目录内，`image` 相对指定根，拒绝绝对图片路径、盘符、路径穿越与逃出根目录的链接。只使用可信本地文件。
- `source_variant` 表示输入图片版本，可为 `"1024"` 或 `"1536"`。实际训练面积由 `resolution` 指定。训练器 TOML 使用字符串格式，例如 `resolution = "1024"` 或 `resolution = "1024,1024"`。切换版本时另建计划，避免给同一 ID 加倍。
- JSONL 推荐 UTF-8 无 BOM、LF 换行。对文件的实际字节计算摘要，含末行换行。可执行 `python -c "import hashlib,pathlib;print(hashlib.sha256(pathlib.Path('demo-visits/visits.jsonl').read_bytes()).hexdigest())"`。大文件建议分块计算。

## WebUI

1. 打开 **Anima 全参微调** 或 **SDXL 全参微调**，选择 **数据集来源 → Visit Plan**，填写本地 `plan.json`。无需训练目录。Standard 或受支持的 Component 优化策略可单独选择。
2. 关闭两种文本编码输出缓存。Anima 预设如为 Disk，手动改成 Off。关闭其他数据源、重复、Multi、通配符、前后缀、打乱、dropout 和 token warmup。冻结文本编码器也必须关闭文本缓存。
3. 设置实际分辨率和桶范围。普通预览允许尚未挂载的路径，未读取的项目会显示未检查。点击 **预检 Visit Plan（不启动训练）** 读取图片、核对计划指纹、每轮数量和预算。百万图在共享存储上可能需要较长时间。
4. 下载配置并在同页重新载入，核实路径、分词长度、缓存和优化器后再启动。导出只引用清单，不包含图文或外部适配器。分享配置前检查个人目录。切回常规数据源可以恢复原配置。

训练器 TOML 不保存本机显卡选择。重新载入后请在显卡设置中确认卡数并重新预检。不要在自定义参数中填写 `gpu_ids`。续训须保持原来的进程数、每卡批量和梯度累积步数。

## 命令行

下列两条调试命令在真实训练器读出首批后退出。Anima 的默认分词器随固定子模块提供。SDXL 使用两套 CLIP 分词器，离线时需已有 Hugging Face 缓存，或用 `--tokenizer_cache_dir` 指定包含 `openai_clip-vit-large-patch14` 和 `laion_CLIP-ViT-bigG-14-laion2B-39B-b160k` 的目录。离线机器先设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。

```bash
python -m tools.anima_visit_plan --config_file examples/visit-plan.toml --debug_dataset
python scripts/stable/sdxl_train.py --config_file examples/visit-plan.toml --max_token_length 225 --debug_dataset
```

下面是会启动训练的示例，替换为真实权重、计划和新输出目录。Anima 入口按功能生成隔离训练器，原始 `sd-scripts/anima_train.py` 没有这项功能。

```bash
python -m tools.anima_visit_plan --visit_plan_config /data/plan.json --pretrained_model_name_or_path /models/anima.safetensors --qwen3 /models/qwen3.safetensors --vae /models/vae.safetensors --resolution 1024 --enable_bucket --max_bucket_reso 2048 --output_dir output/anima --save_state --save_every_n_steps 100
python scripts/stable/sdxl_train.py --visit_plan_config /data/plan.json --pretrained_model_name_or_path /models/sdxl.safetensors --resolution 1024,1024 --enable_bucket --bucket_reso_steps 32 --max_bucket_reso 2048 --max_token_length 225 --output_dir output/sdxl --save_state --save_every_n_steps 100
```

Standard 双进程入口分别为 `accelerate launch --multi_gpu --num_processes 2 --module tools.anima_visit_plan` 和 `accelerate launch --multi_gpu --num_processes 2 scripts/stable/sdxl_train.py`，后接同样选项。各进程必须看到相同的计划、图片和共享输出目录。保留原有 Component 单卡、精度与参数策略准入。未开放 LoRA、DeepSpeed、fused backward、自定义数据集类或远程状态恢复。

## 分桶、尾批与恢复

- `max_train_epochs` 省略或为 1 即完整遍历所有 cycle 一次。每轮独立建桶，桶内保留输入相对次序，用种子打乱该轮的批次。预取和诊断不推进训练进度。
- 每个桶按每卡 batch 乘 world size 向上取整得到同步批次数。将一轮的批次数相加，按累积步数向上取整，再把各轮的优化步数相加。轮末不足一次累积也同步。显式 `max_train_steps` 可截短预算，预检会列出剩余展示数。超过一次遍历会报错，首版不开启重放。
- 某个 rank 没有真实样本时仅做一次同形状的零权重占位前向。占位没有有效 ID。梯度分母只计该更新窗口内全部 rank 的真实展示数。
- 同一图片可复用兼容的 VAE latent。磁盘缓存每次在输出目录下独立生成，进程按图片分工写入。随机裁剪或颜色增强与 latent 缓存互斥。
- 保存使用完整 Accelerate state，含模型、优化器、scheduler、各 rank 随机状态、适用的参数策略状态和 `dts_visit_progress.json`。消费端只在更新边界提交进度。混合精度跳步单独跟踪已消费批次和实际更新数。保存时校验状态文件，再发布完整目录，预留写入空间和校验时间。
- 恢复时增加 `--resume /path/to/checkpoint-state`，用新输出目录或新输出名避免覆盖。保持计划、输入图片、分桶、种子、预算、策略、分词设置和拓扑一致。已完成的计划不会重读首批。只想载入权重时改用新任务的底模路径，不传 `--resume`。序列等价不承诺不同设备的浮点运算逐位一致。

## 分词诊断

以下命令使用本地分词器和训练器的真实数据路径。每条命令单独启动进程。默认选前 128 个图片标识的全部展示，`--pages` 调整范围。诊断仍会构建完整调度，初次建议用小计划。

```bash
python -m tools.visit_plan diagnose demo-visits/plan.json --backend anima-finetune --config examples/visit-plan.toml
python -m tools.visit_plan diagnose demo-visits/plan.json --backend sdxl-finetune --max-token-length 75
python -m tools.visit_plan diagnose demo-visits/plan.json --backend sdxl-finetune --max-token-length 150
python -m tools.visit_plan diagnose demo-visits/plan.json --backend sdxl-finetune --max-token-length 225
```

Anima 核对 Qwen3 与 T5 的有效 ID 和掩码，默认各 512。SDXL 核对 CLIP-L 和 CLIP-bigG 实际分块。专用全参页默认 225 个内容 token，stable 脚本省略时默认 75。75、150、225 分别对应 1、2、3 个含特殊标记的 77 位块。

- `text_mismatches`、`token_mismatches`、`repeat_drift` 分别表示原文错配、分词输入不符和逆序重读漂移。三者应为零。
- `distinct_text_pages` 是至少有两种原文的图片数。`collapsed_pages` 表示该分支有不同原文产生相同有效输入的图片数。`collapsed_pages_all_branches` 要求同一对原文在所有分支同时折叠。原因可能是标准化、大小写或长度限制。
- `artist_visits` 仅计带明确 `@name` 的展示，忽略 `@_@`。诊断会保留逗号与空格，只在对照文本中移除标记，并比较原文与未截断结果。报告分别列出可见、截断和无法单独归因的数量。诊断不改写训练文本或自动扩展长度。`trainer_input` 只表示实际 token 输入，不能证明编码向量或训练效果。
