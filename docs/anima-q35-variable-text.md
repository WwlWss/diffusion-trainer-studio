# Anima 2.9B 第一阶段可变文本长度 v1（实验性）

在 DTS 根目录执行下列命令。`$DTS_PY` 指向 DTS 训练环境，`$Q35_PY` 指向[单独的 Qwen3.5 环境](anima-q35-stage0.md)。请准备固定版本的 sd-scripts 子模块。训练集、特征、权重、状态与本地报告都应放在 Git 仓库外。本文展示接口和合成自检，未确定正式训练参数。

## 先给数据集做只读分词预检

`$PLAN` 是已有 [Visit Plan v1 或 v2](visit-plan.md) 的 `plan.json`。`$BASE_META` 指向本地 `Qwen/Qwen3.5-4B-Base` 修订 `1001bb4d826a52d1f399e183466143f4da7b741b` 的目录。仅需原版 `config.json`、`tokenizer_config.json`、`tokenizer.json`。工具会核对三份文件的摘要。

```powershell
& $Q35_PY -B -m tools.anima_var_features check --plan "$PLAN" --model "$BASE_META" --cap 2048
```

这条命令读取已确定的逐次展示原文和分词元数据，在标准输出写 JSON。无需挂载图库，不读相邻 TXT、不加载任何模型权重、不生成训练清单或特征。**此步骤不要带 `--config`**。进程可使用自动清除的临时 SQLite 去重索引。

- 退出码 0 表示文本通过。3 表示全文扫描发现超限或特殊 ID，2 表示命令、计划、元数据或存储错误。单项有多个问题时，非法 ID 优先，`over_cap` 仍单独计数。
- `full` 给出展示数、去重数、正文 `n` 与含 EOS 的 `L` 的分位数、长度分段、各轮和各档统计。未指定预算时 `budget` 与全文相同。`verified` 中的 `null` 表示未检查。
- 本地保留 `examples` 展示键以供纠偏。跨团队只共享汇总，去掉例子、逐条身份和本地路径。检查 `over_cap`、`reserved`、`invalid_id`、`rejected`，以及 `truncated`、`skipped`、`rewritten`。不推断页数、角色或语义类别。

## 兼容边界

[Stage 0](anima-q35-stage0.md) 的 `q35_native_v1` 固定为 512。旧 Anima 配置仍用 `legacy`。仅在 Anima 2.9B、40 层、全参微调、Component、Visit Plan 下显式选择 `q35_native_var_v1`。使用未拆分的 torch SDPA、FP32 或普通 BF16 混合精度、可选普通梯度检查点。暂不接受 LoRA、SDXL、旧文本塔或联训、二次抽取、旧文本缓存、最终条件缓存、全 BF16、块交换和其他注意力后端。CFG 的正负条件可用 `VarFeatures.from_rows` 同批或分别计算，v1 训练入口不提供出图采样。

正文保持原 UTF-8，分词关闭自动补齐、裁切、聊天模板和额外首尾词。检查全体正文 ID，再追加一个 EOS 248044。空负提示允许，展示原文不能为空。上限是含 EOS 的整数 512 至 2048，默认 2048，超限拒绝整个任务。即使错误在预算之外也应先纠正原始计划并重新预检。

| 正文 n | 有效 L | 每张图可见键数 S |
| --- | --- | --- |
| 117 | 118 | 512 |
| 511 | 512 | 512 |
| 512 | 513 | 513 |
| 1789 | 1790 | 1790 |
| 2047 | 2048 | 2048 |
| 2048 | 2049 | 拒绝 |

Qwen 对每个唯一原文执行一条无填充前向，冻结词嵌入 E 与第 32 层最终归一化后的 H。每条均为两份 `[L,2560]`。全短批保持旧 Adapter 算法。混有长文时六层 Adapter 按有效 L 分组，再恢复原序。短文末尾至 512 的零槽参与图像交叉注意力的 softmax。每个本地微批仅打包到 `M=max(S)`。40 个图像块的交叉注意力分别按 S 计算，排除额外物理补齐，图像自注意力与空间掩码保持原有逻辑。分组不重新分桶或分配 rank。

## 从 WebUI 导出有效配置

1. 在 Anima 全参界面选 2.9B、Visit Plan、Component 和「Anima 文本条件」的 `q35_native_var_v1`。指向原 40 层基座、配套 VAE、计划及两份清单。首次制作清单时可先在平铺 TOML 填写计划中的目标路径。图像训练预检要求两份已发布的清单。
2. 分别确认 `dit.llm_adapter.query_proj`、`dit.llm_adapter.source_proj`、`dit.llm_adapter` 核心和 DiT 的冻结与优化策略。从普通配置生成新策略时两路投影默认冻结，需要训练时显式打开。学习率由 Component 策略决定，支持 AdamW 及 Muon 搭配独立 AdamW 回退。旧 `qwen3` 策略不能直接沿用。
3. 选择 Git 仓库外的输出目录。导出配置和 Component 策略文件，重新导入后核对选择项。GPU 选择属于本次启动。预览、预检和导出均不启动训练。切回 `legacy` 将清除新字段，请重新确认旧文本塔设置。
4. 使用平铺有效 TOML，保留 `parameter_policy_config` 指向导出的策略 JSON。有效 TOML 路径以进程工作目录为基准，建议绝对路径。Visit Plan 内部相对路径仍以计划目录为基准。预检和工作进程共用校验，未知键、重复 CLI 选项、嵌套 TOML 及 CLI 与 TOML 的值或类型冲突会失败。未给出的可覆盖字段可由 CLI 补齐。

新增字段示例仅展示接口。完整的合成配置生成命令见下文。

```toml
condition_type = "q35_native_var_v1"
q35_max_tokens = 2048
q35_overflow = "error"
q35_feature_manifest = "../artifacts/text/visits.json"
q35_adapter_manifest = "../artifacts/variable-adapter/manifest.json"
```

## 离线准备顺序

下面是需要单独安排的实际操作。先设定本地路径 `$CFG`、`$PLAN`、`$FEATURES`、`$BASE_META`、`$BASE_SNAPSHOT`、`$ALIGNED` 和进程数 `$WORLD`。`$FEATURES` 与 TOML 的 `q35_feature_manifest` 必须一致。`$BASE_SNAPSHOT` 是完整的同版只读快照。`$ALIGNED` 指向合法 Stage 0 Adapter 目录或清单。

```powershell
# 精确预算检查会读取图像元数据，单独估算全文和当前调度的特征容量
& $Q35_PY -B -m tools.anima_var_features check --plan "$PLAN" --model "$BASE_META" --config "$CFG" --world-size $WORLD

# 仅在需要提取时执行。使用与已对齐学生相同的快照、精度及提取环境
& $Q35_PY -B -m tools.anima_var_features extract --plan "$PLAN" --model "$BASE_SNAPSHOT" --manifest "$FEATURES" --config "$CFG" --world-size $WORLD --device cuda --embedding-device cpu --dtype bf16

# 无需加载文本塔的特征校验
& $DTS_PY -B -m tools.anima_var_features verify --plan "$PLAN" --manifest "$FEATURES" --config "$CFG" --world-size $WORLD

# 交接只读原档案，目的目录必须尚不存在，清单名固定为 manifest.json
& $DTS_PY -B -m tools.anima_var_train --config_file "$CFG" --migrate "$ALIGNED" --world-size $WORLD

# 仅读取计划、图像元数据、特征、策略及相关文件摘要，不构建模型
& $DTS_PY -B -m tools.anima_var_train --config_file "$CFG" --preflight --world-size $WORLD --step-costs
```

每步须确认退出码为 0 再继续。带 `--config` 时会读取整份计划的图像尺寸，并对预算内的资产读取文件内容、计算摘要。未限制步数时，这可能涉及全部资产。配置由 Python 3.11 的 tomllib 或 Python 3.10 的 tomli 解析。词表也可随模型放置，使用 `--embedding-device same`。FP32 学生需使用 `--dtype fp32`。预检不代为提取、迁移或启动训练。迁移仅接受基座和编码身份一致的 `native_aligned` 或 `image_adapted`，逐项校验 119 个张量，保留源清单和权重。`initialized`、`source_calibrated`、teacher 和旧优化器不能直接进入这条训练路径。

特征只保存当前预算内的有效行。每个唯一位置的 BF16 E/H 共 10240 字节，另预留索引、ID、偏移、临时空间与余量。特征目录使用 SQLite 分片及独立索引，需要支持进程锁和同卷硬链接的本地存储。中断后用完全相同的提取命令继续。已发布清单不可覆盖。预算或计划改变时选择同一目录下的新清单名，匹配的原文记录可跨图像、尺寸和展示复用。旧 512 文本特征须重提取。磁盘 latent 缓存独立，兼容的图像条目可复用。

预检标准输出含 `feature_scan`、`budget`、`step_costs` 和身份。`--step-costs` 另向标准错误流逐微批输出 JSON，记录 rank、窗口、图像桶、真实及占位行数、M、物理和有效键数、注意力工作量代理。同步等待及显存需实测，不能从这些计数直接推导。训练日志按全局窗口给出真实展示数、损失、裁剪前梯度范数和学习率。

`verify` 和训练预检可复用同一计划中覆盖范围更大的特征清单。此时文本统计中的 `full` 为完整计划，`budget` 为本次调度范围，额外字段 `archive_budget` 为已发布的提取范围。`verified.features` 仅说明本次预算所需的特征校验通过。训练预检在 `feature_scan` 中展示这三项，顶层 `budget` 仍为图像调度预算。读取更小的子集不会重写特征清单。启动时各进程会逐条核对预算内的唯一特征，估算磁盘读取量时须计入这一步。

`--migrate` 必须提供非空的源清单路径。可变长度模式下，活动 AdamW 配置（含 Muon 回退）要求 `eps` 转换为 FP32 后仍为正有限值。每次优化后都检查可训练参数，任一进程发现非有限值时，终止任务且不发布本次更新的断点。请保留上一个可用断点并排查参数和输入。

## 明确启动与恢复

以下命令会更新参数。仅在单独批准训练后使用其中一条。单机多卡用同一工作目录和可见设备集合，每个进程一张卡。先按实际进程数预检。`$STEP` 指向完整的 `step-00000001` 一类目录。

```powershell
& $DTS_PY -B -m tools.anima_var_train --config_file "$CFG"
& $DTS_PY -B -m torch.distributed.run --standalone --nproc_per_node $WORLD -m tools.anima_var_train --config_file "$CFG"
& $DTS_PY -B -m torch.distributed.run --standalone --nproc_per_node $WORLD -m tools.anima_var_train --config_file "$CFG" --resume "$STEP"
```

单进程续训在第一条末尾加 `--resume "$STEP"`。按 `save_every_n_steps` 和计划终点保存完整 FP32 模型、优化器、调度、每个 rank 的随机流与带摘要的状态清单。每轮的不足累积窗口单独更新，全局分母仅计真实展示，空 rank 执行权重为零的占位前反向。末断点再次恢复的更新数为 0。改变 worker 数允许，任务身份、进程数、来源、调度、特征绑定、掩码、运行时和初始权重需要匹配。已有完整断点不能覆盖，回放早期窗口时可改用新的 `output_name`。只读重载可用 `mikazuki.anima_conditioning.var_artifacts.reload_model` 并提供原特征的 `encoder_id`。

## 本地合成自检

以下示例只在新建的临时目录写合成图片、特征和微型训练状态。`tests.var_train_fixture` 输出可阅读的 `train.toml`、`policy.json` 和计划。测试专用占位权重只能传给测试入口。`integration` 另行生成真实结构的随机学生，执行迁移、预检、更新和重载。

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:ACCELERATE_USE_CPU = "true"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$TEMP_CASE = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
& $DTS_PY -B -m tests.var_train_fixture "$TEMP_CASE"
& $DTS_PY -B -m tests.var_train_rank "$TEMP_CASE/train.toml"
& $Q35_PY -B -m tools.run_anima_var_tests q35
& $Q35_PY -B -m tests.test_var_model --bridge "$DTS_PY"
foreach ($group in "storage","model","migration","integration","numerics","train","gui","browser") {
    & $DTS_PY -B -m tools.run_anima_var_tests $group
    if ($LASTEXITCODE -ne 0) { throw "Failed $group" }
}
```

浏览器用例需要已初始化的前端子模块及 Playwright Chromium。每组独立进程执行，跳过不计通过。测试数据、随机学生和缩窄图像块仅验证算法与工程接线。真实权重、图库、NCCL、多卡精确恢复、1024 和 1536 高面积桶显存、吞吐、长程稳定性及长文本画质仍需分别验收。
