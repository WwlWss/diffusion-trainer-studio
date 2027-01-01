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

特征只保存当前预算内的有效行。特征目录使用 SQLite 分片及独立索引，需要支持进程锁和同卷硬链接的本地存储。中断后用完全相同的提取命令继续。已发布清单不可覆盖。预算或计划改变时选择同一目录下的新清单名，匹配的原文记录可跨图像、尺寸和展示复用。旧 Stage 0 固定 512 文本特征须重提取。磁盘 latent 缓存独立，兼容的图像条目可复用。

预检标准输出含 `feature_scan`、`budget`、`step_costs` 和身份。`--step-costs` 另向标准错误流逐微批输出 JSON，记录 rank、窗口、图像桶、真实及占位行数、M、物理和有效键数、注意力工作量代理。同步等待及显存需实测，不能从这些计数直接推导。训练日志按全局窗口给出真实展示数、损失、裁剪前梯度范数和学习率。

`verify` 和训练预检可复用同一计划中覆盖范围更大的特征清单。此时文本统计中的 `full` 为完整计划，`budget` 为本次调度范围，额外字段 `archive_budget` 为已发布的提取范围。`verified.features` 仅说明本次预算所需的特征校验通过。训练预检在 `feature_scan` 中展示这三项，顶层 `budget` 仍为图像调度预算。读取更小的子集不会重写特征清单。启动时各进程会逐条核对预算内的唯一特征，估算磁盘读取量时须计入这一步。

`--migrate` 必须提供非空的源清单路径。可变长度模式下，活动 AdamW 配置（含 Muon 回退）要求 `eps` 转换为 FP32 后仍为正有限值。每次优化后都检查可训练参数，任一进程发现非有限值时，终止任务且不发布本次更新的断点。请保留上一个可用断点并排查参数和输入。

## 选择文本特征布局

`check` 与 `extract` 默认使用 `--layout v1`、`--dtype bf16`。v1 也支持 `--dtype fp32`。两种布局都适用于 Visit Plan v1 和 v2，保持同一个可变长度条件接口。特征精度由冻结文本塔决定，与图像模型的混合精度选项独立。

| 布局 | 每个有效位置的 BF16 载荷 | 整库额外文件 |
| --- | ---: | --- |
| `v1` | 10,252 B，含 ID、偏移、E 和 H | 无共享表 |
| `shared-e` | 5,132 B，含 ID、偏移和 H | 每个匹配的词表身份一份 1,271,398,400 B 的 BF16 表 |

**仅在固定的 Qwen3.5-4B-Base、冻结 BF16 文本塔上选择 `shared-e`。** E 只取决于词表和 token ID，读取时从只读映射复制本条所需的行。H 依赖上下文，按每条原文完整保存。训练输入仍含 E、H、ID 和偏移，首次提取仍需逐条前向。共用一张新表时，去重后的有效位置总数（含 EOS）超过 248,320 才开始节省理论空间。短任务可能反而更大。容量差不能用于推算速度或显存。

### 小计划示例

下面的 PowerShell 示例在本机新目录创建两轮共四次展示的合成计划。先做只读检查，确认估算和可用空间。请将 `$PRIVATE` 设为仓库、模型和图库以外的私有本地绝对路径，避免 `..`、符号链接和目录联接。

```powershell
$DEMO = Join-Path $PRIVATE ([guid]::NewGuid().ToString())
$DEMO_PLAN = Join-Path $DEMO 'plan.json'
$SHARED = Join-Path $DEMO 'features/shared.json'
& $DTS_PY -B -m tools.visit_plan example "$DEMO"
if ($LASTEXITCODE) { throw '示例创建失败' }
& $Q35_PY -B -m tools.anima_var_features check --layout shared-e --plan "$DEMO_PLAN" --model "$BASE_META"
if ($LASTEXITCODE) { throw '分词预检失败' }
```

下一步需要完整的本地 Base 快照，会写入共享词表和特征分片。仅做估算时请跳过。训练配置中的 `q35_feature_manifest` 指向目标 JSON。WebUI 选择同一清单，点击「预检 Visit Plan」后查看布局、已校验的共享词表和各范围容量，无需新增训练开关。

```powershell
& $Q35_PY -B -m tools.anima_var_features extract --layout shared-e --dtype bf16 --device cuda --embedding-device cpu --plan "$DEMO_PLAN" --model "$BASE_SNAPSHOT" --manifest "$SHARED"
if ($LASTEXITCODE) { throw '提取失败' }
& $DTS_PY -B -m tools.anima_var_features verify --plan "$DEMO_PLAN" --manifest "$SHARED"
if ($LASTEXITCODE) { throw '特征校验失败' }
```

### 读取报告

- 特征命令在 `layout` 和 `storage` 报告布局与字节估算。训练预检和 WebUI 对应 `feature_layout` 和 `feature_storage`。旧 `full.estimated_bytes` 等字段仍按 v1 计算，独立保留在原始扫描结果中。
- `full`、`budget` 和可选的 `archive_budget` 分别对应完整计划、本次调度和较大的既有归档，三者不能相加。各范围独立计入一份适用的共享表。`steady_bytes` 含 `table_bytes`、`e_bytes`、`h_bytes` 和 `ids_offsets_and_index`。`peak_bytes` 另加 `temporary_bytes` 与 `reserve_bytes`。`saved_bytes` 表示相对同范围新建 v1 的节省，负数表示增加。实际分片大小和磁盘峰值需实测。
- `check` 只做估算。共享表的 `table_verified` 为 false、`table_reused` 为 null，按新建一份表估算。兼容表已校验并复用时，`new_table_bytes` 为 0。`new_bytes_if_no_rows_reused` 和 `new_bytes_if_all_rows_reused` 分别假设为新清单写入全部记录或复用全部记录。已有清单原样重试成功时无需新增清单或索引。
- 共享布局的 `extract` 额外返回 `extraction`，包含 `manifest_reused`、`table_reused`、本次写入及复用的唯一行数和有效位置数。估算不含图像 latent、训练模型和断点。

### 中断、迁移和离线读取

1. 构建中断后，保留特征目录，使用相同的提取命令、环境、权重、精度、上限和布局继续。已完成且校验通过的记录可复用。只有发布后的清单才能用于训练。发现损坏时停止使用，从完整备份恢复，或在新目录重建。
2. v1 与共享布局可在同一目录使用不同清单名。旧库不会自动转换。切换布局时另建清单，并在提取时明确指定布局。`verify` 省略 `--layout` 时自动识别，显式指定则必须匹配。WebUI 和训练入口始终依据已发布清单识别。训练任务身份绑定特征摘要，更换布局、词表或归档身份后不能使用原训练状态续训。可单独导入兼容的模型权重开始新任务。
3. **共享词表属于模型权重。** 停止写入后在有权使用该权重的本地环境复制整个特征目录，包括清单、索引、分片、共享表、`bindings-*.sqlite` 校验库和隐藏的 `.q35-build.sqlite` 写入锁。不要单独移动分片或改名。保留原计划及展示顺序，更新特征清单路径，再运行 `verify`。仅覆盖部分预算的清单需提供相应 `--config`、`--world-size` 和图像资产。校验与训练读取均无需原始 Qwen 快照或在线服务。训练另需计划图片、基座、VAE、匹配的 Adapter、Component 策略和运行环境。切勿将词表、缓存、私有清单或断点提交到仓库。

共享布局的写入器将每条记录和独立校验值放在同一次 SQLite 事务中提交。分片和校验库均需要默认回滚日志模式，不能改成 WAL。跨任务复用时核对校验库，读取已发布清单时核对不可变索引和内容。估算沿用 v1 的索引余量，实际校验库大小、数据库页分配与临时日志需另行测量。共享表在每个进程首次打开时完整校验一次，进程内后续查询只复制本条所需的行。

PR #78 合并版的 v1 断点可在本次已核对的运行时继续使用。兼容映射仅覆盖这两版的确切运行时代码摘要，并保持原检出的换行约定。训练仍逐项核对计划、特征、基座、Adapter、优化器配置及进程数。后续更改运行时代码时需要重新验证兼容性。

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

#### 共享表完整性与恢复

每个进程打开共享表时会在全表校验的同一次读取中建立逐行摘要，常驻摘要数据为 7,946,240 字节，约 7.58 MiB。后续仅对本次取出的行复核。新清单发布前还会顺序复读一次共享表，覆盖未被本次计划取用的行。训练过程中保持特征目录只读，禁止在用表上执行原地同步或截断。校验无法替代并发写隔离。

如果分片和独立校验库一并遗失，写入器会在重建前检查目录内已有的特征索引。识别到同一共享表的记录就会停止。请从完整备份恢复或在新的空目录重建。保留损坏现场以便核查。读取已有清单仍通过独立索引核对记录。仅剩清单且索引也遗失时，应直接恢复完整备份。

如果只恢复了较早的分片与校验库，目录可能包含较新的索引和清单，且文件名仍然齐全。共享写入器在遇到缺失记录时，按原文摘要和完整记录键查询目录中的既有索引。发现对应记录已被索引引用时，将在重新编码该条记录前停止，不发布本次清单。正常命中的记录无需此查询。此检查只覆盖本次写入遇到的缺项，依赖可读的原索引，不能替代恢复后的整库核验。请在停止写入后统一备份和还原整个目录，并对需要使用的清单执行 `verify`。
