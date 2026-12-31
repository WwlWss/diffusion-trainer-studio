# Anima 原生 Qwen3.5 条件接口与 0A 文本蒸馏（实验性）

本轮保留 Preview V1 的 40 个图像块。独立工具用于验证条件迁移，在单机单进程运行。**不会为 WebUI、普通目录、Visit Plan 或 Component DDP 开启新图文训练模式。** 后者属于后续阶段。0B 仅有[无更新速度对照与合成反向](anima-q35-validation.md)。

## 条件路径

- `q35_native_v1` 只对最终文本做一次原生分词。冻结 4B 从同一组 ID 产生输入词嵌入 E 和上下文 H。学生把两个 2560 维输入分别投影到 1024 维，再经原六层、输出投影和 RMSNorm。右侧无效位置清零，向 DiT 提供完整 `[B,512,1024]`。不要在图像侧裁短或额外屏蔽零行。
- `raw-eos-v1` 不改写正文，不拼聊天模板，正文至多 511 个 token，再加配置声明的 EOS。空提示有一个有效 EOS。遇到保留 ID 会拒绝并指出样本键。负提示独立编码。默认第 32 层最后归一化输出，也可分别试 24/28/32 和 `pre_final_norm`。每个候选均需单独提取、转换与校准。
- 单独的 `dit.llm_adapter.query_proj` 与 `dit.llm_adapter.source_proj` 各有 2,621,440 个参数，继承的 `dit.llm_adapter` 有 101,764,608 个。新学生不含旧查表。Component 定义、编辑器元数据和参数归属按显式接口选择。原版 `legacy` 仍走原有训练入口。`precomputed_final` 只能给冻结路径，不能绕过可训练投影。
- 运行时副本由原版 `sd-scripts 45dddfc` 生成。独立副本拒绝启动图文训练。原 28/40 层路由不做替换，原生模式拒绝 28/48 层。普通 ComfyUI 与 WebUI Neo 还不能直接使用这个 Adapter。

## 环境与隔离

以下示例从 DTS 根目录运行。`DTS_PY` 指向已有 DTS Python，`Q35_PY` 指向具备 `Qwen3_5TextModel`、torch、tokenizers、safetensors 的独立 Python。原 DTS 的 Transformers 4.54.1 无法加载新塔。独立环境用 Transformers 5.17.0 和 torch 2.10.0 验证过随机小模型，完整 4B 仍需实测。不要在原环境升级依赖。CUDA 无可用加速内核时，新塔可能使用 PyTorch 回退实现。

`P` 是仓库外的私有实验目录。每个写命令必须指定不同的新目录。保留本地权重、输入清单、特征、曲线、探针和断点，不将这些材料提交到 Git。程序只读取本地文件。原版基座必须是单文件 safetensors，旧 Qwen 可给配套单文件，使用子模块内置分词器。新塔使用带 config、tokenizer.json、tokenizer_config.json 与完整 safetensors 或分片索引的本地快照，不执行自定义代码、不实例化视觉塔、输出头或 T5 编码器。

## 准入清单

先在仓库外确定已核验的 UTF-8 JSONL 小样本清单和 SHA-256，按组预先划分。每行的最终文本、准入决定和分区均由调用方提供。工具不会从其他副本恢复数据。

| 字段 | 约束 |
| --- | --- |
| `key`、`caption` | 唯一展示键、最终原文。保留所有标点、空白、画师标记、分数和质量词 |
| `split`、`family` | `train`、`dev`、`test` 或 `calibration`。同一作品、翻译或对照家族不可跨分区 |
| `trusted` | 必填布尔值。只有确认过教师参考的行可为真。不可信行保留原生特征，在 0A 排除，在 0B 单列图像目标 |
| `teacher` | 可选，默认同原文。跨语言时须先人工确认等义参考 |
| `work`、`template`、`kind` | 可选字符串。前两项若提供，会独立检查不可跨区 |
| `pair`、`pair_trusted` | 可选。一个对照名恰好两行且同区。任一侧不可信或显式关闭对照，则不计算这组差分 |
| `visit` | 可选 `[cycle,pos]`，周期从 1、位置从 0 开始。提供时必须同时传 `--plan` 和 `--plan-sha256`，逐次验证 v1/v2 计划中的最终文本 |

准备训练与开发行；正式比较另留锁定测试行。对照实验在每区至少准备一对可信提示。空提示仅允许一条可信的 `calibration` 行，不参与独立成绩。完全相同的文本（含教师参考）禁止跨区。分区清单另列去标点、大小写及 Unicode 规范化后相同的键组供人工复核，不会重写真实正文或自动判断语义相似度。Visit Plan 的指纹来自已核验的计划文件和计划声明的逐行摘要。相同文本可跨尺寸共用，展示键始终分别保留。

导出特征与打开已有档案时，学生侧检查实际 token IDs，教师侧检查送入 DiT 前的最终条件 C，分别防止跨分区重复和可信对照两侧完全相同。旧 Qwen3 与 T5 可能同时截掉不同的句尾。仅 T5 ID 一致、仅发生截断或响应较弱均不会单独触发。教师检查按分片读取每条唯一可信参考的 C，不读取 E、H 或 X。遇到冲突请检查两侧教师参考并重新确认分区。同区普通重复与明确停用的对照可以保留，停用对照不解除跨区限制。

## 复验命令

以下是供后续获准小试使用的 shell 模板。`BASE`、`Q06`、`Q35` 是三份本地资源，`BASE_ID`、`Q06_ID`、`SELECTION_ID` 为已确认的文件 SHA-256，`REV` 为快照的固定 revision。先执行不更新权重的几步。若旧 GPU 环境按需禁用 xformers 的 Triton 探测，仅在当前命令环境设置 `XFORMERS_FORCE_DISABLE_TRITON=1`。

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
stage() { "$DTS_PY" -B -m tools.anima_condition_distill "$@"; }
stage doctor --base "$BASE" --device cuda
stage split --selection "$P/approved.jsonl" --selection-sha256 "$SELECTION_ID" --out "$P/split"
"$Q35_PY" -B -m tools.anima_q35_extract --split "$P/split" --model "$Q35" --revision "$REV" \
  --device cuda --embedding-device cpu --dtype bf16 --layer 32 --normalization post_final_norm \
  --batch-size 1 --shard-size 64 --out "$P/native"
stage convert --base "$BASE" --base-id "$BASE_ID" --split "$P/split" --native "$P/native" --out "$P/s0"
stage doctor --base "$BASE" --split "$P/split" --native "$P/native" --adapter "$P/s0"
stage forward --split "$P/split" --native "$P/native" --base-id "$BASE_ID" --adapter "$P/s0" \
  --allow-unaligned --key "$SAMPLE_KEY" --device cuda
stage export-teacher --base "$BASE" --base-id "$BASE_ID" --qwen "$Q06" --qwen-id "$Q06_ID" \
  --split "$P/split" --device cuda --keep-hidden 4 --out "$P/teacher"
stage export-probes --split "$P/split" --teacher "$P/teacher" --base "$BASE" --synthetic-latent 32 32 \
  --count 32 --per-partition 1 --device cuda --out "$P/probes"
```

- 先按 `doctor` 的 `resources_checked` 核对真正检查过的资源。`encoder_id` 是整个原生提取身份的摘要，不是 HF 仓库名。默认候选为 `Qwen/Qwen3.5-4B-Base`。指令版需单独传 `--encoder-id Qwen/Qwen3.5-4B`，不得混用产物。新塔命令输出 CPU 词表和混批检查、有效长度、H 标准差和截断统计。`--embedding-device same` 可做全 GPU 对照。独立环境内也可使用 `NativeEncoder.from_local(...).encode(text)` 编码任意单条原生文本。
- 探针使用原图像侧 FP32，读取 AdaLN 后、q_proj 前的状态并验证重放。按 0.2/0.5/0.8 三档 sigma，时间步为原生 1000 刻度除以 1000。训练使用第 1/10/19/24/33/40 层，开发保留 5/14/22/28/36/39，锁定测试保留 4/12/21/26/34/38。每区默认按批准顺序取首个可信锚点，`--per-partition` 可提高数量。每个锚点抽 16 至 64 个位置，各分区的种子和位置互斥。合成 latent 只可用于流程核对。
- 实图锚点可改用 `--latents FILE --latents-sha256 SHA`，格式与 [0B](anima-q35-validation.md) 的 `q35.latents.v1` 一致，0A 输入须覆盖训练和开发，可另提供锁定测试。仅允许所选清单的可信行。不同分区不得使用同一资产。0B 应另用仅含对应留出分区的文件。
- 离线小库将有效 E/H、ID 和 offset 保存为独立分片。原始图像未读取，既有 latent 缓存不变。教师库单独保存 X、C、有效长度和可选 H。训练不缓存学生 C 或依赖学生权重的响应。不要将小库默认设置直接扩展到百万展示。

### 单条前向与批量诊断

- 冻结文本塔按每条有效长度分别前向，特征归档始终取无填充的单条 E/H。默认 `--batch-size 1`。分片大小、去重、Adapter 训练的 batch 和 micro 独立设置。
- 需要排查批量差异时可显式设置 `--batch-size 2` 或更大。此时额外做多条前向，等长和异长都用单条 H 作相对误差基准。遇到超差，复用已计算的整批单条结果，当前编码器后续停止多条探测。显式诊断不会加快导出。非有限数、非法输入与嵌入不一致仍会报错。
- `checked_equal_samples` 与 `checked_mixed_samples` 统计实际对照条数。`batch_mismatches` 表示超差条数，`single_fallback` 表示已停用批量探测，`bypassed_batch_samples` 表示此后跳过探测的多条请求中的样本数。旧字段 `equal_length_fallback` 仅保留异长探测超差的信号。容差内有差异也只写单条结果。
- 新身份含 `batch_policy=singleton_unpadded_v1`。旧原生特征可以保留备查。进入新工具的蒸馏和验证前，请从原始分区重导，同时在新目录重建与原生编码器身份绑定的 Adapter、断点等产物。不得修改旧清单来补字段。此变更不涉及原版教师或图像 latent。

### 正式快照与有效输入检查

- 保留同一 revision 的 `tokenizer.json` 和 `tokenizer_config.json`。若后者额外声明了连续的尾部 ID，按数值顺序在内存中补全，同时保留 `special`、空白及归一化属性。已有 ID 和属性必须一致。禁止手改词表文件、填补空号或重排 ID。
- 4B-Base 的正文以 248044 结束。显式选用 `--encoder-id Qwen/Qwen3.5-4B` 时，若官方文本配置声明 248044，且分词器明确声明 EOS 为 `<|im_end|>` 248046、PAD 为 `<|endoftext|>` 248044，则按分词器以 248046 结束，身份另存 `model_eos_token_id` 和 `eos_source`。两个 ID 都禁止出现在正文中。其他冲突继续报错。两种模型都使用原文，无聊天模板。
- 原生特征导出和重载都会检查实际保留的 ID 序列。跨分区的相同输入或可信对照两侧变成同一输入都会报错。应调整分区或改写被截断的提示再重建特征。关闭失效对照只适用于同区，同一分区内普通重复展示可以保留。加载器修改会改变提取代码指纹，请在新目录重建学生特征与依赖它的产物。

### 0A 控制实验

下方 8 步仅用于测试流程和断点。每个训练锚点按三个噪声档、每档六层依次导出。8 步只用到前两档，若需所有组合至少各一次，更新预算应覆盖 `18 × 训练锚点数`。从 `curve.jsonl` 的 `probe` 逐步核对。比较真实效果时同时报告留出对照的相对幅度、方向余弦以及将学生差分置零的损失。

先留存 S0 原生响应，然后校准 source，随后初始化 query，最后做原生响应蒸馏。每一步均为独立任务。以下仅示例极短小试，无需调用图像训练器。

```sh
experiment() { stage "$@" --split "$P/split" --native "$P/native" --teacher "$P/teacher" --device cuda; }
experiment evaluate --adapter "$P/s0" --allow-unaligned --probes "$P/probes" --out "$P/s0-dev"
experiment fit-source --adapter "$P/s0" --steps 5 --batch 4 --micro 2 --interval 5 --out "$P/b"
experiment init-query --adapter "$P/b/adapter" --out "$P/q"
experiment fit-native --adapter "$P/q" --probes "$P/probes" --steps 8 --batch 4 --micro 2 --interval 4 --out "$P/n"
experiment evaluate --adapter "$P/n/adapter" --probes "$P/probes" --out "$P/n-dev"
stage export --adapter "$P/n/adapter" --base-id "$BASE_ID" --encoder-id "$ENCODER_ID" --out "$P/student"
stage forward --adapter "$P/student" --base-id "$BASE_ID" --native "$P/native" --split "$P/split" --key "$SAMPLE_KEY"
```

`ENCODER_ID` 取原生提取命令返回的摘要。`forward` 只需已核验的原生特征和独立学生，不打开教师、T5 或图像基座。`initialized` 与 `source_calibrated` 默认禁止当作已对齐的学生。`native_aligned` 表示已完成规定更新，仍属实验性，不能据此推断质量达到部署要求。

| 命令 | 默认预算与判据 |
| --- | --- |
| `fit-source` | 200 次，仅 source_proj，学习率 1e-4。同一教师查询位置的有效行归一化误差及余弦项 |
| `init-query` | FP64 分块岭回归，`--alpha 0.001`。只用原文相同、可靠跨度、去重后的训练对。秩不足、数值异常或未见开发对无改善，回退固定种子 RMS 初值。`--disable-ridge` 可直接使用回退方案 |
| `fit-native` | 500 次，query_proj 为 1e-4，source_proj 为 3e-5。默认核心冻结，另开同预算试验可设 `--core-lr 1e-6`。按更新轮换读出，绝对项和对照差分别按有效样本和有效对归约。默认差分权重 0.5，可用 `--no-blank-pairs` 关闭与空条件的配对 |
| `evaluate` | 默认 dev。必须显式提供 `--probes` 评估原生响应或 `--source-bridge` 评估同查询校准。分列绝对、成对、对空、最小差异、方向、幅度、弱差异、长度、层号与噪声。测试集只在冻结版本后用 `--partition test` 做一次最终比较 |

两阶段使用 FP32 AdamW、零衰减、5% 线性预热、全局裁剪 1、默认有效批量 32 和每 50 次验证。微批默认 2；配对绝不跨微批，空条件仅作为额外参考。尾批单独更新。`run.json`、`curve.jsonl`、`result.json` 都仅留私有目录。对照 S0 和 N 的留出绝对项、最小差异方向与幅度，并用 0B 比较同噪声下的速度差。单项下降不表示语义或画质改善。

### 断点与复验

`--stop-after 4` 可在原 8 步预算的第 4 个完整更新后暂停。恢复时必须重新指定同一个初始 Adapter、相同参数和输入，新增 `--resume "$P/partial/step-000004"` 并把 `--out` 换为新目录，不要缩短 `--steps`。每个完整断点保存可训练参数、AdamW 一二阶矩、调度进度、随机流和下一组游标。变更模型、取层、分区、教师、探针、参数组、预算、代码或数值环境会拒绝精确续跑。跨阶段只转入导出权重。

```sh
"$DTS_PY" -B -m tools.run_anima_q35_tests dts
"$Q35_PY" -B -m tools.run_anima_q35_tests q35
"$DTS_PY" -B -m tools.anima_q35_validate --self-test --out "$P/zero-b-check"
```

[Stage 0 专项 CI](../.github/workflows/anima-q35-stage0.yml) 在 Windows 和 Ubuntu 上分别运行前两条命令。DTS 环境发现全部专项测试，仅允许跳过需要新版 Transformers 的两项 `HFSmall`。独立环境完整运行编码器和特征测试，包含这两项，禁止跳过。每个平台的基线为 69 项和 36 项通过，按日志中的 `Q35 PASS` 测试全名去重后共 71 项。两套环境均使用合成样本，无需下载模型权重。

CPU 合成回归使用原六层及缩窄图像通道的 40 层主干，包含独立进程重启。隔离环境另跑真正的随机小型 Qwen3.5 类与 4B meta 结构。不能替代预训练模型、完整显存峰值、真实图像盲评或多机多卡验证。
