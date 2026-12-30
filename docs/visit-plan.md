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
- 混合来源（`version` 2，目前仅 Anima 全参）：`source_variant` 写作 `"mixed"`，并用 `root_variants` 把每个根 ID 映射到 `"1024"` 或 `"1536"`（必须恰好覆盖 `roots` 的全部键，允许多个根同属一档）。每条展示仍然只写 `root`，版本由显式映射给出，不从目录名、长边、像素或文件名推断。示例：
  ```json
  {
    "format": "dts.visit_plan", "version": 2, "source_variant": "mixed",
    "roots": {"low": "./images-1024", "high": "./images-1536"},
    "root_variants": {"low": "1024", "high": "1536"},
    "cycle_counts": [2, 2], "visits": "visits.jsonl", "visits_sha256": "<sha256>"
  }
  ```
  混合计划必须显式给出 `resolution`（不会从 `"mixed"` 推出尺寸），并要求 `enable_bucket = true`、`bucket_no_upscale = true`；不满足会被拒绝，SDXL 会明确提示混合模式仅支持 Anima。分桶仍由每个文件的实际宽高经同一个面积上限和步长计算，不改变 v1 算法。`check`/预检输出增加 `mixed` 块：每档每轮展示数与唯一资产、实际桶宽高分布、低档被 resize 放大与高档面积缩减>10% 的资产/展示数、桶轴/短边/宽高比极端统计及警告（`bucket_no_upscale` 模式下 `max_bucket_reso` 只约束放大网格，不限制单轴，例如 3072×64 桶不会被记作 1536）。`--metadata-only` 未读图的统计显示未核对。计划指纹和调度指纹纳入规范化后的 `root_variants`；只改变 JSON 键顺序不改变身份，修改映射或逐次来源会导致精确续训拒绝。latent 缓存对同一资产按解析后的版本身份区分（同资产不同 caption 仍复用，同页两版本不互相覆盖）；共享目录时以最小变体身份作为目录名：v1 1024 缓存可被含 1024 的混合计划复用；v1 1536 缓存在混合计划最小变体为 1536 时复用，若混合计划同时含 1024 则不会误用旧目录，而是安全重建。旧读取器会拒绝 `version` 2。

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

Standard 双进程入口分别为 `accelerate launch --multi_gpu --num_processes 2 --module tools.anima_visit_plan` 和 `accelerate launch --multi_gpu --num_processes 2 scripts/stable/sdxl_train.py`，后接同样选项。各进程必须看到相同的计划、图片和共享输出目录。未开放 LoRA、DeepSpeed、fused backward、自定义数据集类或远程状态恢复。

## Anima Component DDP

**当前范围为 Anima 全参、单机复制式 DDP、Visit Plan v1 或 v2。** 每张卡都要放得下完整模型、梯度和优化器状态。SDXL 仍只支持单来源计划，Component 多卡也未开放给普通目录、其他模型或 Qwen3 联训。单卡和 Standard 任务按原有流程使用。

1. 在 Anima 全参页选择 Visit Plan，指定计划文件，按所需顺序勾选显卡。例如选第 3、1 号卡，子进程使用逻辑设备 0、1。若父进程已有可见卡列表，选择按该列表中的本地编号映射。不要把物理卡号、进程数或 rank 写入训练 TOML。
2. 选择 Component，可从 `component-anima-finetune-muon.toml` 开始。冻结 Qwen3 和 VAE。LLM Adapter 可单独配置 AdamW 和 LR 或冻结。Muon 只用于符合条件的矩阵，必须显式设置独立 AdamW 回退及回退 LR。也可全部使用 AdamW，并分别设置组件 LR。卡数不会自动放大学习率。
3. 使用普通 BF16 混合精度或 FP32。可开普通梯度检查点、静态图和全局梯度裁剪。关闭 CPU/offload 检查点、文本输出缓存、随机改写标注、随机裁剪、色彩增强、Full BF16、FP8、块交换、编译、融合更新和模型分片。详见[参数策略说明](parameter-policy.md#anima-full-with-a-single-host-and-multiple-gpus)。
4. 点击预检。配置可用时，尚未检查的资产和实际参数量会分别标明。修改显卡、清单、策略、缓存、每卡批量或累积后请重新预检。导出 `.dts.json` 会包含有效 TOML、策略文件及其哈希，导入时保留本机当前选卡，重新计算预算。运行时才会核对设备、参数归属、实际元素数和调度器。

在仓库根目录用一个新目录生成离线夹具。它包含两档合成图像、v2 清单、策略文件和有效 TOML。图片尺寸刻意缩小，来源档位与实际分桶尺寸分别记录。以下两条命令不会启动训练。

```bash
python -m tools.visit_plan example demo --component-ddp
python -m tools.visit_plan check demo/plan.json --config demo/train.toml --backend anima-finetune --world-size 2
```

预期为 4 次展示、4 个同步批次、2 个更新窗口、4 个空 rank 占位。名义有效 batch 为 `W × B × G`，本例为 4。每轮分别对每个桶按 `ceil(展示数 / (W × B))` 求同步批次数，再按 `ceil(该轮同步批次数 / G)` 求更新窗口数，最后跨轮求和。尾窗单独提交，按该窗口全局真实展示数归一化。占位会参与通信，不计入展示或损失分母。预检输出 `component_ddp_config_only` 表示通过配置检查，`data_only` 仅表示检查数据。`runtime_verified` 在离线检查时始终为 false。

下面的命令**会启动训练**。先在有对应硬件的机器上准备完整的 `train.toml` 和它引用的同一策略文件、模型路径、清单和新输出目录。CLI 读取有效训练 TOML，不能将 GUI 的 `.dts.json` 直接传给训练器。保持相同工作目录。选择两张可见 GPU 时，启动和从已有状态恢复分别使用以下命令。

```bash
accelerate launch --multi_gpu --num_machines 1 --num_processes 2 --module tools.anima_visit_plan --config_file train.toml
accelerate launch --multi_gpu --num_machines 1 --num_processes 2 --module tools.anima_visit_plan --config_file train.toml --resume output/run-step00000100-state
```

设置 `save_state=true` 和 `save_every_n_steps` 后，在完整窗口边界保存。只有所有进程都完成写入并核对文件清单后才会发布断点。恢复使用实际生成的状态目录，包含模型、组合优化器与调度器、`dts_parameter_policy_manifest.json`、`dts_visit_progress.json` 和各 rank 的 RNG 文件。保持 W/B/G、种子、输入、预算、来源、冻结集合、优化器、LR、调度器、损失函数、时间步、精度与梯度配置一致。冻结的 Qwen3、VAE 和分词器也要保持一致。已完成的计划仍会验证状态，随后退出。改分组、LR 或拓扑请用模型权重新建任务，不传 `--resume`。共享磁盘缓存的复用资格独立于续训资格。内存缓存只重建各进程剩余批次所需的资产，包含占位读取。

### 多卡随机种子、续训与损失

- 新任务显式设置 `seed` 时，请用 0 到 4294967295 之间的整数。展示分桶、水平翻转和模型初始化共用原种子。模型同步后，各进程用 `(seed + rank) % 2**32` 分别生成训练噪声和时间步。离散时间步偶尔相同是正常的。
- 续训沿用断点中的每个 rank 的随机状态。旧版断点如果保存了相同的随机流，续训也会延续它们。要改用独立随机流，请加载模型权重新开任务。各 rank 可以读取同一份断点在不同目录的副本，训练器会在加载权重和预热前核对所有状态文件的相对路径、大小与摘要。相同步数的不同训练结果不可混用。
- 默认损失是 `l2`，也可用 `l1`。选 `loss_type="huber"` 或 `loss_type="smooth_l1"` 时，请同时显式设置 `huber_schedule="constant"`。固定版本的 Anima 没有给阈值函数提供噪声调度器，因此这里不能使用默认的 `snr` 或 `exponential`。请使用数值型的正数 `huber_c` 和 `huber_scale`（默认分别为 0.1 和 1.0）。预检会拒绝乘积或其平方在计算时溢出或归零的配置。
- 每次成功更新记录一次 `loss`。分子是所有 rank 在该窗口内有效展示的损失之和，保留掩码和逐样本权重，分母是实际有效展示数。空占位不参与统计。梯度累积和 DDP 的反传补偿不进入日志。`avr_loss` 和 `loss/epoch` 按本次启动以来的有效展示数加权，断点恢复后从剩余展示重新累计，更新编号接续原进度。

### 离线回归与双 CUDA 验收

在安装训练依赖并初始化固定子模块的环境中执行。前四条使用合成数据和 CPU，生成训练器测试只替换外部权重及重型模型计算。可通过 `DTS_DDP_LOG_DIR` 保留各 rank 的日志。浏览器测试还需要 Playwright 和 Chromium。

```bash
python -m unittest -v tests.test_anima_ddp_host tests.test_anima_ddp_contract
python -m unittest -v tests.test_anima_ddp_numerics
python -m unittest -v tests.test_anima_ddp_entry
python -m unittest -v tests.test_anima_ddp_faults
python -m unittest -v tests.test_anima_ddp_browser
```

Linux 实机另行显式启动下列小模型验收，输出目录必须是新目录。脚本检查两卡 NCCL、BF16、梯度更新与恢复，记录每卡显存峰值、共享缓存命中和包含诊断与保存开销的吞吐。CPU 测试不能证明实机性能。正式权重和长程收敛仍需单独验证。

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m tools.verify_anima_ddp_cuda --run --output /tmp/dts-anima-nccl
```

## 分桶、尾批与恢复

- `max_train_epochs` 省略或为 1 即完整遍历所有 cycle 一次。每轮独立建桶，桶内保留输入相对次序，用种子打乱该轮的批次。预取和诊断不推进训练进度。
- 每个桶按每卡 batch 乘 world size 向上取整得到同步批次数。将一轮的批次数相加，按累积步数向上取整，再把各轮的优化步数相加。轮末不足一次累积也同步。显式 `max_train_steps` 可截短预算，预检会列出剩余展示数。超过一次遍历会报错，首版不开启重放。
- 某个 rank 没有真实样本时仅做一次同形状的零权重占位前向。占位没有有效 ID。梯度分母只计该更新窗口内全部 rank 的真实展示数。
- 同一图片可复用兼容的 VAE latent。内存和磁盘都只预热本次训练剩余步数用到的图片。随机裁剪或颜色增强与 latent 缓存互斥。
- 保存使用完整 Accelerate state，含模型、优化器、scheduler、各 rank 随机状态、适用的参数策略状态和 `dts_visit_progress.json`。消费端只在更新边界提交进度。混合精度跳步单独跟踪已消费批次和实际更新数。保存时校验状态文件，再发布完整目录，预留写入空间和校验时间。
- 恢复时增加 `--resume /path/to/checkpoint-state`，用新输出目录或新输出名避免覆盖。保持计划、输入图片、分桶、种子、预算、策略、分词设置和拓扑一致。已完成的计划不会重读首批。只想载入权重时改用新任务的底模路径，不传 `--resume`。序列等价不承诺不同设备的浮点运算逐位一致。

## 跨任务复用图像缓存

在 Anima 全参页把 **VAE latent 缓存** 设为 **Disk**，在 SDXL 全参页启用图像缓存和磁盘缓存。选择 Visit Plan 后可填写共用的图像缓存目录。要跨输出目录复用，请显式指定同一个持久化路径。留空时使用当前任务的 `output_dir/.visit-latents`。仅在内存缓存模式下，进程退出即释放缓存。

两个训练器都接受以下生效 TOML 字段。命令行可用 `--cache_latents --cache_latents_to_disk --visit_latent_cache_dir /data/dts-cache`。路径按启动时工作目录解析。缓存目录不需要放入图片库。导出配置时只记录显式填写的路径，不复制缓存文件。向他人分享配置前请检查个人路径。

```toml
cache_latents = true
cache_latents_to_disk = true
visit_latent_cache_dir = "/data/dts-cache"
cache_text_encoder_outputs = false
cache_text_encoder_outputs_to_disk = false
```

1. **先试跑一小段**。将 `max_train_steps` 限为正整数。一个优化步可能包含梯度累积、多个进程和多张图。预热会合并同图的多次展示。首次为确定分桶与次序仍须检查整份计划的图片尺寸。短任务会在磁盘缓存目录写入可重建的尺寸索引。再次启动仍遍历计划、验证路径和文件属性，对预算内的原图重新计算内容摘要。完整预检始终检查所有图片。若要避免首次扫描全库，请单独准备一份小计划。
2. **预热中断后重启**。使用原缓存目录重新运行。每个文件校验合格后才发布，已完成的文件可以命中，缺失、未完成或损坏的文件重新编码。预热不改变训练步数。如果已有训练断点，请同时传入 `--resume`，预热从已提交的下一批开始。训练状态和图像缓存分开保存，仅有缓存无法恢复优化器或训练进度。
3. **从试跑转为完整训练**。创建新任务并移除短步数上限，沿用缓存路径。不要用短预算的训练断点恢复到不同预算。完整训练和精确续训仍须校验计划及输入。兼容的旧版 Anima 短任务断点沿用原有全量摘要校验。

日志中的 `assets` 是待用的不同图片数，`hits` 是复用数，`encoded` 是本次编码数，`invalid` 是其中因原缓存损坏而重建的数量。磁盘模式下所有 DDP 进程共享同一目录并按图片分工。所有进程需要能读写这处存储。

缓存依据已加载的 VAE 权重和精度、训练后端、源图版本、图片标识和内容、分桶与缩放尺寸、插值、翻转和透明度掩码设置区分。新任务更改 caption、训练步数或 batch 无需为相同图片重新编码。无论是否启用 `skip_cache_check`，均会核对磁盘缓存身份和内容完整性。不会读取图片旁的旧 NPZ、旧任务随机目录或文本编码缓存。

请使用可信的缓存目录。命中仍需读取缓存文件做完整性检查，VAE 也需要加载以确认权重。存储费用按实际分桶估算。以 Anima 1024 × 1024、16 通道、8 倍下采样、FP32 缓存为例，单张约 1 MiB，百万张约 0.95 TiB，开启翻转还需要第二份 latent。另需预留掩码、文件系统及断点空间。更换 VAE 或配置后，旧缓存保留，确认没有任务在读写后再自行清理。

### 水平翻转与旧断点

启用 `flip_aug` 时，Anima 和 SDXL 都按计划种子与展示 ID（`cycle`、`pos`）决定是否水平翻转。重复展示同一张图片时可以选不同方向。同一次展示在续训、更改 DataLoader worker 数、跨轮或重建缓存后仍选相同方向。原图、latent、透明度掩码和裁剪信息由训练器一起处理。普通目录训练保留原有随机翻转方式。

新断点在启用翻转时记录 `visit_flip_policy`。**来自 `ad8af23` 的 Visit Plan 任务**按下表处理。

| 原任务设置 | 新版能否用 `--resume` 继续 |
|---|---|
| Anima 或 SDXL 关闭翻转 | 可以，仍须通过原有计划、采样与状态校验 |
| SDXL 开启翻转，使用内存或磁盘缓存 | 可以，沿用原有逐次展示的方向映射，不修改旧断点 |
| SDXL 开启翻转，未缓存 latent | 不能保证恢复同一方向，扫描计划前拒绝 |
| Anima 开启翻转，任意缓存模式 | 不能保证恢复同一方向，扫描计划前拒绝 |

旧随机翻转任务要保留训练进度，只能在原版本中按原配置继续，仍有翻转偏差风险。要使用新版规则，请仅加载模型权重新建任务。不要编辑进度文件或中途切换翻转开关。兼容的磁盘缓存已经保存原图和翻转图，选择规则变化无需重新编码。其他随机增强及跨硬件数值一致性不在此保证范围内。

### SDXL 后验采样与断点兼容性

**早于 `ad8af23` 的 SDXL Visit Plan 断点缺少采样方式记录，新版会在扫描计划前拒绝 `--resume`。** 这包括旧版未开启缓存的任务。要保留原任务的进度，请用保存断点时的版本与配置继续，原版本的采样限制仍然存在。要采用新版采样，请只加载模型权重并新建任务，重新开始优化器、学习率调度和展示进度。已有的兼容 v1 磁盘缓存仍可复用，无需删除或手动编辑进度文件。

新断点会记录采样方式。启用缓存的任务还记录 VAE 身份，在命中缓存或重新编码前验证。续训可以切换内存与磁盘缓存，不能切换到不缓存的在线采样，也不能更换 VAE 权重、精度或影响缓存身份的环境和设置。

两种缓存都按图片独立抽取后验噪声，翻转图使用同一随机数序列的下一次抽样。预热不消耗训练随机数。训练时按计划种子和展示 ID 决定是否翻转，重复图片可以有不同方向。改变 VAE 批次形状、硬件或计算内核可能带来浮点舍入差异。如需逐元素比对，请在同一环境中从首次生成缓存起使用 `vae_batch_size = 1`。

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
