# Anima 0B 无更新验证

本入口比较冻结的原版 40 层图像主干在旧教师条件和新学生条件下的单步速度。仅支持单进程，不启动训练，不创建优化器。使用原 DTS 训练依赖和已初始化的 `sd-scripts`。在仓库根目录单独启动进程，将所有私有文件放在 Git 工作树外。输出必须指向新目录。

## CPU 自检

```sh
python -B -m tools.anima_q35_validate --self-test --out ../private/zero-b-check
```

自检使用随机初始化、缩小图像通道的 40 层 DiT 和完整宽度的六层 Adapter。它通过实际生成的 `anima_train.py` 验证两条输入路径，随后对同一组合成输入单独求两投影梯度，检查权重和缓冲区保持不变。自检不读取预训练权重，不能判断图像质量。

## 已获准的离线特征与权重

先通过第零阶段工具导出学生 Adapter、原生特征、教师特征和分区清单。开发集需有一组可信对照提示和独立的空提示校准行。以下命令使用这些文件，另生成形状为 `[1,16,128,128]` 的合成 latent。按清单顺序选取第一组可信对照，以及可用时第一条不可信样本。

```sh
python -B -m tools.anima_q35_validate --base ../private/anima.safetensors --adapter ../private/student --split ../private/split --native ../private/native --teacher ../private/teacher --partition dev --synthetic-latent 128 128 --device cuda --dtype bf16 --out ../private/zero-b-smoke
```

需要已授权图像的验证时，将 `--synthetic-latent 128 128` 替换为 `--latents ../private/approved.safetensors --latents-sha256 <批准文件的完整SHA256>`，改用新的输出目录。合成 latent 的误差只能核对流程。使用 `--partition test` 时应先冻结版本和评估方案，保留一次最终对照。默认拒绝未对齐的 `initialized`、`source_calibrated`，仅在有意测对照基线时加入 `--allow-unaligned`。

### 已授权 latent 的输入格式

一个 safetensors 文件只包含选定分区中明确批准的样本。每个张量名是分区记录的 `key`，内容为已完成裁切、翻转和 Anima VAE 归一化的单图 latent，形状为 `[1,16,h,w]` 或 `[1,16,1,h,w]`。高宽均为 2 到 512 的偶数。至少一项须能关联可信提示对。文件头的五个 metadata 字段都是字符串。

| 字段 | 内容 |
| --- | --- |
| `schema` | `q35.latents.v1` |
| `split_id` | 本次验证分区的指纹，与两个特征库一致 |
| `base_id` | 基座文件 SHA-256，与教师及 Adapter 一致 |
| `vae_id` | 生成 latent 的 VAE 文件 SHA-256 |
| `records` | JSON 数组字符串。每个对象仅含 `key`、`asset_id`（图像版本 SHA-256）、`crop`（左、上、右、下四个非负整数）和 `flip`（布尔值） |

验证器核对完整文件摘要、分区、基座、特征来源和记录绑定。图像及 VAE 已在上游处理，须由文件提供方确认图像、VAE、裁切和方向记录。验证器不会从磁盘重新寻找图像或重抽标注。

## 判读结果

本地 `result.json` 记录各样本的输入摘要、布局和原始误差。教师、学生、空提示及同对另一提示共用同一个含噪 latent、时间步和全零 padding。固定 σ 为 0.2、0.5、0.8，按 DTS 的 1000 步时间尺度构造输入。关闭 CFG。每个样本的三档共用一次噪声抽取。

- `fm_mse` 是学生对 `ε − z` 的未加权速度均方误差。不可信样本仅记录该项，另在 `untrusted_fm` 按噪声档单列汇总。可信样本另记 `teacher_fm_mse`。
- `absolute`、`minus_blank`、`minus_peer` 分别比较原始响应、相对空提示的变化和相对配对提示的变化。只有两侧都可信、允许成对比较时才记录最后一项。各项包含均方误差、学生与教师的幅度比和余弦，分母为零时相应比值为 `null`。
- `velocity` 取完整预测。第 1、10、19、24、33、40 层以最多 16 个相同位置的交叉注意力输出作诊断，包含前层累积变化。0A 的固定查询探针单独评估。

逐层诊断从单帧 patch 网格按二维分区取中心点。常规画幅为 4 行 × 4 列，窄图重新分配位置，小于 16 个位置时全部取用。每行结果的 `patch_grid_hw` 和 `attention_positions` 分别给出网格高宽和从零开始的行优先索引。更换选点规则后，请用同一版本重跑全部逐层对照。完整速度与 FM 误差仍取整张 latent。

结果含本地样本标识和资产摘要。请仅分享脱敏后的汇总。
