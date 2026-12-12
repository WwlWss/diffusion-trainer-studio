# QG-6 SD3.5 Medium Component 数值稳定性

本实验只收集证据。`sd3-lora` 的正式 Full-BF16 资格保持 pending，每次执行矩阵都需要明确确认。生产训练的注意力实现、准入范围和运行时资格表保持原样。

## 预先约定的矩阵

所有实验均为单进程单 GPU，512×512，batch 1，rank 和 alpha 都为 4，学习率 0.0001，裁剪范数 1。只训练 MMDiT 的 attention、MLP、modulation/norm 适配器。训练目标为两个完整轮次，在轮末保存检查点。A、B 是从头训练的独立进程。C、D 均从 **A 的第一个轮末状态** 各自启动新进程。每行都运行 default 和 math 两种模式。

| 配置 | 数据 | 每轮批数 | 累积 | 恢复步骤 | 种子 | 进程 |
| --- | --- | ---: | ---: | --- | --- | --- |
| R1 AdamW | 单图，目录类词 smoke | 1 | 1 | 1 → 2 | 123456 | A、C |
| R2 Muon 和 AdamW 回退 | 同图重复两次 | 2 | 2 | 1 → 2 | 123456 | A、C |
| R2 多图 | 四幅不同 JPEG 和各自的 txt | 4 | 2 | 2 → 4 | 123456、20261213 | A、B、C、D |

共 8 个组合、24 个进程。仅诊断子进程在 MMDiT 的 attention 中选择 MATH，其他调用不改。每次前向实测 24 次联合注意力及 13 次额外注意力的 ATen 算子。default 由 Torch 正常选择，math 必须实际使用数学实现。两者各自在组内比较权重，不要求不同内核输出逐位一致。

## 通过条件与数值口径

1. 提交和文件树固定，工作树干净，模型、三份外置编码器、分词器快照、策略及数据哈希在运行前后相同。所有进程退出成功。实际样本序列须符合独立重放，恢复后的每一批与 A 对应批次的潜变量、噪声、时间步和两类文本条件哈希必须一致。两种后端也使用相同输入。
2. 每步同步反向使用训练器的 CUDA BF16 审计，每个进程日志须包含 526 对参数和梯度。独立检查 526 个 BF16 参数、263 个 LoRA 模块、策略、物理状态、恢复来源、优化器和调度器时钟。拒绝非有限值、无效更新、错误归属和不完整记录。
3. **精确复现的容差为零**。逐位比较权重、按类型和张量字节比较解码后的优化器与调度器。每组比较所有可用终态对，多图另比较 A/B 在第一个轮末的状态。调度器漂移直接判失败。math 组任一不一致标记为 `control_failed` 并返回失败。default 的非零差异标记为 `drift_observed`。矩阵命令成功只说明证据完整且数学对照通过，查看 `default_exact` 判断默认路径是否精确复现。
4. 权重差距按拼接后的 L2 范数计算。有效 LoRA 用 263 个模块的矩阵乘积差的联合 Frobenius 范数，alpha/rank 为 1。两类相对差分别除以同一组 A 的第一轮末至第二轮末相应更新量。分母为零即失败。比较 A/C、A/D 和同源 C/D，另列 A/B。A/B 包含前轮已经累积的分歧，不能拿来设定恢复容差。
5. CPU、CUDA 生成器在恢复时由训练器进行校验。另对相同配置、轮次下的 Torch CPU、CUDA 和 NumPy 完整随机状态摘要进行比对。Python 日志可能消耗随机数，精确判定不比较日志文本、UUID、压缩封装及最终 Python 随机状态。耗时包含诊断同步和算子观测，显存为进程峰值，均不代表生产性能。

本实验没有预设允许质量退化的非零容差。单卡、两轮、两个多图种子不足以证明长程收敛或画质等价。即使精确复现，也不能自动放行。正式资格仍需同一提交的 D0 八项、R0 混合精度基线、双平台 CPU 回归及独立审查。

## 离线操作

使用仓库锁定的 Python 3.11 与 CUDA 依赖，准备好三套本机分词器缓存、含 VAE 的 SD3.5 Medium、三份编码器、一张 PNG 和仅含四张 .jpg 及对应 .txt 的目录。工作目录须为仓库外尚不存在的绝对路径。下例从仓库根目录执行。

```sh
sha=$(git rev-parse HEAD)
work=/absolute/path/to/new-evidence
python -B tools/run_sd35_stability_matrix.py prepare --expected-commit "$sha" --work-dir "$work" \
  --model /models/sd3.5_medium.safetensors --clip-l /models/clip_l.safetensors \
  --clip-g /models/clip_g.safetensors --t5xxl /models/t5xxl_fp16.safetensors \
  --single /data/one.png --four /data/four
python -B tools/run_sd35_stability_matrix.py run --expected-commit "$sha" --work-dir "$work" --experimental-full-bf16-ack
python -B tools/run_sd35_stability_matrix.py verify --expected-commit "$sha" --work-dir "$work"
```

`prepare` 构造两份受限策略并复制数据。确认仅用于本次固定矩阵的子进程，配置中不保存确认值。`verify` 在原路径读取原始证据并重新计算结果，无需运行训练。完整结果见 `result.json`。若证据已损坏，请在新目录重新执行，避免覆盖已有记录。

```sh
python -B -m unittest tests.qg6_plan tests.qg6_state tests.qg6_metrics tests.qg6_worker
```
