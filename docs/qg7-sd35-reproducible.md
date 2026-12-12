# QG-7 · SD3.5 Medium 可复现模式与资格复核

此选项只适用于 SD3.5 Medium Component Full-BF16 的两条实验路径。后端资格仍为 `pending`，每次启动都要单独确认。既有参数边界见 [SD3 Full-BF16 范围](parameter-policy-sd3-full-bf16-scope.md)。仅限单进程、单 GPU、512×512、batch 1、rank 和 alpha 为 4、固定缓存与训练目标。R1 使用 AdamW 和累积 1，R2 使用 Muon、显式 AdamW 回退和累积 2。

## 使用与恢复

- 界面在符合条件的 SD3 Component 配置中提供可复现开关。直接训练可给 `scripts/dev/sd3_train_network.py` 添加 `--sd3_reproducible`，也可以在 TOML 顶层写 `sd3_reproducible = true`。只接受布尔值。省略或设为 false 时保留原有注意力选择。单次确认 `--experimental_full_bf16_ack` 只能随本次启动提供。
- 只对 MMDiT 的 24 次联合注意力和 13 次额外图像自注意力选择数学 SDPA。每次调用后还原原先的 PyTorch 后端设置。文本编码器与 VAE 不受影响。数学实现可能增加显存或耗时。后端无法隔离、计算失败或显存不足时停止，禁止自动切回其他内核。释放显存后按原模式重启。
- 要重复一次从头训练，需固定种子、数据顺序与内容、模型、编码器、分词器、环境和配置。相同内核无法保证跨驱动、硬件或软件版本的逐位一致性。短程验证不能推断长程收敛或图像质量等价。

| 存档 | 默认模式 | 可复现模式 |
| --- | --- | --- |
| 历史生产存档，数据顺序和前向记录均为 v1，执行身份与默认设置一致 | 允许按原约束恢复 | 拒绝 |
| QG-7 默认存档 | 允许 | 拒绝 |
| QG-7 可复现存档，顺序、前向记录均为 v2，执行签名绑定数学 SDPA | 拒绝 | 允许 |
| 缺少必要记录、记录矛盾、未完成整轮或已记录的执行身份、调度、样本顺序不匹配 | 拒绝 | 拒绝 |

QG-6 的数学对照由外部诊断脚本临时干预，历史存档未记录该干预。它不能证明生产可复现，也不应作为本模式的恢复起点。新模式需要重新开始。状态恢复还会核对策略、优化器、调度器、进度、随机流和数据顺序。恢复不接受跨模式迁移。常规恢复不重新计算模型、编码器或同路径图片的完整哈希，操作者须保持这些文件内容不变。完整内容核对在离线资格复核中进行。仅有 LoRA 权重不能恢复训练状态。使用其他导出精度或关闭元数据的实验导出不满足资格证据要求。

## 验收与候选证据

沿用 [QG-6 的 8 组、24 进程矩阵与命令](qg6-sd35-stability.md)。本版 `dts.sd35-stability.v2` 通过生产 CLI 启用数学模式，观察器只读实际调用和 ATen 事件。每个前向必须观测到 37 个算子。核对每个进程的 526 对 CUDA BF16 参数和梯度、263 个 LoRA 模块、恢复父状态、模式、拓扑、样本与输入。R2 的 430 个参数归 Muon，96 个归 AdamW。两种模式必须具有相同输入和 Torch CPU、CUDA、NumPy 随机流。

精确复现的容差为零。对每个模式分别进行 16 次比较，权重、解码后的优化器和调度器都须逐位一致。数学模式出现任何差异即失败。默认模式记录实际漂移，始终排除在本轮候选之外。矩阵包含分析器同步开销，正常吞吐另用关闭分析器的独立进程测量。

先用同一干净提交、同一训练环境和离线缓存执行上述矩阵。然后运行联合基线生成器。它使用独立进程执行 R0 准备、预检、生产 CLI 的 CPU 检查、D0 和 R0 GPU 基线，写入原始结果、五份命令记录和摘要。最后的资格复核只使用 CPU。路径均为仓库外可信的本地绝对路径。基线目录与候选报告文件必须尚不存在。

```sh
python -B tools/run_sd35_reproducible_baselines.py \
  --expected-commit "$(git rev-parse HEAD)" \
  --matrix-dir "$matrix" --baseline-dir "$baseline" --assets "$inventory"
python -B tools/qualify_sd35_reproducible.py \
  --expected-commit "$(git rev-parse HEAD)" \
  --matrix-dir "$matrix" --baseline-dir "$baseline" \
  --assets "$inventory" --output "$candidate"
```

- `matrix` 是已完成的 v2 矩阵原始目录，保留 plan、environment、result、每个进程的启动记录、日志、算子轨迹与全部检查点。
- `inventory` 独立固定四个 safetensors 文件及 R0 的一张 PNG 和同名 txt。JSON 以文件绝对路径为键，每个值包括整数 `bytes` 和十六进制 `sha256`。不从被验收的输出反推可信清单。
- `baseline` 使用同一提交的 D0/R0 联合归档。保存 `run_parameter_policy_execution_gpu_matrix.py` 的 `d0.json`、`prepare_sd3_component_baseline.py` 与 `run_sd3_component_gpu_evidence.py` 生成的 `r0/`、两次输入清单 `inputs-before.json`、`inputs-after.json` 及 `summary.json`。输入清单还要覆盖三套离线分词器、R0 策略和清单。联合摘要包含 sha、tree、mode=both、status=pass、checks 及除摘要本身以外的全部文件相对路径、大小和 SHA-256。复核会重新计算文件、D0 八项十四阶段、R0 混合精度状态和矩阵结果。
- 主机只匹配配置与 R1/R2 参考用例。匹配不代表模型或资产已验真。离线报告必须由可信操作人员在原验收目录生成，哈希不能鉴别证据来源。请求、配置与离线报告均无权改变正式资格表。

候选复核通过后，还需核对同一提交和文件树的 Windows、Ubuntu CI，审阅无分析器性能、异常路径，并独立检查原始证据。放行和扩大参数范围分别决策，本阶段均不自动执行。
