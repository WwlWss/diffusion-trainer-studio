# QG-5 修复和复验边界

本轮保留 SD3.5 Medium Component LoRA 的实验状态。每次启动仍须明确确认 Full-BF16。预览、导出、导入和恢复均不能沿用前一次确认。正式资格保持 pending。

## 兼容性

- 修复 SD、SDXL、Flux 全量训练和 Anima 两处 Component 入口的训练准入。已有 Anima 补丁目录需要通过当前补丁检查，过期目录应重新生成。
- Component 的 [SGDNesterov8bit 更新与状态格式](qg5-component-nesterov.md) 已变化。旧普通动量状态无法恢复为 Nesterov。
- SD3.5 实验仅覆盖固定 512×512、batch 1、单进程、零加载工作线程、恒定学习率 0.0001、梯度裁剪范数 1。R1 使用 AdamW 并累积 1 批，R2 使用 Muon 和显式 AdamW 回退并累积 2 批。每轮须能划分为完整累积组。数据集构建后才可判断批数，R2 请检查图片数和重复次数。
- 恢复请指定绝对步数目标并保留完整状态目录。新增的 `dts_sd3_data_order.json` 记录种子、批数、累积数和初始桶索引、样本键及标题的摘要。未显式提供种子时从状态读取。旧实验存档缺少顺序记录，需要重新起训。摘要不验证文件内容，请保持模型和训练数据不变。
- 仅在支持的轮次边界恢复。载入前检查原始优化器状态、子调度器和随机状态文件。载入后校验实际累积步数、优化器、调度器和随机数生成器。加载日志会消耗 Python 全局随机数，因此日志结束后会重新应用存档中的 Python 随机状态。采样顺序相同并不保证 CUDA 计算结果逐位相等。

## 整合版兼容性说明

- Component 页面导入及自定义参数仅接受平铺的 Trainer TOML。嵌套表在训练脚本中会被展开，可能改变预览时的参数。将表内的训练参数移到顶层，并通过 WebUI 配置策略与多标注。
- SD3.5 Full-BF16 的 VAE 和文本编码器缓存批量均固定为 1。保留默认值即可。恢复会重新建立缓存，变更批量可能导致相同种子得到不同输入。
- 恢复 SD3.5 实验时，加载前会核对 `model.safetensors` 与当前适配器的键、形状、BF16 类型、有限值和 alpha。AdamW 的二阶矩必须非负。请保留完整的原始训练状态目录。

## 复验

在仓库根目录、具备对应依赖的环境中运行以下专项检查。CPU 环境和安装版本见 [QG-5 工作流](../.github/workflows/qg5-sd35-repair.yml)。

```sh
python -B -m unittest tests.qg5_entries tests.qg5_sd35 tests.test_sd3_resume_cursor tests.test_sd3_ui_resume tests.test_sd3_full_bf16_scope tests.test_parameter_policy_qg3_sd35
python -B -m tests.qg5_optimizer --device cpu
python -B -m tests.qg5_optimizer --device cuda
```

候选提交需通过 Windows 与 Ubuntu 的 SR1、E2 和专项检查。另在同一提交上复验 D0 八项、R0 混合精度基线、R1、R2 及多图跨轮恢复。记录实际样本顺序、梯度与参数精度、状态来源、有效更新和恢复后的数值差异。独立审查这些证据后再决定是否扩大范围。
