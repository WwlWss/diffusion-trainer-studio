# Component 模式的 SGDNesterov8bit

bitsandbytes 0.46.0 的 `SGD8bit` 接收 `nesterov=True`，实际仍按普通动量更新。Component 模式改由 [DTS 子类](../mikazuki/sgd_nesterov_8bit.py) 计算 Nesterov 方向。Standard 路径保持原状，使用该版本原生 `SGD8bit` 时仍有上述限制。此项修复未改变 true-BF16 资格。

## 更新和恢复

令 `g` 为梯度加上 `weight_decay * p`，`μ` 为动量系数。每个参数首次收到梯度时，动量 `v = g`。后续先读回上一步的动量，再计算 `v = μ * v_prev + g`。当前参数按 `p -= lr * (g + μ * v)` 更新，学习率取自当前参数组。

动量和更新方向在 FP32 临时张量中计算。对达到 `min_8bit_size` 的参数，以 256 个元素为一块，将动量量化后保存到 `uint8` 的 `state1`，下一步按 `qmap1` 和 `absmax1` 解码。更小的参数沿用 bitsandbytes 的 FP32 状态。非均匀梯度可能引入量化误差。临时张量会占用额外显存。

只支持 bitsandbytes 0.46.0 和稠密梯度。默认 `momentum=0.9`、`weight_decay=0`、`min_8bit_size=4096`，要求动量在 0 与 1 之间，权重衰减非负，阈值为非负整数。固定 `nesterov=True`、`dampening=0`、`block_wise=True` 和 `percentile_clipping=100`。不支持的组合在配置或构造阶段报错。

新存档在子优化器各参数组中写入 `dts_nesterov_format=dts_nesterov_blockwise_v1`。旧版同名优化器使用普通动量。恢复时如果缺少或不匹配该标记，DTS 会在装载任何子优化器前拒绝存档。如需沿用旧模型权重，请用这些权重重新开始训练，重新初始化优化器。

## 数值回归

在安装项目固定依赖的环境中，从仓库根目录运行[独立检查](../tests/qg5_optimizer.py)。CPU 模式仅屏蔽 bitsandbytes 基类无条件执行的 CUDA 同步，仍使用真实分块量化和反量化算子。CUDA 模式不作替换，找不到 CUDA 时返回非零退出码。

```sh
python -B -m tests.qg5_optimizer --device cpu
python -B -m tests.qg5_optimizer --device cuda
```

每组使用 8192 个初始值为 1 的 FP32 参数，连续两次反向传播产生 1 和 −0.25 的梯度。默认动量为 0.9。表中给出两组学习率下的预期权重。

| 学习率 | Nesterov 第一步 | Nesterov 第二步 | 普通动量第一步 | 普通动量第二步 |
| --- | --- | --- | --- | --- |
| 0.1 | 0.81 | 0.7765 | 0.9 | 0.835 |
| 0.025 | 0.9525 | 0.944125 | 0.975 | 0.95875 |

脚本逐元素对比原生 PyTorch Nesterov，要求最大绝对误差不超过 `2e-6`，并确认两步均可与普通动量区分。第一步后序列化并重载优化器，要求恢复后的第二步与连续运行结果完全相同。其他用例覆盖非均匀梯度、分块尾部、组学习率变更、权重衰减、小参数、旧版存档和不支持的配置。成功时标准输出给出 JSON，标准错误输出各项测试结果。CPU 记录不能替代真实 CUDA 验收。
