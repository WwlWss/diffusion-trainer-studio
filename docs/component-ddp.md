# SDXL LoRA Component 多卡训练（实验）

首版支持一台主机上的多张 CUDA 显卡。每张卡使用一个进程，训练 U-Net 的原生 `networks.lora` 适配器。多张实体 GPU 和完整 SDXL 底模的联合验收尚未完成，功能默认关闭。使用与开发分支对应的 DTS 主训练环境即可，无需 DiffSynth 环境。

## 从单卡开始

1. 在 SDXL LoRA 页面加载 [Component：SDXL LoRA — Muon + AdamW（实验性 DDP）](../config/presets/component-sdxl-lora-ddp.toml)。先选择一张卡，提供底模、数据集和新的输出目录，确认能训练并加载导出的 LoRA。
2. 预设用 Muon 更新 U-Net 注意力中符合条件的矩阵，其他参数回退到 AdamW。前馈层直接用 AdamW。这样即使注意力层的所有参数都适用 Muon，两套优化器也都有实际工作。其余适配器和文本编码器冻结。学习率仅作示例。
3. 初次比较建议选 BF16 混合精度、SDPA、每卡批量 1、固定种子和 0 个加载进程。另可使用 `mixed_precision = "no"`。确认没有从旧配置继承自定义网络参数、断点恢复、梯度检查点或训练预览。
4. 启用实验开关后重启 WebUI，再在显卡设置中明确选中两张卡。留空仍为单进程。预览会显示 DDP 警告或阻断原因。导出的配置包不保存卡号或实验开关，导入后需重新选卡。

在项目根目录激活主训练环境后，按系统运行以下命令。开关仅需设在启动 WebUI 的终端中。

**Windows PowerShell**

```powershell
$env:DTS_EXPERIMENTAL_COMPONENT_DDP = "1"
python gui.py
```

**Linux**

```bash
DTS_EXPERIMENTAL_COMPONENT_DDP=1 python gui.py
```

Linux 使用 NCCL，Windows 使用 Gloo。Windows 版通过本机临时文件协调启动，避免依赖 libuv。共享机器应让机主或调度器先分配设备。多卡 Component 启动器会依照父进程的 `CUDA_VISIBLE_DEVICES` 把界面逻辑卡号映射回分配范围。单卡试跑可只暴露一张获分配的卡，并在 UI 留空。

## 支持范围

- 每张卡保存一个模型副本。DDP 用于提高吞吐量，单卡仍需容纳模型、梯度、优化器状态和激活。
- 批次完整时，等效批量为每卡批量 × 卡数 × 梯度累积步数。双卡、每卡 1 张、累积 2 次等效于每次更新 4 张。每个进程的局部批次等权参与归约。数据桶尾批可能不满，Accelerate 也可能为对齐进程而补样。首次核对样本覆盖时，让总批次数能被卡数与累积步数的乘积整除。
- 每个进程先核对参数注册顺序、实际归属、配置、调度器和批次数。通过后由 DDP 负责梯度同步。各进程在本地对同步后的梯度执行相同的 Muon 和 AdamW 更新。预热及衰减步数按优化器更新次数解释。
- 只由主进程导出 LoRA 权重。建议保留元数据以核对 `ss_dts_component_ddp_world_size`、`ss_dts_component_ddp_backend` 和 `ss_dts_parameter_policy_profiles`。不支持多卡保存训练状态、断点续训或切换卡数恢复。
- 暂未开放其他模型、全参训练、文本编码器训练、Full-BF16、FP16、Multi-Caption、FSDP、DeepSpeed 或跨主机训练。SD3.5 Medium Component Full-BF16 仍遵循独立的单卡实验条件。
- 训练预览采样、梯度检查点、自定义数据集或网络参数及部分并发写缓存选项会被拦截。以参数预览的具体提示为准。不要通过修改训练器绕过检查。

## 本地离线复验

在主环境从仓库根目录直接运行。以下命令使用小张量和临时数据，无需下载底模。

```bash
python -B -m unittest tests.test_component_ddp tests.test_stable_component_ddp
python -B -m tests.component_ddp_probe --device cpu
python -B -m tests.component_ddp_trainer_smoke
python -B -m tests.component_ddp_trainer_smoke --persistent
```

优化器探针比较单进程参考与双进程的梯度、权重、动量和学习率，并验证 Accelerate 保存重载后再更新一步。训练器测试使用微型 U-Net、真实 LoRA、8 张临时图片和两轮训练，核对样本覆盖、四次更新及导出文件。CPU 测试用 Gloo 替代生产 CUDA 拓扑检查。Windows 仅一张可见显卡时，可另外运行以下 BF16 演练。

```powershell
python -B -m tests.component_ddp_trainer_smoke --device shared-cuda
```

共享单卡模式只在测试进程中启用，不能证明跨卡传输可用。

## 两张实体卡到位后的验收

1. 记录显卡型号、驱动、系统和主环境 PyTorch 版本。运行 `nvidia-smi -L`，并确认分配了同机至少两张支持 BF16 的独立 CUDA 设备。Linux 可用 `nvidia-smi topo -m` 记录互连。
2. 在主环境运行下列命令。二者都会自行启动两个进程，不要再外套 torchrun 或 accelerate。CUDA 模式执行生产设备校验，缺卡时直接失败。

```bash
python -B -m tests.component_ddp_probe --device cuda
python -B -m tests.component_ddp_trainer_smoke --device cuda
```

3. 两项都通过后，使用同一 SDXL 底模和小数据集从 WebUI 分别跑单卡与双卡 20 次更新。保持等效批量、种子、学习率和调度一致，各自使用新输出目录。在第 10、20 步保存 LoRA，确认两卡都有负载、两种优化器生效、损失和权重有限、每个保存点仅有一份可重新加载的权重。
4. 记录吞吐量、每卡显存峰值和损失曲线，核对相同提示词和种子下的出图。真实训练会按进程拆分噪声流，无需强求单卡和双卡生成结果逐位一致。单独记录已验证的操作系统和卡数，双卡结果不能代替四卡验收。
