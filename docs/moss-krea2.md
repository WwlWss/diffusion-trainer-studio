# MOSS-Image 与 Krea 2 RAW 标准训练（实验）

这里的全参指整个 DiT，包括 DiT 内部的文本投影和融合层。外部文本编码器与 VAE 始终冻结。LoRA 仅更新 DiT 上的适配器，alpha 等于 rank。四个入口都使用单卡 CUDA、BF16 混合精度和 FP32 可训练参数。当前没有 Component、SD3.5 Full-BF16、分布式训练、断点续训或多标注选项。

| 底模 | LoRA 页面 | 全参页面 |
| --- | --- | --- |
| MOSS-Image Base / SFT | `/lora/moss-image.html` | `/finetune/moss-image.html` |
| Krea 2 RAW | `/lora/krea2.html` | `/finetune/krea2.html` |

## 先检查显存

| 模型 | 仅冻结的 BF16 DiT | 仅全参 DiT、梯度和 AdamW 状态 | 每轮全参文件约占 |
| --- | ---: | ---: | ---: |
| MOSS-Image | 9.47 GiB | 75.73 GiB | 18.93 GiB |
| Krea 2 RAW | 23.88 GiB | 191.03 GiB | 47.76 GiB |

按完整 DiT 的参数量估算。LoRA 还需适配器、梯度及优化器状态。两种模式都要额外容纳 VAE、激活、临时张量、CUDA 运行时和放在显卡上的文本编码器。这些数字是下限，不能据此保证某张卡能完成训练。显存小于 DiT 下限时，训练进程在载入大权重前退出。

MOSS-Image LoRA 默认在 CPU 运行冻结的文本编码器，可减少显存占用，但需要足够的内存并增加耗时。其他页面也可勾选此项。DiT 与 VAE 始终使用 GPU。梯度检查点节省激活占用，缩小分辨率也能降低开销。16 GB 显卡无法用本实现完成上述任何一条全参路径或 Krea 2 RAW LoRA。MOSS-Image LoRA 在 16 GB 上尚未经完整权重验证。

## 安装可选引擎

**仅安装 `requirements.txt` 无法启动这四个训练任务。** 请准备支持 `--torch-backend` 的 [uv](https://docs.astral.sh/uv/getting-started/installation/)、CPython 3.11、支持 CUDA 12.8 的驱动和原生 BF16 显卡。当前锁定环境覆盖 Windows 和 Linux x86-64。首次安装 WebUI 可直接运行 `.\install.ps1 -WithDiffSynth`、`.\install-cn.ps1 -WithDiffSynth` 或 `bash install.bash --with-diffsynth`。

已有 WebUI 时，直接在仓库根目录运行以下命令补装或更新独立引擎。

```text
python tools/install_diffsynth.py
```

脚本在 `.venv-diffsynth` 建立独立的 Python 3.11 环境，下载 CUDA 版 PyTorch 及 [固定版 DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio/tree/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6)，检查依赖并显示 GPU 是否支持 BF16。无需在 WebUI 自身环境安装这些包。已有匹配环境可在启动 WebUI 前把环境变量 `DTS_DIFFSYNTH_PYTHON` 设为其 python 可执行文件的绝对路径。该项不能通过训练表单或 TOML 设置。

### 在 WebUI 检查

打开上述任意训练页面，右侧会显示环境状态。点击 **重新检测** 可在安装或更新后立即复查。四个页面共享最近 60 秒的结果。检查运行在独立进程中，首次导入 PyTorch 可能较慢。预览和导出无需等待检测完成。

- **未安装 / 版本不匹配**。先确认 WebUI 是否指定了 `DTS_DIFFSYNTH_PYTHON`。安装器只管理项目内的 `.venv-diffsynth`。如使用外部解释器，请在该环境中核对版本或取消覆盖后重启 WebUI。
- **CUDA 不可用 / 不支持 BF16**。检查驱动和默认可见的显卡。选择其他训练 GPU 后，仍以启动时的实际检查为准。
- **检测失败**。在仓库根目录运行 `.\.venv-diffsynth\Scripts\python.exe -I -X utf8 scripts/diffsynth_train.py --check`。Linux 将解释器替换为 `.venv-diffsynth/bin/python`。使用外部解释器时请改用其路径。
- **环境可用**。已核对锁定版本、依赖导入、CUDA 与原生 BF16。权重、分词器、数据集和剩余显存需另行核对。环境检查不会下载模型。

### 维护锁文件

[直接依赖](../requirements-diffsynth.txt)记录解析输入。[公共锁文件](../requirements-diffsynth.lock)包含 Python 3.11 运行时的直接与间接依赖，CPU CI 共用这组版本。[CUDA 锁文件](../requirements-diffsynth-cu128.lock)引用公共锁文件，另行指定 PyTorch 的 `+cu128` 构建与 Linux 专用 CUDA 库。安装器以 `--no-deps` 安装明确列出的运行包，随后执行 `uv pip check` 和独立环境检查。锁文件固定包版本和 DiffSynth 源码提交，不包含构建工具链或安装包哈希。

升级时在两个平台分别用 `uv pip compile --python-version 3.11 --torch-backend cu128 requirements-diffsynth.txt` 解析完整依赖，另用 `--torch-backend cpu` 核对 CPU 差异。同步更新两份锁文件，保留平台标记，运行双平台 CPU 测试并用支持 BF16 的 GPU 验证。请勿把 WebUI 主环境的 `pip freeze` 写入这些文件。

## 选择完整本地模型

训练时禁用自动下载。分片可直接填写目录，也可选择带编号的任一分片，DTS 会检查同组编号并按序加载。目录内只放一套权重。分词器需保留原始目录的配置与模板，单独复制 tokenizer.json 不够。

| 字段 | [MOSS-Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) 或 [SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | [Krea 2 RAW](https://huggingface.co/krea/Krea-2-Raw) |
| --- | --- | --- |
| DiT | `transformer/` 下的 diffusion_pytorch_model 分片 | 原生 `raw.safetensors` |
| 文本编码器 | 原模型的 `text_encoder/`，Qwen3.5 | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 权重目录 |
| 分词器 | `tokenizer/`，含聊天模板 | 上述 Qwen3-VL 完整目录 |
| VAE | 原模型的 `vae/diffusion_pytorch_model.safetensors` | [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) 的 `vae/diffusion_pytorch_model.safetensors` |

限原生非量化权重。Krea 2 的 Diffusers transformer 转换版和 Turbo 不在支持范围。引擎会比对键名和张量形状，无法根据形状区分改名的同构权重，请自行核对来源。

## 准备训练数据和结果

1. 将图片与同名 UTF-8 标注放在选定目录中，例如 `train/3_cat/a.png` 和 `train/3_cat/a.txt`。支持递归读取 PNG、JPG、JPEG、WebP 和 BMP。每张图必须有非空标注。一级目录名的 `3_` 表示每轮重复 3 次，普通目录和根目录中的图片每轮各用 1 次。
2. 选择对应页面并设置分辨率、轮数、学习率和梯度累积。每次前向处理一张图，按指定边长等比缩放并居中裁剪。默认边长 512，默认学习率为 LoRA 1e-4、全参 1e-5，默认 LoRA rank 32。先用少量图片跑一轮，检查 loss、梯度和显存。
3. 在 WebUI 预览或导出 TOML。预览只检查配置。启动时先核对本地文件、标注和输出路径，随后独立训练进程验证权重布局和显存。每次训练使用新的 `output_dir/output_name` 子目录，已存在时需换名。
4. 运行目录包含展开后的 `metadata.jsonl` 和每轮的 `epoch-1.safetensors` 等文件。元数据含标注原文。全参文件为 FP32 DiT 状态字典，保留持久缓冲区。LoRA 为 DiffSynth 可读取的 PEFT 适配器键。两种结果均不含外部编码器、VAE 或优化器。使用相同模型管线加载，其他工具的格式兼容性未验证。

也可用独立环境的 Python 从仓库根目录运行 `python -I scripts/diffsynth_train.py --config_file 导出的配置.toml`。训练类型随 TOML 写入，跨模型和跨模式导入会被拒绝。

## 验证范围

实现沿用 DiffSynth 的 [MOSS-Image](https://github.com/modelscope/DiffSynth-Studio/tree/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/examples/moss_image/model_training) 和 [Krea 2](https://github.com/modelscope/DiffSynth-Studio/tree/7d490db324a7da7a4d166bdb03fa50d3e4abf7a6/examples/krea2/model_training) 管线、调度器及流匹配损失。DTS 负责单卡训练循环、FP32 参数更新、梯度检查和保存。独立环境下运行 `python -B -m unittest -v tests.test_diffsynth_engine`，可验证完整 DiT 的结构以及缩小版真实 DiT 的梯度更新、冻结范围和保存重载。测试替换了分词器、文本编码器与 VAE，不包含原始大模型的训练、长程稳定性或画质验收。
