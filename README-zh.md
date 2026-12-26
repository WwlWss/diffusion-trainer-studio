<div align="center">

<img src="assets/dts-logo.webp" width="200" height="200" alt="Diffusion Trainer Studio" style="border-radius: 25px">

# Diffusion Trainer Studio

_✨ 多架构 Diffusion 模型训练工作台 ✨_

**v2.0.0**

</div>

<p align="center">
  <a href="https://github.com/WwlWss/diffusion-trainer-studio">GitHub</a>
  ·
  <a href="https://github.com/WwlWss/diffusion-trainer-studio/releases">Releases</a>
  ·
  <a href="README.md">English README</a>
</p>

Diffusion Trainer Studio（DTS）是一套用于 LoRA 训练和全参微调的 WebUI，基于秋葉的 [LoRA-scripts / SD-Trainer](https://github.com/Akegarasu/lora-scripts) 和 [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) 开发。DTS 在训练页面里增加了两项可以独立使用的控制。

| 你想做什么 | 从这里开始 |
| --- | --- |
| 只训练部分 LoRA，给不同组件设不同学习率，或在同一次训练中搭配 Muon 和 AdamW | [Component 按组件训练](#component-按组件训练) |
| 给一张图同时准备自然语言和标签，按 7∶3 抽取，只打乱标签 | [Multi-Caption 一图多提示词](#multi-caption-一图多提示词) |

[支持的模型](#主要训练工作流) · [安装与独立训练环境](#安装) · [启动 WebUI](#启动-webui)

## Component 按组件训练

训练 SDXL LoRA 时，如果只想调整 U-Net 的注意力和前馈网络，同时保持文本编码器不变，可以把这两组适配器打开，给它们设置不同的学习率，再冻结其余组。**Component 让你在一次训练里逐组决定哪些参数更新、用哪个优化器、学习率是多少。**

组件按模型结构和功能划分，各模型的清单不同。LoRA 页面控制挂在对应模块上的适配器，底模保持冻结。全参微调页面直接控制模型原有参数，也能选择冻结其中一部分。多个组件可以共用一份优化器配置（Optimizer Profile），同时保留各自的学习率。

### 为什么要搭配 Muon 和 AdamW

[Muon](https://kellerjordan.github.io/posts/muon/) 对矩阵更新做近似正交化，主要面向隐藏层的权重矩阵。即使在同一层里，线性层的权重可能是二维矩阵，偏置却是一维向量。**能否使用 Muon 取决于参数的形状和用途，单看层号无法判断。**

以 [Flux 全参预设](config/presets/component-flux-finetune-muon.toml) 为例，双流块和单流块都指定 Muon 为主优化器、AdamW 为备用优化器。加载模型后，DTS 逐个检查可训练参数。

| 参数 | 这份预设如何更新 |
| --- | --- |
| 双流块和单流块中符合规则的隐藏层二维权重 | Muon，学习率 `1e-4` |
| 同组中不符合条件的参数，如偏置 | AdamW，学习率 `1e-4` |
| 输入与条件投影、输出层、调制与归一化等其他组 | AdamW，学习率 `5e-5` |

DTS 只把模型规则允许的隐藏层二维权重交给 Muon。LoRA 还会检查适配器所挂载的原始线性层。卷积核、归一化向量等需要其他优化器。**备用优化器在训练前就分配好**。如果遇到不符合条件的可训练参数且没有指定备用方案，DTS 会报错并停止。

实际分配可以在训练日志中核对。在 [SD3.5 Medium 的 R2 实验](docs/qg8-sd35-long-review.md)中，526 个可训练 LoRA 参数张量里，430 个由 Muon 更新，96 个由 AdamW 更新。这个比例只代表该次配置，不能据此推断画质提升。

### 从内置预设开始

即使全程使用 AdamW，分组也方便做对照实验。固定数据、种子和训练步数，每次只改变一个组件的学习率或冻结状态，就能比较这项改动对生成结果的影响。

| 想验证的问题 | 可加载的预设 |
| --- | --- |
| 只训练注意力和前馈网络会怎样？ | [SDXL LoRA](config/presets/component-sdxl-lora-selective.toml) 仅训练这两组 U-Net 适配器，分别使用 AdamW `1e-4` 和 `7.5e-5` |
| 能否给两个文本编码器单独调低学习率？ | [SDXL 全参](config/presets/component-sdxl-finetune-split-lr.toml) 给 U-Net Transformer 设 `1e-6`，两个文本编码器分别设 `5e-7` 和 `2.5e-7` |
| 怎样保留 Qwen3，只在 DiT 内混用优化器？ | [Anima 全参](config/presets/component-anima-finetune-muon.toml) 冻结 Qwen3，在自注意力、交叉注意力和 MLP 中搭配 Muon 与 AdamW |

1. 打开对应的训练页面，点击 **加载训练预设**，选择名称以 `Component` 开头的预设。也可以从已经能运行的 Standard 配置切换 **优化模式**（`optimization_mode`）到 `component`。
2. 核对每组的训练开关、优化器配置和学习率。预设里的数值仅用于演示。使用 Muon 时，给需要回退的组件指定备用优化器。
3. 在**参数预览**中检查分组规则和冲突。实际张量归属要等模型加载后才能确认。导出时保留完整的 `.dts.json` 配置包，断点续训时 DTS 会核对参数与优化器的对应关系。

默认模式仍为 `standard`。切换、导入和断点续训的限制见 [Component 使用指南](docs/parameter-policy.md)。

**实验性多卡训练**目前只支持在同一台主机上训练 SDXL LoRA 的 U-Net 适配器。[混合优化器预设](config/presets/component-sdxl-lora-ddp.toml)对注意力层使用 Muon，对前馈层使用 AdamW。DDP 默认关闭，尚待多张实体 GPU 验收，仅保存 LoRA 权重。详见[启用方法与实机验收步骤](docs/component-ddp.md)。

## Multi-Caption 一图多提示词

同一张图可以既有一句自然语言描述，又有一组逗号分隔的标签。**每次训练读到这张图时，DTS 按权重抽取一组文字，再应用该组的处理规则。** 这样可以保留句子的语序，同时让标签随机打乱。改抽取比例只需修改组权重，无需复制图片或重写标注。

### 让自然语言占 70%，标签占 30%

假设图片是 `train/10_cat/01.jpg`。在同一目录新建 UTF-8 文件 `01.txt`，写入两行。

```text
A tabby cat sits on a windowsill in the morning sun.
tabby cat, sitting, windowsill, morning sunlight
```

在 **Caption 模式** 中把 `caption_mode` 改为 `multi`，将 `multi_caption_storage` 设为 `multiline`。沿用默认的 `caption` 组，再添加 `tags` 组。两组都启用，文件扩展名保留 `.txt`。

| 组名 | 行号 `line` | 抽取权重 `weight` | 组内处理 `processing` |
| --- | ---: | ---: | --- |
| `caption` | 1 | 7 | 关闭 `shuffle_caption`，保留完整句子 |
| `tags` | 2 | 3 | 开启 `shuffle_caption`，随机打乱标签 |

两组都有内容时，第一行的抽取概率是 `7 / (7 + 3) = 70%`。权重改为 `1` 和 `1` 就是等概率。短期结果会有波动，每十次不保证恰好七次抽到描述。行号从 1 开始，空行也占行号。

只有启用、权重大于零且对当前图片有非空内容的组参与抽取。若某张图只有标签，就只用标签。没有任何可用组时，训练会报错并指出图片。这里的权重决定**选哪份标注**，与提示词内部的词语强调或图片重复次数无关。

### 其他存储方式

沿用上面的两组和权重，以下方式任选一种。

- **多份 TXT**（`files`，默认）将描述写入 `01.txt`，标签写入 `01.tags.txt`。两组的 `extension` 分别填 `.txt` 和 `.tags.txt`。
- **JSON**（`json`）将下方内容保存为 `train/captions.json`，在 `multi_caption_json_path` 选择该文件。两组的 `key` 分别填 `caption` 和 `tags`。

```json
{
  "10_cat/01.jpg": {
    "caption": "A tabby cat sits on a windowsill in the morning sun.",
    "tags": "tabby cat, sitting, windowsill, morning sunlight"
  }
}
```

- **JSONL**（`jsonl`）在同一位置使用 `captions.jsonl`，每张图片一行。沿用相同的组键，默认用 `image` 指定图片。

```json
{"image":"10_cat/01.jpg","caption":"A tabby cat sits on a windowsill in the morning sun.","tags":"tabby cat, sitting, windowsill, morning sunlight"}
```

JSON 和 JSONL 默认以标注文件所在目录为根目录，用相对路径匹配图片。如果一个字段的值是数组，DTS 会按该组的分隔符拼接。需要分别抽取的版本请放在不同字段，分别建组。

> [!IMPORTANT]
> Multi-Caption 可以配合 Standard 优化模式使用。请关闭文本编码器输出缓存 `cache_text_encoder_outputs` 和 `cache_text_encoder_outputs_to_disk`，否则无法随每次抽取更换文本条件。图像 Latent 缓存可以保留。当前不支持自定义 `dataset_class`。

## 与秋葉上游的区别

以 [LoRA-scripts `b3a66c6`](https://github.com/Akegarasu/lora-scripts/tree/b3a66c640533702bcd5bc5cc592fc03101fa42e0) 为准，上游已有 [SDXL 分块学习率](https://github.com/Akegarasu/lora-scripts/blob/b3a66c640533702bcd5bc5cc592fc03101fa42e0/scripts/dev/sdxl_train.py#L354-L426)和[多候选 TXT 和微调元数据中的 JSON 数组](https://github.com/Akegarasu/lora-scripts/blob/b3a66c640533702bcd5bc5cc592fc03101fa42e0/scripts/dev/README.md#L73-L74)。上游的分隔行方案[等概率抽取候选](https://github.com/Akegarasu/lora-scripts/blob/b3a66c640533702bcd5bc5cc592fc03101fa42e0/scripts/dev/library/dataset.py#L618-L630)。DTS 的扩展是按模型组件搭配优化器、为不同提示词组设置相对权重和独立处理规则。迁移标注时，请把分隔行或候选数组转换成上面的分组格式。

## 其他功能

- Anima 和 Anima 2.9B 支持 LoRA 与全参微调，全参训练可选 Qwen3 文本编码器联合微调。
- 配置预览、导入、导出和启动共用一套校验逻辑，检查模型、训练目标、数据集、缓存和显存选项是否兼容。
- Tagger 支持 AnimeTimm、DanbooruTagQuery、PixAI 和原有 WD / CL 工作流。
- 自动化测试覆盖训练页面、参数表单、API 和训练脚本的对应关系。

## 主要训练工作流

| 模型家族 | LoRA / Network | 全参 / Finetune | Component 和 Multi-Caption |
| --- | --- | --- | --- |
| SD 1.5 / SD2 | 支持 | DreamBooth | 两个入口均支持 |
| SDXL | 支持 | 支持 | 两个入口均支持 |
| Flux | 支持 | 支持 | 两个入口均支持 |
| Chroma | 支持 | — | LoRA |
| Anima / Anima 2.9B | 支持 | 支持 | 两个入口均支持 |
| SD3 / SD3.5 | 支持 | — | LoRA，见下方精度限制 |
| MOSS-Image Base / SFT | 实验性支持 | 实验性 DiT 全参 | 暂不支持 |
| Krea 2 RAW | 实验性支持 | 实验性 DiT 全参 | 暂不支持 |

表中十个支持两项功能的训练入口各有配置限制。常规 BF16 混合精度与 Full-BF16 是不同选项。**SD3.5 Medium 的 Component Full-BF16 LoRA 仍为实验功能**，每次启动需单独确认。该路径要求缓存文本编码器输出，不能同时使用 Multi-Caption。可复现模式只覆盖 [R1 和 R2 两组配置](docs/qg7-sd35-reproducible.md)。[长程评审](docs/qg8-sd35-long-review.md)发现部分提示的主体细节会丢失，正式资格仍待确认。

MOSS-Image 和 Krea 2 的四个入口目前使用 Standard 模式，每张图配一份同名 `.txt`。独立环境安装、模型文件和显存下限见 [MOSS-Image 与 Krea 2 RAW 训练指南](docs/moss-krea2.md)。

Anima 的 2.9B 模型、Block Swap、Qwen3 联合训练等额外说明见 [ANIMA.md](ANIMA.md)。

## WebUI

训练、配置预览、任务管理、TensorBoard、Tagger 与标签编辑工具都集成在同一个浏览器界面中。安装后在 Windows 运行 `run_gui.ps1`，Linux 运行 `bash run_gui.sh`。默认地址为：

`http://127.0.0.1:28000`

当前项目继续固定使用上游预编译 frontend，并通过运行时注入的方式添加 DTS 自己的训练页面、导航与配置行为，而不是直接修改 frontend 子模块。这可以降低与上游 GUI 更新之间的冲突。

## 安装

> [!IMPORTANT]
> **只安装 `requirements.txt` 无法启用 MOSS-Image 或 Krea 2 训练。**
> 请使用下方安装脚本配置 WebUI 和内置训练器。MOSS-Image 与 Krea 2 的四个实验性训练页面还需要独立的 DiffSynth 环境。两个环境使用不同版本的 PyTorch 和 Transformers，请勿混装。

### 选择安装方式

克隆仓库后，在项目根目录按需选择一条命令。选装 DiffSynth 需要支持 `--torch-backend` 的 [uv](https://docs.astral.sh/uv/getting-started/installation/)、CPython 3.11、兼容 CUDA 12.8 的驱动和原生支持 BF16 的 GPU。

| 平台 | WebUI 和内置训练器 | 同时安装 DiffSynth |
| --- | --- | --- |
| Windows | `.\install.ps1` | `.\install.ps1 -WithDiffSynth` |
| Windows 国内加速 | `.\install-cn.ps1` | `.\install-cn.ps1 -WithDiffSynth` |
| Linux | `bash install.bash` | `bash install.bash --with-diffsynth` |

**已经装好 WebUI？** 在项目根目录运行 `python tools/install_diffsynth.py` 即可单独补装或更新 `.venv-diffsynth`。Linux 可按实际情况使用 `python3`。安装器会读取[运行时锁文件](requirements-diffsynth.lock)和 [CUDA 版本锁文件](requirements-diffsynth-cu128.lock)。请勿在 WebUI 的 `venv` 中安装 `requirements-diffsynth.txt`。

进入任意 MOSS-Image 或 Krea 2 训练页面，点击 **重新检测** 查看版本、CUDA 和 BF16 状态。模型权重需单独准备，训练前请先查看[模型文件与显存要求](docs/moss-krea2.md)。

### 必要环境

- Python 3.11 是 v2.0.0 当前 CI 实际测试并推荐的版本
- Git
- 进行 GPU 训练时需要可用的 CUDA 环境

### 克隆仓库和子模块

```sh
git clone --recurse-submodules https://github.com/WwlWss/diffusion-trainer-studio
cd diffusion-trainer-studio
```

如果之前没有初始化子模块：

```sh
git submodule sync --recursive
git submodule update --init --recursive
```

### 启动 WebUI

| 平台 | 命令 |
| --- | --- |
| Windows | `.\run_gui.ps1` |
| Linux | `bash run_gui.sh` |

### Docker

建议直接基于当前仓库自行构建镜像，不再把上游历史镜像描述成 DTS 的官方镜像：

```bash
docker build -t diffusion-trainer-studio:latest .
docker run --gpus all -p 28000:28000 -p 6006:6006 diffusion-trainer-studio:latest
```

国内环境仍可使用 `Dockerfile-for-Mainland-China` 进行构建。

## 传统脚本训练方式

仓库仍保留不依赖 WebUI 的传统脚本入口。

Windows 可编辑并运行 `train.ps1`。Linux 可先激活虚拟环境，再编辑并运行 `train.sh`：

```sh
source venv/bin/activate
bash train.sh
```

TensorBoard 默认使用 `6006` 端口，也可以继续使用仓库中的 TensorBoard 辅助脚本。

## 程序参数

| 参数名称 | 类型 | 默认值 | 描述 |
| --- | --- | --- | --- |
| `--host` | str | `127.0.0.1` | WebUI 主机地址 |
| `--port` | int | `28000` | WebUI 端口 |
| `--listen` | bool | false | 启用监听模式 |
| `--skip-prepare-environment` | bool | false | 跳过环境准备 |
| `--disable-tensorboard` | bool | false | 禁用 TensorBoard |
| `--disable-tageditor` | bool | false | 禁用标签编辑器 |
| `--tensorboard-host` | str | `127.0.0.1` | TensorBoard 主机地址 |
| `--tensorboard-port` | int | `6006` | TensorBoard 端口 |
| `--localization` | str | — | 界面本地化设置 |
| `--dev` | bool | false | 开发者模式 |

## 项目沿革与致谢

DTS 从 v2.0.0 起采用独立的项目名称和版本号。SD-Trainer v1.x 的历史更新可查阅 [LoRA-scripts Releases](https://github.com/Akegarasu/lora-scripts/releases)。感谢秋葉、kohya-ss 以及所有上游贡献者。

- [Akegarasu/lora-scripts](https://github.com/Akegarasu/lora-scripts) — 原 LoRA-scripts / SD-Trainer 项目，作者 **秋葉 / Akegarasu**。
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) — 项目大量训练脚本与模型架构实现的基础。
- [hanamizuki-ai/lora-gui-dist](https://github.com/hanamizuki-ai/lora-gui-dist) — 当前固定使用的预编译 frontend 分发。
- [Schemastery](https://github.com/shigma/schemastery) — schema 驱动的界面基础组件。

子模块、上游派生文件和第三方代码继续遵循各自的许可证和版权声明。DTS 的 GitHub Issues 仅用于当前项目，不代表任何上游项目的官方支持渠道。
