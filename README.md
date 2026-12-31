<div align="center">

<img src="assets/dts-logo.webp" width="200" height="200" alt="Diffusion Trainer Studio" style="border-radius: 25px">

# Diffusion Trainer Studio

_✨ A unified training studio for diffusion models. ✨_

**v2.0.0**

</div>

<p align="center">
  <a href="https://github.com/WwlWss/diffusion-trainer-studio">GitHub</a>
  ·
  <a href="https://github.com/WwlWss/diffusion-trainer-studio/releases">Releases</a>
  ·
  <a href="README-zh.md">中文 README</a>
</p>

Diffusion Trainer Studio (DTS) is a WebUI for LoRA training and full finetuning built on Akegarasu’s [LoRA-scripts / SD-Trainer](https://github.com/Akegarasu/lora-scripts) and [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts). Choose how to update parameters and how to supply training examples.

| What do you want to do? | Start here |
| --- | --- |
| Train selected adapters, set different learning rates, or use Muon and AdamW in the same run | [Component training](#component-training) |
| Give one image both a sentence and tags, sample them at a 70/30 ratio and shuffle only the tags | [Multi-Caption](#multi-caption) |
| Schedule exact captions per exposure, including repeats, buckets and resumable cycles in Anima and SDXL full finetuning | [Visit Plan](docs/visit-plan.md) |
| Experiment with offline Qwen3.5-4B conditioning on the 40-block Anima backbone | [Stage 0 text distillation](docs/anima-q35-stage0.md) and [read-only velocity checks](docs/anima-q35-validation.md) |
| Check long captions and train Anima 2.9B with frozen Qwen3.5 features | [Experimental Stage 1 variable text, Visit Plan and Component DDP (Chinese)](docs/anima-q35-variable-text.md) |

[Supported models](#training-workflows) · [Installation and optional environments](#installation) · [Start the WebUI](#start-the-webui)

## Component training

Suppose you want to train only the attention and feed-forward adapters in an SDXL U-Net while leaving both text encoders untouched. Enable those two groups, give them different learning rates and freeze the rest. **Component mode lets you choose which parameters to update, which optimizer to use and how fast each group learns.**

Each model exposes a list of components based on its architecture. On LoRA pages, the controls apply to the adapters attached to those modules. The base model stays frozen. On full finetuning pages, the controls apply directly to the model weights, and you can still freeze selected groups. Several components can share an Optimizer Profile while using different learning rates.

### Why combine Muon and AdamW?

[Muon](https://kellerjordan.github.io/posts/muon/) approximately orthogonalizes matrix updates and targets hidden-layer weights. A single linear layer can contain both a two-dimensional weight matrix and a one-dimensional bias. **The shape and role of each parameter matter more than the layer number.**

The [Flux full finetuning preset](config/presets/component-flux-finetune-muon.toml) assigns Muon as the primary optimizer and AdamW as the fallback for both double-stream and single-stream blocks. Once the model loads, DTS checks each trainable parameter.

| Parameters | How this preset updates them |
| --- | --- |
| Eligible hidden weight matrices in double-stream and single-stream blocks | Muon at `1e-4` |
| Other parameters in those groups, such as biases | AdamW at `1e-4` |
| The remaining groups, including input and conditioning projections, output layers, modulation and normalization | AdamW at `5e-5` |

DTS assigns only approved two-dimensional hidden weights to Muon. For LoRA, it also checks the original linear layer that each adapter targets. Convolution kernels and normalization vectors need another optimizer. **DTS assigns the fallback before training begins.** If a trainable parameter needs a fallback and none is configured, training stops with an error.

You can check the assignments in the training log. In the [SD3.5 Medium R2 experiment](docs/qg8-sd35-long-review.md), Muon updated 430 of the 526 trainable LoRA tensors and AdamW updated the remaining 96. Those counts describe one configuration and say nothing about relative image quality.

### Try a built-in preset

Even with AdamW alone, component controls let you compare runs. Keep the dataset, seed and step count fixed, then change one component’s learning rate or freeze it to see how that affects your samples.

| Experiment | Preset |
| --- | --- |
| Train only attention and feed-forward adapters | [SDXL LoRA](config/presets/component-sdxl-lora-selective.toml) uses AdamW at `1e-4` and `7.5e-5` for those two U-Net groups |
| Set lower learning rates for both text encoders than for the U-Net transformer | [SDXL full](config/presets/component-sdxl-finetune-split-lr.toml) sets the U-Net transformer rate to `1e-6` and the encoder rates to `5e-7` and `2.5e-7` |
| Freeze Qwen3 and mix optimizers inside the DiT | [Anima full](config/presets/component-anima-finetune-muon.toml) pairs Muon with AdamW in self-attention, cross-attention and MLP components |

1. Open the matching training page, select **Load training preset** (加载训练预设) and choose a preset starting with `Component`. You can also start from a working Standard configuration and switch `optimization_mode` to `component`.
2. Review each group’s training switch, optimizer and learning rate. The preset values are examples. Supply a fallback for groups where Muon may encounter ineligible parameters.
3. Check the routes and conflicts in **Parameter Preview**. Exact tensor assignments become available when the model loads. Keep the complete `.dts.json` bundle when exporting. On resume, DTS checks that optimizer states still belong to the expected parameters.

The default mode remains `standard`. See the [Component guide](docs/parameter-policy.md) for switching modes, importing configurations and resuming runs.

## Multi-Caption

One image can have both a natural-language description and a list of tags. **Each time training reads the image, DTS samples one caption group by weight and applies that group’s processing rules.** You can preserve sentence order while shuffling tags. To change the mix, edit the weights without duplicating images or rewriting captions.

### Sample descriptions 70% of the time and tags 30%

For `train/10_cat/01.jpg`, save these two lines in a UTF-8 file named `01.txt` beside the image.

```text
A tabby cat sits on a windowsill in the morning sun.
tabby cat, sitting, windowsill, morning sunlight
```

Under **Caption mode**, set `caption_mode` to `multi` and `multi_caption_storage` to `multiline`. Keep the default `caption` group and add a `tags` group. Enable both and keep the `.txt` extension.

| Group | `line` | `weight` | Group `processing` |
| --- | ---: | ---: | --- |
| `caption` | 1 | 7 | Leave `shuffle_caption` off to preserve sentence order |
| `tags` | 2 | 3 | Turn `shuffle_caption` on to shuffle the tags |

When both groups have content, the first line has a `7 / (7 + 3) = 70%` chance on each draw. Set both weights to `1` for equal odds. A sample of ten draws can contain more or fewer than seven descriptions. Line numbers start at 1 and include blank lines.

Only enabled groups with positive weights and nonempty text for the current image participate. If an image only has tags, DTS uses the tags every time. If no group is usable, training reports the offending image. These weights control **which caption is selected**. They leave token emphasis and image repeat counts unchanged.

### Other storage options

Keep the same groups and weights and choose one of the following formats.

- **Separate TXT files** (`files`, the default) store the sentence in `01.txt` and the tags in `01.tags.txt`. Set the two `extension` fields to `.txt` and `.tags.txt`.
- **JSON** (`json`) uses one file for the dataset. Save the following as `train/captions.json`, select it in `multi_caption_json_path` and set the groups’ `key` fields to `caption` and `tags`.

```json
{
  "10_cat/01.jpg": {
    "caption": "A tabby cat sits on a windowsill in the morning sun.",
    "tags": "tabby cat, sitting, windowsill, morning sunlight"
  }
}
```

- **JSONL** (`jsonl`) uses one record per image. Select `train/captions.jsonl` and keep the same group keys. The image field defaults to `image`.

```json
{"image":"10_cat/01.jpg","caption":"A tabby cat sits on a windowsill in the morning sun.","tags":"tabby cat, sitting, windowsill, morning sunlight"}
```

JSON and JSONL use image paths relative to the caption file’s directory by default. DTS joins array values using the group’s separator. To sample versions independently, put them in separate fields and assign each field to its own group.

> [!IMPORTANT]
> Multi-Caption works with Standard optimization. Turn off both `cache_text_encoder_outputs` and `cache_text_encoder_outputs_to_disk` so the text conditioning can change on each draw. Image latent caching can stay on. Custom `dataset_class` implementations are unsupported.

## How this differs from upstream

[LoRA-scripts at `b3a66c6`](https://github.com/Akegarasu/lora-scripts/tree/b3a66c640533702bcd5bc5cc592fc03101fa42e0) already supports [SDXL block learning rates](https://github.com/Akegarasu/lora-scripts/blob/b3a66c640533702bcd5bc5cc592fc03101fa42e0/scripts/dev/sdxl_train.py#L354-L426), [multiple TXT candidates and caption arrays in finetuning metadata](https://github.com/Akegarasu/lora-scripts/blob/b3a66c640533702bcd5bc5cc592fc03101fa42e0/scripts/dev/README.md#L73-L74). Its separator-based workflow [samples candidates uniformly](https://github.com/Akegarasu/lora-scripts/blob/b3a66c640533702bcd5bc5cc592fc03101fa42e0/scripts/dev/library/dataset.py#L618-L630). In DTS you can choose optimizers by model component and give each caption group its own sampling weight and processing rules. When migrating, map separator-delimited candidates or array entries to the groups shown above.

## More features

- Anima and Anima 2.9B support LoRA and full finetuning, with optional joint Qwen3 text encoder training in full mode.
- Preview, import, export and start share validation for model, training target, dataset, caching and memory settings.
- Tagger includes AnimeTimm, DanbooruTagQuery and PixAI alongside WD and CL workflows.
- Automated tests check that training pages, form schemas, API requests and trainer selection agree.

## Training workflows

| Family | LoRA / network training | Full finetuning | Component and Multi-Caption |
| --- | --- | --- | --- |
| SD 1.5 / SD2 | Yes | DreamBooth | Both paths |
| SDXL | Yes | Yes | Both paths |
| Flux | Yes | Yes | Both paths |
| Chroma | Yes | — | LoRA |
| Anima / Anima 2.9B | Yes | Yes | Both paths |
| SD3 / SD3.5 | Yes | — | LoRA, see precision limits below |
| MOSS-Image Base / SFT | Experimental | Experimental DiT | Unavailable |
| Krea 2 RAW | Experimental | Experimental DiT | Unavailable |

The ten paths that offer both controls have configuration-specific limits. BF16 mixed precision and Full-BF16 are separate options. **SD3.5 Medium Component Full-BF16 LoRA remains experimental.** Each run needs explicit consent. This path requires cached text encoder outputs, which rules out Multi-Caption. The [reproducible mode](docs/qg7-sd35-reproducible.md) covers only R1 and R2. The [long-run review](docs/qg8-sd35-long-review.md) found loss of key prompt details in a sample. Release qualification remains pending.

The four MOSS-Image and Krea 2 paths use Standard mode and one matching `.txt` file per image. See the [optional DiffSynth training guide](docs/moss-krea2.md) for the separate environment, local weights and GPU memory requirements.

See [ANIMA.md](ANIMA.md) for Anima 2.9B model selection, block swapping and optional Qwen3 joint training.

## WebUI

Everything is integrated into one browser UI. After installation, run `run_gui.ps1` on Windows or `bash run_gui.sh` on Linux. The default address is:

`http://127.0.0.1:28000`

The repository keeps the pinned prebuilt frontend distribution clean and injects project-specific training pages and behavior at runtime. This reduces divergence from the frontend upstream while allowing DTS to maintain its own backend contracts and UI navigation.

## Installation

> [!IMPORTANT]
> **Installing only `requirements.txt` will not enable MOSS-Image or Krea 2 training.**
> Use the platform installer below for the WebUI and built-in trainers. The four experimental MOSS-Image and Krea 2 pages also need a separate DiffSynth environment. Their PyTorch and Transformers versions differ from the WebUI versions. Keep the environments separate.

### Choose your installation

Run one command from the repository root after cloning. The optional worker needs [uv](https://docs.astral.sh/uv/getting-started/installation/) with `--torch-backend` support, CPython 3.11, a driver compatible with CUDA 12.8 and a GPU with native BF16 support.

| Platform | WebUI and built-in trainers | Include DiffSynth |
| --- | --- | --- |
| Windows | `.\install.ps1` | `.\install.ps1 -WithDiffSynth` |
| Windows, mainland China | `.\install-cn.ps1` | `.\install-cn.ps1 -WithDiffSynth` |
| Linux | `bash install.bash` | `bash install.bash --with-diffsynth` |

**Already installed the WebUI?** Run `python tools/install_diffsynth.py` from the repository root to add or update just the worker in `.venv-diffsynth`. Use `python3` if that is the Python command on your system. The installer reads the [runtime lock](requirements-diffsynth.lock) and [CUDA pins](requirements-diffsynth-cu128.lock). Keep `requirements-diffsynth.txt` out of the WebUI environment.

Open a MOSS-Image or Krea 2 page and select **重新检测** (Check again) to see the worker versions and CUDA/BF16 status. Weights are supplied separately. Check the [model and VRAM requirements](docs/moss-krea2.md) before training.

### Requirements

- Python 3.11 is the currently tested and recommended version for v2.0.0
- Git
- A CUDA-capable environment for GPU training

### Clone with submodules

```sh
git clone --recurse-submodules https://github.com/WwlWss/diffusion-trainer-studio
cd diffusion-trainer-studio
```

If the repository was cloned without submodules, initialize them with:

```sh
git submodule sync --recursive
git submodule update --init --recursive
```

### Start the WebUI

| Platform | Command |
| --- | --- |
| Windows | `.\run_gui.ps1` |
| Linux | `bash run_gui.sh` |

### Docker

Build the current repository directly rather than relying on historical upstream images:

```bash
docker build -t diffusion-trainer-studio:latest .
docker run --gpus all -p 28000:28000 -p 6006:6006 diffusion-trainer-studio:latest
```

The Mainland China Dockerfile remains available as `Dockerfile-for-Mainland-China`.

## Traditional script workflow

The repository still contains the original script-oriented entry points for users who do not want the WebUI.

On Windows, edit and run `train.ps1`. On Linux, activate the environment, edit `train.sh`, and run it:

```sh
source venv/bin/activate
bash train.sh
```

TensorBoard can be started with the existing TensorBoard helper scripts and is normally available on port `6006`.

## Program arguments

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `--host` | str | `127.0.0.1` | Server host |
| `--port` | int | `28000` | WebUI port |
| `--listen` | bool | false | Enable listening mode |
| `--skip-prepare-environment` | bool | false | Skip environment preparation |
| `--disable-tensorboard` | bool | false | Disable TensorBoard |
| `--disable-tageditor` | bool | false | Disable the tag editor |
| `--tensorboard-host` | str | `127.0.0.1` | TensorBoard host |
| `--tensorboard-port` | int | `6006` | TensorBoard port |
| `--localization` | str | — | UI localization |
| `--dev` | bool | false | Developer mode |

## Project lineage and acknowledgements

DTS has used its own name and version numbers since v2.0.0. See [LoRA-scripts Releases](https://github.com/Akegarasu/lora-scripts/releases) for the historical SD-Trainer v1.x changelog. We thank Akegarasu, kohya-ss and all upstream contributors.

- [Akegarasu/lora-scripts](https://github.com/Akegarasu/lora-scripts) — original LoRA-scripts / SD-Trainer project by **秋葉 / Akegarasu**.
- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) — training scripts and model-family implementations used throughout the project.
- [hanamizuki-ai/lora-gui-dist](https://github.com/hanamizuki-ai/lora-gui-dist) — pinned prebuilt frontend distribution.
- [Schemastery](https://github.com/shigma/schemastery) — schema-driven UI foundation.

Submodules and vendored/upstream-derived files keep their own license and attribution information. A DTS repository link should not be interpreted as an official support channel for any upstream project.
