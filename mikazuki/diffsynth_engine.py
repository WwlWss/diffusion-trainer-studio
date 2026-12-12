"""Single-device Standard trainer. Imported only by the isolated worker.

Uses the model-specific pipelines and flow schedules from DiffSynth-Studio.
Frozen encoders never enter the optimizer or exported state dict.
"""
from __future__ import annotations

from pathlib import Path

import torch
from diffsynth.core import ModelConfig, UnifiedDataset
from diffsynth.core.loader.file import hash_model_file
from diffsynth.diffusion import DiffusionTrainingModule, FlowMatchSFTLoss
from diffsynth.pipelines.krea2 import Krea2Pipeline
from diffsynth.pipelines.moss_image import MOSSImagePipeline
from safetensors.torch import save_file

from mikazuki.diffsynth_data import write_metadata
from mikazuki.diffsynth_standard import training_inputs

# DiffSynth's built-in signatures cover tensor names and shapes, not weight values.
# Pin the unquantized native layouts (the Diffusers Krea converter remaps Q/K norms).
_LAYOUTS = {
    "moss-image": ("b2e1de16b1415bb811bcfc428d7991a7", "a7140be40b65f94f31942d5b5225f781", "dc89b5bac72b57182f384e21632db90d"),
    "krea2": ("2a05e69084a6d608516ee47c8ad03334", "b8750c24f732c87797f551196c4cef78", "ed4ea5824d55ec3107b09815e318123a"),
}
# Counts are checked against the pinned full architectures on the meta device.
_DIT_PARAMETERS = {"moss-image": 5_082_308_608, "krea2": 12_820_073_036}
_KREA_TARGETS = "wq,wk,wv,gate,wo,up,down,first,tmlp.0,tmlp.2,projector,txtmlp.1,txtmlp.3,last.linear,tproj.1"


def configure_training(pipe, config: dict) -> None:
    family, mode = config["model_train_type"].rsplit("-", 1)
    if mode == "lora":
        targets = _KREA_TARGETS
        if family == "moss-image":
            # Same repeated blocks as upstream's auto-detection, independent of width.
            targets = ",".join(
                name for name, layer in pipe.dit.named_modules()
                if name.startswith(("layers.", "text_embedder.blocks.")) and isinstance(layer, torch.nn.Linear)
            )
        DiffusionTrainingModule().switch_pipe_to_training_mode(
            pipe, lora_base_model="dit", lora_target_modules=targets, lora_rank=config["network_dim"],
        )
    else:
        DiffusionTrainingModule().switch_pipe_to_training_mode(pipe, trainable_models="dit")

    pipe.dit.train()
    for name, param in pipe.dit.named_parameters():
        expected = mode == "finetune" or ".lora_A." in name or ".lora_B." in name
        if param.requires_grad != expected:
            raise RuntimeError(f"Unexpected training scope for DiT parameter {name}")
        if expected:
            # AdamW must retain sub-BF16 updates between steps.
            param.data = param.data.float()
    if not any(p.requires_grad for p in pipe.dit.parameters()) or any(
        p.requires_grad for name, p in pipe.named_parameters() if not name.startswith("dit.")
    ):
        raise RuntimeError("Invalid DiT training scope.")


def _loss(pipe, data: dict, checkpointing: bool):
    image = data["image"]
    shared = {
        "input_image": image, "width": image.width, "height": image.height,
        "cfg_scale": 1, "rand_device": pipe.device, "max_sequence_length": 512,
        "use_gradient_checkpointing": checkpointing, "use_gradient_checkpointing_offload": False,
    }
    positive, negative = {"prompt": data["prompt"]}, {"negative_prompt": ""}
    # Text/VAE preparation is frozen. Krea text fusion is inside DiT, never cached.
    with torch.no_grad():
        for unit in pipe.units:
            if "text_encoder" not in (unit.onload_model_names or ()):
                shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
                continue
            # The upstream prompt unit uses pipe.device for tokenizer tensors.
            # Keep these on the encoder device, then move only the embeddings and mask.
            target = pipe.device
            try:
                pipe.device = next(pipe.text_encoder.parameters()).device
                shared, positive, negative = pipe.unit_runner(unit, pipe, shared, positive, negative)
            finally:
                pipe.device = target
            for name in unit.output_params:
                positive[name] = positive[name].to(target)
    # Production is CUDA BF16. The CPU-only reference fixture uses FP32 and
    # must not implicitly dispatch BF16 kernels on heterogeneous CI hosts.
    device_type = torch.device(pipe.device).type
    with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
        return FlowMatchSFTLoss(pipe, **shared, **positive)


def _save_epoch(dit, output: Path, train_type: str, epoch: int) -> None:
    # Full must include persistent buffers (notably MOSS rope.bands).
    if train_type.endswith("-lora"):
        state = {k: p.detach() for k, p in dit.named_parameters() if p.requires_grad}
    else:
        state = dit.state_dict()
    path = output / f"epoch-{epoch}.safetensors"
    temporary = path.with_suffix(".tmp")
    try:
        save_file(state, str(temporary), metadata={"train_type": train_type, "epoch": str(epoch)})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {path}", flush=True)


def run_epochs(pipe, config: dict, dataset, output: Path) -> None:
    params = [p for p in pipe.dit.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], foreach=False)
    accumulation = config["gradient_accumulation_steps"]
    count = len(dataset)
    if count < 1:
        raise ValueError("Empty training dataset")
    print(f'Training {config["model_train_type"]}, {sum(p.numel() for p in params):,} parameters, {count} images/epoch')
    for epoch in range(1, config["max_train_epochs"] + 1):
        order = torch.randperm(count).tolist()
        for start in range(0, count, accumulation):
            group = order[start:start + accumulation]
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for index in group:
                loss = _loss(pipe, dataset[index], config["gradient_checkpointing"])
                if not torch.isfinite(loss).all():
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}, sample {index}")
                (loss / len(group)).backward()
                total += loss.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            print(f"epoch={epoch} images={start+len(group)}/{count} loss={total/len(group):.7f} grad_norm={norm.item():.5f}", flush=True)
        _save_epoch(pipe.dit, output, config["model_train_type"], epoch)


def train(config: dict) -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("DiffSynth 标准训练需要原生支持 BF16 的 CUDA GPU。")
    weights, samples, output = training_inputs(config)
    family = config["model_train_type"].rsplit("-", 1)[0]
    for label, path, signature in zip(("DiT", "text_encoder", "VAE"), weights, _LAYOUTS[family], strict=True):
        if hash_model_file(path) != signature:
            raise ValueError(f"{family} 的 {label} 权重布局不符，请核对模型版本、格式和分片。")
    # Even at zero activation cost these tensors must coexist on the selected device.
    full = config["model_train_type"].endswith("-finetune")
    minimum = _DIT_PARAMETERS[family] * (16 if full else 2)
    capacity = torch.cuda.get_device_properties(0).total_memory
    if minimum > capacity:
        raise RuntimeError(
            f"{family} 当前模式下仅 DiT 常驻张量就至少需要 {minimum / 2**30:.2f} GiB 显存，"
            f"当前显卡总容量为 {capacity / 2**30:.2f} GiB。请更换显卡或训练模式。"
        )
    pipeline = MOSSImagePipeline if family == "moss-image" else Krea2Pipeline
    pipe = pipeline.from_pretrained(
        device="cuda", torch_dtype=torch.bfloat16,
        model_configs=[
            ModelConfig(path=weights[0]),
            ModelConfig(path=weights[1], computation_device="cpu" if config["text_encoder_cpu"] else "cuda"),
            ModelConfig(path=weights[2]),
        ],
        tokenizer_config=ModelConfig(path=str(Path(config["tokenizer_path"]).absolute())),
    )
    if any(getattr(pipe, key, None) is None for key in ("dit", "text_encoder", "tokenizer", "vae")):
        raise RuntimeError("DiffSynth 未能完整加载模型、文本编码器、分词器与 VAE。")
    if family == "moss-image" and not pipe.tokenizer.chat_template:
        raise ValueError("MOSS-Image 的分词器必须包含原始聊天模板，请使用完整 tokenizer 目录。")
    if family == "krea2" and pipe.tokenizer.pad_token_id is None:
        raise ValueError("请使用含填充标记的完整 Qwen3-VL-4B-Instruct 分词器。")
    configure_training(pipe, config)
    output.mkdir(parents=True, exist_ok=False)
    metadata = output / "metadata.jsonl"
    write_metadata(metadata, samples)
    size = config["resolution"]
    dataset = UnifiedDataset(
        base_path=config["train_data_dir"], metadata_path=str(metadata), data_file_keys=("image",),
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=config["train_data_dir"], height=size, width=size,
        ),
    )
    run_epochs(pipe, config, dataset, output)
