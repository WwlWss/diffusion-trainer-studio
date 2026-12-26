"""Offline SDXL Component DDP Trainer smoke. Run: python -B -m tests.component_ddp_trainer_smoke

The synthetic U-Net and tokenizer avoid downloads. Uses the production training
loop, dataset, stock LoRA, route compiler, AdamW, Muon, Accelerate and DDP.
Default CPU/Gloo and shared-cuda rehearsals replace only the topology guard.
Use --device cuda for two physical GPUs with the production topology guard.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    # Top-level class so Windows DataLoader subprocesses can unpickle it.
    model_max_length = 77

    def __call__(self, text, max_length, **kwargs):
        import torch

        return SimpleNamespace(input_ids=torch.zeros(1, max_length, dtype=torch.long))


def worker(rank, port, work, persistent, device):
    os.environ.update(
        RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0",
        OMP_NUM_THREADS="1",
        DTS_EXPERIMENTAL_COMPONENT_DDP="1", DTS_COMPONENT_DDP_WORLD_SIZE="2",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    )
    if device == "cpu":
        os.environ.update(ACCELERATE_USE_CPU="true", ACCELERATE_TORCH_DEVICE="cpu")
    else:
        os.environ.pop("ACCELERATE_USE_CPU", None)
        os.environ.pop("ACCELERATE_TORCH_DEVICE", None)
        if device == "shared-cuda":
            # Only this rehearsal maps two ranks to one GPU. DDP must not
            # scatter rank 1's inputs to a nonexistent second device.
            os.environ["ACCELERATE_BYPASS_DEVICE_MAP"] = "true"
    sys.path.insert(0, str(ROOT / "scripts" / "stable"))
    import torch
    from torch import nn
    import sdxl_train_network as xl
    from mikazuki import component_ddp
    from networks.lora import LoRANetwork

    seen, times = [], []
    saves = []
    save_weights = LoRANetwork.save_weights

    def save_from_leader(network, file, *args, **kwargs):
        assert rank == 0, "Only rank 0 may export LoRA weights"
        saves.append(Path(file).name)
        return save_weights(network, file, *args, **kwargs)

    class TextEncoder(nn.Identity):
        device = torch.device("cpu")

    class VAE(nn.Module):
        def set_use_memory_efficient_attention_xformers(self, enabled):
            assert not enabled

        def encode(self, images):
            latents = torch.nn.functional.avg_pool2d(images, 8)
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: latents))

    class Transformer2DModel(nn.Module):
        # Stock SDXL LoRA discovers this class name and the original target paths.
        def __init__(self):
            super().__init__()
            self.attn1 = nn.Linear(3, 8)
            self.ff = nn.Linear(8, 3)

        def forward(self, x):
            return self.ff(self.attn1(x))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Transformer2DModel()

        def forward(self, latents, timesteps, text, vector):
            return self.block(latents.movedim(1, -1)).movedim(-1, 1)

    class Trainer(xl.SdxlNetworkTrainer):
        def load_tokenizer(self, args):
            return [Tokenizer(), Tokenizer()]

        def load_target_model(self, args, weight_dtype, accelerator):
            return "sdxl_base_v1-0", [TextEncoder(), TextEncoder()], VAE(), UNet()

        def get_text_cond(self, args, accelerator, batch, tokenizers, text_encoders, weight_dtype):
            seen.extend(batch["captions"])
            return tuple(torch.zeros(*shape, device=accelerator.device)
                         for shape in ((1, 1, 4), (1, 1, 4), (1, 4)))

        def call_unet(self, args, accelerator, unet, noisy_latents, timesteps, *rest):
            assert isinstance(unet, nn.parallel.DistributedDataParallel)
            self.adapters = accelerator.unwrap_model(unet).network
            times.extend(timesteps.tolist())
            return super().call_unet(args, accelerator, unet, noisy_latents, timesteps, *rest)

    def rehearsal_topology(accelerator, *, args, train_type):
        assert device in ("cpu", "shared-cuda") and train_type == "sdxl-lora"
        assert accelerator.device.type == ("cpu" if device == "cpu" else "cuda")
        if device == "shared-cuda":
            assert accelerator.device.index == 0 and accelerator.mixed_precision == "bf16"
        assert accelerator.num_processes == 2 and accelerator.process_index == rank
        assert torch.distributed.get_backend() == "gloo"
        return True

    args = xl.setup_parser().parse_args([
        "--pretrained_model_name_or_path", "tiny-sdxl", "--train_data_dir", str(work / "train"),
        "--output_dir", str(work / "output"), "--output_name", "ddp",
        "--parameter_policy_config", str(work / "policy.json"),
        "--resolution", "64,64", "--caption_extension", ".txt",
        "--mixed_precision", "no" if device == "cpu" else "bf16", "--network_module", "networks.lora",
        "--network_dim", "2", "--network_alpha", "2", "--network_train_unet_only",
        "--save_model_as", "safetensors", "--save_every_n_steps", "2",
        "--max_train_epochs", "2", "--gradient_accumulation_steps", "2", "--ddp_timeout", "1",
        "--lr_scheduler", "linear", "--lr_warmup_steps", "1",
        "--max_data_loader_n_workers", "1" if persistent else "0",
        *(["--persistent_data_loader_workers"] if persistent else []),
        "--seed", "1337", "--train_batch_size", "1",
    ])
    intent = xl.train_network.extract_direct_trainer_admission_intent(args)
    trainer = Trainer()
    with (
        nullcontext() if device == "cuda" else patch.object(component_ddp, "validate_accelerator", rehearsal_topology),
        patch.object(LoRANetwork, "save_weights", save_from_leader),
    ):
        trainer.train(args, admission_intent=intent)
    assert len(seen) == len(times) == 8
    assert len(saves) == (0 if rank else 3)
    weights = {key: value.cpu() for key, value in trainer.adapters.state_dict().items()}
    torch.save({"weights": weights, "seen": seen, "timesteps": times},
               work / f"rank-{rank}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "shared-cuda", "cuda"), default="cpu")
    parser.add_argument("--persistent", action="store_true", help="Use one persistent loader worker per rank.")
    options = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that all smoke-test assertions are active.")
    if options.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["XFORMERS_FORCE_DISABLE_TRITON"] = "1"
    import toml
    import torch
    from PIL import Image
    from safetensors import safe_open
    from mikazuki.parameter_policy import build_parameter_policy_sidecar

    if options.device == "shared-cuda" and (os.name != "nt" or torch.cuda.device_count() != 1):
        parser.error("Shared CUDA rehearsal requires Windows Gloo and exactly one visible GPU.")
    if options.device == "cuda" and torch.cuda.device_count() < 2:
        parser.error("CUDA mode requires at least two visible GPUs.")
    backend = "gloo" if options.device == "cpu" or os.name == "nt" else "nccl"

    with TemporaryDirectory(prefix="dts-ddp-smoke-") as directory:
        work = Path(directory)
        images = work / "train" / "1_test"
        images.mkdir(parents=True)
        for i in range(8):
            Image.new("RGB", (64, 64), (i * 31, 55, 73)).save(images / f"{i}.png")
            (images / f"{i}.txt").write_text(f"example {i}", encoding="utf-8")
        config = toml.load(ROOT / "config/presets/component-sdxl-lora-ddp.toml")["data"]
        _, sidecars, _ = build_parameter_policy_sidecar(config, "sdxl-lora")
        (work / "policy.json").write_text(next(iter(sidecars.values())), encoding="utf-8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        torch.multiprocessing.spawn(worker, args=(port, work, options.persistent, options.device), nprocs=2)
        ranks = [torch.load(work / f"rank-{rank}.pt", weights_only=True) for rank in range(2)]
        for start in (0, 4):
            seen = [caption for rank in ranks for caption in rank["seen"][start:start + 4]]
            assert sorted(seen) == [f"example {i}" for i in range(8)], seen
        assert ranks[0]["timesteps"] != ranks[1]["timesteps"]
        torch.testing.assert_close(ranks[0]["weights"], ranks[1]["weights"], rtol=0, atol=0)
        path = work / "output" / "ddp.safetensors"
        with safe_open(path, framework="pt") as saved:
            metadata = saved.metadata()
            assert metadata["ss_steps"] == "4"
            assert metadata["ss_dts_component_ddp_world_size"] == "2"
            assert metadata["ss_dts_component_ddp_backend"] == backend
            profiles = json.loads(metadata["ss_dts_parameter_policy_profiles"])
            assert sorted(profiles.values()) == ["AdamW", "Muon"]
            assert set(saved.keys()) == set(ranks[0]["weights"])
            for key in saved.keys():
                torch.testing.assert_close(saved.get_tensor(key), ranks[0]["weights"][key], rtol=0, atol=0)
            up = [key for key in saved.keys() if key.endswith("lora_up.weight")]
            assert len(up) == 2
            for name in up:
                weight = saved.get_tensor(name)
                assert torch.isfinite(weight).all() and weight.count_nonzero(), name
        with safe_open(work / "output" / "ddp-step00000002.safetensors", framework="pt") as first:
            assert first.metadata()["ss_steps"] == "2"
            for key in up:
                assert not torch.equal(first.get_tensor(key), ranks[0]["weights"][key])
        print(f"PASS SDXL Component trainer, {options.device}/{backend} sharding, "
              "four Muon+AdamW updates and rank-0 LoRA export")


if __name__ == "__main__":
    main()
