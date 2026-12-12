"""Offline smoke tests for the optional DiffSynth environment, with no model downloads."""

import importlib.util
from pathlib import Path
import tempfile
import unittest


def tiny_pipeline(moss, device):
    import torch
    from transformers import BatchEncoding

    from diffsynth.models.krea2_dit import SingleStreamDiT
    from diffsynth.models.moss_image_dit import MOSSImageDiT
    from diffsynth.pipelines.krea2 import Krea2Pipeline
    from diffsynth.pipelines.moss_image import MOSSImagePipeline

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            # Krea discards a fixed 34-token prefix and appends a separate suffix.
            prefix = [1] * 34 if kwargs.get("padding") == "max_length" else []
            text = text if isinstance(text, str) else text[0]
            ids = torch.tensor([prefix + [ord(c) % 16 for c in text[-4:]]])
            return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    class TextEncoder(torch.nn.Embedding):
        def forward(self, input_ids, **kwargs):
            embeddings = super().forward(input_ids)
            return embeddings if moss else (embeddings,) * 36

    class VAE(torch.nn.Conv2d):
        def encode(self, image):
            return self(image)

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if moss:
        pipe = MOSSImagePipeline(device=device, torch_dtype=dtype)
        pipe.dit = MOSSImageDiT(
            dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, freq_dim=32, latent_channels=16,
        )
    else:
        pipe = Krea2Pipeline(device=device, torch_dtype=dtype)
        pipe.dit = SingleStreamDiT(config=dict(
            features=64, tdim=32, txtdim=32, heads=2, kvheads=1, multiplier=4,
            layers=2, patch=2, channels=16, txtheads=2, txtkvheads=2, txtlayers=12,
        ))
    pipe.tokenizer = Tokenizer()
    pipe.text_encoder = TextEncoder(16, 32)
    pipe.vae = VAE(3, 16, kernel_size=1, stride=16 if moss else 8)
    return pipe.to(device=device, dtype=dtype)


@unittest.skipUnless(importlib.util.find_spec("diffsynth"), "requires the optional DiffSynth environment")
class DiffSynthEngineTests(unittest.TestCase):
    def test_full_dit_layouts_without_allocating_weights(self):
        import torch
        from diffsynth.core.loader.file import hash_state_dict_keys
        from diffsynth.models.krea2_dit import SingleStreamDiT
        from diffsynth.models.moss_image_dit import MOSSImageDiT
        from mikazuki.diffsynth_engine import _DIT_PARAMETERS, _LAYOUTS

        for family, model in (("moss-image", MOSSImageDiT), ("krea2", SingleStreamDiT)):
            with self.subTest(family=family), torch.device("meta"):
                dit = model()
                self.assertEqual(hash_state_dict_keys(dit.state_dict()), _LAYOUTS[family][0])
                self.assertEqual(sum(p.numel() for p in dit.parameters()), _DIT_PARAMETERS[family])

    def test_moss_lora(self):
        self.check_training("moss-image-lora")

    def test_moss_full(self):
        self.check_training("moss-image-finetune")

    def test_krea2_lora(self):
        self.check_training("krea2-lora")

    def test_krea2_full(self):
        self.check_training("krea2-finetune")

    def check_training(self, mode):
        import torch
        from PIL import Image
        from safetensors.torch import load_file

        from mikazuki.diffsynth_engine import configure_training, run_epochs

        native_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        device = torch.device("cuda" if native_bf16 else "cpu")
        if device.type == "cpu":
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(2)
        moss = mode.startswith("moss")
        lora = mode.endswith("-lora")
        config = dict(
            model_train_type=mode, learning_rate=1e-4, max_train_epochs=1,
            gradient_checkpointing=True, gradient_accumulation_steps=2,
        )
        if lora:
            config["network_dim"] = 4
        dataset = [
            {"image": Image.new("RGB", (32, 32), color), "prompt": color}
            for color in ("red", "blue", "green")
        ]

        def fresh_pipe():
            torch.manual_seed(42)
            pipe = tiny_pipeline(moss, device)
            if mode == "moss-image-lora":
                pipe.text_encoder.cpu()
            configure_training(pipe, config)
            return pipe

        with torch.random.fork_rng(), tempfile.TemporaryDirectory() as directory:
            pipe = fresh_pipe()
            before = {name: p.detach().clone() for name, p in pipe.named_parameters()}
            trainable = {name for name, p in pipe.named_parameters() if p.requires_grad}
            if lora:
                expected = {name for name in before if name.startswith("dit.") and ".lora_" in name}
                # MOSS has 2x6 main and 2x5 text linears. Krea has 2x8 main, 4x8 text and 8 other linears.
                self.assertEqual(len(expected), 2 * (22 if moss else 56))
            else:
                expected = {name for name in before if name.startswith("dit.")}
            self.assertEqual(trainable, expected)
            self.assertTrue(all(before[name].dtype == torch.float32 for name in trainable))

            # The first two samples must share parameters. The third runs after
            # one optimizer step and must itself produce a final partial step.
            projection = "layers.0.proj.v" if moss else "blocks.0.attn.wv"
            suffix = ".lora_B.default.weight" if lora else ".weight"
            tracked = pipe.dit.get_parameter(projection + suffix)
            snapshots = []

            def record_step(*_):
                self.assertEqual(torch.is_autocast_enabled(device.type), device.type == "cuda")
                snapshots.append(tracked.detach().clone())

            hook = pipe.dit.register_forward_pre_hook(record_step)
            try:
                run_epochs(pipe, config, dataset, Path(directory))
            finally:
                hook.remove()
            self.assertEqual(len(snapshots), 3)
            self.assertTrue(torch.equal(snapshots[0], snapshots[1]))
            self.assertFalse(torch.equal(snapshots[1], snapshots[2]))
            self.assertFalse(torch.equal(snapshots[2], tracked))

            saved = load_file(Path(directory) / "epoch-1.safetensors")
            changed = {name for name, p in pipe.named_parameters() if not torch.equal(before[name], p)}
            self.assertTrue(changed)
            self.assertFalse(changed - trainable)
            if lora:
                self.assertTrue(any(".lora_B." in name for name in changed))
                self.assertEqual(set(saved), {name.removeprefix("dit.") for name in trainable})
            else:
                self.assertEqual(set(saved), set(pipe.dit.state_dict()))
                if moss:
                    self.assertIn("rope.bands", saved)
            self.assertTrue(all(value.dtype == torch.float32 for value in saved.values()))

            restored = fresh_pipe().dit
            result = restored.load_state_dict(saved, strict=not lora)
            self.assertFalse(result.unexpected_keys)
            self.assertEqual(set(result.missing_keys), set(restored.state_dict()) - set(saved))
            restored_state = restored.state_dict()
            for name, param in pipe.dit.state_dict().items():
                self.assertTrue(torch.isfinite(param).all(), name)
                self.assertTrue(torch.equal(param, restored_state[name]), name)
