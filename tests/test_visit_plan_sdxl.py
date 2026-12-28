"""Offline integration with the stable SDXL entry point and synthetic CLIP vocabularies."""

from collections import Counter
from contextlib import ExitStack
import argparse
import ast
import gc
import hashlib
import importlib.util
import json
import logging
import os
import pathlib
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def native_config_reader(path, *, stage_anima=False):
    """Exercise native TOML readers without importing the competing library packages."""
    import toml

    text = path.read_text(encoding="utf-8")
    if stage_anima:
        from tools.apply_anima_visit_plan_patch import patch_args

        text = patch_args(text)
    fn = next(n for n in ast.parse(text).body if getattr(n, "name", None) == "read_config_from_file")

    # Simulate a Windows process whose locale is not UTF-8.
    def native_open(*args, **kwargs):
        kwargs.setdefault("encoding", "cp1252")
        return open(*args, **kwargs)

    scope = dict(argparse=argparse, os=os, toml=toml, logger=logging.getLogger(__name__),
                 pathlib=pathlib, open=native_open)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["read_config_from_file"]


class StableVisitPlanTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("toml"), "TOML is not installed.")
    def test_native_config_export_uses_utf8_for_both_trainers(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--config_file")
        parser.add_argument("--output_config", action="store_true")
        parser.add_argument("--visit_plan_config")
        parser.add_argument("--visit_latent_cache_dir")
        parser.add_argument("--cache_latents_to_disk", action="store_true")
        parser.add_argument("--max_train_steps", type=int)
        with tempfile.TemporaryDirectory() as temp:
            for backend, path in (
                ("sdxl", ROOT / "scripts/stable/library/train_util.py"),
                ("anima", ROOT / "sd-scripts/library/args.py"),
            ):
                with self.subTest(backend=backend):
                    read = native_config_reader(path, stage_anima=backend == "anima")
                    config = str(Path(temp) / (backend + ".toml"))
                    manifest = "数据 目录/plan.json"
                    cache = "共享 缓存/latents"
                    args = parser.parse_args(["--output_config", "--config_file", config,
                                              "--visit_plan_config", manifest, "--max_train_steps", "1600",
                                              "--cache_latents_to_disk", "--visit_latent_cache_dir", cache])
                    with self.assertRaises(SystemExit) as exported:
                        read(args, parser)
                    self.assertEqual(exported.exception.code, 0)
                    with patch.object(sys, "argv", ["train", "--config_file", config]):
                        loaded = read(parser.parse_args(), parser)
                    self.assertEqual(loaded.visit_plan_config, manifest)
                    self.assertEqual(loaded.visit_latent_cache_dir, cache)
                    self.assertTrue(loaded.cache_latents_to_disk)
                    self.assertEqual(loaded.max_train_steps, 1600)

    @unittest.skipUnless(importlib.util.find_spec("toml"), "TOML is not installed.")
    def test_unsupported_toml_cannot_silently_switch_to_directory_training(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--config_file")
        parser.add_argument("--output_config", action="store_true")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.toml"
            for backend, source in (
                ("dev", "scripts/dev/library/train_util.py"),
                ("stable", "scripts/stable/library/train_util.py"),
                ("anima", "sd-scripts/library/args.py"),
            ):
                read = native_config_reader(ROOT / source, stage_anima=backend == "anima")
                with self.subTest(backend=backend), patch.object(sys, "argv", ["train", "--config_file", str(path)]):
                    path.write_text('[dataset]\ntrain_data_dir = "images"\n', encoding="utf-8")
                    self.assertEqual(read(parser.parse_args(), parser).train_data_dir, "images")
                    for field in ('visit_plan_config = "plan.json"', 'dataset_source = "visit_plan"',
                                  'visit_latent_cache_dir = "cache"'):
                        path.write_text("[dataset]\n" + field + "\n", encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "visit_plan_config"):
                            read(parser.parse_args(), parser)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in
            ("torch", "accelerate", "transformers", "diffusers", "PIL", "voluptuous", "toml")),
        "Install the SDXL trainer dependencies for this CPU integration test.",
    )
    def test_stable_training_input(self):
        # Avoid importing the stable 'library' over another trainer in a discovery run.
        run = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--stable"],
            cwd=ROOT, capture_output=True, text=True, timeout=240,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", ACCELERATE_USE_CPU="true",
                     HF_HUB_OFFLINE="1", WANDB_MODE="disabled", PYTHONUTF8="1"),
            encoding="utf-8",
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


def write_plan(root):
    from PIL import Image

    for directory, image, size, colour in (
        ("main", "a.png", (64, 64), "red"),
        ("main", "wide.png", (128, 32), "blue"),
        ("other", "a.png", (32, 128), "lime"),
        ("other", "unlisted.png", (64, 64), "white"),
    ):
        path = root / directory / image
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", size, colour).save(path)
        path.with_suffix(".txt").write_text("wrong caption", encoding="utf-8")
        path.with_name(path.stem + "_te_outputs.npz").write_bytes(b"not an embedding")
    cycles = [
        [
            ("main", "a.png", "score 8, best quality, sky, @demo"),
            ("main", "a.png", "best quality, sky"),
            ("main", "a.png", "best quality, sky"),
            ("main", "wide.png", "sky " * 70 + "@demo"),
        ],
        [
            ("main", "a.png", "score 8, sky"),
            ("main", "a.png", "sky, @demo"),
            ("other", "a.png", "  @_@, 中文, A, A, {a|b}, @Demo  "),
        ],
    ]
    records = {
        (cycle, pos): dict(cycle=cycle, pos=pos, root=alias, image=image, caption=caption)
        for cycle, rows in enumerate(cycles, 1)
        for pos, (alias, image, caption) in enumerate(rows)
    }
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records.values()).encode()
    (root / "rows.jsonl").write_bytes(raw)
    manifest = root / "plan.json"
    manifest.write_text(json.dumps(dict(
        format="dts.visit_plan", version=1, source_variant="1024", roots={"main": "main", "other": "other"},
        cycle_counts=list(map(len, cycles)), visits="rows.jsonl", visits_sha256=hashlib.sha256(raw).hexdigest(),
    )), encoding="utf-8")
    return manifest, records


def write_tokenizers(root, sdxl):
    from transformers import CLIPTokenizer
    from transformers.models.clip.tokenization_clip import bytes_to_unicode

    chars = list(bytes_to_unicode().values())
    alphabet = chars + [ch + "</w>" for ch in chars] + ["<|startoftext|>", "<|endoftext|>"]
    vocab = root / "vocab.json"
    merges = root / "merges.txt"
    vocab.write_text(json.dumps(dict(zip(alphabet, range(len(alphabet))))), encoding="utf-8")
    merges.write_text("#version: 0.2\n", encoding="utf-8")
    for name in (sdxl.TOKENIZER1_PATH, sdxl.TOKENIZER2_PATH):
        tokenizer = CLIPTokenizer(vocab_file=str(vocab), merges_file=str(merges), model_max_length=77)
        tokenizer.save_pretrained(root / name.replace("/", "_"))
    return len(alphabet)


def expected_chunks(tokenizer, text, length):
    # Independent oracle from untruncated content, including the EOS of an
    # empty block and the two encoders' different padding conventions.
    body = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(text))
    chunks = []
    for offset in range(0, length, 75):
        chunk = [tokenizer.bos_token_id, *body[offset:offset + 75], tokenizer.eos_token_id]
        chunks.append(chunk + [tokenizer.pad_token_id] * (77 - len(chunk)))
    return chunks


def check_stable():
    sys.path.insert(0, str(ROOT / "scripts" / "stable"))
    import sdxl_train as trainer
    from library.multi_caption import MultiCaptionResolver
    import torch
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    torch.set_num_threads(1)
    torch.multiprocessing.set_start_method("spawn", force=True)
    sdxl = trainer.sdxl_train_util
    util = trainer.train_util

    parser = trainer.setup_parser()
    args = parser.parse_args(["--visit_plan_config", "plan.json"])
    assert args.visit_latent_cache_dir is None
    assert args.max_train_steps is None
    assert args.max_token_length is None
    assert parser.parse_args(["--visit_plan_config", "plan.json", "--max_train_steps", "1600"]).max_train_steps == 1600
    assert parser.parse_args(["--visit_plan_config", "plan.json", "--max_token_length", "75"]).max_token_length == 75
    case = unittest.TestCase()
    for legacy in ([], ["--multi_caption_config", "captions.json"]):
        ordinary = parser.parse_args(legacy)
        with patch.object(sdxl, "load_tokenizers", side_effect=StopIteration), case.assertRaises(StopIteration):
            trainer.train(ordinary)
        assert ordinary.max_train_steps == 1600
    with case.assertRaisesRegex(ValueError, "visit_plan_config"):
        util.verify_training_args(args)  # An unsupported stable trainer cannot accept a TOML-injected plan.

    class Autoencoder(torch.nn.Module):
        device, dtype = torch.device("cpu"), torch.float32

        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(1))

        def set_use_memory_efficient_attention_xformers(self, enabled):
            assert not enabled

        def encode(self, images):
            encoded.extend(images.shape[-2:] for _ in images)
            latent = torch.nn.functional.avg_pool2d(images, 8)
            latent = torch.cat((latent, torch.zeros_like(latent[:, :1])), dim=1) * self.scale
            posterior = DiagonalGaussianDistribution(torch.cat((latent, torch.full_like(latent, -12)), dim=1))

            def sample(generator=None):
                if generator is None:
                    return posterior.sample()
                assert len(generator) == len(images)
                sample_seeds.extend(g.initial_seed() for g in generator)
                state = torch.get_rng_state()
                value = posterior.sample(generator=generator)
                assert torch.equal(state, torch.get_rng_state())
                return value

            return SimpleNamespace(latent_dist=SimpleNamespace(sample=sample))

    class Denoiser(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.1))

        def forward(self, noisy, timesteps, text, vector):
            assert text.shape == (len(noisy), length + 2, 16)
            assert vector.shape == (len(noisy), 1544)
            forwarded.append(len(noisy))
            return noisy * self.scale + text.mean() + vector[:, :8].mean()

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        manifest, records = write_plan(root)
        vocab_size = write_tokenizers(root, sdxl)
        common = [
            "--visit_plan_config", str(manifest), "--tokenizer_cache_dir", str(root), "--seed", "42",
            "--resolution", "64", "--enable_bucket", "--min_bucket_reso", "32", "--max_bucket_reso", "128",
            "--bucket_reso_steps", "32", "--max_data_loader_n_workers", "0", "--train_batch_size", "2",
            "--gradient_accumulation_steps", "2", "--pretrained_model_name_or_path", "synthetic",
        ]
        with patch.object(sdxl, "load_tokenizers", side_effect=AssertionError("late validation")):
            cache_only = ["--visit_latent_cache_dir", str(root / "cache")]
            with case.assertRaisesRegex(ValueError, "visit_plan_config"):
                trainer.train(parser.parse_args([*cache_only, "--cache_latents_to_disk"]))
            with case.assertRaisesRegex(ValueError, "cache_latents_to_disk"):
                trainer.train(parser.parse_args(common + cache_only))
            with patch.object(sys, "argv", [trainer.__file__, *cache_only, "--cache_latents_to_disk",
                                           "--output_config", "--config_file", str(root / "bad.toml")]):
                with case.assertRaisesRegex(ValueError, "visit_plan_config"):
                    runpy.run_path(trainer.__file__, run_name="__main__")
            with patch.object(sys, "argv", [trainer.__file__, *common, "--output_config"]):
                with case.assertRaises(SystemExit) as missing_output:
                    runpy.run_path(trainer.__file__, run_name="__main__")
                assert missing_output.exception.code == 2
            for flag in ("cache_text_encoder_outputs", "cache_text_encoder_outputs_to_disk",
                         "shuffle_caption", "enable_wildcard", "deepspeed", "fused_backward_pass"):
                with case.assertRaisesRegex(ValueError, flag):
                    trainer.train(parser.parse_args(common + ["--" + flag]))
            toml = root / "invalid.toml"
            for field in ("train_type", "model_train_type", "page_train_type"):
                toml.write_text(f'[training]\n{field} = "sdxl-lora"\n', encoding="utf-8")
                with patch.object(sys, "argv", ["sdxl_train.py", *common, "--config_file", str(toml)]):
                    with case.assertRaisesRegex(ValueError, field):
                        trainer.train(util.read_config_from_file(parser.parse_args(), parser))
            for value in ("true", '"false"'):
                toml.write_text(f"[training]\nskip_cache_check = true\ncache_text_encoder_outputs = {value}\n", encoding="utf-8")
                with patch.object(sys, "argv", ["sdxl_train.py", *common, "--config_file", str(toml)]):
                    with case.assertRaisesRegex(ValueError, "cache_text_encoder_outputs"):
                        trainer.train(util.read_config_from_file(parser.parse_args(), parser))

        from mikazuki.visit_plan_runtime import VisitRuntime

        accumulate = VisitRuntime.accumulate
        tokenize = CLIPTokenizer.__call__

        def load_model(*_):
            return True, te1, te2, Autoencoder(), Denoiser(), None, None

        def capture_text(tokenizer, caption, **kwargs):
            actual_text[tokenizer.pad_token_id].append(caption)
            return tokenize(tokenizer, caption, **kwargs)

        def check_batch(batch):
            for i, identity in enumerate(batch["visit_ids"]):
                record = records[identity]
                assert batch["captions"][i] == record["caption"]
                pixels = batch["images"] if batch["images"] is not None else batch["latents"]
                expected_colour = 1 if record["root"] == "other" else 2 if record["image"] == "wide.png" else 0
                assert pixels[i, :, 0, 0].argmax().item() == expected_colour
                for branch, key in enumerate(("input_ids", "input_ids2")):
                    assert batch[key][i].tolist() == expected_chunks(tokenizers[branch], record["caption"], length)

        def inspect_batch(runtime, accelerator, batch, *models):
            boundaries.append(tuple(batch["visit_ids"]))
            check_batch(batch)
            return accumulate(runtime, accelerator, batch, *models)

        def model(cls, layers):
            return cls(CLIPTextConfig(
                vocab_size=vocab_size, hidden_size=8, intermediate_size=16, num_hidden_layers=layers,
                num_attention_heads=2, projection_dim=8, max_position_embeddings=77,
                bos_token_id=vocab_size - 2, eos_token_id=vocab_size - 1,
            ))

        def run(extra, *, expected_encodes=3):
            nonlocal te1, te2
            te1, te2 = model(CLIPTextModel, 12), model(CLIPTextModelWithProjection, 2)
            boundaries.clear()
            forwarded.clear()
            encoded.clear()
            sample_seeds.clear()
            for texts in actual_text.values():
                texts.clear()
            args = parser.parse_args(common + extra)
            gradients = []
            te1.get_input_embeddings().weight.register_hook(lambda grad: gradients.append(grad.norm().item()))
            with ExitStack() as stack:
                for target, name, value in (
                    (sdxl, "load_target_model", load_model),
                    (VisitRuntime, "accumulate", inspect_batch),
                    (CLIPTokenizer, "__call__", capture_text),
                ):
                    stack.enter_context(patch.object(target, name, value))
                stack.enter_context(patch.object(MultiCaptionResolver, "choose", side_effect=AssertionError("random text")))
                stack.enter_context(patch.object(util.BaseDataset, "process_caption", side_effect=AssertionError("rewrite")))
                stack.enter_context(patch.object(sdxl, "save_sd_model_on_epoch_end_or_stepwise"))
                final = stack.enter_context(patch.object(sdxl, "save_sd_model_on_train_end"))
                trainer.train(args)
                if boundaries:
                    assert final.call_args.args[6] == args.max_train_steps
                else:
                    final.assert_not_called()
            presented = [identity for batch in boundaries for identity in batch]
            assert sum(forwarded) == len(presented)
            assert any(gradients) == (bool(presented) and args.train_text_encoder)
            if args.cache_latents and not args.resume:
                assert len(encoded) == expected_encodes, (encoded, expected_encodes)
            assert len(sample_seeds) == (len(encoded) if args.cache_latents_to_disk else 0)
            if args.max_data_loader_n_workers == 0:
                for texts in actual_text.values():
                    assert texts == [records[identity]["caption"] for identity in presented]
            return list(boundaries), args.max_train_steps

        te1 = te2 = None
        tokenizers = sdxl.load_tokenizers(parser.parse_args(common))
        actual_text = {tok.pad_token_id: [] for tok in tokenizers}
        assert len(actual_text) == 2
        boundaries, forwarded, encoded, sample_seeds = [], [], [], []
        for length in (75, 150, 225):
            options = ["--output_dir", str(root / str(length))]
            if length != 75:
                options.extend(["--max_token_length", str(length), "--train_text_encoder", "--cache_latents"])
            if length == 150:
                shared = root / "shared-cache"
                options.extend(["--cache_latents_to_disk", "--visit_latent_cache_dir", str(shared), "--log_config"])
                assert "visit_latent_cache_dir" not in util.get_sanitized_config_or_none(parser.parse_args(common + options))
                partial, _ = run([*options, "--max_train_steps", "1", "--gradient_accumulation_steps", "1",
                                  "--output_dir", str(root / "partial")], expected_encodes=1)
                warm_seeds = list(sample_seeds)
            if length == 225:
                from mikazuki.model_component_profiles import get_model_component_profile

                policy = root / "policy.json"
                components = {k: {"train": False} for k in get_model_component_profile("sdxl-finetune").components}
                components["text_encoder_1"] = {"train": True, "optimizer_profile": "main", "learning_rate": 1e-4}
                policy.write_text(json.dumps({
                    "version": 1, "optimizer_profiles": {"main": {"type": "AdamW", "args": {}}},
                    "components": components,
                }), encoding="utf-8")
                options.extend(["--save_state", "--save_every_n_steps", "1", "--save_every_n_epochs", "1",
                                "--parameter_policy_config", str(policy)])
            # Seven visits share three assets. The disk run reuses the first step's image.
            complete, steps = run(options, expected_encodes=2 if length == 150 else 3)
            assert Counter(i for batch in complete for i in batch) == Counter(records.keys())
            assert len(complete) == 5 and steps == 3
            if length == 150:
                assert partial == complete[:1]
                paths = list(shared.rglob("*.npz"))
                assert len(paths) == 3
                assert set(warm_seeds + sample_seeds) == {int(p.stem[:16], 16) & ((1 << 63) - 1) for p in paths}
                repeat = run([*options, "--output_dir", str(root / "repeat")], expected_encodes=0)
                assert repeat == (complete, steps)
                for directory in (root / "main", root / "other"):
                    assert all(path.name.endswith("_te_outputs.npz") for path in directory.glob("*.npz"))
            runtime = VisitRuntime(parser.parse_args(common + options), "sdxl-finetune", dataset_module=util, tokenizer=tokenizers)
            for index in reversed(range(len(complete))):
                batch = runtime.dataset[index]
                assert tuple(batch["visit_ids"]) == complete[index]
                check_batch(batch)
            assert runtime.next_batch == 0
            runtime.plan.close()
            if length == 225:
                step_one = root / "225" / "at-step00000001-state"
                assert (root / "225" / "epoch-000001-state" / "dts_visit_progress.json").is_file()
                resumed, total = run(options + ["--resume", str(step_one), "--output_dir", str(root / "restart"),
                                                "--max_data_loader_n_workers", "2", "--persistent_data_loader_workers"])
                assert resumed == complete[2:] and total == steps
                end = root / "225" / "last-state"
                for state, expected in ((step_one, 1), (end, steps), (root / "restart/last-state", steps)):
                    scheduler = torch.load(state / "scheduler.bin", map_location="cpu", weights_only=True)
                    assert scheduler["last_epoch"] == expected
                assert run(options + ["--resume", str(end)])[0] == []
        gc.collect()


if __name__ == "__main__":
    if sys.argv[1:] == ["--stable"]:
        check_stable()
    else:
        unittest.main()
