"""The Visit Plan trainer must compose with the pinned Anima runtime."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mikazuki.anima_runtime import (
    _cache_key,
    _is_valid_materialized_tree,
    materialize_anima_runtime_tree,
    requested_runtime_features,
)
from tools.anima_visit_plan import runtime_features


ROOT = Path(__file__).resolve().parents[1]


class AnimaVisitPlanStagingTests(unittest.TestCase):
    def test_only_anima_full_can_stage_visit_plan(self):
        requested = SimpleNamespace(train_type="anima-finetune", config={})
        self.assertEqual(requested_runtime_features(requested), ())
        requested.config.update(visit_plan_config="plan.json")
        self.assertEqual(requested_runtime_features(requested), ("visit_plan",))
        requested.config.update(train_qwen3_text_encoder=True, parameter_policy_config="components.json")
        self.assertEqual(
            requested_runtime_features(requested),
            ("parameter_policy_runtime", "qwen3_joint", "visit_plan"),
        )
        requested.train_type = "anima-lora"
        with self.assertRaisesRegex(ValueError, "visit_plan_config"):
            requested_runtime_features(requested)
        with self.assertRaisesRegex(ValueError, "multi_caption"):
            materialize_anima_runtime_tree(("visit_plan", "multi_caption"))

    def test_cache_tracks_visit_code_only_when_enabled(self):
        regular_key = _cache_key(("qwen3_joint",))
        plan_key = _cache_key(("qwen3_joint", "visit_plan"))
        read_bytes = Path.read_bytes
        for name in ("apply_anima_visit_plan_patch.py", "visit_plan_runtime.py", "visit_plan_index.py", "visit_latent_cache.py"):
            def revised(path):
                return read_bytes(path) + (b"# simulated change" if path.name == name else b"")

            with self.subTest(name=name), patch.object(Path, "read_bytes", revised):
                self.assertNotEqual(plan_key, _cache_key(("qwen3_joint", "visit_plan")))
                self.assertEqual(regular_key, _cache_key(("qwen3_joint",)))

    @unittest.skipUnless(importlib.util.find_spec("toml"), "TOML is not installed")
    def test_cli_and_toml_stage_the_same_features(self):
        cli = ["--visit_plan_config", "plan.json", "--train_qwen3_text_encoder",
               "--parameter_policy_config", "components.json"]
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "train.toml"
            config.write_text(
                '[dataset]\nvisit_plan_config = "plan.json"\n[training]\n'
                'train_qwen3_text_encoder = true\nparameter_policy_config = "components.json"\n',
                encoding="utf-8",
            )
            self.assertEqual(runtime_features(cli), runtime_features(["--config_file", str(config)]))
            self.assertEqual(runtime_features(["--visit_plan_config", "plan.json"]), ("visit_plan",))

    def test_refreshes_staged_dataset_without_touching_directory_training(self):
        source = ROOT / "sd-scripts/library/dataset.py"
        original = source.read_bytes()
        self.assertNotIn(b"visit_flip", original)
        with tempfile.TemporaryDirectory() as cache:
            features = ("visit_plan",)
            tree = materialize_anima_runtime_tree(features, cache_root=cache)
            dataset = tree / "library/dataset.py"
            patched = dataset.read_bytes()
            self.assertIn(b'getattr(image_info, "visit_flip", None)', patched)
            # Simulate a staged tree with current markers but an obsolete dataset.
            dataset.write_bytes(original)
            self.assertFalse(_is_valid_materialized_tree(tree, features))
            self.assertEqual(materialize_anima_runtime_tree(features, cache_root=cache), tree)
            self.assertEqual(dataset.read_bytes(), patched)
            regular = materialize_anima_runtime_tree(("qwen3_joint",), cache_root=cache)
            self.assertNotIn(b"visit_flip", (regular / "library/dataset.py").read_bytes())
        self.assertEqual(source.read_bytes(), original)

    def test_composes_after_optimizer_and_qwen_staging(self):
        source = Path("sd-scripts/anima_train.py")
        before = source.read_bytes()
        with tempfile.TemporaryDirectory() as cache:
            for other_features in ((), ("qwen3_joint",), ("parameter_policy_runtime",),
                                   ("parameter_policy_runtime", "qwen3_joint")):
                features = (*other_features, "visit_plan")
                with self.subTest(features=features):
                    tree = materialize_anima_runtime_tree(features, cache_root=cache)
                    self.assertTrue(_is_valid_materialized_tree(tree, features))
                    trainer = (tree / "anima_train.py").read_text(encoding="utf-8")
                    self.assertIn("--visit_plan_config", trainer)
                    self.assertIn("--visit_latent_cache_dir", trainer)
                    self.assertIn("visit.commit(batch, accelerator)", trainer)
                    self.assertLess(trainer.index("visit.verify_ranks(accelerator)"),
                                    trainer.index("train_dataset_group.new_cache_latents("))
                    self.assertNotIn("accelerator.prepare(optimizer, train_dataloader", trainer)
                    self.assertNotIn("shuffle=True", trainer)
                    self.assertNotIn("generate_dreambooth_subsets_config", trainer)
                    self.assertLess(
                        trainer.index("checkpoint_io.save_state_on_train_end("),
                        trainer.rindex("accelerator.end_training()"),
                    )
                    if "parameter_policy_runtime" in features:
                        self.assertLess(
                            trainer.index("preflight_component_runtime_booleans("),
                            trainer.index("visit = build_visit_runtime(args)"),
                        )
                        self.assertIn('phase="post_resume"', trainer)
                        self.assertIn('phase="epoch_start"', trainer)
                    if "qwen3_joint" in features:
                        self.assertIn("with torch.set_grad_enabled(train_qwen3):", trainer)
                        self.assertIn("register_save_state_pre_hook(save_qwen3_mode_hook)", trainer)
                    (tree / "anima_train.py").write_text(
                        trainer.replace("--visit_latent_cache_dir", "--obsolete"), encoding="utf-8"
                    )
                    self.assertFalse(_is_valid_materialized_tree(tree, features))
        self.assertEqual(source.read_bytes(), before)

    @unittest.skipUnless(
        all(importlib.util.find_spec(module) for module in
            ("torch", "accelerate", "diffusers", "transformers", "PIL", "voluptuous", "toml")),
        "Install the trainer dependencies for the CPU integration test.",
    )
    def test_trainer_consumes_plan_and_restores_state(self):
        # A subprocess prevents accidental imports of stable's same-named library.
        # Keep the DTS tree above the staged Component bridge and let the child
        # release all Windows file mappings before the parent removes fixtures.
        scratch = ROOT / "config" / "autosave"
        scratch.mkdir(parents=True, exist_ok=True)
        for mode in ("frozen", "component_joint"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir=scratch) as tmp:
                run = subprocess.run(
                    [sys.executable, "-m", "tests.test_visit_plan_anima", "--cpu-loop", tmp, mode],
                    cwd=ROOT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", ACCELERATE_USE_CPU="true",
                             HF_HUB_OFFLINE="1", WANDB_MODE="disabled", PYTHONUTF8="1"),
                    text=True, encoding="utf-8", capture_output=True, timeout=240,
                )
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


def _fixture(root):
    from PIL import Image

    images = root / "images"
    images.mkdir()
    Image.new("RGB", (64, 64), "red").save(images / "same.png")
    Image.new("RGB", (32, 128), "blue").save(images / "other.png")
    (images / "same.txt").write_text("WRONG TEXT", encoding="utf-8")
    (images / "same_anima_te.npz").write_bytes(b"never read text cache")
    captions = {
        (1, 0): "score 8, best quality, sky, @demo",
        (1, 1): "best quality, sky",
        (1, 2): "score 7,  中文, @_@, MiXeD, MiXeD ",
        (2, 0): "score 8, best quality, sky",
        (2, 1): "best quality, sky, @demo",
    }
    records = [
        dict(cycle=cycle, pos=pos, root="main", image="other.png" if pos == 2 else "same.png", caption=caption)
        for (cycle, pos), caption in captions.items()
    ]
    raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode()
    (root / "visits.jsonl").write_bytes(raw)
    manifest = dict(format="dts.visit_plan", version=1, source_variant="1024", roots={"main": "images"},
                    cycle_counts=[3, 2], visits="visits.jsonl", visits_sha256=hashlib.sha256(raw).hexdigest())
    (root / "plan.json").write_text(json.dumps(manifest), encoding="utf-8")
    policy = {
        "version": 1,
        "optimizer_profiles": {"base": {"type": "AdamW", "args": {}}},
        "components": {
            "dit.self_attention": {"train": False},
            "dit.cross_attention": {"train": False},
            "dit.mlp": {"train": False},
            "dit.modulation": {"train": False},
            "dit.llm_adapter": {"train": False},
            "dit.base_other": {"train": True, "optimizer_profile": "base", "learning_rate": 1e-4},
            "qwen3": {"train": True, "optimizer_profile": "base", "learning_rate": 1e-5},
        },
    }
    (root / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    return captions


def _check_loop(root, joint):
    """Exercise real parser, strategies, Accelerate, optimization and state on CPU.

    Replace only weight-loading and model forwards with tiny local modules. The
    reference token IDs come directly from the bundled tokenizers.
    """
    import torch

    features = ("visit_plan", "qwen3_joint", "parameter_policy_runtime") if joint else ("visit_plan",)
    tree = materialize_anima_runtime_tree(features, cache_root=root / "runtime")
    sys.path.insert(0, str(tree))
    import anima_train as trainer

    captions = _fixture(root)
    qwen_tokenizer = trainer.anima_utils.load_qwen3_tokenizer("")
    t5_tokenizer = trainer.anima_utils.load_t5_tokenizer()
    parser = trainer.setup_parser()
    argv = [
        "--visit_plan_config", str(root / "plan.json"), "--output_dir", str(root / "out"),
        "--output_name", "tiny", "--resolution", "64", "--train_batch_size", "2",
        "--enable_bucket", "--bucket_reso_steps", "32", "--min_bucket_reso", "32", "--max_bucket_reso", "128",
        "--gradient_accumulation_steps", "2", "--max_data_loader_n_workers", "0", "--seed", "71",
        "--save_every_n_steps", "1", "--save_every_n_epochs", "1", "--save_state",
        "--cache_latents", "--skip_cache_check", "--train_qwen3_text_encoder",
        "--parameter_policy_config", str(root / "policy.json"),
    ]
    if not joint:
        import toml

        config = root / "frozen.toml"
        config.write_text(toml.dumps({"data": {"visit_plan_config": str(root / "plan.json")}}), encoding="utf-8")
        with unittest.TestCase().assertRaisesRegex(ValueError, "visit_plan_config"):
            other_trainer = SimpleNamespace(config_file=str(config), output_config=False)
            trainer.args_util.read_config_from_file(other_trainer, parser)
        wrong_backend = parser.parse_args(["--visit_plan_config", str(root / "plan.json")])
        wrong_backend.train_type = "anima-lora"
        with unittest.TestCase().assertRaisesRegex(ValueError, "train_type"):
            trainer.train(wrong_backend)
        argv = ["--config_file", str(config), "--output_dir", str(root / "out"), "--resolution", "64",
                "--max_data_loader_n_workers", "2", "--persistent_data_loader_workers"]
    assert parser.parse_args(argv).max_train_steps is None
    assert parser.parse_args(argv).visit_latent_cache_dir is None
    with unittest.TestCase().assertRaisesRegex(ValueError, "cache_latents_to_disk"):
        trainer.train(parser.parse_args(["--visit_plan_config", "missing.json", "--visit_latent_cache_dir", "cache"]))
    assert parser.parse_args(argv + ["--max_train_steps", "1600"]).max_train_steps == 1600
    for key in ("cache_text_encoder_outputs", "cache_text_encoder_outputs_to_disk", "shuffle_caption"):
        with unittest.TestCase().assertRaisesRegex(ValueError, key):
            trainer.train(parser.parse_args(["--visit_plan_config", "missing.json", "--" + key, "--skip_cache_check"]))
    seen = []
    batches = []
    gradients = []
    cached = []

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        @property
        def device(self):
            return self.weight.device

        @property
        def dtype(self):
            return self.weight.dtype

    class VAE(TinyModel):
        def encode_pixels_to_latents(self, images):
            cached.extend(images.shape[-2:] for _ in images)
            pooled = torch.nn.functional.avg_pool2d(images, 8)
            return pooled.repeat(1, 6, 1, 1)[:, :16] * self.weight

    class Qwen(TinyModel):
        def forward(self, input_ids, attention_mask):
            assert self.weight.requires_grad == torch.is_grad_enabled() == joint
            seen.append([input_ids, attention_mask])
            hidden = input_ids.float().unsqueeze(-1) * self.weight / 100000
            if joint:
                hidden.register_hook(lambda grad: gradients.append(grad.abs().sum().item()))
            return SimpleNamespace(last_hidden_state=hidden)

    class DiT(TinyModel):
        def forward(self, noisy, timesteps, prompt_embeds, **kw):
            seen[-1].extend([kw["t5_input_ids"], kw["t5_attn_mask"]])
            assert torch.equal(kw["source_attention_mask"], seen[-1][1])
            return self.weight * noisy + prompt_embeds.mean((1, 2)).reshape(-1, 1, 1, 1, 1)

    create_loader = trainer.create_visit_dataloader

    def capture(visit, accelerator):
        loader = create_loader(visit, accelerator)
        for batch in loader:
            ids = batch["visit_ids"]
            assert batch["captions"] == [captions[x] for x in ids]
            batches.append(ids)
            yield batch

    def run(extra_args=()):
        with ExitStack() as stack:
            for strategy in ("TokenizeStrategy", "TextEncodingStrategy", "LatentsCachingStrategy"):
                stack.enter_context(patch.object(getattr(trainer.strategy_base, strategy), "_strategy", None))
            stack.enter_context(patch.object(trainer.anima_utils, "load_qwen3_text_encoder",
                                             return_value=(Qwen(), qwen_tokenizer)))
            stack.enter_context(patch.object(trainer.anima_train_utils, "load_qwen_image_vae", return_value=VAE()))
            stack.enter_context(patch.object(trainer.anima_utils, "load_anima_model", return_value=DiT()))
            stack.enter_context(patch.object(trainer, "create_visit_dataloader", capture))
            stack.enter_context(patch.object(trainer.dataset_util.BaseDataset, "process_caption",
                                             side_effect=AssertionError("unexpected legacy caption processing")))
            stack.enter_context(patch.object(sys, "argv", [trainer.__file__, *argv, *extra_args]))
            args = trainer.args_util.read_config_from_file(parser.parse_args(), parser)
            assert args.max_train_steps == (1 if "--max_train_steps" in extra_args else None)
            trainer.train(args)
            return args

    args = run()
    if joint:
        assert args.max_train_steps == 2
        assert len(cached) == 2, cached
        assert len(batches) == len(seen) == len(gradients) == 3 and all(gradients)
    else:
        assert args.max_train_steps == len(batches) == len(seen) == len(cached) == 5
        assert not gradients
    assert sorted(x for batch in batches for x in batch) == sorted(captions)
    for ids, actual in zip(batches, seen):
        for tokenizer, pair in zip((qwen_tokenizer, t5_tokenizer), (actual[:2], actual[2:])):
            expected = tokenizer([captions[x] for x in ids], padding="max_length", max_length=512,
                                 truncation=True, return_tensors="pt")
            assert torch.equal(pair[0], expected.input_ids)
            assert torch.equal(pair[1], expected.attention_mask)
    if not joint:
        reference_batches, reference_tokens = list(batches), list(seen)
        shared = root / "shared-cache"
        disk = ["--cache_latents_to_disk", "--visit_latent_cache_dir", str(shared),
                "--max_data_loader_n_workers", "0", "--log_config"]
        # Warm only one step, then reuse it across independent full runs.
        for name, expected_encodes in (("partial", 1), ("full", 1), ("reuse", 0)):
            cached.clear()
            batches.clear()
            seen.clear()
            override = ["--max_train_steps", "1"] if name == "partial" else []
            args = run([*disk, "--output_dir", str(root / name), *override])
            assert "visit_latent_cache_dir" not in trainer.args_util.get_sanitized_config_or_none(args)
            assert len(cached) == expected_encodes, (name, cached)
            if name == "partial":
                assert batches == reference_batches[:1]
                continue
            assert batches == reference_batches
            for first, second in zip(reference_tokens, seen, strict=True):
                assert all(torch.equal(x, y) for x, y in zip(first, second, strict=True))
        assert len(list(shared.rglob("*.npz"))) == 2
        assert list((root / "images").glob("*.npz")) == [root / "images/same_anima_te.npz"]
        return
    first = root / "out/tiny-step00000001-state"
    assert (first / "anima_qwen3_training.json").is_file()
    assert (root / "out/tiny-000001-state").is_dir()
    assert (root / "out/tiny-state").is_dir()
    run(["--resume", str(first), "--output_dir", str(root / "resumed")])
    assert batches[3:] == batches[2:3]
    assert (root / "resumed/tiny-step00000002-state").is_dir()
    for state, expected in ((first, 1), (root / "out/tiny-state", 2), (root / "resumed/tiny-state", 2)):
        scheduler = torch.load(state / "scheduler.bin", map_location="cpu", weights_only=True)
        assert scheduler["last_epoch"] == expected
    run(["--resume", str(root / "resumed/tiny-state")])
    assert len(batches) == 4


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cpu-loop"]:
        _check_loop(Path(sys.argv[2]), sys.argv[3] == "component_joint")
    else:
        unittest.main()
