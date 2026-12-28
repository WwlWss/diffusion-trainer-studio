"""Exercise real Visit Plan image, latent and alpha-mask reads across a worker change."""
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest


class _Tokenizer:
    model_max_length = 77

    def tokenize(self, caption):
        import torch
        return [torch.zeros(1, 77, dtype=torch.long)]

    def __call__(self, caption, **kwargs):
        return SimpleNamespace(input_ids=self.tokenize(caption)[0])


def _collect(items, others):
    """Exercise all native dataset views on the same worker, with one worker pool per backend."""
    import torch
    first, = items
    index = first["visit_batch"]
    worker = torch.utils.data.get_worker_info()
    records = []
    for batch in [first] + [ds[index] for ds in others]:
        values = batch["images"] if batch["latents"] is None else batch["latents"]
        mask = batch["alpha_masks"]
        flipped, = batch["flippeds"]
        # Both red and opacity are higher on the left of the source.
        assert (values[0, 0, 0, 0] < 0).item() == flipped
        assert (values[0, 0, 0, -1] > 0).item() == flipped
        assert (mask[0, 0, 0] < 0.5).item() == flipped
        assert (mask[0, 0, -1] > 0.5).item() == flipped
        records.append((batch["visit_ids"][0], batch["captions"][0], flipped,
                        sha256(values.numpy().tobytes()).hexdigest(), sha256(mask.numpy().tobytes()).hexdigest()))
    return worker.id if worker else None, records


def _exercise(backend, root):
    import torch
    from PIL import Image
    from mikazuki.visit_plan import fingerprint
    from mikazuki.visit_plan_runtime import VisitRuntime
    from tests.test_visit_plan import config, write
    from tests.test_visit_plan_progress import AcceleratorStub

    import random
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    anima = backend == "anima"
    if anima:
        from mikazuki.anima_runtime import materialize_anima_runtime_tree
        source = materialize_anima_runtime_tree(("visit_plan",), cache_root=root / "stage")
        sys.path.insert(0, str(source))
        from library import dataset as native, strategy_anima, strategy_base, accelerator_setup
        accelerator_setup.HIGH_VRAM = True
        strategy_base.TokenizeStrategy._strategy = _Tokenizer()
    else:
        sys.path.insert(0, str(Path.cwd() / "scripts/stable"))
        from library import train_util as native
        native.HIGH_VRAM = True

    class Encoder(torch.nn.Module):
        device, dtype = torch.device("cpu"), torch.float32

        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(1))

        def encode_pixels_to_latents(self, images):
            return images[:, :1, ::8, ::8].repeat(1, 16, 1, 1) * self.scale

        def encode(self, images):
            from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
            means = self.encode_pixels_to_latents(images)[:, :4]
            params = torch.cat([means, torch.full_like(means, -24)], dim=1)
            return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(params))

    for n in range(3):
        image = Image.new("RGBA", (64, 64), (20 + n, 0, 0, 40))
        image.paste((230, 0, 0, 255), (0, 0, 32, 64))
        image.save(root / f"{n}.png")
    rows = [dict(cycle=c, pos=i, root="a", image=f"{i % 3}.png", caption=f"tag {c}-{i}")
            for c in (1, 2) for i in range(6)]
    path = write(root, rows, dict(format="dts.visit_plan", version=1, source_variant="1024",
                                  roots={"a": "."}, cycle_counts=[6, 6], visits="visits.jsonl"))
    acc = AcceleratorStub()
    acc.gradient_accumulation_steps = 1
    acc.is_main_process = True
    cases = [(mode, flip) for mode in ("online", "memory", "disk") for flip in (True, False)]
    expected = []
    for workers in (0, 2):
        with ExitStack() as stack:
            runs = []
            for mode, flip in cases:
                disk = mode == "disk"
                checkpoint = root / f"state-{mode}-{flip}"
                opts = config(path) | dict(seed=42, train_batch_size=1, gradient_accumulation_steps=1,
                                           max_data_loader_n_workers=workers, persistent_data_loader_workers=True,
                                           flip_aug=flip, alpha_mask=True, output_dir=str(root), cache_latents_to_disk=disk,
                                           cache_latents=mode != "online", resume=checkpoint if workers else None)
                run = VisitRuntime(SimpleNamespace(**opts), backend + "-finetune",
                                   dataset_module=native, tokenizer=_Tokenizer())
                stack.callback(run.plan.close)
                if anima:
                    strategy_base.LatentsCachingStrategy._strategy = (
                        None if mode == "online" else strategy_anima.AnimaLatentsCachingStrategy(disk, 1, False)
                    )
                    run.dataset.set_current_strategies()
                if mode != "online":
                    if anima:
                        run.dataset.new_cache_latents(Encoder(), acc)
                    else:
                        run.dataset.cache_latents(Encoder(), 1, disk)
                    if disk and workers:
                        assert run.dataset.cache_stats["encoded"] == 0
                runs.append(run)
            loader = runs[0].dataloader(acc)
            loader.collate_fn = partial(_collect, others=[r.dataset for r in runs[1:]])
            if not workers:
                iterator = iter(loader)
                for batch in range(5):
                    next(iterator)
                    for run in runs:
                        run._observed = batch + 1
                        run.commit({"visit_batch": batch}, acc)
                for (mode, flip), run in zip(cases, runs):
                    run.save_state(acc, root / f"state-{mode}-{flip}")
                expected = [records for _, records in iterator]
                assert len(expected) == len({group[0][0] for group in expected}) == 7
                assert {group[0][0][0] for group in expected} == {1, 2}
                assert {group[0][2] for group in expected} == {True, False}
                continue
            assert loader.persistent_workers
            # Read a second time with the same workers and advanced RNG streams.
            for _ in range(2):
                actual = list(loader)
                assert {w for w, _ in actual} == {0, 1}
                assert len(actual) == len(expected)
                for (_, group), reference in zip(actual, expected):
                    for (mode, flip), record, control in zip(cases, group, reference):
                        visit, caption, side, *_ = record
                        assert record == control, (backend, mode, flip, record, control)
                        assert caption == f"tag {visit[0]}-{visit[1]}"
                        key = fingerprint([backend + "-flip-v1", 42, visit])
                        assert side == (flip and int(key[:2], 16) < 128), (backend, mode, visit)
            del loader


@unittest.skipUnless(all(importlib.util.find_spec(mod) for mod in
                         ("torch", "accelerate", "diffusers", "transformers", "PIL", "voluptuous", "toml")),
                     "Install the trainer dependencies for the CPU integration test.")
class VisitFlipTests(unittest.TestCase):
    def check_backend(self, name):
        # Each trainer imports a different top-level library package.
        # Clean up after the child exits so Windows workers have released their plan mappings.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--backend", name, tmp.name],
            cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True, encoding="utf-8", timeout=240,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", ACCELERATE_USE_CPU="true", HF_HUB_OFFLINE="1",
                     TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", PYTHONUTF8="1", WORLD_SIZE="1", RANK="0"),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_anima_flip_on_worker_restart(self):
        self.check_backend("anima")

    def test_sdxl_flip_on_worker_restart(self):
        self.check_backend("sdxl")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--backend"]:
        sys.path.insert(0, str(Path.cwd()))
        _exercise(sys.argv[2], Path(sys.argv[3]))
    else:
        unittest.main()
