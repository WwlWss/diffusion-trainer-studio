"""Two real Gloo ranks including empty local tails, without any diffusion model."""
from __future__ import annotations

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from PIL import Image

from tests.test_visit_plan import config, make_plan, write


class _Base:
    def __init__(self, **kwargs):
        pass

    def is_latent_cacheable(self):
        return True

    def __getitem__(self, k):
        import torch
        return {"captions": [i.caption for i in self.image_data.values()],
                "loss_weights": torch.ones(len(self.image_data))}


class _Image:
    def __init__(self, key, repeats, caption, reg, path):
        self.caption = caption
        self.absolute_path = path


class _Module:
    ImageInfo = _Image
    BaseDataset = _Base


def _flip_resume(root, rank, launch, backend, source):
    """The first resumed update includes a shared image and a rank with no local tail."""
    import hashlib
    import random
    import sys
    import torch
    from unittest.mock import patch
    from accelerate import Accelerator
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from mikazuki.visit_plan_runtime import VisitRuntime

    # One native library per spawn group. Keep tokenization and the VAE tiny.
    sys.path.insert(0, str(source))
    anima = backend == "anima-finetune"
    if anima:
        from library import accelerator_setup, dataset, strategy_anima, strategy_base
        accelerator_setup.HIGH_VRAM = True
        strategy_base.TokenizeStrategy.set_strategy(
            SimpleNamespace(tokenize=lambda text: [torch.zeros(1, 77, dtype=torch.long)])
        )
    else:
        from library import train_util as dataset
        dataset.HIGH_VRAM = True

    class Posterior(torch.nn.Module):
        device, dtype = torch.device("cpu"), torch.float32

        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(1))

        def encode(self, images):
            pixels = images[:, :1, ::8, ::8].expand(-1, 4, -1, -1) * self.scale
            params = torch.cat([pixels, torch.zeros_like(pixels)], dim=1)
            return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(params))

        def encode_pixels_to_latents(self, images):
            return images[:, :1, ::8, ::8].expand(-1, 16, -1, -1) * self.scale

    vae = Posterior()
    for mode in ("memory", "disk", "online"):
        disk = mode == "disk"
        cached = mode != "online"
        checkpoint = root / f"state-{mode}"
        restart = launch == "restart"
        args = SimpleNamespace(**config(root / "plan.json"), cache_latents=cached, cache_latents_to_disk=disk,
                               output_dir=str(root), flip_aug=True, resume=str(checkpoint) if restart else None)
        visit = VisitRuntime(args, backend, dataset_module=dataset,
                             tokenizer=SimpleNamespace(model_max_length=77))
        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
        random.seed(24 + rank)
        torch.manual_seed(110 + rank)
        model = torch.nn.Linear(1, 1, bias=False)
        model, opt = accelerator.prepare(model, torch.optim.SGD(model.parameters(), lr=0.01))
        before, python_before = torch.get_rng_state(), random.getstate()
        if anima:
            cache = strategy_anima.AnimaLatentsCachingStrategy(disk, 2, False) if cached else None
            with patch.object(strategy_base.LatentsCachingStrategy, "get_strategy", return_value=cache):
                if cached:
                    visit.dataset.new_cache_latents(vae, accelerator)
                else:
                    visit.dataset.set_current_strategies()
        else:
            visit.dataset.base.get_input_ids = lambda *args: torch.zeros(1, 77, dtype=torch.long)
            if cached:
                visit.dataset.cache_latents(vae, 2, disk)
        unchanged = torch.equal(before, torch.get_rng_state()) and python_before == random.getstate()
        stats = visit.dataset.cache_stats if cached else None
        if restart:
            # In the trainer the precomputed tensors already exist at load_state.
            accelerator.load_state(str(checkpoint))
            # Simulate a fresh input worker's Python RNG without nesting more
            # processes inside Gloo. Keep the restored PyTorch training RNG.
            random.seed(701 + rank)
        batches = []
        for batch in visit.dataloader(accelerator):
            with visit.accumulate(accelerator, batch, model):
                inputs = batch["latents"] if cached else batch["images"]
                batches.append([batch["visit_ids"], batch["captions"], batch["flippeds"],
                                [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in inputs]])
                latents = inputs
                if not cached:
                    latents = vae.encode_pixels_to_latents(inputs) if anima else vae.encode(inputs).latent_dist.sample()
                # An average over the whole image would hide horizontal flips.
                prediction = model(latents[..., :4].flatten(1).mean(1, keepdim=True))
                error = prediction - torch.randn_like(prediction)
                accelerator.backward(visit.loss(error.square(), batch))
                if accelerator.sync_gradients:
                    grad = next(model.parameters()).grad.item()
                opt.step()
                opt.zero_grad()
            if accelerator.sync_gradients:
                step = visit.commit(batch, accelerator)
                if step == 1:
                    visit.save_state(accelerator, checkpoint)
                    batches.clear()
        if disk and not restart and rank == 0:
            # Leave two hits and one miss for the other launch. Ownership of
            # the first remaining image moves from rank 1 to rank 0 on resume.
            idx = next(visit.schedule.warm_indices(1))
            Path(visit.dataset._info(idx, visit.plan[idx]).latents_npz).unlink()
        result = dict(batches=batches, grad=grad, weight=next(model.parameters()).item(),
                      stats=stats, unchanged=unchanged)
        (root / f"{launch}-{rank}-{mode}.json").write_text(json.dumps(result))
        visit.plan.close()
        accelerator.free_memory()


def _rank(rank, folder, launch, backend=None, source=None):
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from mikazuki.visit_plan_runtime import VisitRuntime
    from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT="29509", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      USE_LIBUV="0", ACCELERATE_USE_CPU="true")
    torch.set_num_threads(1)
    root = Path(folder)
    from tests.anima_ddp_probe import ipv4_gloo
    with ipv4_gloo():
        dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=80),
                                init_method=(root/("rendezvous-"+launch)).as_uri())
    try:
        if backend:
            _flip_resume(root, rank, launch, backend, source)
            return
        for accum in (1, 2, 3):
            args = SimpleNamespace(**(config(root/"plan.json") | {"gradient_accumulation_steps":accum}))
            if launch == "restart":
                args.resume = str(root/f"state-{accum}")
            visit = VisitRuntime(args, "anima-finetune", dataset_module=_Module)
            plugin = GradientAccumulationPlugin(num_steps=accum)
            ddp = DistributedDataParallelKwargs(static_graph=accum == 3)
            accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=plugin, kwargs_handlers=[ddp])
            if launch == "continuous" and accum == 1:
                # Exactly one rank warms each image. All ranks must see all
                # resulting latent files before handing the loader to workers.
                import numpy as np
                visit.dataset.cache_dir = root / "shared"
                vae = torch.nn.Linear(1, 1, bias=False)
                vae.weight.data.fill_(1)

                def write_cache(items):
                    for info in items:
                        w, h = info.bucket_reso
                        suffix = f"_{h//8}x{w//8}"
                        ratio = info.image_size[0] / info.image_size[1]
                        rw, rh = (h * ratio, h) if w / h > ratio else (w, w / ratio)
                        l, t = (w-rw)//2, (h-rh)//2
                        np.savez(info.latents_npz, **{
                            "latents"+suffix: np.full((16, h//8, w//8), rank, dtype=np.float32),
                            "original_size"+suffix: info.image_size,
                            "crop_ltrb"+suffix: [l, t, l+rw, t+rh],
                        })

                def interrupted(items):
                    if rank:
                        raise OSError("simulated VAE failure")
                    write_cache(items)

                try:
                    visit.dataset._cache(True, 1, interrupted, vae)
                except ValueError as exc:
                    if "simulated VAE failure" not in str(exc):
                        raise
                else:
                    raise AssertionError("peer did not observe the failure")
                visit.dataset._cache(True, 1, write_cache, vae)
                if visit.dataset.cache_stats != dict(assets=3, hits=2, encoded=1, invalid=0):
                    raise AssertionError(visit.dataset.cache_stats)
                files = list(visit.dataset.disk.rglob("*.npz"))
                owners = set()
                for file in files:
                    with np.load(file, allow_pickle=False) as data:
                        owners.add(int(data[next(k for k in data if k.startswith("latents_"))].flat[0]))
                if len(files) != 3 or owners != {0, 1}:
                    raise AssertionError("cache was not correctly shared across ranks")
                visit.dataset._cache(True, 1, write_cache, vae)
                if visit.dataset.cache_stats["hits"] != 3:
                    raise AssertionError("DDP repeated warm-up did not reuse all assets")
            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(1.0)
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
            model, opt, scheduler = accelerator.prepare(model, opt, scheduler)
            scheduler.split_batches = True
            torch.manual_seed(1234 + rank)
            if launch == "restart":
                accelerator.load_state(args.resume)
            # Matching row counts are insufficient if a different image or
            # bucket assignment on one host changes the shuffled order.
            saved = visit.schedule.fingerprint
            if rank:
                visit.schedule.fingerprint = "different"
            try:
                visit.verify_ranks(accelerator)
            except ValueError as exc:
                if "ranks disagree" not in str(exc):
                    raise
            else:
                raise AssertionError("rank divergence was ignored")
            visit.schedule.fingerprint = saved
            if launch == "continuous" and accum == 1:
                from unittest.mock import patch

                def fail_one_writer(name):
                    if rank:
                        raise OSError("synthetic rank-local disk error")
                    save(name)

                save = accelerator.save_state
                failed = root / "failed-save"
                with patch.object(accelerator, "save_state", fail_one_writer):
                    try:
                        visit.save_state(accelerator, failed)
                    except ValueError as exc:
                        if "synthetic rank-local disk error" not in str(exc):
                            raise
                    else:
                        raise AssertionError("rank-local save failure was ignored")
                if failed.exists():
                    raise AssertionError("a partial snapshot was published")
                # Accelerate 1.6 writes the same scaler.pt from every rank.
                # Only one process may write this shared file, even with AMP.
                scaler = torch.amp.GradScaler("cpu")
                torch_save = torch.save

                def check_scaler_writer(obj, filename, *args, **kwargs):
                    if rank and isinstance(filename, (str, Path)) and Path(filename).name == "scaler.pt":
                        raise AssertionError("duplicate scaler writer")
                    return torch_save(obj, filename, *args, **kwargs)

                with patch.object(accelerator, "scaler", scaler), patch.object(torch, "save", check_scaler_writer):
                    visit.save_state(accelerator, root / "scaled")
                    if accelerator.scaler is not scaler:
                        raise AssertionError("active scaler changed after saving")
                    saved_scaler = torch.load(root / "scaled/scaler.pt", weights_only=True)
                    if saved_scaler != scaler.state_dict():
                        raise AssertionError("scaler checkpoint changed")
            output = []
            seen = []
            for batch in visit.dataloader(accelerator):
                values = [float(i[0]*10+i[1]) if i else 500.0 for i in batch["visit_ids"]]
                seen.extend(i for i in batch["visit_ids"] if i is not None)
                with visit.accumulate(accelerator,batch,model):
                    per_example = model(torch.tensor(values).reshape(-1,1)).reshape(-1)
                    accelerator.backward(visit.loss(per_example,batch))
                    if accelerator.sync_gradients:
                        grad = next(model.parameters()).grad.item()
                    opt.step()
                    scheduler.step()
                    opt.zero_grad()
                if accelerator.sync_gradients:
                    step = visit.commit(batch,accelerator)
                    start,end,n = visit.schedule.window(batch["visit_batch"])
                    ids = [visit.plan[i].id for i in visit.schedule.order[
                        visit.schedule.starts[start]:visit.schedule.starts[end]]]
                    target = sum(c*10+p for c,p in ids) / n
                    if abs(grad-target) > 1e-5:
                        raise AssertionError((rank,step,grad,target))
                    if scheduler.state_dict()["last_epoch"] != step:
                        raise AssertionError("scheduler diverged from optimizer progress")
                    output.append([step, grad, visit.next_batch, seen, next(model.parameters()).item(),
                                   scheduler.get_last_lr(), torch.rand(1).item()])
                    seen=[]
                    if launch == "continuous" and step == 1:
                        visit.save_state(accelerator,root/f"state-{accum}")
            if not visit.finished:
                raise AssertionError("uncommitted last batch")
            (root/f"{launch}-{rank}-{accum}.json").write_text(json.dumps(output))
            accelerator.free_memory()
        dist.barrier()
    finally:
        dist.destroy_process_group()


class GlooCoverage(unittest.TestCase):
    def setUp(self):
        import torch
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            self.skipTest("PyTorch build does not include Gloo")

    def test_uneven_batches_real_two_rank_gradient_and_restart(self):
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_plan(root)
            for mode in ("continuous","restart"):
                torch.multiprocessing.spawn(_rank, args=(tmp,mode), nprocs=2, join=True)
            for accum in (1, 2, 3):
                counts = Counter()
                for rank in range(2):
                    full = json.loads((root/f"continuous-{rank}-{accum}.json").read_text())
                    restart = json.loads((root/f"restart-{rank}-{accum}.json").read_text())
                    self.assertEqual(full[1:],restart)
                    counts.update(tuple(key) for step in full for key in step[3])
                self.assertEqual(counts,Counter((c,p) for c,n in enumerate((13,9),1) for p in range(n)))

    def test_sdxl_cached_resume_on_uneven_tail(self):
        self._check_flip_resume("sdxl-finetune")

    def test_anima_resume_on_uneven_tail(self):
        self._check_flip_resume("anima-finetune")

    def _check_flip_resume(self, backend):
        import torch
        if not all(importlib.util.find_spec(name) for name in ("transformers", "diffusers", "voluptuous", "toml")):
            self.skipTest("Install the trainer dependencies for this CPU integration test.")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if backend == "anima-finetune":
                from mikazuki.anima_runtime import materialize_anima_runtime_tree
                source = materialize_anima_runtime_tree(("visit_plan",), cache_root=root / "stage")
            else:
                source = Path(__file__).resolve().parents[1] / "scripts/stable"
            for i in range(4):
                image = Image.new("RGB", (64, 64), (30 * i, 0, 0))
                image.paste((200 + i, 0, 0), (0, 0, 32, 64))
                image.save(root / f"{i}.png")
            rows = [dict(cycle=c, pos=p, root="a", image=f"{i}.png", caption=f"tag, {c}-{p}")
                    for c, images in enumerate(((0, 1, 2, 0), (1, 1, 2, 3, 1)), 1)
                    for p, i in enumerate(images)]
            write(root, rows, dict(format="dts.visit_plan", version=1, roots={"a": "."},
                                   source_variant="1024", cycle_counts=[4, 5], visits="visits.jsonl"))
            for launch in ("continuous", "restart"):
                torch.multiprocessing.spawn(_rank, args=(tmp, launch, backend, source), nprocs=2, join=True)
            updates = {}
            for rank in range(2):
                reference = None
                for mode in ("memory", "disk", "online"):
                    with self.subTest(rank=rank, cache=mode):
                        full, restart = [json.loads((root / f"{run}-{rank}-{mode}.json").read_text())
                                         for run in ("continuous", "restart")]
                        if mode != "online":
                            self.assertEqual(full.pop("stats")["encoded"], 4)
                            hits = 2 if mode == "disk" else 0
                            self.assertEqual(restart.pop("stats"), dict(assets=3, hits=hits, encoded=3 - hits, invalid=0))
                        self.assertEqual(len(full["batches"]), 2)
                        self.assertEqual(any(None in b[0] for b in full["batches"]), bool(rank))
                        update = (full["grad"], full["weight"])
                        self.assertEqual(update, (restart["grad"], restart["weight"]))
                        self.assertEqual(full, restart)
                        self.assertTrue(restart["unchanged"])
                        self.assertEqual(updates.setdefault(mode, update), update)
                        if reference is None:
                            reference = full
                        elif mode == "disk":
                            self.assertEqual(reference, full)
                        else:
                            self.assertEqual([b[:3] for b in reference["batches"]], [b[:3] for b in full["batches"]])
                            if backend == "anima-finetune":
                                # The online Anima encoder uses the same deterministic mode.
                                self.assertEqual((reference["grad"], reference["weight"]), update)


if __name__=="__main__":
    unittest.main()
