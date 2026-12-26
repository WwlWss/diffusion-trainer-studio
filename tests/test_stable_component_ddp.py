"""Stock adapter integration on two local Gloo processes, without model weights."""
from __future__ import annotations

import ast
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


STABLE = Path(__file__).resolve().parents[1] / "scripts" / "stable"
RUNTIME = all(importlib.util.find_spec(dep) for dep in (
    "accelerate", "diffusers", "transformers", "torch", "pytorch_optimizer", "safetensors", "imagesize", "cv2",
))


def _function(module, name, **namespace):
    path = STABLE / "library" / (module + ".py")
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class _RotatingBuckets:
    """Model the stock per-epoch permutation with one deterministic rotation."""
    epoch = step = 0

    def __len__(self):
        return 8

    def set_current_epoch(self, value):
        self.epoch = value

    def set_current_step(self, value):
        self.step = value

    def __getitem__(self, index):
        return (index + self.epoch) % len(self), self.step


class StableComponentDDPTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_ddp_schedule_counts_updates_and_preserves_input_config(self):
        from scripts.stable.library.dts_component_ddp import ddp_scheduler_args

        args = SimpleNamespace(max_train_steps=31, lr_warmup_steps=3, lr_decay_steps=0.25)
        for world in (2, 4):
            copy = ddp_scheduler_args(args, world)
            self.assertEqual((copy.lr_warmup_steps, copy.lr_decay_steps), (3 * world, 7 * world))
        self.assertEqual((args.lr_warmup_steps, args.lr_decay_steps), (3, 0.25))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_common_bucket_order_and_independent_augmentation_rng(self):
        import random
        from scripts.stable.library.dts_component_ddp import ShardedBucketDataset

        self.addCleanup(random.setstate, random.getstate())
        def sequence(rank):
            data = ShardedBucketDataset(_RotatingBuckets(), SimpleNamespace(value=1),
                                        SimpleNamespace(value=0), seed=123, rank=rank)
            return [(data[i], random.random()) for i in range(4)]

        first, second = sequence(0), sequence(1)
        self.assertEqual(first, sequence(0))
        self.assertNotEqual(first, second)
        self.assertEqual([s[0] for s in first], [s[0] for s in second])

    def test_windows_uses_gloo_for_component_multi_process_only(self):
        args = SimpleNamespace(
            logging_dir=None, log_with=None, torch_compile=False, ddp_timeout=7,
            ddp_gradient_as_bucket_view=False, ddp_static_graph=False,
            gradient_accumulation_steps=2, mixed_precision="bf16",
        )
        for platform, world, policy, gloo in [
            ("nt", "2", "policy.json", True), ("nt", "1", "policy.json", False),
            ("nt", "2", "", False), ("posix", "2", "policy.json", False),
        ]:
            with self.subTest(platform=platform, world=world, policy=policy):
                args.parameter_policy_config = policy
                prepare = _function(
                    "train_util", "prepare_accelerator", Accelerator=lambda **kw: SimpleNamespace(device="cpu", **kw),
                    InitProcessGroupKwargs=dict,
                    os=SimpleNamespace(name=platform, environ={"WORLD_SIZE": world}),
                    datetime=SimpleNamespace(timedelta=timedelta), deepspeed_utils=Mock(),
                )
                settings = prepare(args).kwargs_handlers[0]
                expected = {"timeout": timedelta(minutes=7)}
                if gloo:
                    expected.update(backend="gloo", init_method="env://?use_libuv=False")
                self.assertEqual(settings, expected)

    def test_component_ranks_only_read_the_local_tokenizer_cache(self):
        with tempfile.TemporaryDirectory() as cache:
            tokenizer = Mock()
            args = SimpleNamespace(parameter_policy_config="policy.json", tokenizer_cache_dir=cache)
            load = _function(
                "sdxl_train_util", "load_tokenizers", CLIPTokenizer=tokenizer, logger=Mock(),
                TOKENIZER1_PATH="clip/l", TOKENIZER2_PATH="clip/g", os=os,
            )
            (Path(cache) / "clip_l").mkdir()
            with patch.dict(os.environ, WORLD_SIZE="2"):
                load(args)
            self.assertEqual([c.args[0] for c in tokenizer.from_pretrained.call_args_list],
                             [str(Path(cache) / "clip_l"), "clip/g"])
            tokenizer.from_pretrained.return_value.save_pretrained.assert_not_called()
            with patch.dict(os.environ, WORLD_SIZE="1"):
                load(args)
            tokenizer.from_pretrained.return_value.save_pretrained.assert_called_once_with(str(Path(cache) / "clip_g"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_epoch_is_applied_before_first_fetch_on_each_persistent_worker(self):
        import torch
        from scripts.stable.library.dts_component_ddp import ShardedBucketDataset, unpack_bucket

        for workers in (0, 2):
            with self.subTest(workers=workers):
                epoch, step = (torch.multiprocessing.Value("i", 0) for _ in range(2))
                loader = torch.utils.data.DataLoader(
                    ShardedBucketDataset(_RotatingBuckets(), epoch, step, seed=42, rank=0),
                    num_workers=workers, persistent_workers=bool(workers), collate_fn=unpack_bucket,
                )
                for n in (1, 2):
                    epoch.value, step.value = n, n * 7
                    self.assertEqual(list(loader), [((i + n) % 8, n * 7) for i in range(8)])

    @unittest.skipUnless(RUNTIME, "requires the DTS training environment")
    def test_stock_lora_two_ranks_match_serial_and_export_unwrapped_weights(self):
        import torch

        if not torch.distributed.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1",
            XFORMERS_FORCE_DISABLE_TRITON="1",
        ):
            torch.multiprocessing.spawn(_worker, args=(directory, False), nprocs=2)

    @unittest.skipUnless(os.environ.get("DTS_TEST_SHARED_CUDA") == "1", "opt-in single-GPU Gloo rehearsal")
    def test_stock_lora_two_ranks_on_one_shared_cuda_device(self):
        import torch

        self.assertEqual(torch.cuda.device_count(), 1, "Expose exactly one GPU for this rehearsal")
        self.assertTrue(torch.cuda.is_bf16_supported(including_emulation=False))
        # Test only. Put both replicas on cuda:0 while retaining distinct
        # process ranks. No production launch or admission code runs here.
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", XFORMERS_FORCE_DISABLE_TRITON="1",
            ACCELERATE_BYPASS_DEVICE_MAP="true",
        ):
            torch.multiprocessing.spawn(_worker, args=(directory, True), nprocs=2)


def _runtime(rank, device):
    import torch
    from networks.lora import LoRANetwork
    from mikazuki.parameter_policy_runtime import compile_parameter_policy_runtime_spec
    from mikazuki.parameter_policy_torch import build_parameter_policy_optimizer, build_parameter_policy_scheduler
    from mikazuki.parameter_routing import build_parameter_routing_plan, scan_parameter_roots

    # Match stock LoRA's target discovery on a tiny stand-in for an SDXL block.
    class Transformer2DModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn1 = torch.nn.Linear(8, 8)
            self.ff = torch.nn.Linear(8, 8)
            self.other = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.other(self.ff(self.attn1(x)))

    torch.manual_seed(101)
    unet = torch.nn.Sequential(Transformer2DModel()).requires_grad_(False)
    torch.manual_seed(205 + rank)  # DDP must broadcast all adapters, including frozen ones.
    network = LoRANetwork([], unet, lora_dim=4, alpha=1.0, is_sdxl=True)
    network.apply_to([], unet, apply_text_encoder=False)
    unet.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    network.to(device)
    policy = {
        "version": 1,
        "optimizer_profiles": {"mu": {"type": "Muon", "args": {}}, "aw": {"type": "AdamW", "args": {}}},
        "components": {
            "unet.attention.adapter": {
                "train": True, "optimizer_profile": "mu", "learning_rate": 0.01,
                "fallback_optimizer_profile": "aw", "fallback_learning_rate": 0.001,
            },
            "unet.feed_forward.adapter": {"train": True, "optimizer_profile": "aw", "learning_rate": 0.001},
            "unet.other.adapter": {"train": False},
        },
    }
    plan = build_parameter_routing_plan(
        policy, train_type="sdxl-lora", effective_config={"network_train_unet_only": True},
        descriptors=scan_parameter_roots({"network": network}),
    )
    if not plan.is_valid:
        raise AssertionError(plan.issues)
    for route in plan.assignments:
        route.parameter.requires_grad_(route.route_kind in {"primary", "fallback"})
    opt = build_parameter_policy_optimizer(compile_parameter_policy_runtime_spec(policy, plan))
    sched = build_parameter_policy_scheduler(opt, lambda _, child: torch.optim.lr_scheduler.LambdaLR(child, lambda _: 1.0))
    return unet, network, opt, sched


def _worker(rank, directory, shared_cuda):
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from safetensors.torch import load_file

    sys.path.insert(0, str(STABLE))
    from library.dts_component_ddp import prepare_adapter_ddp

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2")
    url = (Path(directory) / "sync").as_uri()
    if shared_cuda:
        # Accelerate only forwards explicit rank/world_size on its CPU path.
        url += f"?rank={rank}&world_size=2"
    init = InitProcessGroupKwargs(backend="gloo", init_method=url, timeout=timedelta(seconds=90))
    try:
        acc = Accelerator(cpu=not shared_cuda, gradient_accumulation_steps=2,
                          mixed_precision="bf16" if shared_cuda else "no", kwargs_handlers=[init])
        test = unittest.TestCase()
        test.assertEqual((acc.process_index, acc.num_processes, dist.get_backend()), (rank, 2, "gloo"))
        test.assertEqual(acc.device.type, "cuda" if shared_cuda else "cpu")
        if shared_cuda:
            test.assertEqual(acc.device.index, 0)
        unet, network, opt, sched = _runtime(rank, acc.device)
        ref_unet, ref_network, ref_opt, _ = _runtime(0, acc.device)
        loader = torch.utils.data.DataLoader(
            torch.arange(8), shuffle=True, generator=torch.Generator().manual_seed(79),
        )
        model, opt, loader, sched = prepare_adapter_ddp(acc, unet, network, opt, loader, sched)
        test.assertEqual({id(p) for p in model.parameters()}, {id(p) for p in network.parameters()})
        test.assertEqual({type(o).__name__ for o in ref_opt.child_optimizers}, {"Muon", "AdamW"})
        torch.testing.assert_close(network.state_dict(), ref_network.state_dict())
        before = {name: p.detach().clone() for name, p in network.named_parameters()}
        torch.manual_seed(79 + rank)
        data = torch.randn(8, 8, generator=torch.Generator().manual_seed(123)).to(next(unet.parameters()))
        network.on_epoch_start([], unet)
        seen = []
        for index in loader:
            seen.extend(acc.gather(index).tolist())
            with acc.accumulate(model):
                with acc.autocast():
                    loss = model(data[index]).float().square().mean()
                acc.backward(loss)
                if acc.sync_gradients:
                    # Preserve BF16 rounding per microbatch in the serial oracle.
                    for item in seen[-4:]:
                        with acc.autocast():
                            ref_loss = ref_unet(data[[item]]).float().square().mean()
                        (ref_loss / 4).backward()
                    for p, expected in zip(network.parameters(), ref_network.parameters()):
                        torch.testing.assert_close(p.grad, expected.grad)
                    ref_opt.step()
                    ref_opt.zero_grad(set_to_none=True)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            torch.testing.assert_close(network.state_dict(), ref_network.state_dict(), rtol=1e-5, atol=1e-6)
        test.assertEqual(sorted(seen), list(range(8)))
        for name, p in network.named_parameters():
            test.assertEqual(p.requires_grad, "other" not in name)
            test.assertEqual(not torch.equal(p, before[name]), p.requires_grad)
        if acc.is_main_process:
            path = str(Path(directory) / "result.safetensors")
            network.save_weights(path, torch.float32, None)
            saved = load_file(path)
            torch.testing.assert_close(saved, {k: p.cpu() for k, p in network.state_dict().items()})
            test.assertTrue(all(key.startswith("lora_unet_") for key in saved))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
