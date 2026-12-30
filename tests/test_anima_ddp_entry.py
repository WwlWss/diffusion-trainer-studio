"""Exercise the complete generated Anima trainer in fresh pairs of processes.

The synthetic model uses the pinned Anima block, checkpointing and LLM
adapter. Only weight loaders are replaced. No trainer, gradient, optimizer,
checkpoint, scheduler or communication implementation is substituted.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.anima_ddp_entry_checks import LossTracker, check_metrics, check_windows, observe_diffusion
from tests.anima_ddp_probe import REPO, config_for, init_gloo, make_plans, run_pair, write_policy


MODULE = "tests.test_anima_ddp_entry"
PHASES = ("full", "restart", "finished")


def _model(api):
    import torch

    dit = api.Anima(
        max_img_h=16, max_img_w=16, max_frames=1, in_channels=16, out_channels=16,
        patch_spatial=2, patch_temporal=1, model_channels=32, num_heads=2, num_blocks=1,
        mlp_ratio=2.0, crossattn_emb_channels=32, pos_emb_cls="rope3d",
        use_adaln_lora=True, adaln_lora_dim=8,
    )
    # The stock constructor hardcodes the full-size adapter. Attach the same
    # class at reduced width to exercise its real in-forward gradients.
    dit.llm_adapter = api.LLMAdapter(32, 32, 32, num_layers=1, num_heads=2, self_attn=True)
    dit.use_llm_adapter = True
    with torch.no_grad():
        for param in dit.parameters():
            if not param.any():
                param.normal_(0, 0.015)  # open initially zero AdaLN gates
    return dit


def _digest(tensors):
    import torch

    result = sha256()
    for value in tensors:
        result.update(value.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
    return result.hexdigest()


def _reject_bad_launches(script, argv):
    """Use the staged TOML reader and train function, with no model access."""
    trainer = runpy.run_path(script)
    parser = trainer["setup_parser"]()
    check = unittest.TestCase()
    with patch.object(sys, "argv", [script, *argv]):
        args = trainer["args_util"].read_config_from_file(parser.parse_args(), parser)
    cases = (
        ({"gpu_ids": [3, 1]}, "gpu_ids"),
        ({"mixed_precision": "fp16"}, "mixed_precision"),
        ({"train_qwen3_text_encoder": True}, "train_qwen3_text_encoder"),
        ({"parameter_policy_config": None}, "parameter_policy_config"),
    )
    with (
        patch.dict(os.environ, DTS_ANIMA_DDP_WORLD_SIZE="2"),
        patch.object(trainer["args_util"], "verify_training_args", side_effect=AssertionError("late preflight")),
    ):
        for override, message in cases:
            with patch.dict(vars(args), override), check.assertRaisesRegex(ValueError, message):
                trainer["train"](args)


def _rank(root, phase, cuda, peer_state=None):
    import torch
    import torch.distributed as dist
    from mikazuki import anima_ddp
    from mikazuki.anima_runtime import materialize_anima_runtime_tree
    from mikazuki.visit_plan_runtime import VisitRuntime
    from tools.anima_visit_plan import runtime_features

    rank = int(os.environ["RANK"])
    if cuda:
        assert sys.platform == "linux" and torch.cuda.device_count() == 2
        torch.multiprocessing.set_start_method("spawn", force=True)
        torch.use_deterministic_algorithms(True)
    else:
        init_gloo()
    argv = ["--config_file", str(root / "train.toml"), "--output_dir", str(root / phase)]
    if phase in ("restart", "finished", "split", "split_finished"):
        name = "probe-step00000001-state" if phase in ("restart", "split") else "probe-state"
        state = Path(peer_state) if rank and peer_state else root / "full" / name
        argv.extend(["--resume", str(state)])
    if phase == "restart":
        argv.extend(["--max_data_loader_n_workers", "2"])
    features = runtime_features(argv)
    assert features == ("parameter_policy_runtime", "visit_plan")
    tree = materialize_anima_runtime_tree(features, cache_root=root / "runtime")
    sys.path.insert(0, str(tree))
    from library import anima_models, anima_train_utils, anima_utils

    class Frozen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        @property
        def device(self):
            return self.weight.device

        @property
        def dtype(self):
            return self.weight.dtype

    class Qwen(Frozen):
        def forward(self, input_ids, attention_mask):
            assert not self.weight.requires_grad and not torch.is_grad_enabled()
            values = input_ids.float().unsqueeze(-1) / torch.arange(101, 133, device=self.device)
            return SimpleNamespace(last_hidden_state=values.sin().to(self.dtype))

    class VAE(Frozen):
        def encode_pixels_to_latents(self, images):
            assert not self.weight.requires_grad
            return images[:, :1, ::8, ::8].repeat(1, 16, 1, 1) * self.weight

    result = dict(rank=rank, mode=phase, batches=[], steps=[], cache={}, recorded=[], displayed=[], tracker=[])
    load = VisitRuntime.dataloader
    restore, update = anima_ddp.after_resume, anima_ddp.step
    begin = None

    def load_model(*args, **kwargs):
        model = _model(anima_models)
        if phase == "other":
            # Produce a second valid history. Do not edit checkpoint files.
            with torch.no_grad():
                model.blocks[0].mlp.layer1.weight.add_(0.125)
        return model

    def observe_loader(visit, accelerator):
        loader = load(visit, accelerator)
        result["workers"] = loader.num_workers

        def observe():
            nonlocal begin
            begin = time.monotonic()
            for batch in loader:
                result["batches"].append(dict(
                    n=batch["visit_batch"], ids=batch["visit_ids"], valid=batch["visit_valid"],
                    flipped=batch["flippeds"], tokens=_digest(batch["input_ids_list"]),
                    pixels=_digest([batch["latents"], batch["alpha_masks"]]),
                ))
                yield batch
        return observe()

    def observe_restore(args, visit, acc, session, opt, sched, *, model):
        restore(args, visit, acc, session, opt, sched, model=model)
        if acc.is_main_process:
            acc.trackers.append(LossTracker(result))
        assert isinstance(model, torch.nn.parallel.DistributedDataParallel)
        assert model.module.blocks[0].gradient_checkpointing and model.static_graph
        assert acc.num_processes == 2 and acc.process_index == acc.local_process_index == rank
        assert acc.mixed_precision == ("bf16" if cuda else "no")
        assert dist.get_backend() == ("nccl" if cuda else "gloo")
        if cuda:
            assert acc.device.index == rank == torch.cuda.current_device()
            result["gpu"] = torch.cuda.get_device_name(rank)
        assert all(p.dtype == torch.float32 for p in model.parameters())
        result.update(backend=dist.get_backend(), device=str(acc.device), precision=acc.mixed_precision,
                      begin=visit.next_batch, resumed_step=visit.global_step,
                      cache=getattr(visit.dataset, "cache_stats", {}), steps_expected=visit.schedule.steps)

        def precision_check(module, inputs):
            if cuda:
                assert torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
            result["forward_checked"] = True
        model.module.blocks[0].self_attn.register_forward_pre_hook(precision_check)

    def observe_step(args, visit, acc, session, opt, sched, loss):
        params = session.trainable_parameters
        assert acc.sync_gradients and all(p.grad is not None for p in params)
        gradients = _digest(p.grad for p in params)
        entries = session.optimizer.entries
        groups = {e.optimizer_type: e.optimizer.param_groups for e in entries}
        assert set(groups) == {"Muon", "AdamW"}
        rates = {name: [g["lr"] for g in gs] for name, gs in groups.items()}
        update(args, visit, acc, session, opt, sched, loss)
        assert all(p.grad is None for p in params)
        clocks = {e.optimizer_type: e.scheduler.last_epoch for e in sched.scheduler.entries}
        assert set(clocks.values()) == {visit.global_step + 1}
        weights = {k: _digest(p for g in gs for p in g["params"]) for k, gs in groups.items()}
        state = {e.optimizer_type: _digest(
            v for g in e.optimizer.param_groups for p in g["params"]
            for _, v in sorted(e.optimizer.state[p].items()) if torch.is_tensor(v)
        ) for e in entries}
        result["steps"].append(dict(step=visit.global_step + 1, clocks=clocks, lr=rates,
                                    gradients=gradients, state=state, weights=weights))

    tokenizer = anima_utils.load_qwen3_tokenizer("")
    script = str(tree / "anima_train.py")
    if phase == "full" and not cuda:
        _reject_bad_launches(script, argv)
    with (
        patch.object(anima_utils, "load_anima_model", side_effect=load_model) as dit,
        patch.object(anima_utils, "load_qwen3_text_encoder", return_value=(Qwen(), tokenizer)) as qwen,
        patch.object(anima_train_utils, "load_qwen_image_vae", return_value=VAE()) as vae,
        observe_diffusion(result, _digest),
        patch.object(VisitRuntime, "dataloader", observe_loader),
        patch.object(anima_ddp, "after_resume", observe_restore),
        patch.object(anima_ddp, "step", observe_step),
        patch.object(sys, "argv", [script, *argv]),
    ):
        try:
            runpy.run_path(script, run_name="__main__")
        except ValueError as exc:
            if phase.startswith("split") and "ranks disagree at resume inventory" in str(exc):
                assert not (dit.called or qwen.called or vae.called or result["batches"] or result["steps"])
                print(f"rank={rank} refused before model load; updates=0", flush=True)
            raise
    if cuda:
        torch.cuda.synchronize(rank)
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(rank)
    result["elapsed"] = time.monotonic() - begin if begin else 0
    (root / f"{phase}-{rank}.json").write_text(json.dumps(result), encoding="utf8")


def _audit(root, phase, results):
    pair = results[phase]
    check_metrics(pair)
    assert pair[0]["steps"] == pair[1]["steps"], "ranks disagree on gradients, LR, weights or child state"
    if phase == "full":
        assert len(list((root / "cache").rglob("*.npz"))) == 4
        ids = [uid for r in pair for batch in r["batches"] for uid in batch["ids"] if uid]
        assert sorted(ids) == [[cycle, pos] for cycle in (1, 2) for pos in range(5)]
        assert sum(not b["valid"] for r in pair for b in r["batches"]) == 6
        assert len(pair[0]["steps"]) == 4
        for name in ("Muon", "AdamW"):
            assert pair[0]["steps"][0]["weights"][name] != pair[0]["steps"][-1]["weights"][name]
    for r, ref in zip(pair, results["full"], strict=True):
        assert r["workers"] == (2 if phase == "restart" else 0)
        assert r["begin"] == {"full": 0, "repeat": 0, "restart": 2, "finished": 8}[phase]
        assert r["resumed_step"] == r["begin"] // 2
        assert r["batches"] == ref["batches"][r["begin"]:]
        assert r["steps"] == ref["steps"][r["resumed_step"]:]
        if phase == "finished":
            assert not r["cache"] and not r["batches"] and not r["steps"]
            continue
        assert r["forward_checked"]
        assert r["cache"]["assets"] == 4
        assert r["cache"]["encoded"] == (4 if phase == "full" else 0)
        assert r["cache"]["hits"] == (0 if phase == "full" else 4)
    if phase == "finished":
        return
    for name in ("probe-step00000004-state", "probe-000001-state", "probe-state"):
        state = root / phase / name
        for item in ("model.safetensors", "optimizer.bin", "scheduler.bin", "dts_parameter_policy_manifest.json",
                     "dts_visit_progress.json", "random_states_0.pkl", "random_states_1.pkl"):
            assert (state / item).is_file(), (state, item)
        progress = json.loads((state / "dts_visit_progress.json").read_bytes())
        assert progress["global_step"] == progress["consumed_windows"] == 4
        assert progress["committed_visits"] == 10 and progress["next_batch"] == 8


def exercise(root: Path, logs: Path, *, cuda=False):
    import toml

    make_plans(root)
    policy = root / "B.json"
    write_policy(policy)
    cfg = config_for(root, "A2")
    cfg.update(parameter_policy_config=str(policy), ddp_static_graph=True,
               mixed_precision="bf16" if cuda else "no", output_name="probe", save_state=True,
               qwen3_max_token_length=32, t5_max_token_length=32, save_every_n_steps=1, save_every_n_epochs=1)
    (root / "train.toml").write_text(toml.dumps(cfg), encoding="utf8")
    env = dict(TOKENIZERS_PARALLELISM="false")
    if cuda:
        env.update(CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"], ACCELERATE_USE_CPU="false",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", DTS_ANIMA_DDP_WORLD_SIZE="2")
    results = {}
    for phase in (*PHASES, "repeat"):
        folder = logs / phase
        argv = ["--rank", str(root), phase, "cuda" if cuda else "cpu"]
        if phase == "restart":
            # Different mount paths are fine when every verified file matches.
            mirror = shutil.copytree(root / "full" / "probe-step00000001-state", root / "mirror")
            argv.append(str(mirror))
        codes = run_pair(folder, MODULE, argv, env=env, timeout=300)
        if any(codes):
            for rank in range(2):
                print((folder / f"rank{rank}.log").read_text(encoding="utf8", errors="replace")[-4500:])
            raise RuntimeError(f"Anima DDP {phase} failed, exits={codes}")
        results[phase] = pair = [json.loads((root / f"{phase}-{r}.json").read_bytes()) for r in (0, 1)]
        _audit(root, phase, results)
        if phase != "finished":
            # Include checkpoint I/O and diagnostic hashes, not model loading.
            visits = sum(b["valid"] for r in pair for b in r["batches"])
            rate = visits / max(r["elapsed"] for r in pair)
            for r in pair:
                r["global_visits_per_second"] = rate
        print("Anima DDP", phase, codes, "updates", len(pair[0]["steps"]), "cache", pair[0]["cache"], flush=True)
        (logs / "entry.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    if not cuda:
        _reject_split_checkpoints(root, logs, env, results["full"])


def _reject_split_checkpoints(root, logs, env, baseline):
    """Fork a valid run with a different initial DiT at identical training settings."""
    codes = run_pair(logs / "other", MODULE, ["--rank", str(root), "other", "cpu"], env=env, timeout=300)
    assert codes == (0, 0), codes
    other = [json.loads((root / f"other-{rank}.json").read_bytes()) for rank in (0, 1)]
    assert other[0]["steps"] == other[1]["steps"]
    assert other[0]["steps"][0]["weights"] != baseline[0]["steps"][0]["weights"]
    check_metrics(other)
    evidence = {}
    for phase, name in (("split", "probe-step00000001-state"), ("split_finished", "probe-state")):
        checkpoints = [root / source / name for source in ("full", "other")]
        saved = [json.loads((p / "dts_visit_progress.json").read_bytes()) for p in checkpoints]
        inventories = [state.pop("state_files") for state in saved]
        for state in saved:
            del state["progress_sha256"]
        assert saved[0] == saved[1]
        models = [files["model.safetensors"][1] for files in inventories]
        assert models[0] != models[1]
        argv = ["--rank", str(root), phase, "cpu", str(checkpoints[1])]
        codes = run_pair(logs / phase, MODULE, argv, env=env, timeout=300)
        for rank, code in enumerate(codes):
            log = (logs / phase / f"rank{rank}.log").read_text(encoding="utf8", errors="replace")
            assert code == 1, log[-1800:]
            assert f"rank={rank} refused before model load; updates=0" in log, log[-1800:]
            assert "ValueError: Anima Component DDP: ranks disagree at resume inventory" in log, log[-1800:]
        assert not list((root / phase).rglob("*-state*"))
        evidence[phase] = dict(step=saved[0]["global_step"], next_batch=saved[0]["next_batch"],
                               model_sha256=models, exits=codes, updates=0, published=False,
                               stage="resume inventory")
        print(phase, evidence[phase], flush=True)
    (logs / "split.json").write_text(json.dumps(evidence, indent=2), encoding="utf8")


class GeneratedEntryTests(unittest.TestCase):
    def test_seed_zero_real_streams_and_short_windows(self):
        """64 actual diffusion calls per rank, including multi-sample losses and G=3 tails."""
        import toml
        from tests.test_visit_plan_mixed_ddp import MIXED_RECORDS, _write

        scratch = REPO / "config" / "autosave"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            make_plans(root)
            mixed = root / "mixed"
            manifest = json.loads((mixed / "plan.json").read_bytes())
            manifest["cycle_counts"] = [128, 128]
            records = [dict(MIXED_RECORDS[i % 4], cycle=c, pos=i) for c in (1, 2) for i in range(128)]
            _write(mixed, records, manifest)
            write_policy(root / "B.json")
            cfg = config_for(root, "B2")
            cfg.update(seed=0, train_batch_size=2, loss_type="huber", huber_schedule="constant",
                       output_name="stream", qwen3_max_token_length=32, t5_max_token_length=32)
            (root / "train.toml").write_text(toml.dumps(cfg), encoding="utf8")
            logs = Path(os.environ.get("DTS_DDP_LOG_DIR", folder)) / "streams"
            codes = run_pair(logs, MODULE, ["--rank", str(root), "streams", "cpu"], timeout=300)
            self.assertEqual(codes, (0, 0))
            pair = [json.loads((root / f"streams-{rank}.json").read_bytes()) for rank in (0, 1)]
            self.assertEqual(pair[0]["steps"], pair[1]["steps"])
            self.assertEqual(len(pair[0]["steps"]), 22)
            calls = list(zip(*(r["batches"] for r in pair), strict=True))
            self.assertEqual(len(calls), 64)
            self.assertTrue(all(a["valid"] == b["valid"] == 2 and a["noise"] != b["noise"] for a, b in calls))
            self.assertTrue(all(a["cpu_rng"] != b["cpu_rng"] for a, b in calls))
            for start in range(0, 64, 8):
                self.assertTrue(any(a["timesteps"] != b["timesteps"] for a, b in calls[start:start + 8]))
            check_windows(pair, ([(3, 12)] * 10 + [(2, 8)]) * 2)
            (logs / "streams.json").write_text(json.dumps(pair, indent=2), encoding="utf8")

    def test_staging_retains_both_features_and_rebuilds_stale_entry(self):
        from mikazuki.anima_runtime import _cache_key, _is_valid_materialized_tree, materialize_anima_runtime_tree

        features = ("parameter_policy_runtime", "visit_plan")
        with tempfile.TemporaryDirectory() as folder:
            tree = materialize_anima_runtime_tree(features, cache_root=folder)
            script = tree / "anima_train.py"
            text = script.read_text(encoding="utf8")
            self.assertLess(text.index("anima_ddp.preflight("), text.index("visit = build_visit_runtime("))
            self.assertLess(text.index("anima_ddp.bind("), text.index("load_qwen3_text_encoder("))
            self.assertLess(text.index("anima_ddp.before_prepare("), text.index("accelerator.prepare(dit,"))
            self.assertLess(text.index("anima_ddp.after_resume("), text.index("for step, batch in"))
            for name in ("save_and_remove_state_stepwise", "save_and_remove_state_on_epoch_end",
                         "save_state_on_train_end"):
                self.assertLess(text.index("checkpoint_io." + name + "("), text.rindex("accelerator.end_training()"))
            self.assertIn("DTS_ANIMA_DDP_WORLD_SIZE", text)
            self.assertIn("DTS_ANIMA_DDP_WORLD_SIZE", (tree / "train_network.py").read_text(encoding="utf8"))
            plain = materialize_anima_runtime_tree(("visit_plan",), cache_root=folder)
            self.assertIn("DTS_ANIMA_DDP_WORLD_SIZE", (plain / "anima_train.py").read_text(encoding="utf8"))
            script.write_text(text.replace("anima_ddp.step(", "old_step("), encoding="utf8")
            self.assertFalse(_is_valid_materialized_tree(tree, features))
            self.assertEqual(materialize_anima_runtime_tree(features, cache_root=folder), tree)
            self.assertEqual(script.read_text(encoding="utf8"), text)
            key = _cache_key(features)
            original = Path.read_bytes
            for filename in ("anima_ddp.py", "anima_ddp_admission.py", "anima_ddp_state.py", "parameter_policy_trainer.py"):
                def revised(path):
                    return original(path) + (b"# modified" if path.name == filename else b"")
                with patch.object(Path, "read_bytes", revised):
                    self.assertNotEqual(_cache_key(features), key)

    def test_mixed_ddp_entry_and_restart(self):
        scratch = REPO / "config" / "autosave"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            exercise(root, Path(os.environ.get("DTS_DDP_LOG_DIR", folder)) / "entry")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rank"]:
        _rank(Path(sys.argv[2]), sys.argv[3], sys.argv[4] == "cuda", *sys.argv[5:])
    else:
        unittest.main()
