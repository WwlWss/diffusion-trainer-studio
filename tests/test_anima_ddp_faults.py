"""Gloo failure containment and recovery. Negative cases must fail both processes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.anima_ddp_probe import BACKEND, init_gloo, make_plans, run_pair, write_policy
from tests.test_visit_plan_mixed_ddp import config


def arguments(root, **options):
    cfg = config(root / "mixed" / "plan.json", root)
    cfg.update(flip_aug=False, train_qwen3_text_encoder=False, parameter_policy_config=str(root / "B.json"),
               mixed_precision="no", lr_scheduler="constant", max_grad_norm=1.0)
    cfg.update(options)
    return SimpleNamespace(**cfg)


def worker(root, phase):
    import torch
    from accelerate import Accelerator
    from mikazuki import anima_ddp
    from mikazuki.parameter_policy_trainer import create_parameter_policy_session, make_legacy_scheduler_factory
    from mikazuki.visit_plan_runtime import VisitRuntime
    from tests._parameter_policy_admission_fixtures import make_test_admission_kwargs
    from tests.anima_ddp_reference import MiniDiT, sample_losses
    from tests.test_visit_plan_mixed_cache import Module, encode_batch

    init_gloo()
    torch.manual_seed(600)
    args = arguments(root)
    visit = VisitRuntime(args, BACKEND, dataset_module=Module)
    rank = visit.rank
    print(f"stage={phase} rank={rank}", flush=True)
    acc = Accelerator(cpu=True, gradient_accumulation_steps=args.gradient_accumulation_steps)
    visit.verify_ranks(acc)
    if phase == "cache":
        with patch.dict(os.environ, {"ACCELERATE_USE_CPU": "false"}), unittest.TestCase().assertRaisesRegex(
            RuntimeError, "GPU launch cannot fall back"
        ):
            anima_ddp.bind(args, visit, acc)
    anima_ddp.bind(args, visit, acc)
    vae = torch.nn.Linear(1, 1)

    def encode(items):
        if phase == "preheat" and rank == 1:
            raise OSError("injected VAE error")
        encode_batch(vae, items, False, False, False)

    if phase in ("cache", "preheat"):
        data = visit.dataset
        stats = []
        for i in range(3):
            if i == 2:
                if rank == 0:
                    next(data.disk.rglob("*.npz")).write_bytes(b"damage")
                torch.distributed.barrier()
            data._cache(True, 1, encode, vae)
            stats.append(data.cache_stats)
        assert [(d["encoded"], d["hits"], d["invalid"]) for d in stats] == [(4, 0, 0), (0, 4, 0), (1, 3, 1)]
        assert len(list(data.disk.rglob("*.npz"))) == 4
        print("shared-cache", stats, flush=True)
        # New task: different LR, same assets, no authority to reuse optimizer state.
        args = arguments(root, parameter_policy_config=str(root / "new-lr.json"), max_train_steps=1)
        prefix = VisitRuntime(args, BACKEND, dataset_module=Module)
        anima_ddp.bind(args, prefix, acc)
        prefix.dataset._cache(True, 1, encode, vae)
        count = len(list(prefix.schedule.warm_indices(0)))
        assert 0 < count < 4 and prefix.dataset.cache_stats["hits"] == count
        qwen = torch.nn.Linear(1, 1).requires_grad_(False)
        token = SimpleNamespace(get_vocab=lambda: {"demo": 0})
        tokens = SimpleNamespace(qwen3_tokenizer=token, t5_tokenizer=token)
        encoders = (prefix, acc, qwen, vae, tokens, torch.float32)
        anima_ddp.bind_encoders(*encoders)
        prefix.previous_component = dict(prefix.component_config)
        with torch.no_grad():
            qwen.weight.add_(1)
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "frozen Qwen3"):
            anima_ddp.bind_encoders(*encoders)
        prefix.plan.close()
        visit.plan.close()
        torch.distributed.destroy_process_group()
        return

    raw = MiniDiT(False)
    session = create_parameter_policy_session(
        args=args, train_type=BACKEND, roots={"dit": raw},
        **make_test_admission_kwargs(args, BACKEND),
    )
    scheduler = session.build_scheduler(make_legacy_scheduler_factory(
        args=args, get_scheduler_fix=lambda _, child, w: torch.optim.lr_scheduler.LambdaLR(child, lambda n: 1.0),
        num_processes=1,
    ))
    if phase == "order" and rank:
        # Same names/shapes and policy; a different gradient bucket order is still unsafe.
        raw._modules["input"] = raw._modules.pop("input")
    anima_ddp.before_prepare(args, visit, acc, session, model=raw)
    model, opt, sched = acc.prepare(raw, session.optimizer, scheduler)
    sched.split_batches = True
    session.finalize_after_prepare(accelerator=acc, optimizer=opt, scheduler=sched)
    call = (args, visit, acc, session, opt, sched)
    anima_ddp.after_prepare(*call, model=model)
    if phase == "save" and rank:
        def fail(*_):
            raise OSError("injected checkpoint error")
        acc.register_save_state_pre_hook(fail)
    if phase == "child" and rank:
        def fail(*_):
            raise RuntimeError("injected child failure")
        session.optimizer.child_optimizers[-1].register_step_pre_hook(fail)
    if phase == "overflow" and rank:
        def poison(*_):
            with torch.no_grad():
                session.trainable_parameters[0].fill_(float("inf"))
        session.optimizer.child_optimizers[-1].register_step_post_hook(poison)
    for k in range(visit.schedule.ends[0]):
        ids = [visit.plan[i].id for i in visit.schedule.local(k, rank)]
        batch = dict(visit_batch=k, visit_valid=len(ids), visit_ids=ids or [None])
        with visit.accumulate(acc, batch, model):
            loss = visit.loss(sample_losses(model, batch["visit_ids"]), batch)
            acc.backward(loss)
            if acc.sync_gradients:
                if phase == "nonfinite" and rank:
                    session.trainable_parameters[0].grad.fill_(float("nan"))
                anima_ddp.step(*call, loss)
    visit.commit(batch, acc)
    visit.save_state(acc, root / ("good" if phase == "good" else "bad"))
    visit.plan.close()
    torch.distributed.destroy_process_group()


class Faults(unittest.TestCase):
    def test_rank_failures_and_inventory(self):
        from mikazuki.visit_plan import fingerprint
        from mikazuki.visit_plan_runtime import STATE_FILE, VisitRuntime, _state_inventory
        from tests.test_visit_plan_mixed_cache import Module

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs = Path(os.environ.get("DTS_DDP_LOG_DIR", tmp)) / "faults"
            make_plans(root)
            policy = write_policy(root / "B.json")
            policy["components"]["dit.mlp"]["learning_rate"] *= 2
            (root / "new-lr.json").write_text(json.dumps(policy), encoding="utf-8")
            good = root / "good"
            for phase, needle in (
                ("good", None), ("save", "rank 1: injected checkpoint error"),
                ("child", "optimizer and scheduler rank 1"), ("nonfinite", "synchronized gradients rank 1"),
                ("overflow", "nonfinite parameter after optimizer step"),
                ("order", "ranks disagree at before DDP prepare"), ("preheat", "rank 1: Visit Plan: latent cache failed"),
                ("cache", None),
            ):
                folder = logs / phase
                codes = run_pair(folder, "tests.test_anima_ddp_faults", [str(root), phase], timeout=150,
                                 env={"DTS_ANIMA_DDP_DIAGNOSTIC_STEPS": "1"})
                print(phase, "rank exits", codes, flush=True)
                for rank, code in enumerate(codes):
                    log = (folder / f"rank{rank}.log").read_text(encoding="utf-8", errors="replace")
                    if needle:
                        self.assertNotEqual(code, 0, log[-2000:])
                        self.assertIn(needle, log, log[-2000:])
                    else:
                        self.assertEqual(code, 0, log[-2000:])
                    if phase == "good":
                        line = next(line for line in log.splitlines() if line.startswith("[Anima DDP sample] "))
                        record = json.loads(line.removeprefix("[Anima DDP sample] "))
                        self.assertEqual((record["rank"], record["step"]), (rank, 1))
                        self.assertTrue(any("muon_update_coefficient" in s for s in record["samples"]))
                        self.assertTrue(any(s["relative_update"] > 0 for s in record["samples"]))
                self.assertFalse((root / "bad").exists() or list(root.glob(".bad-*")))
                if phase == "good":
                    inventory = _state_inventory(good)
                    self.assertEqual(set(inventory), {"model.safetensors", "optimizer.bin", "scheduler.bin",
                        "dts_parameter_policy_manifest.json", "random_states_0.pkl", "random_states_1.pkl"})
                self.assertEqual(_state_inventory(good), inventory)
                if phase == "preheat":
                    # Preserve valid per-key writes. Use a different cold directory for the cache probe.
                    (root / "cache").rename(root / "interrupted")

            with patch.dict(os.environ, {"WORLD_SIZE": "2", "RANK": "0"}):
                def resume(**cfg):
                    return VisitRuntime(arguments(root, resume=str(good), **cfg), BACKEND, dataset_module=Module)

                run = resume()
                self.assertEqual(run.global_step, 1)
                run.plan.close()
                for key, value in (("train_batch_size", 2), ("gradient_accumulation_steps", 1),
                                   ("seed", 999), ("max_train_steps", 1)):
                    with self.subTest(field=key), self.assertRaisesRegex(ValueError, "schedule changed"):
                        resume(**{key: value})
                with patch.dict(os.environ, WORLD_SIZE="4"), self.assertRaisesRegex(ValueError, "schedule changed"):
                    resume()
                path = good / STATE_FILE
                progress = json.loads(path.read_bytes())
                for name in ("random_states_1.pkl", "dts_parameter_policy_manifest.json", "scheduler.bin"):
                    blob = (good / name).read_bytes()
                    (good / name).unlink()
                    with self.assertRaisesRegex(ValueError, "incomplete trainer state"):
                        resume()
                    # Omitting an entire writer is also invalid if someone reseals the inventory.
                    updated = dict(progress, state_files=_state_inventory(good))
                    del updated["progress_sha256"]
                    updated["progress_sha256"] = fingerprint(updated)
                    path.write_text(json.dumps(updated), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "missing"):
                        resume()
                    (good / name).write_bytes(blob)
                    path.write_text(json.dumps(progress), encoding="utf-8")


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
