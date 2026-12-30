"""Real, empty Anima structures and negative Component checkpoint controls."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from mikazuki import anima_ddp
from mikazuki.anima_ddp_state import _fixed_groups, validate_children
from mikazuki.parameter_policy_trainer import create_parameter_policy_session, make_legacy_scheduler_factory
from tests._parameter_policy_admission_fixtures import make_test_admission_kwargs
from tests.anima_ddp_cases import LOSS_CASES, policy_for
from tests.anima_ddp_reference import MiniDiT, sample_losses
from tests.test_visit_plan_mixed_ddp import config, make_fixture

BACKEND = "anima-finetune"


def meta_model(depth):
    # Run this module in its own interpreter, as the sd-scripts package is named 'library'.
    with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "sd-scripts"), *sys.path]):
        from library.anima_models import Anima
        with torch.device("meta"):
            return Anima(max_img_h=512, max_img_w=512, max_frames=128, in_channels=16,
                         out_channels=16, patch_spatial=2, patch_temporal=1, model_channels=2048,
                         pos_emb_cls="rope3d", pos_emb_learnable=True, num_blocks=depth,
                         use_adaln_lora=True, rope_h_extrapolation_ratio=4., rope_w_extrapolation_ratio=4.,
                         rope_enable_fps_modulation=False, use_llm_adapter=True)


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "policy.json"
        settings = config(make_fixture(self.root, "mixed"), self.root)
        self.args = SimpleNamespace(**settings, parameter_policy_config=str(self.path),
                                    mixed_precision="no", train_qwen3_text_encoder=False,
                                    max_train_steps=4, lr_scheduler="linear")

    def session(self, model, variant):
        self.path.write_text(json.dumps(policy_for(variant)), encoding="utf-8")
        return create_parameter_policy_session(
            args=self.args, train_type=BACKEND, roots={"dit": model},
            **make_test_admission_kwargs(self.args, BACKEND),
        )

    def test_generated_loss_options(self):
        # The unmodified meta model and the generated trainer both import
        # "library". Give the staged code a fresh interpreter and module cache.
        result = subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "tests.test_anima_ddp_contract.Contracts.staged_loss_options"],
            capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"), timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def staged_loss_options(self):
        from mikazuki.anima_runtime import materialize_anima_runtime_tree

        # The Component bridge locates the DTS host via its parent directories.
        cache = self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parents[1]))
        tree = materialize_anima_runtime_tree(("parameter_policy_runtime", "visit_plan"), cache_root=cache)
        self.path.write_text(json.dumps(policy_for("B")), encoding="utf-8")
        with patch.object(sys, "path", [str(tree), *sys.path]):
            trainer = runpy.run_path(str(tree / "anima_train.py"))
            parser = trainer["setup_parser"]()
            env = dict(WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", RANK="1", LOCAL_RANK="1")
            # Stop allowed combinations at the very next statement, before
            # trainer setup. Invalid combinations must never reach this point.
            with patch.dict(os.environ, env, clear=True), patch.object(
                trainer["args_util"], "verify_training_args", side_effect=RuntimeError("past preflight")
            ) as boundary:
                for loss, schedule, allowed in LOSS_CASES:
                    with self.subTest(loss=loss, schedule=schedule):
                        argv = ["--loss_type", loss] + (["--huber_schedule", schedule] if schedule else [])
                        args = parser.parse_args(argv)
                        self.assertEqual(args.huber_schedule, schedule or "snr")
                        vars(args).update(vars(self.args))
                        # Pinned Anima passes no diffusion scheduler to this helper.
                        threshold = trainer["loss_util"].get_huber_threshold_if_needed
                        times = torch.tensor([0.2, 0.7])
                        boundary.reset_mock()
                        if allowed:
                            result = threshold(args, times, None)
                            if loss == "l2":
                                self.assertIsNone(result)
                            else:
                                torch.testing.assert_close(result, torch.full_like(times, args.huber_c * args.huber_scale))
                            with self.assertRaisesRegex(RuntimeError, "past preflight"):
                                trainer["train"](args)
                        else:
                            with self.assertRaises(AttributeError if schedule else NotImplementedError):
                                threshold(args, times, None)
                            with self.assertRaisesRegex(ValueError, "huber_schedule.*constant"):
                                trainer["train"](args)
                            boundary.assert_not_called()

    def test_real_anima_meta_40_and_28(self):
        expected = {"A": (2516582400, 253251584), "B": (2516582400, 387915264),
                    "C": (2516582400, 404964864), "D": (0, 2921547264)}
        model = meta_model(40)
        for variant, counts in expected.items():
            with self.subTest(group=variant):
                session = self.session(model, variant)
                self.assertTrue(all(p.is_meta for p in model.parameters()))
                specs = {e.optimizer_type: e for e in session.runtime_spec.optimizers}
                self.assertEqual(tuple(specs[k].numel if k in specs else 0 for k in ("Muon", "AdamW")), counts)
                self.assertEqual(session.trainable_parameter_element_count, sum(counts))
                self.assertGreaterEqual(len(specs["AdamW"].groups), 2)
                if variant != "D":
                    self.assertEqual(specs["Muon"].tensor_count, 400)
                    fallback = [p for g in specs["AdamW"].groups for p in g.parameters if p.route_kind == "fallback"]
                    self.assertEqual(sum(p.numel for p in fallback), 20480)
                    self.assertTrue(all(p.canonical_name.endswith(("q_norm.weight", "k_norm.weight"))
                                        for p in fallback))
                else:
                    self.assertEqual(set(specs), {"AdamW"})
                adapters = [r for r in session.routing_plan.assignments if ".llm_adapter." in r.canonical_name]
                self.assertEqual(sum(r.parameter.numel() for r in adapters), 134663680)
                self.assertTrue(all(r.component_id == "dit.llm_adapter" for r in adapters))
                self.assertTrue(all(r.parameter.requires_grad == (variant != "A") for r in adapters))
                print(f"Anima meta 40 {variant}: Muon={counts[0]} AdamW={counts[1]} total={sum(counts)}")
        small = self.session(meta_model(28), "A")
        self.assertEqual(next(s.tensor_count for s in small.runtime_spec.optimizers if s.optimizer_type == "Muon"), 280)
        self.assertTrue(any(".27." in a.canonical_name for a in small.routing_plan.assignments))

    def test_reject_stale_groups_and_freeze_drift(self):
        model = MiniDiT(False)
        session = self.session(model, "A")
        anima_ddp._ownership(session, model)
        group = session.optimizer.param_groups[0]
        with patch.dict(group, params=[group["params"][0]] * (len(group["params"]) + 1)):
            with self.assertRaises(ValueError):
                anima_ddp._ownership(session, model)
        with patch.object(session.optimizer, "param_groups", [dict(g) for g in session.optimizer.param_groups]):
            with self.assertRaisesRegex(ValueError, "detached"):
                anima_ddp._ownership(session, model)
        model.input.weight.requires_grad_(True)
        with self.assertRaisesRegex(RuntimeError, "requires-grad"):
            anima_ddp._ownership(session, model)
        model.input.weight.requires_grad_(False)
        model.input.weight = torch.nn.Parameter(model.input.weight.detach(), requires_grad=False)
        with self.assertRaisesRegex(ValueError, "aliases"):
            anima_ddp._ownership(session, model)

    def test_reject_rehashed_partial_states(self):
        model = MiniDiT(False)
        session = self.session(model, "B")
        opt = session.optimizer
        sched = session.build_scheduler(make_legacy_scheduler_factory(
            args=self.args, get_scheduler_fix=lambda _, child, w: torch.optim.lr_scheduler.LambdaLR(
                child, lambda step: (4 - step) / 4), num_processes=1))
        fixed = {e.profile_name: _fixed_groups(e.optimizer.state_dict()["param_groups"]) for e in opt.entries}
        sample_losses(model, [(1, 0)]).sum().backward()
        opt.step()
        sched.step()
        original = opt.state_dict()["children"], sched.state_dict()

        def check(pair):
            validate_children(pair[0], session.runtime_spec.optimizers, fixed, pair[1], 1)

        check(original)
        for name in ("adamw", "muon"):
            for field in ("profile", "param", "buffer", "nonfinite", "clock", "group", "lr", "scheduler"):
                with self.subTest(profile=name, field=field):
                    children, state = copy.deepcopy(original)
                    raw = children[name]["state_dict"]
                    group = raw["param_groups"][0]
                    values = raw["state"][group["params"][0]]
                    buf = "exp_avg_sq" if name == "adamw" else "momentum_buffer"
                    if field == "profile":
                        del children[name]
                    elif field == "param":
                        del raw["state"][group["params"][0]]
                    elif field == "buffer":
                        del values[buf]
                    elif field == "nonfinite":
                        values[buf].fill_(float("nan"))
                    elif field == "clock":
                        if name == "muon":
                            group["step"] += 1
                        else:
                            values["step"].add_(1)
                    elif field == "group":
                        group["weight_decay"] = 0.8
                    elif field == "lr":
                        group["lr"] *= 2
                    else:
                        state["children"][name]["state_dict"]["last_epoch"] = 7
                    with self.assertRaisesRegex(ValueError, "Component checkpoint"):
                        check((children, state))

    def test_constant_huber_threshold_bounds(self):
        self.path.write_text(json.dumps(policy_for("B")), encoding="utf-8")
        env = dict(WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", RANK="1", LOCAL_RANK="1")
        with patch.dict(os.environ, env, clear=True):
            for loss in ("huber", "smooth_l1"):
                with patch.dict(vars(self.args), loss_type=loss, huber_schedule="constant"):
                    anima_ddp.preflight(self.args, visit_trainer=True)
                    for c, scale in ((0.05, 2.0), (1, 1)):
                        with patch.dict(vars(self.args), huber_c=c, huber_scale=scale):
                            anima_ddp.preflight(self.args, visit_trainer=True)
                    invalid = ((0, 1), (-0.1, 1), (1, 0), (1, -0.1), (-1, -1), ("0.1", 1),
                               (True, 1), (1, False), (float("inf"), 1), (0.1, float("nan")),
                               (1e-30, 1e-30), (1e-12, 1e-12), (1e20, 1.0), (1e30, 1e30), (2**32, 1))
                    for c, scale in invalid:
                        with self.subTest(loss=loss, c=c, scale=scale), patch.dict(
                            vars(self.args), huber_c=c, huber_scale=scale
                        ), self.assertRaisesRegex(ValueError, "huber_c.*huber_scale"):
                            anima_ddp.preflight(self.args, visit_trainer=True)
            for loss in ("l1", "l2"):
                with patch.dict(vars(self.args), loss_type=loss, huber_c=0, huber_scale=0):
                    anima_ddp.preflight(self.args, visit_trainer=True)

    def test_direct_trainer_topology_and_fallback(self):
        policy = policy_for("B")
        self.path.write_text(json.dumps(policy), encoding="utf-8")
        env = dict(WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", RANK="1", LOCAL_RANK="1")
        with patch.dict(os.environ, env, clear=True):
            anima_ddp.preflight(self.args, visit_trainer=True)
            for seed in (None, 0, 2**32 - 1):
                with self.subTest(seed=seed), patch.dict(vars(self.args), seed=seed):
                    anima_ddp.preflight(self.args, visit_trainer=True)
            for name in ("random_crop", "color_aug"):
                online = vars(self.args).copy()
                online.pop("visit_latent_cache_dir")
                online.update(cache_latents=False, cache_latents_to_disk=False)
                with self.assertRaisesRegex(ValueError, name):
                    anima_ddp.preflight(SimpleNamespace(**online, **{name: True}), visit_trainer=True)
            with self.assertRaisesRegex(ValueError, "directory trainer"):
                anima_ddp.preflight(self.args, visit_trainer=False)
            for field, value in (("DTS_ANIMA_DDP_WORLD_SIZE", "3"), ("RANK", "-1"), ("RANK", "2"),
                                 ("LOCAL_RANK", "0"), ("LOCAL_WORLD_SIZE", "1"), ("GROUP_RANK", "1"),
                                 ("ACCELERATE_TORCH_DEVICE", "cuda:0")):
                with self.subTest(field=field), patch.dict(os.environ, {field: value}):
                    with self.assertRaises(ValueError):
                        anima_ddp.preflight(self.args, visit_trainer=True)
            for key, value in (("full_bf16", True), ("train_qwen3_text_encoder", True),
                               ("loss_type", "unknown"), ("seed", True), ("seed", -1), ("seed", 2**32),
                               ("cpu_offload_checkpointing", True), ("mixed_precision", "fp16"),
                               ("num_processes", 2), ("deepspeed", True), ("torch_compile", True),
                               ("max_grad_norm", -1), ("lr_scheduler", "cosine_with_min_lr"),
                               ("lr_scheduler", "piecewise_constant"), ("lr_scheduler_args", ["last_epoch=9"])):
                with self.subTest(field=key), patch.dict(vars(self.args), {key: value}):
                    with self.assertRaises(ValueError):
                        anima_ddp.preflight(self.args, visit_trainer=True)
            with patch.dict(vars(self.args), {"lr_scheduler": "constant", "lr_warmup_steps": 1}):
                with self.assertRaisesRegex(ValueError, "lr_warmup_steps"):
                    anima_ddp.preflight(self.args, visit_trainer=True)
            route = policy["components"]["dit.self_attention"]
            del route["fallback_optimizer_profile"], route["fallback_learning_rate"]
            self.path.write_text(json.dumps(policy), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fallback"):
                anima_ddp.preflight(self.args, visit_trainer=True)
            with patch.dict(os.environ, {"DTS_ANIMA_DDP_WORLD_SIZE": "2"}):
                with self.assertRaisesRegex(ValueError, "Standard"):
                    anima_ddp.preflight(SimpleNamespace(), visit_trainer=True)
