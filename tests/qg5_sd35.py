"""QG-5 host checks, independent of the frozen Host partition."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mikazuki import sd3_full_bf16_scope as scope
from tests import test_parameter_policy_qg3_sd35 as qg3
from tests.test_sd3_full_bf16_scope import config, make_policy, r2_policy


class TestSD35Repair(unittest.TestCase):
    def test_reference_only(self):
        for acc, policy in enumerate((make_policy(), r2_policy()), 1):
            base = config(Path("model.safetensors"), accumulation=acc)
            defaults = dict(lr_scheduler_args=None, lr_scheduler_type="", lr_warmup_steps=0,
                            max_grad_norm=1.0, training_shift=1.0, alpha_mask=False,
                            network_alpha=4.0, network_dropout=None, seed=0)
            check = scope.sd3_full_bf16_config_blockers
            self.assertEqual(check(policy, {**base, **defaults}), [])
            self.assertTrue(check(policy, dict(base, resume="state", max_train_epochs=2)))
            for name, values in {
                "lr_scheduler_type": ["StepLR"], "lr_scheduler_args": [["step_size=1"], ["gamma=0.1"]],
                "max_grad_norm": [-1, 0, 1.5, float("inf"), float("nan"), True, "1"],
                "lr_warmup_steps": [1, 0.1, "0"], "lr_decay_steps": [1],
                "alpha_mask": [True, "false"], "masked_loss": [True], "flip_aug": [True],
                "min_snr_gamma": [5], "training_shift": ["1", None],
                "gradient_accumulation_steps": [str(acc), float(acc)], "network_dim": ["4", 4.0],
                "network_alpha": ["4"], "train_batch_size": [True, "1"],
                "max_data_loader_n_workers": ["0"], "t5xxl_max_token_length": ["256"],
                "min_timestep": [""], "max_timestep": [[]], "face_crop_aug_range": [""],
                "network_weights": [""], "dataset_config": [""], "shuffle_caption": [True],
                "caption_dropout_rate": [0.1], "caption_tag_dropout_rate": [0.2],
                "token_warmup_step": [2], "dim_from_weights": [True],
                "custom_attributes": [{"diff_output_preservation": True}],
                "batch_size": [2], "validation_split": [0], "caption_dropout_every_n_epochs": [0.0],
                "initial_step": [1], "initial_epoch": [1], "seed": [True, -1, "0", 2**32],
            }.items():
                for bad in values:
                    with self.subTest(acc=acc, field=name, value=bad):
                        self.assertTrue(check(policy, {**base, name: bad}))

    def test_all_admission_paths_reject_before_reading_assets(self):
        prepare = qg3._real_prepare_request()
        case = qg3.SD35ExperimentalAdmissionTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        with patch.object(scope, "_read_safetensors_shape_index", side_effect=AssertionError("asset read")):
            for acc, policy in enumerate((make_policy(), r2_policy()), 1):
                for change in (
                    dict(lr_scheduler_type="StepLR", lr_scheduler_args=["step_size=1", "gamma=0.1"]),
                    dict(max_grad_norm=-1.0), dict(alpha_mask=True), dict(training_shift="1"),
                ):
                    with self.subTest(acc=acc, change=change):
                        def ui():
                            return {**case._ui(policy, acc), **change}
                        for purpose in ("preview", "export"):
                            job = prepare(ui(), "sd3-lora", admission_purpose=purpose)
                            self.assertEqual(job.admission.status, "blocked")
                        with self.assertRaises(ValueError):
                            prepare(ui(), "sd3-lora", launch=True, admission_intent=case.intent)
                        self.assertEqual(case._direct(policy, acc, True, **change).admission.status, "blocked")

class TestSD35Order(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    @staticmethod
    def group(keys):
        from types import SimpleNamespace as NS
        class Dataset:
            current_epoch = 0
            def set_seed(self, seed):
                self.seed = seed
        class Group:
            def __len__(self):
                return len(keys)
        d = Dataset()
        d.buckets_indices = [NS(bucket_batch_size=1, bucket_index=0, batch_index=i) for i in range(len(keys))]
        d.bucket_manager = NS(buckets=[keys])
        d.image_data = {key: NS(caption=key + " caption") for key in keys}
        group = Group()
        group.datasets = [d]
        return group

    def test_resume_rejects_order_and_seed_drift_and_partial_accumulation(self):
        from mikazuki.sd3_full_bf16_order import bind_order, resolve_order_seed, register_order_hooks
        from tests.test_sd3_resume_cursor import Accelerator
        keys = ["a", "b", "c", "d"]
        group = self.group(keys)
        order = bind_order(group, seed=7, accumulation=2, resume=None)
        self.assertEqual(group.datasets[0].seed, 7)
        with self.assertRaisesRegex(ValueError, "data order"):
            resolve_order_seed(None, self.root)
        accelerator = Accelerator()
        accelerator.gradient_accumulation_steps = 2
        register_order_hooks(accelerator, group, order)
        accelerator.save_hooks[0]([], [], self.root)
        accelerator.load_hooks[0]([], self.root)
        self.assertEqual(resolve_order_seed(None, self.root), 7)
        with self.assertRaisesRegex(ValueError, "seed"):
            resolve_order_seed(12, self.root)
        self.assertEqual(bind_order(self.group(keys), seed=7, accumulation=2, resume=self.root), order)
        with self.assertRaisesRegex(ValueError, "dataset order"):
            bind_order(self.group(keys[::-1]), seed=7, accumulation=2, resume=self.root)
        for count in (1, 3):
            with self.assertRaisesRegex(ValueError, "accumulation"):
                bind_order(self.group(keys[:count]), seed=7, accumulation=2, resume=None)
        with self.assertRaisesRegex(ValueError, "geometry"):
            register_order_hooks(accelerator, keys[:2], order)

    def test_both_clocks_and_all_profiles_must_agree(self):
        from mikazuki.sd3_full_bf16_order import validate_progress, check_scheduler_clock
        path = self.root / "dts_sd3_resume_progress.json"
        path.write_text(json.dumps(dict(completed_optimizer_steps=2)), encoding="utf-8")
        data = dict(optimizer_profiles={"a": {"step_values": [2]}, "b": {"step_values": [2]}},
                    scheduler={"step_count": 3, "last_epoch": 2})
        validate_progress(self.root, data)
        for bad in [None, [], True, [True], [1], [1, 2], [2.0]]:
            data["optimizer_profiles"]["b"]["step_values"] = bad
            with self.assertRaises(ValueError):
                validate_progress(self.root, data)
        data["optimizer_profiles"]["b"]["step_values"] = [2]
        for count, epoch in [(2, 2), (3, 1), (3.0, 2), (3, True), (2, 1)]:
            with self.assertRaises(ValueError):
                check_scheduler_clock(dict(step_count=count, last_epoch=epoch), 2)
        path.write_text(json.dumps(dict(completed_optimizer_steps=1)), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_progress(self.root, data)

    def test_epoch_switch_precedes_every_fetch(self):
        # Use the actual epoch methods and collator. Substitute integer IDs for
        # the expensive image decode, preserving the live bucket selection.
        import ast
        import logging
        import random
        from types import SimpleNamespace as NS
        import torch
        from torch.utils.data import DataLoader
        root = Path(__file__).resolve().parents[1] / "scripts/dev"
        source = (root / "library/train_util.py").read_text(encoding="utf-8")
        classes = {c.name: c for c in ast.parse(source).body if isinstance(c, ast.ClassDef)}

        def extract(name, names):
            methods = {}
            for node in classes[name].body:
                if not isinstance(node, ast.FunctionDef) or node.name not in names:
                    continue
                if node.name == "__getitem__":
                    node.body = node.body[:3] + ast.parse("return (self.current_epoch, bucket[image_index])").body
                tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
                exec(compile(tree, "train_util.py", "exec"),
                     dict(random=random, logger=logging.getLogger("epoch"), torch=torch), methods)
            self.assertEqual(set(methods), set(names))
            return type(name, (), methods)

        ds_type = extract("BaseDataset", ["set_current_epoch", "set_current_step", "set_seed",
                                         "shuffle_buckets", "__getitem__", "__len__"])
        bucket_type = extract("BucketManager", ["shuffle"])
        collate = extract("collator_class", ["__init__", "__call__"])
        src = (root / "train_network.py").read_text(encoding="utf-8")
        loop = src[src.index("for epoch in range(epoch_to_start,"):]
        self.assertLess(loop.index("train_dataloader.dataset.set_current_epoch(current_epoch.value)"),
                        loop.index("for step, batch in enumerate("))
        self.assertIn("shuffle=sd3_order is None", src)
        state = random.getstate()
        self.addCleanup(random.setstate, state)

        def build(seed):
            fixture = self.group(list("abcd")).datasets[0]
            d = ds_type()
            d.__dict__.update(vars(fixture))
            d.bucket_manager = bucket_type()
            d.bucket_manager.buckets = [list(range(4))]
            d._length = 4
            d.current_epoch = d.seed = 0
            d.shuffle_buckets()
            d.set_seed(seed)
            return d

        def run(d, epoch):
            d.set_current_epoch(epoch)
            return list(DataLoader(d, shuffle=False, batch_size=1, num_workers=0,
                                   collate_fn=collate(NS(value=epoch), NS(value=0), d)))

        for seed in (160847570, 473605068):
            continuous = build(seed)
            run(continuous, 1)
            result = run(continuous, 2)
            self.assertEqual(sorted(result), [(2, n) for n in range(4)])
            self.assertEqual(result, run(build(seed), 2))


class TestPhysicalSteps(unittest.TestCase):
    def test_require_every_parameter_clock_and_buffer(self):
        from types import SimpleNamespace as NS
        import torch
        from mikazuki.sd3_full_bf16_state import checked_sd3_step_values

        def verify_bad(owner, field, value):
            with self.subTest(kind=kind, field=field, value=value):
                with patch.dict(owner, {field: value}), self.assertRaises(ValueError):
                    checked_sd3_step_values(state, spec)

        for kind in ("AdamW", "Muon"):
            adam = kind == "AdamW"
            spec = NS(profile_name="test", optimizer_type=kind,
                      groups=[NS(learning_rate=1e-4, parameters=[NS(shape=(2, 3))] * 2)])
            group = dict(params=[0, 1], lr=1e-4, initial_lr=1e-4)
            tensor = torch.zeros((2, 3), dtype=torch.bfloat16)
            if adam:
                row = dict(step=torch.tensor(1.), exp_avg=tensor, exp_avg_sq=tensor)
                field = "exp_avg"
            else:
                group.update(step=1, use_muon=True)
                row = dict(momentum_buffer=tensor)
                field = "momentum_buffer"
            state = dict(param_groups=[group], state={0: row, 1: row.copy()})
            self.assertEqual(checked_sd3_step_values(state, spec), [1])
            verify_bad(state, "state", {0: row})
            verify_bad(state, "state", {0: row, 1: row, 2: row})
            verify_bad(group, "params", [0, 0])
            verify_bad(group, "lr", 1e-5)
            verify_bad(group, "initial_lr", 1e-5)
            for value in (None, tensor.float(), tensor.flatten()):
                verify_bad(row, field, value)
            if adam:
                verify_bad(row, "exp_avg_sq", None)
                for step in (True, None, torch.tensor(1.5), torch.tensor(float("nan")), torch.tensor(2.)):
                    verify_bad(row, "step", step)
            else:
                verify_bad(group, "use_muon", False)
                for step in (True, 1.0, 0, -1):
                    verify_bad(group, "step", step)


class TestActualResume(unittest.TestCase):
    def test_accelerate_override_cannot_change_r2(self):
        import os
        import subprocess
        import sys
        code = """
from accelerate import Accelerator
from mikazuki.sd3_full_bf16_order import check_accelerator
acc = Accelerator(cpu=True, gradient_accumulation_steps=2)
assert acc.gradient_accumulation_steps == 1
try:
    check_accelerator(acc, dict(accumulation=2))
except ValueError as e:
    assert 'gradient accumulation' in str(e)
else:
    raise AssertionError('R2 accepted accumulation 1')
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True,
                       env=dict(os.environ, ACCELERATE_GRADIENT_ACCUMULATION_STEPS="1"))

    def test_raw_adapter_before_accelerate_casts_or_copies(self):
        import torch
        from safetensors.torch import save_file
        from mikazuki.sd3_full_bf16_state import validate_saved_adapter

        module = torch.nn.Linear(3, 4, bias=False, dtype=torch.bfloat16)
        module.register_buffer("alpha", torch.tensor(4, dtype=torch.bfloat16))
        network = torch.nn.ModuleDict({"adapter": module})
        valid = network.state_dict()
        weight = valid["adapter.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            with self.assertRaisesRegex(ValueError, "model.safetensors"):
                validate_saved_adapter(tmp, network)
            save_file(valid, str(path))
            validate_saved_adapter(tmp, network)
            for reason, state in (
                ("missing", {"adapter.weight": weight}),
                ("extra", dict(valid, extra=weight.clone())),
                ("shape", {**valid, "adapter.weight": weight[:1]}),
                ("dtype", {**valid, "adapter.weight": weight.float()}),
                ("nan", {**valid, "adapter.weight": torch.full_like(weight, float("nan"))}),
                ("alpha", {**valid, "adapter.alpha": torch.tensor(8, dtype=torch.bfloat16)}),
            ):
                with self.subTest(reason=reason):
                    save_file(state, str(path))
                    with self.assertRaises(ValueError):
                        validate_saved_adapter(tmp, network)
        source = (Path(__file__).resolve().parents[1] / "scripts/dev/train_network.py").read_text(encoding="utf-8")
        check = source.index("validate_saved_adapter(args.resume, accelerator.unwrap_model(network))")
        self.assertLess(check, source.index("train_util.resume_from_local_or_hf_if_specified("))

    def test_raw_adamw_and_scheduler_files_before_torch_casts(self):
        from types import SimpleNamespace as NS
        import torch
        from mikazuki.parameter_policy_torch import (
            CompositeOptimizer, CompositeLRScheduler, OptimizerRuntimeEntry, SchedulerRuntimeEntry,
        )
        from mikazuki.sd3_full_bf16_state import validate_saved_children
        param = torch.nn.Parameter(torch.ones(3, 4, dtype=torch.bfloat16))
        spec = NS(topology_fingerprint="f", optimizers=[NS(profile_name="main", optimizer_type="AdamW",
                  groups=[NS(learning_rate=1e-4, parameters=[NS(shape=tuple(param.shape))])])])
        child = torch.optim.AdamW([param], lr=1e-4)
        opt = CompositeOptimizer(spec, (OptimizerRuntimeEntry("main", "AdamW", "f", child),))
        sub = torch.optim.lr_scheduler.LambdaLR(child, lambda _: 1.)
        sch = CompositeLRScheduler(opt, (SchedulerRuntimeEntry(
            "main", "AdamW", "f", "external", child, sub, "LambdaLR"),))
        param.grad = torch.ones_like(param)
        opt.step()
        sch.step()
        opt.zero_grad()
        progress = {"scheduler": {"last_epoch": 1, "step_count": 2}}
        osd, ssd = opt.state_dict(), sch.state_dict()
        group = osd["children"]["main"]["state_dict"]["param_groups"][0]
        row = osd["children"]["main"]["state_dict"]["state"][0]
        clock = ssd["children"]["main"]["state_dict"]
        with tempfile.TemporaryDirectory() as tmp:
            def validate():
                torch.save(osd, Path(tmp) / "optimizer.bin")
                torch.save(ssd, Path(tmp) / "scheduler.bin")
                validate_saved_children(tmp, opt, progress)
            validate()
            for target, name, value in (
                (group, "weight_decay", 2.), (clock, "base_lrs", [0.75]),
                (clock, "_last_lr", [0.75]), (clock, "last_epoch", True), (clock, "_step_count", 1),
                (row, "exp_avg", row["exp_avg"].float()),
                (row, "exp_avg", torch.full_like(param, float("nan"))),
                (row, "exp_avg_sq", -torch.ones_like(param)),
            ):
                with self.subTest(field=name), patch.dict(target, {name: value}), self.assertRaises(ValueError):
                    validate()
            del clock["_step_count"], clock["last_epoch"]
            with self.assertRaises(ValueError):
                validate()

    def test_rng_must_actually_restore(self):
        import random
        import numpy as np
        import torch
        from types import SimpleNamespace as NS
        from mikazuki.sd3_full_bf16_state import read_rng_state, verify_restored_rng
        state = dict(step=0, random_state=random.getstate(), numpy_random_seed=np.random.get_state(),
                     torch_manual_seed=torch.get_rng_state(), torch_cuda_manual_seed=[])
        with tempfile.TemporaryDirectory() as tmp, patch.object(torch.cuda, "get_rng_state_all", return_value=[]):
            with self.assertRaises(ValueError):
                read_rng_state(tmp)
            path = Path(tmp) / "random_states_0.pkl"
            torch.save(dict(state, step=1), path)
            with self.assertRaises(ValueError):
                read_rng_state(tmp)
            torch.save(state, path)
            expected = read_rng_state(tmp)
            self.addCleanup(random.setstate, state["random_state"])
            random.randint(0, 999999)
            verify_restored_rng(NS(step=0), expected)
            self.assertEqual(random.getstate(), state["random_state"])
            with self.assertRaises(ValueError):
                verify_restored_rng(NS(step=1), expected)
            with torch.random.fork_rng(devices=[]), self.assertRaises(ValueError):
                torch.rand(1)
                verify_restored_rng(NS(step=0), expected)
