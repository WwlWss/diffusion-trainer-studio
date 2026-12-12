"""CPU checks on the experiment design and rejection of incomplete evidence."""
import copy
from itertools import combinations
from pathlib import Path
import tempfile
import unittest

from tools import run_sd35_stability_matrix as runner
from tools import sd35_stability_plan as plan


class StabilityPlanTests(unittest.TestCase):
    def test_fixed_matrix_and_same_parent(self):
        cases = plan.matrix()
        self.assertEqual(len(set(cases)), 8)
        self.assertEqual(sum(len(c.roles) for c in cases), 24)
        self.assertEqual({c.seed for c in cases if c.multi}, {123456, 20261213})
        self.assertEqual({(c.profile, c.backend) for c in cases if not c.multi},
                         {(p, b) for p in ("R1", "R2") for b in ("default", "math")})
        root = Path("external")
        for case in cases:
            for role in case.roles:
                args = plan.worker_command(root, case, role, dict.fromkeys(plan.ASSETS, "model"))
                self.assertNotIn("--experimental_full_bf16_ack", args)
                self.assertEqual(args.count("--full_bf16"), 1)
                self.assertEqual(args[args.index("--"):].count("--sd3_reproducible"), int(case.backend == "math"))
                self.assertEqual(args[args.index("--max_train_steps") + 1], "4" if case.multi else "2")
                self.assertEqual(args[args.index("--gradient_accumulation_steps") + 1], case.profile[-1])
                if role in ("C", "D"):
                    self.assertEqual(args[args.index("--resume") + 1], str(case.state(root, "A", 1)))
                else:
                    self.assertNotIn("--resume", args)

    def test_seeded_replay_and_caption_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data" / "four" / "1_smoke"
            data.mkdir(parents=True)
            for i in range(4):
                (data / f"{i}.jpg").touch()
                (data / f"{i}.txt").write_text(str(i), encoding="utf-8")
            case = plan.matrix()[4]
            signature, events = plan.expected_order(case, root)
            self.assertEqual([p["key"] for p in events], [f"{i}.jpg" for i in (3, 2, 1, 0, 1, 0, 2, 3)])
            (data / "1.txt").write_text("new", encoding="utf-8")
            self.assertNotEqual(plan.expected_order(case, root)[0], signature)

    def test_windows_replay_matches_trainer_string_sort(self):
        from pathlib import PureWindowsPath
        from unittest.mock import patch
        paths = [PureWindowsPath("c:/data/" + x + ".jpg") for x in ("a", "D", "b", "C")]
        with patch.object(Path, "rglob", return_value=paths), patch.object(
                PureWindowsPath, "read_text", return_value="smoke", create=True):
            _, samples = plan.expected_order(plan.matrix()[4], Path("root"))
        self.assertEqual([p["key"] for p in samples[:4]], ["b.jpg", "a.jpg", "D.jpg", "C.jpg"])

    def test_trace_must_attest_actual_backend_and_all_inputs(self):
        case = plan.matrix()[2]
        sample = [dict(epoch=2, key="a")]
        math = "aten::_scaled_dot_product_attention_math"
        good = dict(ok=True, sd3_reproducible=True, backend="math", kernels={math: 37}, forwards=[[math] * 37],
                    inputs=[dict.fromkeys(plan.INPUTS, "1" * 64)], samples=sample,
                    batch_seconds=[1.0], train_seconds=1.0, peak_allocated_bytes=1, peak_reserved_bytes=2)
        plan.check_trace(good, case=case, samples=sample)
        wrong = "aten::_scaled_dot_product_efficient_attention"
        for changes in (dict(sd3_reproducible=1), dict(sd3_reproducible=False), dict(ok=False), dict(kernels={math: 35}), dict(samples=[]), dict(inputs=[{}]),
                        dict(kernels={wrong: 37}, forwards=[[wrong] * 37]), dict(train_seconds=float("nan"))):
            with self.assertRaises(ValueError):
                plan.check_trace({**good, **changes}, case=case, samples=sample)

    def test_default_drift_does_not_grant_qualification(self):
        ordinary, math = plan.matrix()[4:6]
        equal = dict(optimizer_equal=True, weights_equal=True, scheduler_equal=True,
                     effective_ratio=0., weight_ratio=0.)
        results = dict(parent_AB=equal, pairs={a + b: equal.copy() for a, b in combinations("ABCD", 2)})
        self.assertEqual(plan.classify(math, results), "exact")
        results["pairs"]["CD"]["optimizer_equal"] = False
        self.assertEqual(plan.classify(ordinary, results), "drift_observed")
        self.assertEqual(plan.classify(math, results), "control_failed")
        for key, value in (("weight_ratio", float("nan")), ("scheduler_equal", False)):
            with self.assertRaises(ValueError):
                invalid = copy.deepcopy(results)
                invalid["pairs"]["AC"][key] = value
                plan.classify(ordinary, invalid)
        del results["pairs"]["AB"]
        with self.assertRaises(ValueError):
            plan.classify(math, results)

    def test_final_state_must_preserve_last_optimizer_update(self):
        import torch
        from tools.sd35_stability_metrics import check_final_buffers
        with tempfile.TemporaryDirectory() as folder:
            step, final = Path(folder) / "step", Path(folder) / "final"
            for path in (step, final):
                path.mkdir()
                for file in ("optimizer.bin", "scheduler.bin"):
                    torch.save({"step": 2, "buffer": torch.ones(3)}, path / file)
            check_final_buffers(step, final)
            torch.save({"step": 2, "buffer": torch.zeros(3)}, final / "optimizer.bin")
            with self.assertRaisesRegex(ValueError, "optimizer"):
                check_final_buffers(step, final)

    def test_receipt_rejects_changed_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = plan.matrix()[0]
            where = root / case.name
            where.mkdir()
            spec = dict(head="a" * 40, tree="b" * 40, models=dict.fromkeys(plan.ASSETS, "m"))
            (where / "A.log").write_bytes(b"first")
            (where / "A.trace.json").write_bytes(b"{}")
            rec = dict(head=spec["head"], tree=spec["tree"], role="A", code=0,
                       args=plan.worker_command(root, case, "A", spec["models"]),
                       files=runner.recorded_files(root, case, "A"))
            runner.save(where / "A.json", rec)
            runner.check_record(root, spec, case, "A")
            (where / "A.log").write_bytes(b"other")
            with self.assertRaises(ValueError):
                runner.check_record(root, spec, case, "A")
