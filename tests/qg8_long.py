"""Model-free tests of QG-8 replay. No GPU, model download or stored acknowledgement."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import review_sd35_long as review
from tools import sd35_stability_state as state


class LongTests(unittest.TestCase):
    def test_geometry_and_both_restart_offsets(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "data/four/1_smoke"
            folder.mkdir(parents=True)
            for i in range(4):
                (folder / f"{i}.jpg").touch()
                (folder / f"{i}.txt").write_text(str(i), encoding="utf-8")
            for profile, epochs in (("R1", 32), ("R2", 64)):
                case = review.Case(profile, 123456, "math", True)
                self.assertEqual(epochs * case.boundary, 128)
                signature, samples = review.expected_order(case, Path(tmp), epochs=epochs)
                previous, two = review.expected_order(case, Path(tmp))
                self.assertEqual(signature, previous)
                self.assertEqual(samples[:8], two)
                self.assertEqual(len(samples), 128 * case.accumulation)
                for _, step, _ in review.RUNS:
                    self.assertEqual(samples[step * case.accumulation]["epoch"], step // case.boundary + 1)
                for start in range(0, len(samples), 4):
                    self.assertEqual(len({s["key"] for s in samples[start:start+4]}), 4)

    def test_existing_matrix_does_not_accept_long_evidence(self):
        kwargs = dict(profile="R1", step=32, epoch=8, batches=4, seed=123456, policy_hash="0"*64,
                      parent_id=None, reproducible=True)
        folder = Path("sd35-r1-step00000032-state")
        with self.assertRaisesRegex(ValueError, "batch count"):
            state.inspect_state(folder, **kwargs)
        for changes in (dict(seed=1), dict(step=16), dict(epoch=9), dict(parent_id="a"*32),
                        dict(reproducible=False), dict(batches=1), dict(step=32.0)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                state.inspect_state(folder, long_run=True, **{**kwargs, **changes})

    def test_chained_resume_uses_correct_epoch_log(self):
        manifest = dict(policy_hash="p", runtime_topology_fingerprint="t", scheduler_signature="s",
                        execution_signature="e")
        text = """model saved. enable full bf16 training. execution_trainable_dtype: bfloat16
unet dtype: torch.bfloat16 device: cuda:0 trainable_parameters: 526 tensors / 7403520 elements
policy_hash: p topology: t scheduler_signature: s execution_signature: e
[DTS SD3 Full-BF16] 526 CUDA BF16 parameter/gradient pairs
caption_extension: .txt avr_loss=0.01]
All model weights loaded All optimizer states loaded All scheduler states loaded
All random states loaded SD3 resumed at completed
"""
        text += "".join(f"epoch {i}/64\n" for i in range(49, 65))
        options = dict(case=review.Case("R2", 123456, "math", True), resumed=True, manifest=manifest,
                       completed_epochs=48, epochs=64)
        self.assertEqual(review.check_log(text, **options)["cuda_bf16_pairs"], 526)
        for wrong in ("", "epoch 50/32", "epoch 51/64"):
            with self.assertRaisesRegex(ValueError, "epochs"):
                review.check_log(text.replace("epoch 50/64", wrong), **options)

    def test_loss_threshold_is_per_optimizer_step(self):
        for accum in (1, 2):
            values = [1.0, 10.0, 10.0, 1.5]
            losses = [v for v in values for _ in range(32*accum)]
            record = review._loss_summary(losses, accum)
            self.assertTrue(record["passed"])
            self.assertEqual(record["interval_means"], values)
            losses[-1] += 0.01
            self.assertFalse(review._loss_summary(losses, accum)["passed"])
            for value in (None, True, -0.1, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    review._loss_summary(losses[:-1] + [value], accum)
            with self.assertRaises(ValueError):
                review._loss_summary(losses[:-1], accum)

    def test_reject_discontinuous_inputs_and_hidden_fallback(self):
        kernel = "aten::_scaled_dot_product_attention_math"
        case = review.Case("R1", 123456, "math", True)
        samples = [dict(epoch=i//4+1, key=str(i)) for i in range(128)]
        inputs = [dict.fromkeys(("latents", "noise", "timesteps", "context", "lg_pooled"), f"{i:064x}")
                  for i in range(128)]
        base = dict(inputs=inputs, samples=samples, losses=[i/128 for i in range(128)])
        trace = dict(backend="math", sd3_reproducible=True, forwards=[[kernel]*37 for _ in range(32)],
                     kernels={kernel: 37*32}, ok=True, train_seconds=32., batch_seconds=[1.]*32,
                     peak_allocated_bytes=1, peak_reserved_bytes=2, **{k: v[96:] for k, v in base.items()})
        review._check_trace(trace, case, samples, 96, base)
        for key in ("samples", "losses", "inputs", "forwards", "sd3_reproducible", "peak_allocated_bytes"):
            corrupt = copy.deepcopy(trace)
            if key == "forwards":
                corrupt[key][0][0] = "aten::_scaled_dot_product_efficient_attention"
            elif key in base:
                corrupt[key][0] = base[key][0]
            else:
                corrupt[key] = False
            with self.subTest(key=key), self.assertRaises(ValueError):
                review._check_trace(corrupt, case, samples, 96, base)

    def test_archive_paths_cannot_point_outside(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "inside"
            folder.mkdir()
            (folder / "a").touch()
            (folder.parent / "b").touch()
            self.assertTrue(review._recorded_path(folder.resolve(), "a").is_file())
            with self.assertRaises(ValueError):
                review._recorded_path(folder.resolve(), "../b")

    def test_contradictory_independent_verdict(self):
        pair = dict(step=128, all_required_streams_equal=True, weights_equal=True,
                    optimizer_equal=True, scheduler_equal=True, diff_weights_bf16_words=0,
                    diff_optimizer_bf16_words=0)
        expected = {"A128-vs-C128": 128}
        review._pair_checks({"A128-vs-C128": pair}, expected)
        for key, value in (("weights_equal", False), ("optimizer_equal", 1), ("scheduler_equal", False),
                           ("diff_weights_bf16_words", 1), ("diff_optimizer_bf16_words", False),
                           ("step", 96), ("all_required_streams_equal", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                review._pair_checks({"A128-vs-C128": {**pair, key: value}}, expected)
        with self.assertRaises(ValueError):
            review._pair_checks({}, expected)

    def test_chained_resume_must_match_independent_parent(self):
        common = dict(epoch=32, step=128, rng={}, checkpoint_id="b"*32, model_sha256="0"*64,
                      tensor_data_sha256="a"*64)
        observed = dict(**common, resume_source_checkpoint_id="c"*32)
        cross = dict(**common, resume_source="c"*32, scheduler_count=129)
        review._crosscheck_record(cross, observed)
        for key, value in (("resume_source", "d"*32), ("epoch", 64), ("step", 96),
                           ("scheduler_count", 128), ("rng", {"torch_cuda": "d"*64})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                review._crosscheck_record({**cross, key: value}, observed)

    def test_no_promotion_even_on_numerical_pass(self):
        full = {x.profile: dict(case_id=x.case_id, losses=dict(passed=True), memory_passed=True)
                for x in (review.R1, review.R2)}
        quality = dict(head=review.HEAD, tree=review.TREE, status="pass", errors=[],
                       visual_review_required=True, promotion_eligible=False)
        report = review._verdict(full, quality)
        self.assertEqual(report["numerical_screen"], "pass")
        self.assertTrue(report["visual_review_required"])
        self.assertFalse(report["promotion_eligible"] or report["default_in_scope"])
        self.assertEqual(report["qualification"], "pending")
        for wrong in (dict(head="0"*40), dict(tree="1"*40), dict(promotion_eligible=True),
                      dict(visual_review_required=False)):
            with self.assertRaises(ValueError):
                review._verdict(full, {**quality, **wrong})
        with self.assertRaises(ValueError):
            review._verdict(dict(R1=full["R1"]), quality)
        self.assertEqual(review._verdict(full, dict(quality, status="fail"))["numerical_screen"], "fail")
        for key, bad in (("memory_passed", False), ("losses", {"passed": False})):
            profiles = copy.deepcopy(full)
            profiles["R2"][key] = bad
            self.assertEqual(review._verdict(profiles, quality)["numerical_screen"], "fail")


if __name__ == "__main__":
    unittest.main()
