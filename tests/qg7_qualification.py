"""Host admission and read-only SD3.5 qualification evidence tests."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mikazuki import parameter_policy_execution as execution
from mikazuki.parameter_policy_admission import assess_component_training_admission
from mikazuki.parameter_policy_evidence_coverage import match_full_bf16_evidence_coverage
from mikazuki.sd35_reproducible_qualification import R1, R2
from tests.test_sd3_full_bf16_scope import config, make_policy, r2_policy
from tools import qualify_sd35_reproducible as review
from tools import parameter_policy_execution_gpu_support as d0


def _config(case=R1, **changes):
    values = config(Path("unverified.safetensors"), accumulation=case.accumulation)
    values.update(sd3_reproducible=True)
    return {**values, **changes}


def _match(policy, values):
    return match_full_bf16_evidence_coverage(
        train_type="sd3-lora", canonical_policy=policy, effective_config=values,
    )


class SD35Admission(unittest.TestCase):
    def test_shape_does_not_authorize_execution(self):
        for case, policy in ((R1, make_policy()), (R2, r2_policy())):
            values = _config(case)
            self.assertEqual(_match(policy, values).case_id, case.case_id)
            for purpose in ("preview", "export", "start", "direct_trainer"):
                for ack in (True, False):
                    with self.subTest(case=case.profile, purpose=purpose, ack=ack):
                        result = assess_component_training_admission(
                            policy, train_type="sd3-lora", effective_config=values,
                            purpose=purpose, experimental_ack=ack,
                        )
                        allowed = ack and purpose in ("start", "direct_trainer")
                        self.assertEqual(result.host_admissible, allowed)
                        self.assertEqual(result.status, "experimental_host_candidate" if allowed else "ack_required")
                        self.assertEqual(result.readiness.evidence_tier, "unverified")
                        self.assertIn("qualification.backend.pending", str(result.warnings))
                        self.assertIn(case.case_id, str(result.warnings))

    def test_claims_and_foreign_evidence_cannot_grant_an_exemption(self):
        forged = execution.ExecutionFeatureQualification("qualified", "forged", R1.case_id)
        with patch.dict(execution.FULL_BF16_BACKEND_QUALIFICATIONS, {"sd3-lora": forged}), \
                patch("pathlib.Path.open", side_effect=AssertionError("Unexpected evidence I/O")):
            result = assess_component_training_admission(
                make_policy(), train_type="sd3-lora", purpose="start",
                effective_config=_config(evidence_case_id=R1.case_id, evidence_tier="formally_qualified",
                                         qualification="qualified", can_start=True, evidence_path="forged.json"),
            )
        self.assertEqual(result.status, "ack_required")
        self.assertEqual(result.readiness.evidence_tier, "unverified")
        self.assertEqual(execution.FULL_BF16_BACKEND_QUALIFICATIONS["sd3-lora"].status, "pending")

    def test_default_has_no_math_coverage_and_keeps_its_own_warning(self):
        values = _config(sd3_reproducible=False)
        for _ in range(2):
            self.assertFalse(_match(make_policy(), values).covered)
            admission = assess_component_training_admission(
                make_policy(), train_type="sd3-lora", purpose="start", effective_config=values,
            )
            self.assertIn("drift", str(admission.warnings))
            self.assertEqual(admission.status, "ack_required")
            values.pop("sd3_reproducible", None)

    def test_mode_scope_is_strict_before_ack_even_if_full_bf16_inactive(self):
        variants = [dict(sd3_reproducible=v) for v in ("false", "true", 1, 0, None)]
        variants += [dict(full_bf16=False), dict(mixed_precision="fp16"), dict(gradient_accumulation_steps=2),
                     dict(network_dim=8), dict(network_alpha=2), dict(num_processes=2), dict(distributed_type="DDP"),
                     dict(resolution="1024"), dict(xformers=True), dict(mem_eff_attn=True), dict(optimizer_type="Muon")]
        for changed in variants:
            with self.subTest(changed=changed):
                values = _config(**changed)
                self.assertFalse(_match(make_policy(), values).covered)
                admission = assess_component_training_admission(
                    make_policy(), train_type="sd3-lora", purpose="direct_trainer",
                    effective_config=values, experimental_ack=True,
                )
                self.assertEqual(admission.status, "blocked")

    def test_stock_d1_backends_are_separate(self):
        from tests.test_parameter_policy_qg1b_evidence_coverage import _case

        for backend in ("sd-lora", "sdxl-lora"):
            policy, values = _case(backend)
            for mode in (False, True):
                admission = assess_component_training_admission(
                    policy, train_type=backend, purpose="start",
                    effective_config=dict(values, sd3_reproducible=mode),
                )
                self.assertEqual(admission.status, "blocked" if mode else "legacy_approved")


def _matrix():
    result = dict(schema="dts.sd35-stability.v2", control_passed=True, default_exact=False,
                  qualification="pending", promotion_eligible=False, cases={})
    for case in review.matrix():
        mode = case.backend == "math"
        manifest, routes = review.state._reference(case.profile, case.boundary * 2, reproducible=mode)
        parent = dict(checkpoint_id="a" * 32, step=case.boundary, order={}, manifest=manifest,
                      optimizer_parameters={key: len(values) for key, values in routes.items()})
        states, runs = {"A1": parent}, {}
        for role in case.roles:
            states[role + "2"] = dict(checkpoint_id=role.lower() + "2" * 31, step=case.boundary * 2,
                                      resume_source_checkpoint_id=parent["checkpoint_id"] if role in "CD" else None,
                                      tensor_data_sha256="0" * 64)
            runs[role] = dict(cuda_bf16_pairs=526, trace=dict(sd3_reproducible=mode, kernels={}, inputs=[]))
        pair = dict(optimizer_equal=mode, scheduler_equal=True, weights_equal=True, weight_ratio=0., effective_ratio=0.)
        metrics = dict(pairs={a+b: pair.copy() for a, b in combinations(case.roles, 2)}, parent_AB=pair.copy())
        result["cases"][case.name] = dict(runs=runs, states=states, metrics=metrics,
                                          outcome="exact" if mode else "drift_observed")
    return result


def _cases(result):
    def semantics(path):
        return dict(version=2, mmdit_sdpa="math") if "-math" in str(path) else dict(version=1)
    with patch.object(review, "load", side_effect=semantics):
        return review._cases(Path("matrix"), result)


class SD35OfflineReview(unittest.TestCase):
    def test_d0_requires_real_saved_state_handoff_and_accumulation(self):
        cid = d0.ADAMW_FULL_BF16_CASE_IDS[1]
        bundle = d0.ADAMW_FULL_BF16_EVIDENCE_BUNDLE_ID
        sha = "a" * 40
        checkpoint = dict(model="weights", optimizer="state", scheduler="clock")
        common = dict(evidence_bundle_id=bundle, optimizer_qualification_eligible=False,
                      accelerator=dict(device="cuda", distributed_type="NO", num_processes=1))
        steps = [dict(logical_step=i, accumulation_steps=2,
                      microsteps=[dict(sync_gradients=False), dict(sync_gradients=True)]) for i in (1, 2)]
        steps[0].update(before=dict(optimizer="empty"), after=checkpoint.copy())
        steps[1].update(before=checkpoint.copy(), after=dict(optimizer="updated"))
        first = dict(**common, step=steps[0], trainable_dtypes=["torch.bfloat16"],
                     handoff=dict(**checkpoint, case_id=cid, commit=sha, evidence_bundle_id=bundle))
        second = dict(**common, step=steps[1], restored=checkpoint.copy())
        phases = [dict(details=first), dict(details=second)]
        review._d0_steps(cid, phases, bundle, sha)
        for mutate in (
            lambda a, b: a["handoff"].update(commit="b"*40),
            lambda a, b: b["restored"].pop("scheduler"),
            lambda a, b: b["restored"].update(optimizer="other"),
            lambda a, b: b["step"]["before"].update(optimizer="fresh"),
            lambda a, b: a["step"]["microsteps"][0].update(sync_gradients=True),
        ):
            fake = deepcopy(phases)
            mutate(*(p["details"] for p in fake))
            with self.assertRaises(ValueError):
                review._d0_steps(cid, fake, bundle, sha)

    def test_r0_rejects_foreign_policy_device_and_qualification_claims(self):
        policy = make_policy()
        expected = review.state._reference("R1", 2)[0]["policy_hash"]
        plan = dict(head="a"*40)
        proof = dict(schema=review.r0.EVIDENCE_SCHEMA, source_commit=plan["head"], version=1, status="pass",
                     scope="sd35-medium-component-mixed-bf16-adamw-r0", cuda_device="GPU", policy_hash=expected,
                     policy_bytes_sha256="0"*64, qualifies_full_bf16=False, backend_qualification_eligible=False,
                     production_qualification_mutated=False)
        manifest = dict(schema=review.r0.SCHEMA, version=1)
        for changed in (dict(qualifies_full_bf16=True), dict(source_commit="b"*40), dict(policy_hash="1"*64),
                        dict(status="incomplete"), dict(cuda_device="other device")):
            with patch.object(review, "load", side_effect=[{**proof, **changed}, manifest]), \
                    patch.object(review.r0, "_read_policy", return_value=(policy, expected)), \
                    patch.object(review, "digest", return_value="0"*64):
                with self.assertRaisesRegex(ValueError, "R0 identity"):
                    review._r0(Path("r0"), plan, Path("data"), dict(gpu="GPU"))

    def test_candidate_replays_raw_records_and_stays_pending(self):
        result = _matrix()
        sha = "a" * 40
        plan = dict(head=sha, tree="b"*40, models={}, inputs={})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            root, baseline = folder / "matrix", folder / "baseline"
            root.mkdir()
            (baseline / "r0").mkdir(parents=True)
            pins = folder / "pins.json"
            for path in (pins, root / "environment.json", root / "plan.json",
                         baseline / "d0.json", baseline / "summary.json", baseline / "r0/result.json"):
                review.stability.save(path, {})
            review.stability.save(root / "result.json", result)
            for case in review.matrix():
                p = case.state(root, "A", 1)
                p.mkdir(parents=True)
                mode = dict(version=2, mmdit_sdpa="math") if case.backend == "math" else dict(version=1)
                review.stability.save(p / "dts_sd3_forward_semantics.json", mode)
            with patch.object(review, "_check_head"), patch.object(review, "_plan", return_value=(plan, folder)), \
                    patch.object(review, "_baseline", return_value={"d0": {}, "r0": {}}) as check, \
                    patch.object(review.stability, "review", return_value=result) as verify:
                report = review.candidate(root, baseline, pins, sha)
                check.assert_called_once()
                verify.assert_called_once_with(root, plan)
                self.assertEqual(report["qualification"], "pending")
                self.assertIs(report["promotion_eligible"], False)
                self.assertIs(report["independent_review_required"], True)
                self.assertIs(report["default_in_scope"], False)
                verify.return_value = {**result, "default_exact": True}
                with self.assertRaisesRegex(ValueError, "matrix replay"):
                    review.candidate(root, baseline, pins, sha)

    def test_both_seeds_and_default_drift_are_retained_without_release(self):
        rows = _cases(_matrix())
        self.assertEqual(len(rows), 8)
        self.assertEqual(sum(len(row["runs"]) for row in rows.values()), 24)
        for name, row in rows.items():
            if name.endswith("-default"):
                self.assertIsNone(row["case_id"])
                self.assertEqual(row["outcome"], "drift_observed")
            else:
                self.assertEqual(row["case_id"], R1.case_id if name.startswith("R1") else R2.case_id)
                self.assertEqual(row["checkpoint_id"], row["runs"]["C"]["parent_id"])

    def test_diagnostic_incomplete_and_relabelled_results_rejected(self):
        original = _matrix()
        for change in (dict(schema="dts.sd35-stability.v1"), dict(control_passed=False),
                       dict(default_exact=True), dict(qualification="qualified"), dict(promotion_eligible=True)):
            with self.assertRaises(ValueError):
                _cases({**original, **change})
        name = "R2-four-20261213-math"
        for mutate in (
            lambda data: data["cases"].pop(name),
            lambda data: data["cases"][name]["metrics"]["pairs"]["CD"].update(optimizer_equal=False),
            lambda data: data["cases"][name]["metrics"]["parent_AB"].update(weight_ratio=1e-12),
            lambda data: data["cases"][name]["runs"]["A"]["trace"].update(sd3_reproducible=1),
            lambda data: data["cases"][name]["runs"]["D"].update(cuda_bf16_pairs=525),
            lambda data: data["cases"][name]["states"]["C2"].update(resume_source_checkpoint_id="b"*32),
            lambda data: data["cases"][name]["states"]["A1"]["optimizer_parameters"].update(muon_primary=429),
            lambda data: data["cases"][name]["states"]["A1"]["manifest"].update(
                execution_signature=data["cases"][name.replace("-math", "-default")]["states"]["A1"]["manifest"]["execution_signature"]),
        ):
            fake = deepcopy(original)
            mutate(fake)
            with self.assertRaises(ValueError):
                _cases(fake)

    def test_untrusted_paths_and_stale_baseline_are_rejected_before_asset_reads(self):
        with patch.object(Path, "resolve", side_effect=AssertionError("Unpinned path read")):
            with self.assertRaises(ValueError):
                review._pins({}, {key: key + ".safetensors" for key in review.ASSETS})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review.stability.save(root / "summary.json", dict(sha="a"*40, tree="b"*40, mode="both", status="pass"))
            with self.assertRaisesRegex(ValueError, "Stale"):
                review._baseline(root, root, dict(head="c"*40, tree="b"*40), {}, None, {})
            with self.assertRaisesRegex(ValueError, "Stale"):
                review._baseline(root, root, dict(head="a"*40, tree="c"*40), {}, None, {})
