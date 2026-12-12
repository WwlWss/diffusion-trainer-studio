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
        import hashlib
        import math
        import struct

        cid = d0.ADAMW_FULL_BF16_CASE_IDS[1]
        bundle = d0.ADAMW_FULL_BF16_EVIDENCE_BUNDLE_ID
        sha = "a" * 40
        shapes = {"double_blocks.0.bias": [8], "double_blocks.0.weight": [8, 8]}

        def tensor(shape, n):
            return dict(sha256=str(n)*64, shape=shape, numel=math.prod(shape), finite=True, nonzero=True,
                        dtype="torch.bfloat16", device_type="cuda")

        def record(kind, child, **clocks):
            value = dict(kind="dts_parameter_policy_composite_" + kind, topology_fingerprint="1"*64,
                         children=dict(main=dict(optimizer_type="AdamW", topology_fingerprint="2"*64,
                                                 state_dict=child)), **clocks)
            return dict(value=value, sha256=review.state._signature(value))

        def snapshot(n):
            clock = dict(last_epoch=n, _step_count=n+1, _get_lr_called_within_step=False,
                         _last_lr=[0.01], base_lrs=[0.01], lr_lambdas=[None])
            scheduler = record("scheduler", clock, last_epoch=n, step_count=n+1)
            moments = {}
            if n:
                saved = dict(tensor([], n), dtype="torch.float32", device_type="cpu",
                             sha256=hashlib.sha256(struct.pack("<f", n)).hexdigest())
                for i, shape in enumerate(shapes.values()):
                    moment = dict(tensor=tensor(shape, n))
                    moments[str(i)] = dict(exp_avg=moment, exp_avg_sq=moment, step=dict(tensor=saved))
            group = dict(lr=0.01, initial_lr=0.01, params=[0, 1], amsgrad=False, betas=[0.9, 0.999],
                         capturable=False, decoupled_weight_decay=True, differentiable=False, eps=1e-08,
                         foreach=None, fused=None, maximize=False, weight_decay=0.01)
            optimizer = record("optimizer", dict(param_groups=[group], state=moments))
            return dict(model={k: tensor(v, n+1) for k, v in shapes.items()}, optimizer=optimizer,
                        scheduler=scheduler, **review._d0_clocks(cid, n))

        def phase(i):
            gradients = {str(j): tensor(v, 3) for j, v in enumerate(shapes.values())}
            microsteps = [dict(microstep=j, sync_gradients=sync, loss=0.2, gradients=gradients,
                               model_changed=sync, optimizer_state_changed=sync, scheduler_state_changed=sync,
                               **review._d0_clocks(cid, i if sync else i-1))
                          for j, sync in enumerate((False, True), 1)]
            step = dict(logical_step=i, accumulation_steps=2, before=snapshot(i-1),
                        after=snapshot(i), microsteps=microsteps)
            return dict(step=step, accelerator=review._ACCELERATOR, backend_scaffold="flux-finetune",
                        evidence_bundle_id=bundle, optimizer_qualification_eligible=False)

        first, second = phase(1), phase(2)
        restored = {k: snapshot(1)[k] for k in ("optimizer", "model", "scheduler")}
        contract = execution.build_parameter_policy_execution_contract(
            train_type="flux-finetune", effective_config=dict(full_bf16=True, mixed_precision="bf16"))
        handoff = dict(**restored, case_id=cid, commit=sha, evidence_bundle_id=bundle,
                       version=1, schema="dts.parameter-policy.adamw-full-bf16-handoff", accumulation_steps=2,
                       execution_identity=contract.execution_identity(), execution_signature=contract.execution_signature())
        first.update(handoff=handoff, trainable_dtypes=["torch.bfloat16"])
        second.update(restored=deepcopy(restored))
        phases = [dict(details=first), dict(details=second)]
        review._d0_steps(cid, phases, bundle, sha)
        for mutate in (
            lambda a, b: a["handoff"].update(commit="b"*40),
            lambda a, b: a["handoff"].pop("execution_signature"),
            lambda a, b: a["handoff"].update(accumulation_steps=1),
            lambda a, b: (a["handoff"].update(model=None), b["restored"].update(model=None)),
            lambda a, b: b["restored"].pop("scheduler"),
            lambda a, b: b["restored"].update(optimizer="other"),
            lambda a, b: b["step"]["before"].update(optimizer="fresh"),
            lambda a, b: b["step"].update(after={"optimizer": None}),
            lambda a, b: b["step"]["after"].update(scheduler_step_count=2),
            lambda a, b: b["step"]["after"].update(adamw_step_counters=[1, 1]),
            lambda a, b: a["step"]["microsteps"][0].update(sync_gradients=True),
            lambda a, b: a["step"]["microsteps"][1]["gradients"]["0"].update(finite=False),
        ):
            fake = deepcopy(phases)
            mutate(*(p["details"] for p in fake))
            with self.assertRaises(ValueError):
                review._d0_steps(cid, fake, bundle, sha)

    def test_d0_session_requires_verified_post_prepare_identity(self):
        contract = execution.build_parameter_policy_execution_contract(
            train_type="flux-finetune", effective_config=dict(full_bf16=True, mixed_precision="bf16"))
        probe = dict(execution_identity=contract.execution_identity(), execution_signature=contract.execution_signature(),
                     accelerator=review._ACCELERATOR, b2_post_prepare_identity_audit="pass",
                     optimizer_scaffold="AdamW", optimizer_qualification_eligible=False, backend_scaffold="flux-finetune",
                     trainable_dtypes_before_prepare=["torch.bfloat16"], trainable_dtypes_after_prepare=["torch.bfloat16"])
        review._d0_session(probe)
        for change in (dict(b2_post_prepare_identity_audit="failed"), dict(execution_signature="0"*64),
                       dict(trainable_dtypes_after_prepare=["torch.float32"])):
            with self.assertRaises(ValueError):
                review._d0_session({**probe, **change})

    def test_d0_mixed_requires_actual_ownership_and_reference_contract(self):
        cid = d0.MUON_ADAMW_FALLBACK_FULL_BF16_CASE_IDS[0]
        bundle = d0.MUON_ADAMW_FALLBACK_FULL_BF16_EVIDENCE_BUNDLE_ID
        for key, change in (("ownership", dict(covers_all_trainable=False, disjoint=False)),
                            ("qualification_contract", dict(fallback_parameter_class="matrix_weight")),
                            ("routing", dict(fallback_count=0))):
            first = dict(**review._d0_routing(True), accelerator=review._ACCELERATOR, backend_scaffold="flux-finetune",
                         evidence_bundle_id=bundle, optimizer_qualification_eligible=False,
                         step=dict(logical_step=1, accumulation_steps=1, microsteps=[{}]))
            first[key].update(change)
            with self.assertRaisesRegex(ValueError, key):
                review._d0_steps(cid, [dict(details=first), dict(details={})], bundle, "a"*40)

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

    def test_collector_reconstructs_fixed_cpu_and_gpu_commands(self):
        from tools import run_sd35_reproducible_baselines as runner

        self.assertEqual(runner.ROOT, review.ROOT)
        plan = dict(head="d" * 40, models={key: key + ".safetensors" for key in review.ASSETS})
        commands = review.baseline_commands(Path("baseline"), plan, Path("dataset"))
        self.assertEqual(list(commands), ["prepare", "preflight", "inspect", "d0", "r0"])
        for name, record in commands.items():
            self.assertEqual(record["cwd"], str(review.ROOT))
            self.assertIs(record["gpu"], name in ("d0", "r0"))
            self.assertNotIn("--experimental_full_bf16_ack", record["argv"])
            if record["gpu"]:
                self.assertIn(plan["head"], record["argv"])
        self.assertEqual(commands["preflight"]["argv"], commands["r0"]["argv"] + ["--preflight"])
        self.assertIn("--inspect-r0", commands["inspect"]["argv"])

    def test_final_muon_options_and_reconstructed_r0_fingerprints(self):
        from mikazuki.parameter_policy_admission import fingerprint_effective_training_config

        muon = dict(lr=0.02, initial_lr=0.02, params=[0, 1], momentum=0.95, nesterov=True,
                    ns_coeffs=[[3.4445, -4.775, 2.0315]], ns_steps=5, step=2, use_adjusted_lr=False,
                    use_muon=True, weight_decay=0.0, weight_decouple=True)
        review._d0_group(muon, True, 2)
        for change in (dict(ns_steps=99), dict(nesterov=False), dict(step=1)):
            with self.assertRaisesRegex(ValueError, "D0 optimizer group"):
                review._d0_group({**muon, **change}, True, 2)

        config = dict(sd3_reproducible=False, full_bf16=False, mixed_precision="bf16", seed=123456,
                      output_dir="r0", resolution=[512, 512])
        stage = dict(admission="inactive", ack=False, policy_hash="a"*64, effective_config=config,
                     config=fingerprint_effective_training_config(config))
        review._r0_input(stage, stage["policy_hash"], {"--output_dir": "r0"})
        for change in (dict(config="0"*64), dict(effective_config=dict(config, sd3_reproducible=True))):
            with self.assertRaisesRegex(ValueError, "R0 admission"):
                review._r0_input({**stage, **change}, stage["policy_hash"], {"--output_dir": "r0"})

    def test_mixed_r0_rejects_relabelled_attention_and_progress(self):
        evidence = dict(
            forward_semantics=review.state.expected_forward(False),
            train_state=dict(current_step=1, current_epoch=1),
            progress=dict(schema="dts.sd3.resume-progress", version=1, completed_optimizer_steps=1,
                          current_epoch=1, dataloader_batches=1, gradient_accumulation_steps=1, num_processes=1),
        )
        review._r0_semantics(evidence, 1)
        for change in (dict(forward_semantics=review.state.expected_forward(True)),
                       dict(progress=dict(evidence["progress"], version=True)),
                       dict(train_state=dict(current_step=2, current_epoch=1))):
            with self.assertRaisesRegex(ValueError, "R0"):
                review._r0_semantics({**evidence, **change}, 1)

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
