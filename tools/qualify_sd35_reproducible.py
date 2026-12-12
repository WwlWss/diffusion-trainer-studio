"""CPU-only SD3.5 Medium Full-BF16 qualification candidate, for independent review.

Use only local, trusted archives from the same clean checkout, interpreter
and tokenizer cache as the matrix. --assets is the reviewer's separate,
trusted path -> {bytes, sha256} inventory of four models and R0 PNG/TXT.
--baseline-dir is a combined D0/R0 run (summary.json, d0.json, inputs-before
and inputs-after.json, r0/). No recorded command is executed. Hashes detect
changes but cannot authenticate the producer. Never accept uploaded jobs
or checkpoints as input to this tool. No runtime reads the resulting report.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mikazuki.sd35_reproducible_qualification import R1, R2
from tools import parameter_policy_execution_gpu_support as d0
from tools import run_sd3_component_gpu_evidence as r0
from tools import run_sd35_stability_matrix as stability
from tools import sd35_stability_state as state
from tools.parameter_policy_gpu_qualification_environment import (
    _exact_requirement_pins, validate_qualification_environment_snapshot,
)
from tools.run_sd3_runtime_gpu_evidence import _check_head, _git, _outside_repo
from tools.run_sd35_stability_matrix import digest, load
from tools.sd35_stability_plan import ASSETS, classify, matrix, require


def _files(root):
    """Reject redirects before walking into a directory or reading a checkpoint."""
    for path in root.iterdir():
        require(not path.is_symlink() and path.resolve(strict=True) == path, "Linked evidence")
        if path.is_dir():
            yield from _files(path)
        else:
            require(path.is_file(), "Expected a regular evidence file")
            yield path


def _record(path, sha=None):
    return dict(bytes=path.stat().st_size, sha256=sha or digest(path))


def _pins(pinned, models):
    """Only the operator's inventory may name external model and R0 data files."""
    require(set(models) == set(ASSETS) and len(set(models.values())) == 4, "Missing model or encoder")
    require(len(pinned) == 6 and set(models.values()) <= pinned.keys(), "Unpinned matrix model")
    image, = [Path(p) for p in pinned if Path(p).suffix == ".png"]
    data = image.parent.parent
    require(image.parent.name == "1_smoke" and str(image.with_suffix(".txt")) in pinned
            and all(Path(p).suffix == ".safetensors" for p in models.values()), "Wrong R0 asset inventory")
    for name in pinned:
        path = Path(name)
        require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), "Invalid asset")
    require(set(_files(data)) == {image, image.with_suffix(".txt")}, "Unexpected R0 dataset")
    return image


def _plan(root, sha, pins):
    saved = load(root / "plan.json")
    require(saved["schema"] == "dts.sd35-stability.v2" and saved["head"] == sha
            and saved["tree"] == _git("rev-parse", "HEAD^{tree}"), "Stale or diagnostic matrix")
    models = saved["models"]
    image = _pins(pins, models)
    from huggingface_hub.constants import HF_HUB_CACHE

    for name in stability.TOKENIZERS:
        cache = Path(HF_HUB_CACHE) / ("models--" + name)
        rev = (cache / "refs/main").read_text(encoding="utf-8").strip()
        require(re.fullmatch("[a-f0-9]{40}", rev), "Invalid tokenizer revision")
        files = [p for p in (cache / "snapshots" / rev).rglob("*") if p.is_file()]
        require(files and all(p.resolve(strict=True).is_relative_to(cache.resolve()) for p in files),
                "Invalid tokenizer snapshot")
    plan = stability.specification(root, sha, models)
    state._equal(saved, plan, "matrix plan")
    for path in pins:
        state._equal(pins[path], _record(Path(path), plan["inputs"].get(path)), "pinned inputs")
    png, = (root / "data/R1/1_smoke").glob("*.png")
    require(plan["inputs"][str(png)] == pins[str(image)]["sha256"], "R0 and R1 image mismatch")
    return plan, image.parent.parent


_MUON = "pytorch_optimizer.optimizer.muon.Muon"
_ADAMW = "torch.optim.adamw.AdamW"
_ACCELERATOR = dict(device="cuda", distributed_type="NO", num_processes=1)
_MATRICES = {f"transformer.double_blocks.{i}.weight": shape for i, shape in enumerate(([12, 8], [8, 12]))}
_BIASES = {f"transformer.double_blocks.{i}.bias": shape for i, shape in enumerate(([12], [8]))}
_ADAM_SHAPES = {"transformer.double_blocks.0.bias": [8], "transformer.double_blocks.0.weight": [8, 8]}


def _d0_identity(record):
    identity = d0.execution.build_parameter_policy_execution_contract(
        train_type="flux-finetune", effective_config=dict(full_bf16=True, mixed_precision="bf16"))
    state._equal(record.get("execution_identity"), identity.execution_identity(), "D0 execution identity")
    state._equal(record.get("execution_signature"), identity.execution_signature(), "D0 execution signature")


def _d0_routing(mixed):
    """Independent C3/C4 routes, including both Muon transpose paths and explicit bias ownership."""
    provider = {"class": _MUON, "package": "pytorch-optimizer", "version": "3.10.0"}
    muon = dict(provider=provider, argument_family=list(d0.MUON_FULL_BF16_ARGUMENT_FAMILY),
                reference_arguments=dict(momentum=0.95, nesterov=True, ns_coeffs="original", ns_steps=5,
                                         use_adjusted_lr=False, weight_decay=0.0, weight_decouple=True))
    assignments = {name: dict(component_id="transformer.double_stream", optimizer_profile="muon" if mixed else "main",
                              parameter_class="matrix_weight", route_kind="primary", shape=shape)
                   for name, shape in _MATRICES.items()}
    if not mixed:
        routing = dict(assignments=[dict(canonical_name=k, **v) for k, v in assignments.items()],
                       covers_transpose_false=True, covers_transpose_true=True, fallback_count=0,
                       matrix_shapes=list(_MATRICES.values()), primary_count=2, trainable_count=2)
        contract = dict(**muon, schema="dts.parameter-policy.muon-full-bf16-qualification-family",
                        routing_family="pure_muon", state_family="momentum_buffer", version=1)
        return dict(provider=provider, routing=routing, qualification_contract=contract)
    assignments.update({name: dict(component_id="transformer.double_stream", optimizer_profile="adamw_fallback",
                                   parameter_class="bias", route_kind="fallback", shape=shape)
                        for name, shape in _BIASES.items()})
    ownership = dict(covers_all_trainable=True, disjoint=True,
                     profiles=dict(muon=list(_MATRICES), adamw_fallback=list(_BIASES)))
    routing = dict(assignments=assignments, fallback_count=2, fallback_profile="adamw_fallback",
                   fallback_shapes=list(_BIASES.values()), primary_count=2, primary_profile="muon",
                   primary_shapes=list(_MATRICES.values()), trainable_count=4)
    contract = dict(schema="dts.parameter-policy.muon-adamw-explicit-fallback-qualification-family", version=1,
                    routing_family="muon_primary_adamw_explicit_fallback", primary_parameter_class="matrix_weight",
                    fallback_parameter_class="bias", learning_rates=dict(muon=0.02, adamw_fallback=0.01),
                    muon=muon, adamw=dict(provider=_ADAMW, reference_arguments={}))
    return dict(provider=provider, routing=routing, qualification_contract=contract, ownership=ownership)


def _d0_clocks(cid, n):
    count = 2 if n else 0
    if cid in d0.ADAMW_FULL_BF16_CASE_IDS:
        return dict(adamw_step_counters=[n] * count, scheduler_step_count=n + 1)
    muon = dict(child_class=_MUON, groups=[dict(index=0, parameter_count=2, step=n, use_muon=True)],
                internal_adamw_state_present=False, state_keys=[["momentum_buffer"]] * count,
                state_parameter_count=count)
    if cid in d0.MUON_FULL_BF16_CASE_IDS:
        return dict(muon_group_step_counters=[n], muon_path=muon, scheduler_step_count=n + 1)
    rates = dict(muon=[0.02], adamw_fallback=[0.01])
    clocks = {k: dict(last_epoch=n, last_lr=v, mode="external", step_count=n+1) for k, v in rates.items()}
    return dict(muon=muon, adamw_fallback=dict(child_class=_ADAMW, state_parameter_count=count,
                state_keys=[["exp_avg", "exp_avg_sq", "step"]] * count, step_counters=[n] * count),
                schedulers=dict(by_profile=clocks, composite_last_epoch=n, composite_step_count=n+1,
                                last_lr_by_profile=rates))


def _d0_tensor(item, shape, step=None, *, zero_init=False):
    import hashlib
    import math
    import struct

    sha = item["sha256"]
    require(re.fullmatch("[a-f0-9]{64}", sha), "Invalid D0 tensor digest")
    if step is not None:
        require(sha == hashlib.sha256(struct.pack("<f", step)).hexdigest(), "D0 physical AdamW step")
    if zero_init:
        require(sha == hashlib.sha256(bytes(2 * math.prod(shape))).hexdigest(), "D0 initial bias")
    state._equal(item, dict(sha256=sha, shape=shape, numel=math.prod(shape), finite=True, nonzero=not zero_init,
                            device_type="cpu" if step is not None else "cuda",
                            dtype="torch.float32" if step is not None else "torch.bfloat16"),
                 "D0 tensor device, dtype, shape or values")


def _d0_group(group, muon, step):
    """Bind all optimizer options, including the final resumed step with no successor."""
    if muon:
        expected = dict(initial_lr=0.02, lr=0.02, momentum=0.95, nesterov=True,
                        ns_coeffs=[[3.4445, -4.775, 2.0315]], ns_steps=5, params=[0, 1],
                        use_adjusted_lr=False, use_muon=True, weight_decay=0.0, weight_decouple=True)
        if step:
            expected["step"] = step
    else:
        expected = dict(amsgrad=False, betas=[0.9, 0.999], capturable=False, decoupled_weight_decay=True,
                        differentiable=False, eps=1e-08, foreach=None, fused=None, initial_lr=0.01,
                        lr=0.01, maximize=False, params=[0, 1], weight_decay=0.01)
    state._equal(group, expected, "D0 optimizer group")


def _d0_buffers(snapshot, profiles, n):
    """Verify decoded state against the physical profile shapes and clock, including after Resume."""
    for kind in ("optimizer", "scheduler"):
        record = snapshot.get(kind)
        require(isinstance(record, dict) and isinstance(record.get("value"), dict)
                and record.get("sha256") == state._signature(record["value"]), "D0 " + kind + " digest")
        value = record["value"]
        require(set(value["children"]) == set(profiles) and value["kind"] == "dts_parameter_policy_composite_" + kind
                and re.fullmatch("[0-9a-f]{64}", value["topology_fingerprint"]), "D0 " + kind + " topology")
    opt, sch = (snapshot[k]["value"] for k in ("optimizer", "scheduler"))
    state._equal([sch["last_epoch"], sch["step_count"], sch["topology_fingerprint"]],
                 [n, n+1, opt["topology_fingerprint"]], "D0 scheduler state")
    for name, shapes in profiles.items():
        muon = all(len(shape) == 2 for shape in shapes.values())
        kind, lr = ("Muon", 0.02) if muon else ("AdamW", 0.01)
        a, b = opt["children"][name], sch["children"][name]
        require(a["optimizer_type"] == b["optimizer_type"] == kind
                and a["topology_fingerprint"] == b["topology_fingerprint"]
                and re.fullmatch("[0-9a-f]{64}", a["topology_fingerprint"]), "D0 child identity")
        state._equal(b["state_dict"], dict(last_epoch=n, _step_count=n+1, _get_lr_called_within_step=False,
                                           _last_lr=[lr], base_lrs=[lr], lr_lambdas=[None]), "D0 child scheduler")
        group, = a["state_dict"]["param_groups"]
        _d0_group(group, muon, n)
        states = a["state_dict"]["state"]
        require(set(states) == ({"0", "1"} if n else set()), "D0 optimizer state count")
        for idx, row in states.items():
            require(set(row) == ({"momentum_buffer"} if muon else {"exp_avg", "exp_avg_sq", "step"}),
                    "D0 optimizer buffers")
            for field, tensor in row.items():
                if field == "step":
                    _d0_tensor(tensor["tensor"], [], n)
                else:
                    _d0_tensor(tensor["tensor"], list(shapes.values())[int(idx)])


def _d0_steps(cid, phases, bundle, sha):
    import math

    first, second = (phase["details"] for phase in phases)
    accumulation = 1 if ":accum1:" in cid else 2
    adam = cid in d0.ADAMW_FULL_BF16_CASE_IDS
    mixed = cid in d0.MUON_ADAMW_FALLBACK_FULL_BF16_CASE_IDS
    profiles = dict(muon=_MATRICES, adamw_fallback=_BIASES) if mixed else dict(main=_ADAM_SHAPES if adam else _MATRICES)
    shapes = {k: v for group in profiles.values() for k, v in group.items()}
    grads = shapes if mixed else {str(i): shape for i, shape in enumerate(shapes.values())}
    routes = {} if adam else _d0_routing(mixed)
    for i, detail in enumerate((first, second), 1):
        step = detail["step"]
        state._equal(detail["accelerator"], _ACCELERATOR, "D0 accelerator")
        state._equal([step["logical_step"], step["accumulation_steps"]], [i, accumulation], "D0 optimizer step")
        require(detail["evidence_bundle_id"] == bundle and detail["optimizer_qualification_eligible"] is False
                and detail["backend_scaffold"] == "flux-finetune" and len(step["microsteps"]) == accumulation,
                "D0 optimizer phase")
        for key, value in routes.items():
            state._equal(detail.get(key), value, "D0 " + key)
        models = []
        for snapshot, n in ((step["before"], i-1), (step["after"], i)):
            _d0_buffers(snapshot, profiles, n)
            for key, clock in _d0_clocks(cid, n).items():
                state._equal(snapshot.get(key), clock, "D0 " + key)
            if mixed:
                owners = snapshot["profile_parameters"]
                require(set(owners) == set(profiles) and all(set(owners[k]) == set(v) for k, v in profiles.items()),
                        "Wrong D0 profile parameters")
                model = {k.removeprefix("transformer."): v for group in owners.values() for k, v in group.items()}
            else:
                model = snapshot["model"]
            require(isinstance(model, dict) and set(model) == {k.removeprefix("transformer.") for k in shapes},
                    "D0 model parameters")
            for name, tensor in model.items():
                _d0_tensor(tensor, shapes["transformer." + name],
                           zero_init=mixed and n == 0 and name.endswith(".bias"))
            models.append(model)
        require(all(models[0][k] != models[1][k] for k in models[0]), "D0 parameter did not update")
        before, after = (step[k]["optimizer"]["value"] for k in ("before", "after"))
        require(before["topology_fingerprint"] == after["topology_fingerprint"]
                and all(before["children"][k]["topology_fingerprint"] == after["children"][k]["topology_fingerprint"]
                        for k in profiles), "D0 topology drift")
        for j, micro in enumerate(step["microsteps"], 1):
            sync = j == accumulation
            loss = micro["loss"]
            require(type(loss) in (float, int) and math.isfinite(loss) and loss >= 0
                    and set(micro["gradients"]) == set(grads), "D0 loss or gradients")
            for key, shape in grads.items():
                _d0_tensor(micro["gradients"][key], shape)
            expected = _d0_clocks(cid, i if sync else i-1)
            if mixed:
                expected["profile_parameters"] = step["after" if sync else "before"]["profile_parameters"]
            else:
                expected.update(model_changed=sync, optimizer_state_changed=sync, scheduler_state_changed=sync)
            expected.update(sync_gradients=sync, microstep=j)
            for key, value in expected.items():
                state._equal(micro.get(key), value, "D0 microstep " + key)
        if i == 1:
            saved_model = models[1]
    handoff, restored = first["handoff"], second["restored"]
    _d0_identity(handoff)
    state._equal(handoff.get("accumulation_steps"), accumulation, "D0 handoff accumulation")
    require(handoff["case_id"] == cid and handoff["commit"] == sha and handoff["evidence_bundle_id"] == bundle
            and handoff["schema"] == "dts.parameter-policy." + cid.split(":")[1] + "-full-bf16-handoff"
            and handoff["version"] == 1 and first["trainable_dtypes"] == ["torch.bfloat16"], "Invalid D0 handoff")
    for key, value in routes.items():
        state._equal(handoff.get(key), value, "D0 saved " + key)
    saved = first["step"]["after"]
    state._equal(saved, second["step"]["before"], "D0 step mismatch")
    expected = dict(model=saved_model, optimizer=saved["optimizer"], scheduler=saved["scheduler"])
    if mixed:
        identity = handoff["scheduler_identity"]
        require(handoff["scheduler_signature"] == state._signature(identity)
                and identity["lr_scheduler"] == "constant" and identity["max_train_steps"] == 8, "D0 scheduler identity")
        expected.update(muon=saved["muon"], adamw_fallback=saved["adamw_fallback"],
                        profile_parameters=saved["profile_parameters"], scheduler_children=saved["schedulers"])
    elif not adam:
        expected.update(muon_path=saved["muon_path"])
    state._equal(restored, expected, "D0 resume mismatch")
    state._equal({key: handoff.get(key) for key in expected}, expected, "D0 saved state")


def _d0_session(probe):
    _d0_identity(probe)
    state._equal(probe["accelerator"], _ACCELERATOR, "D0 Session accelerator")
    require(probe["b2_post_prepare_identity_audit"] == "pass" and probe["backend_scaffold"] == "flux-finetune"
            and probe["optimizer_scaffold"] == "AdamW" and probe["optimizer_qualification_eligible"] is False
            and probe["trainable_dtypes_before_prepare"] == probe["trainable_dtypes_after_prepare"] == ["torch.bfloat16"],
            "Missing D0 BF16 Session probe")


def _d0(data, sha, hardware):
    require(data["schema"] == d0.EXECUTION_GPU_EVIDENCE_SCHEMA
            and data["version"] == d0.EXECUTION_GPU_EVIDENCE_VERSION
            and data["qualification_mode"] == "regression"
            and data["commit"] == data["final_provenance_commit"] == data["expected_commit"] == sha,
            "Invalid D0 provenance")
    contract = validate_qualification_environment_snapshot(hardware["environment"], require_muon=True)
    state._equal(data["qualification_contract"], contract, "D0 qualification environment")
    env = data["environment"]
    require(env["gpu_count"] == len(env["gpus"]) == 1 and env["gpus"][0]["name"] == hardware["gpu"]
            and env["torch"] == hardware["torch"] == contract["torch_full_version"]
            and env["cuda_runtime"] == hardware["cuda"] and env["bf16_supported"] is True
            and env["requirements_sha256"] == contract["requirements_sha256"] == digest(ROOT / "requirements.txt")
            and contract["requirements_exact_pins"] == _exact_requirement_pins(ROOT / "requirements.txt"),
            "Different D0 or matrix hardware / requirements")
    rows = data["cases"]
    require([row["case_id"] for row in rows] == list(d0.EXECUTION_GPU_CASE_PHASES), "Incomplete D0 matrix")
    for row in rows:
        cid, phases = row["case_id"], row["phases"]
        require(row["status"] == "pass" and tuple(p["phase"] for p in phases) == d0.EXECUTION_GPU_CASE_PHASES[cid],
                "Missing D0 phase")
        for phase in phases:
            detail = phase["details"]
            require(phase["status"] == "pass" and phase["commit"] == phase["post_run_commit"] == sha
                    and phase["case_id"] == cid and type(phase["worker_returncode"]) is int
                    and phase["worker_returncode"] == 0 and detail["promotion_eligible"] is False
                    and detail["backend_qualification_eligible"] is False, "Failed D0 phase")
        if cid not in d0.EXECUTION_INFRA_CASE_IDS:
            _d0_steps(cid, phases, row["evidence_bundle_id"], sha)
    state._equal(rows[0]["phases"][0]["details"]["environment"], env, "D0 device probe")
    _d0_session(rows[1]["phases"][0]["details"])
    bundles = {
        d0.ADAMW_FULL_BF16_EVIDENCE_BUNDLE_ID: d0.summarize_adamw_full_bf16_bundle(rows),
        d0.MUON_FULL_BF16_EVIDENCE_BUNDLE_ID: d0.summarize_muon_full_bf16_bundle(rows),
        d0.MUON_ADAMW_FALLBACK_FULL_BF16_EVIDENCE_BUNDLE_ID: d0.summarize_muon_adamw_fallback_full_bf16_bundle(rows),
    }
    state._equal(data["evidence_bundles"], bundles, "D0 evidence bundles")
    for row in rows[2:]:
        require(row["case_id"] in bundles[row["evidence_bundle_id"]]["required_cases"], "D0 optimizer family")
    snapshot = data["qualification_snapshot"]
    regression = d0.summarize_shared_full_bf16_regression(rows, snapshot)
    state._equal(data["shared_optimizer_regression"], regression, "D0 regression")
    require(regression["status"] == "pass" and snapshot["backends"]["sd3-lora"]["status"] == "pending",
            "Failed D0 regression or unexpected release")
    return dict(status="pass", bundles=sorted(bundles), cases=len(rows), phases=sum(len(r["phases"]) for r in rows))

def _r0_checkpoint(folder, adapter, step, plan, reference, keys):
    """Mixed-BF16 R0 owns FP32 adapters and moments, unlike R1/R2."""
    import torch
    from safetensors import safe_open

    state._rng(folder, 123456)
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as saved, \
            safe_open(adapter, framework="pt", device="cpu") as out:
        meta = out.metadata()
        require(meta["ss_mixed_precision"] == "bf16" and meta["ss_steps"] == str(step)
                and meta["ss_sd_scripts_commit_hash"] == plan["head"]
                and meta["ss_new_sd_model_hash"] == plan["inputs"][plan["models"][ASSETS[0]]]
                and set(saved.keys()) == set(out.keys()) == state.ADAPTER_SHAPES.keys(), "R0 export identity")
        for key, shape in state.ADAPTER_SHAPES.items():
            value, export = saved.get_tensor(key), out.get_tensor(key)
            require(value.dtype == export.dtype == torch.float32 and value.shape == shape
                    and torch.isfinite(value).all().item() and torch.equal(value, export)
                    and (shape or value.item() == 4), "R0 export mismatch")
    state._physical_state(folder, reference, {"baseline": keys}, step, mixed_r0=True)


def _r0_input(stage, policy_hash, expected):
    from mikazuki.parameter_policy_admission import fingerprint_effective_training_config

    config = stage["effective_config"]
    require(stage["admission"] == "inactive" and stage["ack"] is False and stage["policy_hash"] == policy_hash
            and config["sd3_reproducible"] is False and config["full_bf16"] is False
            and config["mixed_precision"] == "bf16" and config["seed"] == 123456
            and stage["config"] == fingerprint_effective_training_config(config), "Unexpected R0 admission or config")
    for name in (*ASSETS, "train_data_dir", "output_dir", "parameter_policy_config", "resume"):
        state._equal(config.get(name), expected.get("--" + name), "R0 effective " + name)


def _r0_semantics(evidence, step):
    state._equal(evidence["forward_semantics"], state.expected_forward(False), "R0 default attention")
    state._equal(evidence["train_state"], dict(current_step=step, current_epoch=step), "R0 train state")
    state._equal(evidence["progress"], dict(
        schema="dts.sd3.resume-progress", version=1, completed_optimizer_steps=step, current_epoch=step,
        dataloader_batches=1, gradient_accumulation_steps=1, num_processes=1), "R0 progress")


def _r0(folder, plan, dataset, hardware):
    proof, manifest = load(folder / "result.json"), load(folder / "manifest.json")
    policy_path = folder / "component-policy.json"
    policy, policy_hash = r0._read_policy(policy_path)
    reference, routes = state._reference("R1", 2)
    for key in ("execution_signature", "execution_identity"):
        del reference[key]
    require(manifest["schema"] == r0.SCHEMA and proof["schema"] == r0.EVIDENCE_SCHEMA
            and proof["version"] == manifest["version"] == r0.VERSION and proof["status"] == "pass"
            and proof["scope"] == "sd35-medium-component-mixed-bf16-adamw-r0"
            and proof["source_commit"] == plan["head"] and proof["cuda_device"] == hardware["gpu"]
            and proof["policy_hash"] == policy_hash == reference["policy_hash"]
            and proof["policy_bytes_sha256"] == digest(policy_path)
            and all(proof[k] is False for k in ("qualifies_full_bf16", "backend_qualification_eligible",
                                                "production_qualification_mutated")), "R0 identity or scope")
    common = dict(plan["models"], train_data_dir=str(dataset), parameter_policy_config=str(policy_path),
                  output_name="sd3c1-r0", max_train_steps="2", save_every_n_steps="1", save_state=True,
                  mixed_precision="bf16", optimizer_type="AdamW", network_module="networks.lora_sd3",
                  network_train_unet_only=True, network_dim="4", network_alpha="4", train_batch_size="1",
                  gradient_accumulation_steps="1", resolution="512", save_model_as="safetensors",
                  lr_scheduler="constant", seed="123456", max_data_loader_n_workers="0",
                  cache_latents=True, cache_text_encoder_outputs=True)
    options = {"--" + k: v for k, v in common.items()}
    architecture = r0._check_architecture(Path(plan["models"][ASSETS[0]]), fresh=options)
    state._equal(proof["architecture"], architecture, "R0 architecture")
    inspected = load(folder / "cpu-inputs.json")
    state._equal(inspected["architecture"], architecture, "R0 preflight")
    require(inspected["cuda_initialized"] is False and set(inspected["stages"]) == {"fresh", "resume"},
            "Invalid R0 CPU inspection")
    state._equal(inspected["token_shapes"], [[1, 77], [1, 77], [1, 256]] * 2, "R0 tokenizer shapes")
    adapters, records = [], []
    for step, stage, label in ((1, "fresh", "fresh"), (2, "resume", "resumed")):
        argv = manifest[stage + "_command"]
        require(argv[0] == "scripts/dev/sd3_train_network.py", "Wrong R0 trainer")
        expected = {**options, "--output_dir": str(folder / stage)}
        if step == 2:
            expected["--resume"] = manifest["fresh_checkpoint_dir"]
        state._equal(r0.sd3b._read_options(argv), expected, "R0 command")
        _r0_input(inspected["stages"][stage], policy_hash, expected)
        stem = f"sd3c1-r0-step{step:08}"
        path = folder / stage / (stem + "-state")
        adapter = folder / stage / (stem + ".safetensors")
        require(manifest[stage + "_checkpoint_dir"] == str(path)
                and manifest[stage + "_adapter_path"] == str(adapter), "Wrong R0 path")
        log = (folder / f"result-{stage}.log").read_text(encoding="utf-8", errors="replace")
        for marker in ("Loading states from", "All model weights loaded", "All optimizer states loaded",
                       "All scheduler states loaded", "All random states loaded"):
            require((marker in log) == (step == 2), "R0 resume log mismatch")
        evidence = r0.sd3b._checkpoint_evidence(path, step=step)
        state._equal(evidence, proof[label], "R0 saved state")
        _r0_semantics(evidence, step)
        config = r0.verify_component_checkpoint(evidence, policy=policy, policy_hash=policy_hash, expected_step=step)
        state._equal(config, reference, "R0 reference")
        _r0_checkpoint(path, adapter, step, plan, reference, routes["baseline"])
        records.append(dict(stage=stage, step=step, optimizer_tensors=len(routes["baseline"]),
                            scheduler_last_epoch=step, scheduler_count=step + 1))
        adapters.append(adapter)
    r0.compare_component_checkpoints(proof["fresh"], proof["resumed"])
    updates = r0.compare_component_adapter_weights(*adapters, policy=policy)
    state._equal(updates, proof["adapter_updates"], "R0 adapter updates")
    return dict(status="pass", mixed_precision="bf16", qualifies_full_bf16=False, records=records,
                adapter_updates=updates)


def baseline_commands(folder, plan, dataset):
    """Reconstruct every invocation from local inputs, never execute an archived command."""
    target, sha, models = folder / "r0", plan["head"], plan["models"]
    validation = ["tools/run_sd3_component_gpu_evidence.py", "--manifest", target / "manifest.json",
                  "--expected-commit", sha, "--output", target / "result.json"]
    args = {
        "prepare": ["tools/prepare_sd3_component_baseline.py", "--model", models["pretrained_model_name_or_path"],
                    "--clip-l", models["clip_l"], "--clip-g", models["clip_g"], "--t5xxl", models["t5xxl"],
                    "--data-dir", dataset, "--work-dir", target, "--cache-latents", "--cache-text-encoder-outputs"],
        "preflight": [*validation, "--preflight"],
        "inspect": ["-I", "tools/run_sd35_reproducible_baselines.py", "--inspect-r0", target / "manifest.json"],
        "d0": ["tools/run_parameter_policy_execution_gpu_matrix.py", "--expected-commit", sha,
               "--qualification-mode", "regression", "--output", folder / "d0.json"],
        "r0": validation,
    }
    return {name: dict(name=name, argv=[sys.executable, "-B", "-u", *map(str, argv)],
                       cwd=str(ROOT), gpu=name in ("d0", "r0")) for name, argv in args.items()}


def baseline_environment(hardware):
    from importlib.metadata import version

    env = hardware["environment"]
    expected = dict(env["installed_requirement_versions"], torch=env["torch_full_version"],
                    torchvision=env["torchvision_version"])
    installed = {name: version(name) for name in expected}
    state._equal(installed, expected, "Baseline packages")
    return dict(python=sys.executable, version=sys.version, packages=installed,
                requirements=_record(ROOT / "requirements.txt"))


def baseline_inputs(folder, root, plan, pins):
    # Prior tokenizer inputs must exactly match the rehashed matrix cache.
    inputs = dict(pins)
    for path, sha in plan["inputs"].items():
        if path not in pins and not Path(path).is_relative_to(root):
            inputs[path] = _record(Path(path), sha)
    for name in ("component-policy.json", "manifest.json"):
        path = folder / "r0" / name
        inputs[str(path)] = _record(path)
    return inputs


def _baseline(folder, root, plan, pins, dataset, hardware):
    summary = load(folder / "summary.json")
    require(summary["sha"] == plan["head"] and summary["tree"] == plan["tree"]
            and summary["mode"] == "both" and summary["status"] == "pass", "Stale or incomplete D0/R0")
    artifacts = {str(p.relative_to(folder)): _record(p) for p in _files(folder) if p != folder / "summary.json"}
    state._equal(summary["artifacts"], artifacts, "D0/R0 raw artifacts")
    commands = baseline_commands(folder, plan, dataset)
    state._equal([item["name"] for item in summary["commands"]], list(commands), "D0/R0 command sequence")
    state._equal(summary["environment"], baseline_environment(hardware), "D0/R0 environment")
    for item in summary["commands"]:
        state._equal(load(folder / (item["name"] + ".command.json")), item, "D0/R0 command")
        expected = commands[item["name"]]
        state._equal(item, dict(**expected, code=0, seconds=item["seconds"]), "D0/R0 invocation")
        require(type(item["seconds"]) in (float, int) and item["seconds"] > 0, "Invalid baseline duration")
    inputs = baseline_inputs(folder, root, plan, pins)
    for phase in ("before", "after"):
        state._equal(load(folder / f"inputs-{phase}.json"), inputs, "R0 asset identity")
    checks = dict(d0=_d0(load(folder / "d0.json"), plan["head"], hardware),
                  r0=_r0(folder / "r0", plan, dataset, hardware))
    state._equal(summary["checks"], checks, "D0/R0 checks")
    return checks


def _cases(root, result):
    require(result["schema"] == "dts.sd35-stability.v2" and result["control_passed"] is True
            and result["qualification"] == "pending" and result["promotion_eligible"] is False
            and set(result["cases"]) == {case.name for case in matrix()}, "Incomplete production matrix")
    rows, default_exact = {}, True
    for case in matrix():
        ref = {r.profile: r for r in (R1, R2)}[case.profile]
        enabled = case.backend == "math"
        row = result["cases"][case.name]
        outcome = classify(case, row["metrics"])
        require(outcome == row["outcome"] and set(row["runs"]) == set(case.roles)
                and (not enabled or outcome == "exact"), "Inexact or incomplete production case")
        if not enabled:
            default_exact &= outcome == "exact"
        parent = row["states"]["A1"]
        manifest, _ = state._reference(case.profile, case.boundary * 2, reproducible=enabled)
        state._equal(parent["manifest"], manifest, "production execution identity")
        state._equal(parent["optimizer_parameters"], dict(ref.optimizer_parameters), "optimizer ownership")
        semantics = load(case.state(root, "A", 1) / "dts_sd3_forward_semantics.json")
        require(semantics["version"] == (2 if enabled else 1)
                and semantics.get("mmdit_sdpa") == ("math" if enabled else None), "SD3 forward semantics")
        runs = {}
        for role, run in row["runs"].items():
            trace = run["trace"]
            final = row["states"][role + "2"]
            require(trace["sd3_reproducible"] is enabled and run["cuda_bf16_pairs"] == 526
                    and final["resume_source_checkpoint_id"] == (parent["checkpoint_id"] if role in "CD" else None),
                    "Wrong attention mode, BF16 audit or resume parent")
            runs[role] = dict(checkpoint_id=final["checkpoint_id"], parent_id=final["resume_source_checkpoint_id"],
                              step=final["step"], kernels=trace["kernels"], cuda_bf16_pairs=run["cuda_bf16_pairs"],
                              tensor_data_sha256=final["tensor_data_sha256"], input_sha256=state._signature(trace["inputs"]))
        rows[case.name] = dict(
            case_id=ref.case_id if enabled else None, outcome=outcome, sd3_reproducible=enabled,
            order=parent["order"], policy_hash=manifest["policy_hash"], optimizer_parameters=parent["optimizer_parameters"],
            topology=manifest["runtime_topology_fingerprint"], execution_identity=manifest["execution_identity"],
            execution_signature=manifest["execution_signature"], forward_semantics=semantics,
            checkpoint_id=parent["checkpoint_id"], resume_step=parent["step"], runs=runs,
            comparisons_sha256=state._signature(row["metrics"]),
        )
    require(result["default_exact"] is default_exact, "Default drift omitted")
    return rows


def candidate(root: Path, baseline: Path, assets: Path, sha: str) -> dict:
    """Recompute every case. A successful return only prepares evidence for review."""
    _check_head(sha)
    require(not root.is_relative_to(baseline) and not baseline.is_relative_to(root)
            and not assets.is_relative_to(root) and not assets.is_relative_to(baseline), "Overlapping inputs")
    files = tuple(_files(root))
    pins = load(assets)
    plan, dataset = _plan(root, sha, pins)
    hardware = load(root / "environment.json")
    checks = _baseline(baseline, root, plan, pins, dataset, hardware)
    result = stability.review(root, plan)
    state._equal(load(root / "result.json"), result, "matrix replay")
    cases = _cases(root, result)
    sources = dict(assets=digest(assets), baseline=digest(baseline / "summary.json"),
                   d0=digest(baseline / "d0.json"), r0=digest(baseline / "r0/result.json"),
                   plan=digest(root / "plan.json"), matrix=digest(root / "result.json"))
    inventory = {path.relative_to(root).as_posix(): digest(path) for path in files if path.suffix == ".json"}
    inputs = {key: plan["inputs"][value] for key, value in plan["models"].items()}
    for path, value in plan["inputs"].items():
        p = Path(path)
        if path in pins:
            continue
        if p.is_relative_to(root):
            key = p.relative_to(root).as_posix()
        else:
            cache, = [name for name in stability.TOKENIZERS if "models--" + name in p.parts]
            key = "/".join(p.parts[p.parts.index("models--" + cache):])
        inputs[key] = value
    _check_head(sha)
    return dict(
        schema="dts.sd35-reproducible-qualification.v1", head=sha, tree=plan["tree"],
        scope="sd35-medium-component-full-bf16-mmdit-math", qualification="pending",
        independent_review_required=True, promotion_eligible=False, production_qualification_mutated=False,
        remaining_checks=["windows_cpu", "linux_cpu", "throughput_and_memory", "failure_paths", "independent_review"],
        sd3_reproducible=True, default_in_scope=False, default_exact=result["default_exact"],
        hardware=hardware, sources_sha256=sources, matrix_records_sha256=inventory, inputs_sha256=inputs,
        baselines=checks, cases=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--matrix-dir", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--assets", required=True)
    parser.add_argument("--output", help="New JSON file outside the repository and input directories")
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    root = _outside_repo(args.matrix_dir, name="matrix")
    baseline = _outside_repo(args.baseline_dir, name="D0/R0")
    pins = _outside_repo(args.assets, name="trusted inventory")
    output = _outside_repo(args.output, name="candidate") if args.output else None
    if output and (output.exists() or output.is_relative_to(root) or output.is_relative_to(baseline)):
        parser.error("Use a new output path outside the evidence directories")
    try:
        report = candidate(root, baseline, pins, args.expected_commit)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, IndexError) as exc:
        parser.exit(1, f"Rejected SD3.5 qualification evidence: {exc}\n")
    if output:
        stability.save(output, report)
        print("Independent review required. Qualification pending. Default excluded.", output)
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
