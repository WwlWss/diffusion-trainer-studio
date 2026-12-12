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


def _d0_steps(cid, phases, bundle, sha):
    first, second = (phase["details"] for phase in phases)
    accumulation = 1 if ":accum1:" in cid else 2
    for i, detail in enumerate((first, second), 1):
        step = detail["step"]
        state._equal(detail["accelerator"], dict(device="cuda", distributed_type="NO", num_processes=1),
                     "D0 accelerator")
        state._equal([step["logical_step"], step["accumulation_steps"]], [i, accumulation], "D0 optimizer step")
        state._equal([m["sync_gradients"] for m in step["microsteps"]],
                     [False] * (accumulation - 1) + [True], "D0 accumulation")
        require(detail["evidence_bundle_id"] == bundle and detail["optimizer_qualification_eligible"] is False
                and step["before"]["optimizer"] != step["after"]["optimizer"], "D0 optimizer update")
    handoff, restored = first["handoff"], second["restored"]
    fields = {"model", "optimizer", "scheduler"}
    if cid in d0.MUON_FULL_BF16_CASE_IDS:
        fields.add("muon_path")
    if cid in d0.MUON_ADAMW_FALLBACK_FULL_BF16_CASE_IDS:
        fields.update(("muon", "adamw_fallback", "profile_parameters", "scheduler_children"))
    require(handoff["case_id"] == cid and handoff["commit"] == sha and handoff["evidence_bundle_id"] == bundle
            and first["trainable_dtypes"] == ["torch.bfloat16"] and set(restored) == fields, "Invalid D0 handoff")
    state._equal(restored, {key: handoff[key] for key in fields}, "D0 resume mismatch")
    state._equal(first["step"]["after"], second["step"]["before"], "D0 step mismatch")
    for name in ("optimizer", "scheduler"):
        state._equal(handoff[name], first["step"]["after"][name], "D0 saved " + name)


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
    probe = rows[1]["phases"][0]["details"]
    require(probe["trainable_dtypes_before_prepare"] == probe["trainable_dtypes_after_prepare"] == ["torch.bfloat16"],
            "Missing D0 BF16 Session probe")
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
    opt, sch = [torch.load(folder / name, map_location="cpu", weights_only=True)
                for name in ("optimizer.bin", "scheduler.bin")]
    for saved in (opt, sch):
        require(saved["topology_fingerprint"] == reference["runtime_topology_fingerprint"]
                and set(saved["children"]) == {"baseline"}, "R0 topology")
        child = saved["children"]["baseline"]
        require(child["optimizer_type"] == "AdamW" and
                child["topology_fingerprint"] == reference["optimizers"][0]["topology_fingerprint"], "R0 owner")
    inner = sch["children"]["baseline"]["state_dict"]
    state._equal([sch["last_epoch"], sch["step_count"], inner["last_epoch"], inner["_step_count"]],
                 [step, step + 1, step, step + 1], "R0 scheduler")
    adam = opt["children"]["baseline"]["state_dict"]
    group, = adam["param_groups"]
    state._equal(group["params"], list(range(len(keys))), "R0 ordered parameters")
    require(set(adam["state"]) == set(group["params"]), "Incomplete R0 AdamW state")
    for idx, name in enumerate(keys):
        row = adam["state"][idx]
        require(row["step"].item() == step and row["step"].dtype == torch.float32, "R0 AdamW step")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = row[key]
            require(moment.dtype == torch.float32 and moment.shape == state.ADAPTER_SHAPES[name]
                    and torch.isfinite(moment).all().item(), "R0 AdamW moment")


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
    state._equal(load(folder / "cpu-inputs.json")["architecture"], architecture, "R0 preflight")
    adapters, records = [], []
    for step, stage, label in ((1, "fresh", "fresh"), (2, "resume", "resumed")):
        argv = manifest[stage + "_command"]
        require(argv[0] == "scripts/dev/sd3_train_network.py", "Wrong R0 trainer")
        expected = {**options, "--output_dir": str(folder / stage)}
        if step == 2:
            expected["--resume"] = manifest["fresh_checkpoint_dir"]
        state._equal(r0.sd3b._read_options(argv), expected, "R0 command")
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


def _baseline(folder, root, plan, pins, dataset, hardware):
    summary = load(folder / "summary.json")
    require(summary["sha"] == plan["head"] and summary["tree"] == plan["tree"]
            and summary["mode"] == "both" and summary["status"] == "pass", "Stale or incomplete D0/R0")
    artifacts = {str(p.relative_to(folder)): _record(p) for p in _files(folder) if p != folder / "summary.json"}
    state._equal(summary["artifacts"], artifacts, "D0/R0 raw artifacts")
    require([item["name"] for item in summary["commands"]] == ["prepare", "preflight", "inspect", "d0", "r0"],
            "Missing D0/R0 commands")
    for item in summary["commands"]:
        state._equal(load(folder / (item["name"] + ".command.json")), item, "D0/R0 command")
        require(type(item["code"]) is int and item["code"] == 0, "Failed baseline command")
        if item["name"] in ("d0", "r0"):
            argv = item["argv"]
            require(item["gpu"] is True and argv.count("--expected-commit") == 1
                    and argv[argv.index("--expected-commit") + 1] == plan["head"], "Wrong baseline revision")
    # Prior tokenizer inputs must exactly match the rehashed matrix cache.
    inputs = dict(pins)
    for path, sha in plan["inputs"].items():
        if path not in pins and not Path(path).is_relative_to(root):
            inputs[path] = _record(Path(path), sha)
    for name in ("component-policy.json", "manifest.json"):
        path = folder / "r0" / name
        inputs[str(path)] = _record(path)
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
        remaining_checks=["windows_cpu", "linux_cpu", "independent_review"],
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
