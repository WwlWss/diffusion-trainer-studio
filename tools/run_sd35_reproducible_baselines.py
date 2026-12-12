"""Collect D0 and mixed-BF16 R0 on the clean SD3.5 matrix revision, in fresh processes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def inspect_r0(manifest):
    """CPU-only check of the actual CLI, admission snapshots and all three tokenizers."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(ROOT / "scripts/dev"))
    from tools import run_sd3_component_gpu_evidence as r0
    from library import dts_parameter_policy_bridge as bridge
    import sd3_train_network as production
    import torch

    manifest = manifest.resolve(strict=True)
    if ROOT in manifest.parents:
        raise RuntimeError("R0 inputs must be external")
    payload = json.loads(manifest.read_bytes())
    inputs = r0.validate_manifest(payload)
    architecture = r0._check_architecture(inputs["base_model"], fresh=inputs["fresh"])
    parser = production.setup_parser()
    proof = {"architecture": architecture, "stages": {}, "scope": "CPU input inspection only"}
    for stage in ("fresh", "resume"):
        args = parser.parse_args(payload[stage + "_command"][1:])
        production.train_util.verify_command_line_training_args(args)
        args = production.train_util.read_config_from_file(args, parser)
        intent = production.train_network.extract_direct_trainer_admission_intent(args)
        bridge.preflight_component_runtime_booleans(args=args, train_type="sd3-lora")
        production.train_util.verify_training_args(args, parameter_policy_runtime_enabled=True)
        snap = bridge.preflight_direct_trainer_admission(
            policy_path=args.parameter_policy_config, train_type="sd3-lora",
            effective_config=vars(args), admission_intent=intent,
        )
        if (snap.admission.status != "inactive" or snap.experimental_ack or args.full_bf16 or args.sd3_reproducible
                or args.mixed_precision != "bf16" or snap.policy_hash != inputs["policy_hash"]):
            raise RuntimeError(f"{stage} mixed-BF16 admission mismatch: {snap.admission}")
        proof["stages"][stage] = {"admission": snap.admission.status, "ack": snap.experimental_ack,
                                  "policy_hash": snap.policy_hash, "config": snap.effective_config_fingerprint,
                                  "effective_config": vars(args)}

    strategy = production.strategy_sd3.Sd3TokenizeStrategy()
    tokens = strategy.tokenize("offline tokenizer check")
    proof["token_shapes"] = [list(t.shape) for t in tokens]
    if torch.cuda.is_initialized() or any(t.device.type != "cpu" for t in tokens):
        raise RuntimeError("Unexpected GPU activity in host-only check")
    proof["cuda_initialized"] = False
    with (manifest.parent / "cpu-inputs.json").open("x", encoding="utf-8") as file:
        json.dump(proof, file, indent=2)


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      WANDB_MODE="disabled", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    if len(sys.argv) == 3 and sys.argv[1] == "--inspect-r0":
        inspect_r0(Path(sys.argv[2]))
        return

    from tools import qualify_sd35_reproducible as review
    from tools.run_sd35_stability_matrix import load, save, require, _check_head, _outside_repo

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--matrix-dir", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--assets", required=True)
    args = parser.parse_args()
    sha = args.expected_commit
    _check_head(sha)
    root = _outside_repo(args.matrix_dir, name="matrix")
    folder = _outside_repo(args.baseline_dir, name="new baseline")
    inventory = _outside_repo(args.assets, name="trusted inventory")
    require(not folder.exists() and not folder.is_relative_to(root) and not inventory.is_relative_to(root),
            "Use separate matrix, baseline and trusted inventory paths")
    pins = load(inventory)
    plan, dataset = review._plan(root, sha, pins)
    hw = load(root / "environment.json")
    environment = review.baseline_environment(hw)
    folder.mkdir(parents=True)
    commands = []
    for name, command in review.baseline_commands(folder, plan, dataset).items():
        _check_head(sha)
        env = dict(os.environ)
        if not command["gpu"]:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        print("Running", name, flush=True)
        start = time.monotonic()
        with (folder / (name + ".log")).open("xb") as log:
            proc = subprocess.run(command["argv"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        record = dict(**command, code=proc.returncode, seconds=time.monotonic() - start)
        save(folder / (name + ".command.json"), record)
        commands.append(record)
        require(proc.returncode == 0, f"{name} failed. Inspect {folder / (name + '.log')}")
        _check_head(sha)
        if name == "inspect":
            before = review.baseline_inputs(folder, root, plan, pins)
            save(folder / "inputs-before.json", before)
        if name == "d0":
            review._d0(load(folder / "d0.json"), sha, hw)
    require(review._plan(root, sha, load(inventory)) == (plan, dataset) and load(inventory) == pins,
            "Asset or matrix plan changed")
    after = review.baseline_inputs(folder, root, plan, pins)
    save(folder / "inputs-after.json", after)
    require(before == after, "Baseline inputs changed")
    checks = dict(d0=review._d0(load(folder / "d0.json"), sha, hw),
                  r0=review._r0(folder / "r0", plan, dataset, hw))
    artifacts = {str(p.relative_to(folder)): review._record(p) for p in review._files(folder)}
    _check_head(sha)
    save(folder / "summary.json", dict(sha=sha, tree=plan["tree"], mode="both", status="pass", checks=checks,
                                       environment=environment, commands=commands, artifacts=artifacts))
    print("Verified D0 and R0", sha, flush=True)


if __name__ == "__main__":
    main()
