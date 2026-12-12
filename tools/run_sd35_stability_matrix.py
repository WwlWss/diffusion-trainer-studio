"""Generate, run and independently recheck the offline SD3.5 Medium stability matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mikazuki.sd3_full_bf16_scope import sd3_full_bf16_asset_blockers
from tools.parameter_policy_gpu_qualification_environment import (
    qualification_environment_snapshot, validate_qualification_environment_snapshot,
)
from tools.run_sd3_runtime_gpu_evidence import _check_head, _git, _outside_repo
from tools.sd35_stability_plan import (
    ASSETS, check_log, check_trace, classify, expected_order, matrix,
    policy_text, require, worker_command,
)

SCHEMA = "dts.sd35-stability.v2"
TOKENIZERS = ("openai--clip-vit-large-patch14", "laion--CLIP-ViT-bigG-14-laion2B-39B-b160k",
              "google--t5-v1_1-xxl")


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"Duplicate field in {path.name}")
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def digest(path):
    stat = path.stat()
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    current = path.stat()
    require((stat.st_size, stat.st_mtime_ns) == (current.st_size, current.st_mtime_ns),
            f"File changed while hashing: {path}")
    return value


def staged_inputs(root):
    data = root / "data"
    files = []
    for profile, repeats in (("R1", 1), ("R2", 2)):
        images = list((data / profile / f"{repeats}_smoke").glob("*.png"))
        require(len(images) == 1, "Expected a single PNG in each reference dataset")
        files.extend(images)
    require(digest(files[0]) == digest(files[1]), "Reference PNGs differ")
    four = data / "four" / "1_smoke"
    photos = sorted(four.glob("*.jpg"))
    require(len(photos) == 4 and len({digest(p) for p in photos}) == 4, "Need four distinct JPEGs")
    captions = [p.with_suffix(".txt") for p in photos]
    require(all(p.read_text(encoding="utf-8").strip() for p in captions), "Empty four-image caption")
    files.extend(photos + captions)
    require(set(files) == {p for p in data.rglob("*") if p.is_file()}, "Unexpected data files")
    for profile in ("R1", "R2"):
        policy = root / (profile + ".json")
        require(policy.read_bytes() == policy_text(profile).encode(), "Reference policy mismatch")
        files.append(policy)
    return files


def fingerprint(root, models):
    from huggingface_hub.constants import HF_HUB_CACHE

    require(set(models) == set(ASSETS), "Missing explicit model or text encoder")
    blockers = sd3_full_bf16_asset_blockers(models)
    require(not blockers, str(blockers))
    paths = [Path(models[k]) for k in ASSETS]
    require(all(p.is_absolute() and p.is_file() for p in paths), "Invalid model file")
    paths.extend(staged_inputs(root))
    for name in TOKENIZERS:
        cache = Path(HF_HUB_CACHE) / ("models--" + name)
        ref = cache / "refs" / "main"
        folder = cache / "snapshots" / ref.read_text(encoding="utf-8").strip()
        require(folder.is_dir(), f"Missing local tokenizer snapshot {folder}")
        paths.append(ref)
        paths.extend(p for p in folder.rglob("*") if p.is_file())
    return {str(p): digest(p) for p in paths}


def prepare(root, args):
    models = dict(zip(ASSETS, (str(p.expanduser().resolve(strict=True)) for p in
                               (args.model, args.clip_l, args.clip_g, args.t5xxl)), strict=True))
    single = args.single.resolve(strict=True)
    multi = args.four.resolve(strict=True)
    require(single.suffix == ".png" and single.is_file() and multi.is_dir(), "Expected PNG and JPEG folder")
    root.mkdir(parents=True, exist_ok=False)
    for profile, count in (("R1", 1), ("R2", 2)):
        path = root / "data" / profile / f"{count}_smoke"
        path.mkdir(parents=True)
        shutil.copyfile(single, path / single.name)
        (root / (profile + ".json")).write_bytes(policy_text(profile).encode())
    path = root / "data" / "four" / "1_smoke"
    path.mkdir(parents=True)
    for image in sorted(multi.glob("*.jpg")):
        for p in (image, image.with_suffix(".txt")):
            shutil.copyfile(p, path / p.name)
    return models


def specification(root, sha, models):
    _check_head(sha)
    return dict(schema=SCHEMA, head=sha, tree=_git("rev-parse", "HEAD^{tree}"),
                models=models, inputs=fingerprint(root, models),
                cases={case.name: list(case.roles) for case in matrix()},
                qualification="pending", promotion_eligible=False)


def verify_inputs(root, sha):
    saved = load(root / "plan.json")
    require(saved == specification(root, sha, saved["models"]), "Candidate, plan or assets changed")
    return saved


def recorded_files(root, case, role):
    folder = root / case.name
    files = [folder / (role + suffix) for suffix in (".trace.json", ".log")]
    files.extend(p for p in (folder / role).rglob("*") if p.is_file())
    return {p.relative_to(folder).as_posix(): digest(p) for p in files}


def run_role(root, plan, case, role):
    _check_head(plan["head"])
    folder = root / case.name
    folder.mkdir(exist_ok=True)
    record = folder / (role + ".json")
    args = worker_command(root, case, role, plan["models"])
    if record.exists():
        check_record(root, plan, case, role)
        return
    require(not (folder / role).exists(), "Existing unverified training output")
    print(f"{case.name} {role} starting", flush=True)
    start = time.monotonic()
    with (folder / (role + ".log")).open("xb") as log:
        result = subprocess.run([*args, "--experimental_full_bf16_ack"], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    _check_head(plan["head"])
    require(result.returncode == 0, f"{case.name} {role} failed, see {log.name}")
    # No portable job config or reusable acknowledgement is exported.
    save(record, dict(head=plan["head"], tree=plan["tree"], role=role, args=args, code=result.returncode,
                      seconds=round(time.monotonic() - start, 3), files=recorded_files(root, case, role)))


def check_record(root, plan, case, role):
    data = load(root / case.name / (role + ".json"))
    require(data["head"] == plan["head"] and data["tree"] == plan["tree"] and data["role"] == role
            and data["code"] == 0 and data["args"] == worker_command(root, case, role, plan["models"]),
            f"{case.name} {role} execution record mismatch")
    require(data["files"] == recorded_files(root, case, role), f"{case.name} {role} modified evidence")
    return data


def audit_case(root, plan, case):
    from tools.sd35_stability_metrics import check_final_buffers, compare_runs
    from tools.sd35_stability_state import inspect_state

    folder = root / case.name
    order_hash, expected = expected_order(case, root)
    states, roles, paths = {}, {}, {}
    ids = set()
    model_hash = plan["inputs"][plan["models"]["pretrained_model_name_or_path"]]
    policy_hash = plan["inputs"][str(root / (case.profile + ".json"))]
    for role in case.roles:
        record = check_record(root, plan, case, role)
        resumed = role in ("C", "D")
        offset = case.batches if resumed else 0
        trace = load(folder / (role + ".trace.json"))
        check_trace(trace, case=case, samples=expected[offset:])
        if role == "A":
            reference = trace["inputs"]
        require(trace["inputs"] == reference[offset:], f"{case.name} {role} input mismatch")
        parent = "A" if resumed else role
        paths[role] = (case.state(root, parent, 1), case.state(root, role, 2))
        for epoch in ((2,) if resumed else (1, 2)):
            row = inspect_state(case.state(root, role, epoch), profile=case.profile,
                                reproducible=case.backend == "math",
                                step=case.boundary * epoch, epoch=epoch, batches=case.batches, seed=case.seed,
                                policy_hash=policy_hash, parent_id=states["A1"]["checkpoint_id"] if resumed else None)
            require(row["source_commit"] == plan["head"] and row["base_model_sha256"] == model_hash
                    and row["order"]["order_sha256"] == order_hash
                    and row["manifest"]["scheduler_identity"]["max_train_steps"] == case.boundary * 2,
                    f"{case.name} {role} checkpoint identity mismatch")
            require(row["checkpoint_id"] not in ids, "Reused checkpoint ID")
            ids.add(row["checkpoint_id"])
            states[role + str(epoch)] = row
            require(row["manifest"] == states["A1"]["manifest"], "Inconsistent profile topology")
            require(row["rng"] == states[f"A{epoch}"]["rng"], f"{case.name} {role} RNG state drift")
        final = inspect_state(folder / role / (case.output_name + "-state"), profile=case.profile,
                              reproducible=case.backend == "math",
                              step=case.boundary * 2, epoch=2, batches=case.batches, seed=case.seed,
                              policy_hash=policy_hash, parent_id=states["A1"]["checkpoint_id"] if resumed else None)
        for field in ("source_commit", "base_model_sha256", "order", "manifest", "tensor_data_sha256", "rng"):
            require(final[field] == states[role + "2"][field], f"Final and step exports disagree: {field}")
        check_final_buffers(paths[role][1], folder / role / (case.output_name + "-state"))
        require(final["checkpoint_id"] not in ids, "Duplicate final state identifier")
        ids.add(final["checkpoint_id"])
        states[role + "_final"] = final
        evidence = check_log((folder / (role + ".log")).read_text(encoding="utf-8"),
                             case=case, resumed=resumed, manifest=states["A1"]["manifest"])
        roles[role] = dict(**evidence, trace=trace, wall_seconds=record["seconds"])
    metrics = compare_runs(paths)
    return dict(states=states, runs=roles, metrics=metrics, outcome=classify(case, metrics))


def gpu_environment():
    import torch

    require(torch.cuda.device_count() == 1 and int(os.getenv("WORLD_SIZE", "1")) == 1,
            "Expose exactly one CUDA device and one process")
    environment = qualification_environment_snapshot(repo_root=ROOT, torch_module=torch, require_muon=True)
    validate_qualification_environment_snapshot(environment, require_muon=True)
    return dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, environment=environment)


def run_matrix(root, plan):
    # Release the probe's CUDA context before the memory-intensive training process.
    hardware = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", "from tools.run_sd35_stability_matrix import gpu_environment; "
         "import json; print(json.dumps(gpu_environment()))"], cwd=ROOT,
    ))
    device = root / "environment.json"
    if not device.exists():
        save(device, hardware)
    require(load(device) == hardware, "Different qualification environment")
    for case in matrix():
        for role in case.roles:
            run_role(root, plan, case, role)
        report = audit_case(root, plan, case)
        target = root / case.name / "audit.json"
        if not target.exists():
            save(target, report)
        print(case.name, report["outcome"], flush=True)
    require(verify_inputs(root, plan["head"]) == plan, "Plan changed during training")


def review(root, plan):
    env = load(root / "environment.json")
    validate_qualification_environment_snapshot(env["environment"], require_muon=True)
    require(env["environment"]["requirements_sha256"] == digest(ROOT / "requirements.txt"),
            "Qualification requirements changed")
    results, ids = {}, set()
    for case in matrix():
        result = audit_case(root, plan, case)
        require(result == load(root / case.name / "audit.json"), f"{case.name} stored audit mismatch")
        for item in result["states"].values():
            require(item["checkpoint_id"] not in ids, "Duplicate matrix checkpoint ID")
            ids.add(item["checkpoint_id"])
        results[case.name] = result
    for case in matrix():
        if case.backend == "math":
            other = results[case.name.removesuffix("-math") + "-default"]
            for key, state in results[case.name]["states"].items():
                require(state["rng"] == other["states"][key]["rng"], "RNG state drift across attention modes")
            for role, data in results[case.name]["runs"].items():
                require(data["trace"]["inputs"] == other["runs"][role]["trace"]["inputs"],
                        "MATH and default controls did not receive identical inputs")
    _check_head(plan["head"])
    return dict(schema=SCHEMA, head=plan["head"], tree=plan["tree"], hardware=env,
                promotion_eligible=False, qualification="pending", cases=results,
                control_passed=all(row["outcome"] != "control_failed" for row in results.values()),
                default_exact=all(results[c.name]["outcome"] == "exact" for c in matrix() if c.backend == "default"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--work-dir", required=True)
    for option in ("model", "clip-l", "clip-g", "t5xxl", "single", "four"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--experimental-full-bf16-ack", action="store_true")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      WANDB_MODE="disabled", PYTHONNOUSERSITE="1", PYTHONUTF8="1",
                      PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
    root = _outside_repo(args.work_dir, name="SD3.5 stability matrix")
    sha = args.expected_commit
    _check_head(sha)
    if args.action == "prepare":
        if not all((args.model, args.clip_l, args.clip_g, args.t5xxl, args.single, args.four)):
            parser.error("prepare needs --model --clip-l --clip-g --t5xxl --single --four")
        plan = specification(root, sha, prepare(root, args))
        save(root / "plan.json", plan)
        print("Prepared", len(plan["cases"]), "cases, no training")
        return
    plan = verify_inputs(root, sha)
    if args.action == "run":
        if not args.experimental_full_bf16_ack:
            parser.error("run needs a new --experimental-full-bf16-ack for this matrix")
        run_matrix(root, plan)
    result = review(root, plan)
    if args.action == "run":
        save(root / "result.json", result)
    else:
        require(load(root / "result.json") == result, "Matrix result mismatch")
    print("Verified", sha, "control_passed", result["control_passed"], "default_exact", result["default_exact"])
    if not result["control_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
