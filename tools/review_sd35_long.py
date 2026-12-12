"""Recheck trusted, local SD3.5 long-run archives on CPU. Never authorizes a training job."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mikazuki.sd35_reproducible_qualification import R1, R2
from tools import sd35_stability_state as state
from tools.run_sd35_stability_matrix import _outside_repo, digest, fingerprint, load, save
from tools.sd35_stability_plan import Case, check_log, check_trace, expected_order, require


# This review covers exactly the previously exercised training commit.
# The reviewer can run at a later commit. It does not qualify its own checkout.
HEAD = "8d857ec57bb34e4116c571177cc090e34a72f106"
TREE = "d1572091988c19426a2fdf0928d094f2d91c9fa6"
QG7 = "dc4b420931f5084f441539fbbc1193170fccdec25a9aaebbef0878fde0d15c7a"
CRITERIA = "8ee64073a5ea0c60234647c35aea07e1f5af16ea0bf73659eb27c2fedc332590"
PLAN = "5231c73c4de2775eb97afc04e2aec485004a732a3c102ef5b6c36a5ec54ccfbe"
RUNS = (("A", 0, None), ("B", 64, "A"), ("C", 96, "B"))
TARGET = 128
INTERVAL = 32
SEED = 123456


def _recorded_path(root: Path, key: str) -> Path:
    path = root / key
    require(path.resolve().is_relative_to(root) and path.is_file() and not path.is_symlink(),
            f"Invalid archive member {key}")
    return path


def _prior(archive):
    manifest = archive / "manifest.json"
    require(digest(manifest) == QG7, "Unexpected QG-7 archive")
    previous = load(manifest)
    for key, expected in previous["files"].items():
        require(digest(_recorded_path(archive, key)) == expected, f"Changed QG-7 evidence {key}")
    require(previous["head"] == HEAD and previous["tree"] == TREE and previous["checks"] == "verified",
            "Wrong training revision")
    candidate = load(archive / f"candidate-{HEAD[:7]}.json")
    require(candidate["default_in_scope"] is False and candidate["promotion_eligible"] is False
            and candidate["qualification"] == "pending", "Unexpected prior release status")
    for ref in (R1, R2):
        row = candidate["cases"][ref.profile + "-single-123456-math"]
        require(row["case_id"] == ref.case_id and row["outcome"] == "exact",
                "Reference case no longer matches")
    return archive / f"gpu-{HEAD[:7]}"


def _protocol(root, source):
    folder = root / "long"
    require(digest(root / "criteria.json") == CRITERIA and digest(folder / "plan.json") == PLAN,
            "Protocol or plan changed")
    plan = load(folder / "plan.json")
    state._equal(load(folder / "complete.json"), dict(head=HEAD, tree=TREE, plan=PLAN), "completion")
    require(plan["head"] == HEAD and plan["tree"] == TREE and plan["qg7_manifest"] == QG7
            and plan["criteria_sha256"] == CRITERIA and digest(root / "longrun.py") == plan["runner"],
            "Wrong candidate, protocol or runner")
    prior = load(source / "plan.json")
    state._equal(plan["inputs"], prior["inputs"], "long-run inputs")
    state._equal(fingerprint(source, prior["models"]), plan["inputs"], "models, encoders or data")
    return plan, prior["models"]


def _loss_summary(values, accumulation):
    require(len(values) == TARGET * accumulation, "Incomplete continuous loss trajectory")
    require(all(type(x) is float and math.isfinite(x) and x >= 0 for x in values), "Invalid microbatch loss")
    width = INTERVAL * accumulation
    means = [statistics.fmean(values[i:i+width]) for i in range(0, len(values), width)]
    require(means[0] > 0, "Invalid initial loss")
    return dict(interval_means=means, last_first_ratio=means[-1] / means[0],
                passed=means[-1] <= 1.5 * means[0])


def _check_trace(trace, case, samples, start, reference):
    offset = start * case.accumulation
    check_trace(trace, case=case, samples=samples[offset:])
    require(trace.get("sd3_reproducible") is True and trace["backend"] == "math", "Not math SDPA")
    for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
        require(type(trace[key]) is int, "Invalid memory counter")
    if start:
        for field in ("inputs", "losses", "samples"):
            state._equal(trace[field], reference[field][offset:], "Resume drift in " + field)


def _run_record(folder, run):
    role = run["role"]
    state._equal(load(folder / (role + ".command.json")), run, "trainer command")
    result = load(folder / (role + ".result.json"))
    log, trace = folder / (role + ".log"), folder / (role + ".trace.json")
    require(type(result["exit"]) is int and result["exit"] == 0 and result["head"] == HEAD
            and result["log_sha256"] == digest(log) and result["trace_sha256"] == digest(trace),
            f"Incomplete or changed process {role}")
    return log.read_text(encoding="utf-8"), load(trace)


def _compare(row, original, current, baseline):
    from tools.sd35_stability_metrics import check_final_buffers

    for key in ("step", "epoch", "rng", "manifest", "tensor_data_sha256", "order"):
        state._equal(row[key], original[key], f"Checkpoint drift in {key}")
    check_final_buffers(baseline, current)


def _updates(first, second):
    from tools.sd35_stability_metrics import _measure, _read

    delta = _measure(_read(first), _read(second), update=second.name)
    return {name: stats["effective_frobenius"] for name, stats in delta["components"].items()}


def _profile(root, source, plan, models, ref, ids, independent):
    case = Case(ref.profile, SEED, "math", True)
    folder = root / "long" / case.profile
    epochs = TARGET // case.boundary
    order, samples = expected_order(case, source, epochs=epochs)
    model = plan["inputs"][models["pretrained_model_name_or_path"]]
    policy = digest(source / (case.profile + ".json"))
    states, paths, peaks, comparisons, updates = {}, {}, {}, [], {}
    traces = {}
    require(len(independent["states"]) == 10, "Incomplete independent states")
    for role, start, parent in RUNS:
        command = plan["runs"][case.profile + role]
        log, trace = _run_record(folder, command)
        traces[role] = trace
        if not start:
            reference = trace
        _check_trace(trace, case, samples, start, reference)
        peaks[role] = trace["peak_reserved_bytes"]
        parent_key = (parent, start)
        parent_id = states[parent_key]["checkpoint_id"] if parent else None
        previous = paths.get(parent_key)
        for step in [*range(start + INTERVAL, TARGET + 1, INTERVAL), None]:
            final = step is None
            name = case.output_name + ("" if final else f"-step{step:08}") + "-state"
            path = folder / role / name
            actual = TARGET if final else step
            row = state.inspect_state(
                path, profile=case.profile, step=actual, epoch=actual // case.boundary,
                batches=case.batches, seed=SEED, policy_hash=policy, parent_id=parent_id,
                reproducible=True, long_run=True,
            )
            require(row["source_commit"] == HEAD and row["base_model_sha256"] == model
                    and row["order"]["order_sha256"] == order, f"Source mismatch {name}")
            state._equal(row["optimizer_parameters"], dict(ref.optimizer_parameters), "optimizer assignments")
            require(row["checkpoint_id"] not in ids, "Reused checkpoint ID")
            ids.add(row["checkpoint_id"])
            _crosscheck_record(independent["states"][role + ("final" if final else str(step))], row)
            if final:
                _compare(row, states[role, TARGET], path, paths[role, TARGET])
                continue
            if previous is not None:
                updates[role + str(step)] = _updates(previous, path)
            previous = path
            for other in "AB":
                if (other, step) in states:
                    _compare(row, states[other, step], path, paths[other, step])
                    comparisons.append(other + role + str(step))
            states[role, step], paths[role, step] = row, path
        check_log(log, case=case, resumed=bool(start), manifest=states[role, TARGET]["manifest"],
                  epochs=epochs, completed_epochs=start // case.boundary)
        require("sd3_reproducible enabled" in log, "Missing production math selection")
    require(comparisons == ["AB96", "AB128", "AC128", "BC128"], "Incomplete overlap")
    _independent_profile(independent, ref, traces)
    losses = _loss_summary(reference["losses"], case.accumulation)
    peak = max(peaks.values())
    return dict(case_id=ref.case_id, steps=TARGET, epochs=epochs, losses=losses,
                updates=updates, comparisons=comparisons, final_copies_checked=3,
                peak_reserved_bytes=peak, memory_passed=peak <= 15.5 * 2**30,
                tensor_data_sha256=states["A", TARGET]["tensor_data_sha256"])


def _pair_checks(rows, expected):
    state._equal(sorted(rows), sorted(expected), "independent comparisons")
    for key, step in expected.items():
        required = dict(step=step, weights_equal=True, optimizer_equal=True, scheduler_equal=True,
                        all_required_streams_equal=True, diff_weights_bf16_words=0, diff_optimizer_bf16_words=0)
        state._equal({k: rows[key][k] for k in required}, required, "independent comparison " + key)


def _independent_profile(profile, ref, traces):
    _pair_checks(profile["comparisons"], {"A96-vs-B96": 96, "A128-vs-B128": 128,
                                         "A128-vs-C128": 128, "B128-vs-C128": 128})
    _pair_checks(profile["step_vs_final"], {f"{i}128-vs-{i}final": 128 for i in "ABC"})
    state._equal(profile["optimizer_routes"], dict(ref.optimizer_parameters), "independent routes")
    pairs = {}
    for key, steps in (("A-B", [96, 128]), ("A-C", [128]), ("B-C", [128])):
        n = len(steps) * INTERVAL * ref.accumulation
        losses = traces[key[-1]]["losses"]
        require(len(losses) == n, "Unexpected overlap size")
        pairs[key] = dict(save_steps=steps, samples=n, losses=n, digests=5*n, equal=True,
                          overlap_losses_sha256=state._signature(losses))
    state._equal(profile["overlap"], pairs, "independent resume losses")


def _crosscheck_record(actual, row):
    for key in ("epoch", "step", "rng", "model_sha256", "tensor_data_sha256", "checkpoint_id"):
        state._equal(actual[key], row[key], f"Independent state mismatch in {key}")
    state._equal(actual["resume_source"], row["resume_source_checkpoint_id"], "independent parent")
    state._equal(actual["scheduler_count"], row["step"] + 1, "independent clock")


def _independent(root):
    require(digest(root / "independent/review_qg8.py") ==
            "912f0d034bdc6315db1f385e2068a772af288849fb093a4b50fb0b22e2d51473",
            "Unexpected independent reviewer")
    other = load(root / "independent/full.json")
    require(other["reviewer_device"] == "cpu" and set(other["profiles"]) == {"R1", "R2"},
            "Independent review must cover both profiles")
    state._equal(other["pins"], dict(criteria=CRITERIA, plan=PLAN, qg7_manifest=QG7,
                                     runner=digest(root / "longrun.py")), "independent source pins")
    require(other["schema"] == "independent-sd35-qg8-long.v1" and other["head"] == HEAD
            and other["tree"] == TREE and other["partial"] is False and other["long_training_passed"] is True
            and other["qualification_mutated"] is False, "Missing independent review")
    folder = root / "long"
    files = {}
    for path in folder.rglob("*"):
        require(not path.is_symlink() and path.resolve() == path.absolute(), "Indirect long-run evidence")
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest(path))
    state._equal(files, other["records"], "independent archive inventory")
    counts = dict(workers=6, unique_checkpoint_ids=20, optimizer_steps=448, forwards=672, input_digests=3360,
                  math_calls=24864, paired_overlapping_saves=8, duplicate_step_vs_final=6, losses=672,
                  intervals_rechecked=12, microbatches_covered_by_resume=288, evidence_files=246)
    state._equal({k: other["totals"][k] for k in counts}, counts, "independent experiment totals")
    require(len(files) == counts["evidence_files"] and other["inventory_sha256"] == state._signature(files),
            "Independent evidence count or digest mismatch")
    return counts, other["profiles"]


def _verdict(profiles, quality):
    state._equal(sorted(profiles), ["R1", "R2"], "missing reference")
    require(quality["head"] == HEAD and quality["tree"] == TREE
            and quality["promotion_eligible"] is False and quality["visual_review_required"] is True
            and quality["status"] in ("pass", "fail"), "Unbound quality review")
    ok = quality["status"] == "pass" and not quality["errors"]
    for ref in (R1, R2):
        record = profiles[ref.profile]
        require(record["case_id"] == ref.case_id, "Wrong reference ID")
        ok &= record["losses"]["passed"] is True and record["memory_passed"] is True
    return dict(schema="dts.sd35.long-review.v1", head=HEAD, tree=TREE, profiles=profiles, quality=quality,
                numerical_screen="pass" if ok else "fail", visual_review_required=True,
                qualification="pending", promotion_eligible=False, default_in_scope=False)


def review(root, archive):
    from tools.sd35_long_quality import review_quality

    source = _prior(archive)
    plan, models = _protocol(root, source)
    counts, independent = _independent(root)
    ids = set()
    profiles = {ref.profile: _profile(root, source, plan, models, ref, ids, independent[ref.profile])
                for ref in (R1, R2)}
    require(len(ids) == 20, "Incomplete checkpoint set")
    adapters = {p: root / "long" / p / "A" / f"sd35-{p.lower()}.safetensors" for p in profiles}
    quality = review_quality(root / "quality", adapters, source / "data/four/1_smoke")
    result = _verdict(profiles, quality)
    result.update(totals=counts, sources_sha256=dict(qg7_manifest=QG7, criteria=CRITERIA, plan=PLAN,
                                                     independent=digest(root / "independent/full.json")))
    return result


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--qg7-dir", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        archive = _outside_repo(args.qg7_dir, name="QG-7 archive")
        root = _outside_repo(args.evidence_dir, name="QG-8 archive")
        output = _outside_repo(args.output, name="review report")
        require(not output.exists() and not output.is_relative_to(archive) and not output.is_relative_to(root),
                "Choose a new file outside the archives")
        result = review(root, archive)
        save(output, result)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, IndexError) as exc:
        parser.exit(1, f"Rejected long-run evidence: {exc}\n")
    if result["numerical_screen"] != "pass":
        parser.exit(1, f"Numerical screen failed. See {output}\n")
    print("Numerical screen passed. Visual and admission review required.", output)


if __name__ == "__main__":
    main()
