"""Read-only CPU replay of the QG-8 SD3.5 validation and generation screen.

The pre-registered design binds the split, prompts, seeds and thresholds. The
caller reviews the long-run checkpoint chain separately. This module never
executes the external evaluator and cannot certify visual quality or a job.
"""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np
from PIL import Image
from safetensors import SafetensorError, safe_open
import torch

from tools.run_sd35_stability_matrix import digest, load, require
from tools.sd35_stability_plan import ASSETS
from tools.sd35_stability_state import ADAPTER_SHAPES, _equal, _reference, _unique


PRESPEC_SHA256 = "f5bb2c866b1aa487f4c9aaaa259c8ebacf80dc82c92ad26c716ecb252649a33a"
EVALUATOR_SHA256 = "dffd0f19bf34f3a5f0452aa8e51368efde89240e7d232767f60e1e88cf475ab7"
_LABELS = ("base", "R1", "R2")
_LATENT = (1, 16, 64, 64)


def _sha(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked quality input: {path.name}")
    return digest(path)


def _check_split(spec, training_data):
    """Compare source bytes, decoded images and captions, including the actual training copies."""
    names = {f"d1_{i:03d}.{ext}" for i in range(4) for ext in ("jpg", "txt")}
    require(not training_data.is_symlink() and {p.name for p in training_data.iterdir()} == names,
            "Unexpected training split")
    require(len(spec["files"]) == 8, "Incomplete image split")
    thumbnails = []
    for index, row in enumerate(spec["files"]):
        photo = Path(row["path"])
        caption = photo.with_suffix(".txt")
        require(photo.name == f"d1_{index:03d}.jpg" and row["subset"] == ("train" if index < 4 else "holdout"),
                "Unexpected split order")
        for path, key in ((photo, "sha256"), (caption, "caption_sha256")):
            require(_sha(path) == row[key], "Source image or caption changed")
            if index < 4:
                require(_sha(training_data / path.name) == row[key], "Training input changed")
        require(caption.read_text(encoding="utf-8").strip(), "Empty caption")
        with Image.open(photo) as image:
            require(image.format == "JPEG" and image.size == (512, 512), "Unexpected validation image")
            rgb = image.convert("RGB")
        require(hashlib.sha256(rgb.tobytes()).hexdigest() == row["decoded_rgb_sha256"], "Decoded image changed")
        thumbnails.append(np.asarray(rgb.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32) / 255)
    for key in ("sha256", "caption_sha256", "decoded_rgb_sha256"):
        require(len({row[key] for row in spec["files"]}) == 8, "Duplicate image or caption")
    nearest = min(float(np.abs(x - y).mean()) for x in thumbnails[:4] for y in thumbnails[4:])
    require(nearest > 0 and nearest == spec["minimum_train_holdout_rgb_mae_32x32"], "Split overlap or drift")
    return nearest


def _adapter(path, label, head, base_hash):
    """Bind the evaluator input to the real continuous-run BF16 export."""
    ref, _ = _reference(label, 128, reproducible=True)
    expected = dict(ss_steps="128", ss_sd_scripts_commit_hash=head, ss_seed="123456",
                    ss_resolution="(512, 512)", ss_mixed_precision="bf16", ss_network_dim="4",
                    ss_dts_parameter_policy_execution_signature=ref["execution_signature"],
                    ss_dts_parameter_policy_topology=ref["runtime_topology_fingerprint"],
                    ss_dts_parameter_policy_hash=ref["policy_hash"],
                    ss_dts_parameter_policy_trainable_parameter_tensors="526",
                    ss_dts_parameter_policy_trainable_parameter_elements="7403520",
                    ss_dts_parameter_policy_train_type="sd3-lora")
    file_hash = _sha(path)
    with safe_open(path, framework="pt", device="cpu") as reader:
        meta = reader.metadata()
        require(meta and all(meta.get(k) == v for k, v in expected.items())
                and meta.get("ss_new_sd_model_hash") == base_hash
                and meta.get("ss_dts_parameter_policy_scheduler_signature") == ref["scheduler_signature"],
                f"Unexpected {label} training identity")
        _equal(json.loads(meta["ss_dts_parameter_policy_execution_identity"], object_pairs_hook=_unique),
               ref["execution_identity"], f"{label} math mode")
        require(set(reader.keys()) == set(ADAPTER_SHAPES), f"Incomplete {label} LoRA")
        for key, shape in ADAPTER_SHAPES.items():
            t = reader.get_tensor(key)
            require(t.dtype == torch.bfloat16 and t.shape == shape and bool(torch.isfinite(t).all())
                    and (shape or t.item() == 4), f"Invalid {label} adapter tensor {key}")
    return dict(path=str(path.resolve()), sha256=file_hash, **expected)


def _inputs(folder, spec, adapters, training_data):
    q7 = Path(spec["qg7"])
    long_dir = folder.parent / "long"
    require(_sha(folder / "evaluate.py") == EVALUATOR_SHA256, "Unreviewed evaluator")
    require(_sha(q7 / "plan.json") == spec["plan_sha256"], "Quality model plan changed")
    plan = load(q7 / "plan.json")
    training = load(long_dir / "plan.json")
    require(training["inputs"] == plan["inputs"] and set(plan["models"]) == set(ASSETS), "Model inventory drift")
    for path in plan["models"].values():
        require(_sha(Path(path)) == plan["inputs"][path], "Model or encoder changed")
    base_hash = plan["inputs"][plan["models"]["pretrained_model_name_or_path"]]
    hardware = load(q7 / "environment.json")
    require(set(adapters) == {"R1", "R2"}, "Expected both adapters")
    records = {}
    for label, path in adapters.items():
        expected = long_dir / label / "A" / f"sd35-{label.lower()}.safetensors"
        require(path.resolve(strict=True) == expected.resolve(strict=True), "Expected the continuous-run adapter")
        records[label] = _adapter(path, label, spec["head"], base_hash)
    expected = dict(head=spec["head"], tree=spec["tree"], design=PRESPEC_SHA256, criteria=training["criteria_sha256"],
                    qg7_manifest=training["qg7_manifest"], long_plan=_sha(long_dir / "plan.json"),
                    gpu=hardware["gpu"], torch=hardware["torch"], evaluator=EVALUATOR_SHA256,
                    adapters=records)
    _equal(load(folder / "result" / "inputs.json"), expected, "evaluation inputs")
    require(training_data.resolve() == (q7 / "data/four/1_smoke").resolve(), "Unexpected training directory")
    return expected


def _noise(seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(_LATENT, generator=gen, dtype=torch.float32, device="cpu")
    return tuple(hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()
                 for x in (noise, noise.bfloat16()))


def _hashes(row, *names):
    keys = [name + "_sha256" for name in names]
    require(all(type(row[k]) is str and re.fullmatch("[a-f0-9]{64}", row[k]) and row[k] != "0" * 64
                for k in keys), "Invalid trace digest")
    return {k: row[k] for k in keys}


def _validate_trace(trace, inputs, spec, files):
    validation = spec["validation"]
    rows = []
    for index in range(4, 8):
        key = f"d1_{index:03d}"
        same = _hashes(trace["base"]["validation"][len(rows)], "latent", "context", "pooled")
        for seed in validation["noise_seeds"]:
            actual_seed = seed + 100 * index
            noise, _ = _noise(actual_seed)
            for sigma in validation["sigmas"]:
                noisy = _hashes(trace["base"]["validation"][len(rows)], "noisy")
                rows.append(dict(image=key, seed=actual_seed, sigma=sigma, noise_sha256=noise, **same, **noisy))
    require(len({r["noisy_sha256"] for r in rows}) == 24 and len({r["latent_sha256"] for r in rows}) == 4,
            "Degenerate validation inputs")
    sampling = spec["sampling"]
    common = {}
    for p in sampling["prompts"]:
        name = p["id"]
        raw, first = _noise(p["seed"])
        common[name] = dict(seed=p["seed"], steps=sampling["steps"], noise_sha256=raw, first_input_sha256=first,
                            **_hashes(trace["base"]["generation"][name], "context", "pooled"))
    # A truncated encoder can yield the same pooled vector for distinct
    # captions. Check both encodings together across all seven text inputs.
    conditions = {(r["context_sha256"], r["pooled_sha256"]) for r in rows}
    conditions.update((r["context_sha256"], r["pooled_sha256"]) for r in common.values())
    require(len(conditions) == 4 + len(common), "Reused text conditioning across images or prompts")
    expected = {}
    latent_prompts = {}
    for label in _LABELS:
        generation = {}
        for name, item in common.items():
            generation[name] = dict(**item, **_hashes(trace[label]["generation"][name], "latent"),
                                    png_sha256=files[f"{label}-{name}.png"])
            # A given prompt need not change under every adapter.
            latent = generation[name]["latent_sha256"]
            require(latent_prompts.setdefault(latent, name) == name, "Reused latent across different prompts")
        sha = None if label == "base" else inputs["adapters"][label]["sha256"]
        expected[label] = dict(validation=rows, generation=generation, adapter_sha256=sha,
                               errors_sha256=files[f"{label}.safetensors"])
    _equal(trace, expected, "validation grid, noise, generation inputs or adapter binding")
    return [r["image"] for r in rows]


def _losses(path, grid):
    losses = []
    with safe_open(path, framework="pt", device="cpu") as stream:
        require(set(stream.keys()) == {f"loss_{i:02d}" for i in range(24)}, "Missing or extra error tensor")
        for i in range(24):
            t = stream.get_tensor(f"loss_{i:02d}")
            require(t.dtype == torch.float32 and t.shape == _LATENT and bool(torch.isfinite(t).all())
                    and t.min().item() >= 0, "Invalid squared prediction error")
            losses.append(t.double().mean().item())
    per_image = {name: mean(v for k, v in zip(grid, losses, strict=True) if k == name) for name in sorted(set(grid))}
    require(all(v > 0 and math.isfinite(v) for v in per_image.values()), "Invalid per-image MSE")
    return dict(losses=losses, mean_mse=mean(losses), per_image_mse=per_image)


def _rgb(file):
    with Image.open(file) as im:
        require(im.format == "PNG" and im.mode == "RGB" and im.size == (512, 512) and im.n_frames == 1,
                "Expected a single 512x512 RGB PNG")
        im.verify()
    with Image.open(file) as im:
        return np.asarray(im, dtype=np.float64) / 255


def _measure(out, spec, grid):
    """Screen failures are reportable results. Invalid evidence raises instead."""
    validation, sampling = spec["validation"], spec["sampling"]
    prompts = [p["id"] for p in sampling["prompts"]]
    low, high = sampling["extreme_luma_inclusive"]
    metrics, failures = {}, []
    for label in _LABELS:
        row = metrics[label] = _losses(out / f"{label}.safetensors", grid)
        base = metrics["base"]
        ratio = row["mean_mse"] / base["mean_mse"]
        ratios = {name: mse / base["per_image_mse"][name] for name, mse in row["per_image_mse"].items()}
        if ratio > validation["mean_ratio_max"]:
            failures.append(f"{label} held-out loss exceeds overall cap")
        if max(ratios.values()) > validation["per_image_mean_ratio_max"]:
            failures.append(f"{label} held-out loss exceeds per-image cap")

        images = {}
        pixels = {p: _rgb(out / f"{label}-{p}.png") for p in prompts}
        if label == "base":
            originals = pixels
        for name, rgb in pixels.items():
            y = rgb @ np.array([0.2126, 0.7152, 0.0722])
            spread = float(y.std())
            extreme = float(np.mean((y <= low) | (y >= high)))
            if spread < sampling["luma_std_min"] or extreme > sampling["extreme_fraction_max"]:
                failures.append(f"{label} {name} brightness screen failed")
            images[name] = dict(luma_std=spread, extreme_fraction=extreme,
                                mae_vs_base=float(np.abs(rgb - originals[name]).mean()))
        pairs = {f"{i}-{j}": float(np.abs(pixels[i] - pixels[j]).mean()) for i, j in combinations(prompts, 2)}
        if min(pairs.values()) < sampling["pairwise_min_rgb_mae"]:
            failures.append(f"{label} cross-prompt collapse")
        changed = sum(item["mae_vs_base"] > 0 for item in images.values())
        if label != "base" and changed < sampling["min_changed_vs_base"]:
            failures.append(f"{label} did not change enough outputs")
        row.update(mean_ratio=ratio, per_image_ratio=ratios, images=images,
                   pairwise_mae=pairs, changed_vs_base=changed)
    return metrics, failures


def review_quality(quality_dir: Path, adapters: dict[str, Path], training_data: Path) -> dict:
    """Review the frozen QG-8 archive in place, with no CUDA, external script execution or writes."""
    prespec = quality_dir / "prespec.json"
    require(_sha(prespec) == PRESPEC_SHA256, "Changed QG-8 quality design")
    spec = load(prespec)
    out = quality_dir / "result"
    names = {"trace.json", "inputs.json"}
    for label in _LABELS:
        names.add(f"{label}.safetensors")
        names.update(f"{label}-{p['id']}.png" for p in spec["sampling"]["prompts"])
    require(not out.is_symlink() and {p.name for p in out.iterdir()} == names | {"summary.json"},
            "Unexpected quality file inventory")
    files = {k: _sha(out / k) for k in sorted(names)}
    summary = out / "summary.json"
    summary_hash = _sha(summary)
    measured = load(summary)
    _equal(measured["files"], files, "quality file digests")
    try:
        inputs = _inputs(quality_dir, spec, adapters, training_data)
        nearest = _check_split(spec, training_data)
        grid = _validate_trace(load(out / "trace.json"), inputs, spec, files)
        metrics, errors = _measure(out, spec, grid)
    except (SafetensorError, IndexError, KeyError, TypeError, SyntaxError) as exc:
        raise ValueError(f"Malformed quality evidence: {exc}") from exc
    result = dict(head=spec["head"], tree=spec["tree"], status="fail" if errors else "pass",
                  metrics=metrics, errors=errors, qualification="pending",
                  promotion_eligible=False, visual_review_required=True)
    _equal(measured, dict(schema="dts.qg8.quality.v1", files=files, **result), "quality replay")
    require(_sha(summary) == summary_hash and all(_sha(out / k) == sig for k, sig in files.items()),
            "Quality evidence changed during review")
    hashes = dict(summary=summary_hash, prespec=PRESPEC_SHA256, evaluator=inputs["evaluator"], files=files,
                  adapters={k: v["sha256"] for k, v in inputs["adapters"].items()})
    return dict(schema="dts.qg8.quality.review.v1", minimum_train_holdout_rgb_mae_32x32=nearest,
                sources_sha256=hashes, **result)
