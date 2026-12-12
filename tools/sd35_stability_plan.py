"""Fixed SD3.5 Medium LoRA stability experiments. No runtime promotion."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

from mikazuki.parameter_policy import serialize_parameter_policy
from tools.prepare_sd3_component_baseline import make_policy

SEEDS = (123456, 20261213)
BACKENDS = ("default", "math")
INPUTS = {"latents", "noise", "timesteps", "context", "lg_pooled"}
ASSETS = ("pretrained_model_name_or_path", "clip_l", "clip_g", "t5xxl")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Case:
    profile: str
    seed: int
    backend: str
    multi: bool

    @property
    def name(self):
        shape = "four" if self.multi else "single"
        return f"{self.profile}-{shape}-{self.seed}-{self.backend}"

    @property
    def accumulation(self):
        return int(self.profile[-1])

    @property
    def batches(self):
        return 4 if self.multi else self.accumulation

    @property
    def boundary(self):
        return self.batches // self.accumulation

    @property
    def roles(self):
        return "ABCD" if self.multi else "AC"

    @property
    def dataset(self):
        return "four" if self.multi else self.profile

    @property
    def output_name(self):
        return "sd35-" + self.profile.lower()

    def state(self, root, role, epoch):
        return root / self.name / role / f"{self.output_name}-step{epoch*self.boundary:08}-state"


def matrix():
    singles = [Case(profile, SEEDS[0], backend, False)
               for backend in BACKENDS for profile in ("R1", "R2")]
    multi = [Case("R2", seed, backend, True) for seed in SEEDS for backend in BACKENDS]
    return tuple(singles + multi)


def policy_text(profile):
    policy = make_policy()
    if profile == "R2":
        policy["optimizer_profiles"] = {
            "adamw_fallback": {"type": "AdamW", "args": {}},
            "muon_primary": {"type": "Muon", "args": {}},
        }
        for row in policy["components"].values():
            if row["train"]:
                row.update(optimizer_profile="muon_primary", fallback_optimizer_profile="adamw_fallback",
                           fallback_learning_rate=0.0001)
    else:
        require(profile == "R1", "Unknown SD3.5 reference profile")
    return serialize_parameter_policy(policy)[1]


def worker_command(root, case, role, models):
    require(case in matrix() and role in tuple(case.roles), "Unknown experiment")
    target = root / case.name
    args = [
        sys.executable, "-B", "-u", "tools/sd35_stability_worker.py",
        "--backend", case.backend, "--trace", str(target / (role + ".trace.json")), "--",
        "--train_data_dir", str(root / "data" / case.dataset),
        "--parameter_policy_config", str(root / (case.profile + ".json")),
        "--output_name", case.output_name, "--output_dir", str(target / role),
        "--max_train_steps", str(case.boundary * 2), "--save_every_n_steps", str(case.boundary),
        "--save_state", "--mixed_precision", "bf16", "--full_bf16",
        "--optimizer_type", "AdamW", "--lr_scheduler", "constant",
        "--network_module", "networks.lora_sd3", "--network_train_unet_only",
        "--network_dim", "4", "--network_alpha", "4", "--train_batch_size", "1",
        "--gradient_accumulation_steps", str(case.accumulation), "--seed", str(case.seed),
        "--resolution", "512", "--save_model_as", "safetensors", "--max_data_loader_n_workers", "0",
        "--cache_latents", "--cache_text_encoder_outputs",
    ]
    for flag in ASSETS:
        args.extend(["--" + flag, str(models[flag])])
    if case.multi:
        args.extend(["--caption_extension", ".txt"])
    if case.backend == "math":
        args.append("--sd3_reproducible")
    if role in ("C", "D"):
        args.extend(["--resume", str(case.state(root, "A", 1))])
    return args


def expected_order(case, root, *, epochs=2):
    """Independently replay the two shuffles in each fixed-resolution epoch."""
    folder = root / "data" / case.dataset
    # train_util.glob_images sorts strings. WindowsPath sorts case-insensitively.
    paths = sorted(folder.rglob("*.jpg" if case.multi else "*.png"), key=str)
    keys = paths if case.multi else paths * case.batches
    require(len(keys) == case.batches, "Invalid sample count")
    indices = list(range(len(keys)))
    digest = hashlib.sha256()
    samples = []
    for epoch in range(epochs + 1):
        rng = random.Random(case.seed + epoch if epoch else 0)
        rng.shuffle(indices)
        rng.shuffle(keys)
        if epoch == 0:
            for i in indices:
                caption = keys[i].with_suffix(".txt").read_text(encoding="utf-8").splitlines()[0].strip() if case.multi else "smoke"
                row = json.dumps([0, i, str(keys[i]), caption], ensure_ascii=False, separators=(",", ":"))
                digest.update((row + "\n").encode())
        else:
            samples.extend(dict(epoch=epoch, key=keys[i].name) for i in indices)
    return digest.hexdigest(), samples


def check_trace(trace, *, case, samples):
    require(trace["backend"] == case.backend and trace["samples"] == samples, "Backend or sample order drift")
    require(trace.get("sd3_reproducible") is (case.backend == "math"), "Missing or incorrect production mode")
    require(len(trace["inputs"]) == len(samples), "Missing training forwards")
    for row in trace["inputs"]:
        require(set(row) == INPUTS and all(re.fullmatch("[0-9a-f]{64}", v) for v in row.values()),
                "Incomplete SD3 training input hashes")
    require(trace.get("ok") is True and len(trace["forwards"]) == len(samples)
            and all(len(row) == 37 for row in trace["forwards"]), "Incomplete attention trace")
    kernels = trace["kernels"]
    observed = Counter(name for row in trace["forwards"] for name in row)
    require(kernels == dict(observed) and all(name.startswith("aten::_scaled_dot_product_") for name in kernels),
            "Mismatched recorded SDPA dispatch")
    if case.backend == "math":
        require(set(kernels) == {"aten::_scaled_dot_product_attention_math"}, "MATH control did not dispatch MATH")
    require(0 < trace["peak_allocated_bytes"] <= trace["peak_reserved_bytes"]
            and len(trace["batch_seconds"]) == len(samples)
            and all(math.isfinite(v) and v > 0 for v in trace["batch_seconds"])
            and sum(trace["batch_seconds"]) == trace["train_seconds"], "Invalid timing or GPU measurements")
    require(kernels and all(type(n) is int and n > 0 for n in kernels.values())
            and sum(kernels.values()) == 37 * len(samples), "Unexpected MMDiT SDPA call count")


def check_log(text, *, case, resumed, manifest, epochs=2, completed_epochs=None):
    for token in ("model saved.", "enable full bf16 training.", "execution_trainable_dtype: bfloat16",
                  "unet dtype: torch.bfloat16", "device: cuda:", "trainable_parameters: 526 tensors / 7403520 elements",
                  "policy_hash: " + manifest["policy_hash"], "topology: " + manifest["runtime_topology_fingerprint"],
                  "scheduler_signature: " + manifest["scheduler_signature"], "execution_signature: " + manifest["execution_signature"]):
        require(token in text, f"Missing live training evidence: {token}")
    require("Traceback (most recent call last)" not in text and "Could not load" not in text, "Trainer logged a failure")
    require(re.findall(r"\[DTS SD3 Full-BF16\] (\d+) CUDA BF16 parameter/gradient pairs", text) == ["526"],
            "Missing live CUDA BF16 gradient audit")
    if completed_epochs is None:
        completed_epochs = int(resumed)
    require(0 <= completed_epochs < epochs and bool(completed_epochs) == resumed, "Wrong resume boundary")
    expected = [(str(i), str(epochs)) for i in range(completed_epochs + 1, epochs + 1)]
    require(re.findall(r"^epoch (\d+)/(\d+)\s*$", text, flags=re.MULTILINE) == expected, "Wrong epochs")
    losses = [float(x) for x in re.findall(r"avr_loss=([^\],\s]+)", text)]
    require(losses and all(math.isfinite(x) and x >= 0 for x in losses), "Invalid observed training loss")
    if case.multi:
        require("caption_extension: .txt" in text and "No caption file found" not in text, "Missing text captions")
    else:
        require("class_tokens: smoke" in text and "No caption file found" in text, "Unexpected baseline caption")
    for token in ("All model weights loaded", "All optimizer states loaded", "All scheduler states loaded",
                  "All random states loaded", "SD3 resumed at completed"):
        require((token in text) == resumed, f"Unexpected load evidence: {token}")
    return {"cuda_bf16_pairs": 526, "displayed_final_average_loss": losses[-1]}


def classify(case, metrics):
    """Predeclared zero tolerance for claims of exact reproduction, including the math control."""
    pairs = metrics["pairs"]
    expected = {"AB", "AC", "AD", "BC", "BD", "CD"} if case.multi else {"AC"}
    require(set(pairs) == expected, "Incomplete numerical comparisons")
    comparisons = list(pairs.values())
    if case.multi:
        comparisons.append(metrics["parent_AB"])
    for item in comparisons:
        require(item["scheduler_equal"] is True, "Scheduler drift")
        for field in ("effective_ratio", "weight_ratio"):
            value = item[field]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "Invalid update ratio")
    exact = all(row["weights_equal"] is True and row["optimizer_equal"] is True
                and row["weight_ratio"] == row["effective_ratio"] == 0 for row in comparisons)
    return "exact" if exact else ("control_failed" if case.backend == "math" else "drift_observed")
