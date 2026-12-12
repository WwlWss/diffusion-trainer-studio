"""Read-only CPU audit for the SD3.5 Medium Component stability runs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re

from mikazuki.parameter_policy_execution import build_parameter_policy_execution_contract
from mikazuki.sd3_architecture_contract import SD3Architecture, expected_sd3_mmdit_shapes
from mikazuki.sd3_full_bf16_order import check_accumulation, check_scheduler_clock
from mikazuki.sd3_full_bf16_scope import SD3_FULL_BF16_FROZEN_COMPONENTS, SD3_FULL_BF16_TRAINED_COMPONENTS
from mikazuki.sd3_full_bf16_state import checked_sd3_step_values
from tools.sd35_stability_plan import policy_text


_ARCH = SD3Architecture(
    variant="sd35-medium", depth=24, hidden_size=1536, num_heads=24, head_dim=64,
    patch_size=2, pos_embed_grid=384, qk_norm="rms", extra_attention_layers=tuple(range(13)),
    shape_index_sha256="",  # Shape template, not an observed base-model digest.
)
_LR = 0.0001
_SCHEDULER = "torch.optim.lr_scheduler.LambdaLR"


def _adapter_targets():
    shapes, modules = {}, {}
    for key, shape in expected_sd3_mmdit_shapes(_ARCH).items():
        if not (key.startswith("joint_blocks.") and key.endswith(".weight") and len(shape) == 2):
            continue
        name = "lora_unet_" + key.removesuffix(".weight").replace(".", "_")
        modules[name] = ("mlp" if ".mlp." in key else
                         "modulation_norm" if ".adaLN_modulation." in key else "attention")
        shapes[name + ".lora_down.weight"] = (4, shape[1])
        shapes[name + ".lora_up.weight"] = (shape[0], 4)
        shapes[name + ".alpha"] = ()
    return shapes, modules


ADAPTER_SHAPES, MODULES = _adapter_targets()


def _require(value, where):
    if not value:
        raise ValueError(f"Invalid SD3.5 stability evidence: {where}")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _equal(actual, expected, where):
    # JSON comparison keeps Boolean, integer and float clocks distinct.
    _require(_canonical(actual) == _canonical(expected), where)


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _read(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    _require(isinstance(data, dict), path.name)
    return data


def _digest(path, *, body=False):
    with path.open("rb") as src:
        if body:
            src.seek(8 + int.from_bytes(src.read(8), "little"))
        digest = hashlib.sha256()
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def _signature(obj):
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def _reference(profile, steps, *, reproducible=False):
    """Reconstruct the ordered optimizer routes from the model, never from saved IDs."""
    canonical = policy_text(profile)
    keys = sorted(k for k in ADAPTER_SHAPES if k.endswith(".weight"))
    routes = {"baseline": keys}
    if profile == "R2":
        routes = {"adamw_fallback": [], "muon_primary": []}
        for key in keys:
            fallback = MODULES[key.split(".")[0]] == "modulation_norm"
            routes["adamw_fallback" if fallback else "muon_primary"].append(key)
    policy_hash = hashlib.sha256(canonical.encode()).hexdigest()
    profiles = json.loads(canonical)["optimizer_profiles"]
    runtime, optimizers, schedulers = [], [], []
    for name, names in routes.items():
        kind = profiles[name]["type"]
        params = [dict(canonical_name="network." + k, shape=ADAPTER_SHAPES[k]) for k in names]
        child = dict(schema="dts.parameter-policy.optimizer-topology", version=1, profile_name=name,
                     optimizer_type=kind, optimizer_arguments_json=_canonical(profiles[name]["args"]),
                     uses_external_scheduler=True, lr_semantics="normal",
                     groups=[dict(learning_rate_hex=_LR.hex(), parameters=params)])
        item = dict(profile_name=name, topology_fingerprint=_signature(child))
        runtime.append(item)
        optimizers.append(dict(**item, optimizer_type=kind))
        schedulers.append(dict(**item, mode="external", scheduler_type=_SCHEDULER))
    topology = dict(schema="dts.parameter-policy.runtime-topology", version=1, optimizers=runtime)
    clock = dict(schema="dts.parameter-policy.scheduler-identity", version=1, provider="sd-scripts.get_scheduler_fix",
                 lr_scheduler="constant", lr_scheduler_args={}, lr_scheduler_type="", max_train_steps=steps,
                 min_lr_ratio=None, num_cycles=1, num_decay_steps=0, num_processes=1, num_stable_steps=steps,
                 num_training_steps=steps, num_warmup_steps=0, power=1, timescale=None)
    execution = build_parameter_policy_execution_contract(
        train_type="sd3-lora", effective_config=dict(full_bf16=True, mixed_precision="bf16", sd3_reproducible=reproducible))
    manifest = dict(
        version=2, train_type="sd3-lora", trainable_components=sorted(SD3_FULL_BF16_TRAINED_COMPONENTS),
        frozen_components=sorted(SD3_FULL_BF16_FROZEN_COMPONENTS), trainable_parameter_elements=7403520,
        trainable_parameter_tensors=526, optimizer_profiles={k: v["type"] for k, v in profiles.items()},
        optimizers=optimizers, schedulers=schedulers, policy_hash=policy_hash,
        runtime_topology_fingerprint=_signature(topology), scheduler_identity=clock,
        scheduler_signature=_signature(clock), execution_identity=execution.execution_identity(),
        execution_signature=execution.execution_signature())
    return manifest, routes


def _physical_state(folder, manifest, routes, step, *, mixed_r0=False):
    from types import SimpleNamespace
    import torch

    def load(kind):
        data = torch.load(folder / (kind + ".bin"), map_location="cpu", weights_only=True)
        children = data.pop("children")
        header = dict(kind="dts_parameter_policy_composite_" + kind, version=1,
                      topology_fingerprint=manifest["runtime_topology_fingerprint"])
        if kind == "scheduler":
            header.update(last_epoch=step, step_count=step + 1)
        _equal(data, header, kind + " header")
        _equal(sorted(children), sorted(routes), kind + " profiles")
        return children

    opt, sched = load("optimizer"), load("scheduler")
    for item in manifest["optimizers"]:
        name, kind = item["profile_name"], item["optimizer_type"]
        header = dict(optimizer_type=kind, topology_fingerprint=item["topology_fingerprint"])
        clock = dict(base_lrs=[_LR], last_epoch=step, _step_count=step + 1,
                     _get_lr_called_within_step=False, _last_lr=[_LR], lr_lambdas=[None])
        _equal(sched[name], dict(**header, mode="external", scheduler_type=_SCHEDULER, state_dict=clock),
               name + " scheduler")
        saved = opt[name].pop("state_dict")
        _equal(opt[name], header, name + " optimizer")
        _equal(sorted(saved), ["param_groups", "state"], name + " state fields")
        params = [SimpleNamespace(shape=ADAPTER_SHAPES[k]) for k in routes[name]]
        group = SimpleNamespace(learning_rate=_LR, parameters=params)
        spec = SimpleNamespace(profile_name=name, optimizer_type=kind, groups=[group])
        if mixed_r0:
            _require(kind == "AdamW" and name == "baseline", "R0 optimizer")
            _equal(sorted(saved["state"]), list(range(len(params))), "R0 AdamW states")
        else:
            _equal(checked_sd3_step_values(saved, spec), [step], name + " physical steps")
        options = dict(params=list(range(len(params))), lr=_LR, initial_lr=_LR)
        if kind == "Muon":
            options.update(use_muon=True, step=step, momentum=0.95, nesterov=True, weight_decay=0.0,
                           ns_steps=5, ns_coeffs=[(3.4445, -4.775, 2.0315)], use_adjusted_lr=False,
                           weight_decouple=True)
            fields = ["momentum_buffer"]
        else:
            options.update(weight_decay=0.01, eps=1e-8, betas=(0.9, 0.999), amsgrad=False, maximize=False,
                           foreach=None, capturable=False, differentiable=False, fused=None,
                           decoupled_weight_decay=True)
            fields = ["exp_avg", "exp_avg_sq", "step"]
        _equal(saved["param_groups"], [options], name + " group options or ordered parameter IDs")
        for i, key in enumerate(routes[name]):
            row = saved["state"][i]
            _equal(sorted(row), fields, key + " optimizer fields")
            for field, tensor in row.items():
                _require(tensor.device.type == "cpu" and torch.isfinite(tensor).all().item(), key + "." + field)
                if mixed_r0:
                    shape = () if field == "step" else ADAPTER_SHAPES[key]
                    _require(tensor.dtype == torch.float32 and tensor.shape == shape
                             and (field != "step" or tensor.item() == step), "R0 AdamW " + field)
            if kind == "AdamW":
                _require((row["exp_avg_sq"] >= 0).all().item(), key + " negative second moment")


def _rng(folder, seed):
    import numpy as np
    import torch
    from mikazuki.sd3_full_bf16_state import read_rng_state

    data = read_rng_state(folder)
    random.Random(0).setstate(data["random_state"])
    np.random.RandomState(0).set_state(data["numpy_random_seed"])
    generator = torch.Generator(device="cpu").set_state(data["torch_manual_seed"])
    _equal(generator.initial_seed(), seed, "CPU RNG seed")
    cuda = data["torch_cuda_manual_seed"]
    _require(len(cuda) == 1 and cuda[0].dtype == torch.uint8 and cuda[0].shape == (16,)
             and cuda[0].device.type == "cpu", "CUDA RNG")
    _equal(int.from_bytes(bytes(cuda[0][:8].tolist()), "little"), seed, "CUDA RNG seed")
    # Exclude Python's global stream: Rich log formatting consumes it during save.
    np_state = data["numpy_random_seed"]
    return dict(
        torch_cpu=hashlib.sha256(data["torch_manual_seed"].numpy().tobytes()).hexdigest(),
        torch_cuda=hashlib.sha256(cuda[0].numpy().tobytes()).hexdigest(),
        numpy=_signature([np_state[0], np_state[1].tolist(), *np_state[2:]]),
    )


def _model(folder, manifest, order, step, epoch, output_name, final, *, epochs=2):
    from safetensors import safe_open
    import torch

    model = folder / "model.safetensors"
    export = folder.with_name(folder.name.removesuffix("-state") + ".safetensors")
    _require(export.is_file() and not export.is_symlink(), export)
    count = elements = 0
    with safe_open(model, framework="pt", device="cpu") as state, safe_open(export, framework="pt", device="cpu") as out:
        _equal(sorted(state.keys()), sorted(ADAPTER_SHAPES), "state targets")
        _equal(sorted(out.keys()), sorted(ADAPTER_SHAPES), "export targets")
        meta = out.metadata()
        for key, shape in ADAPTER_SHAPES.items():
            t, u = state.get_tensor(key), out.get_tensor(key)
            _require(t.dtype == torch.bfloat16 and t.shape == shape and torch.isfinite(t).all().item(), key)
            _require(u.dtype == t.dtype and u.shape == t.shape and torch.equal(t.view(torch.int16), u.view(torch.int16)),
                     "export differs at " + key)
            if not shape:
                _require(t.item() == 4, key)
            else:
                count += 1
                elements += t.numel()
    _equal([count, elements], [manifest["trainable_parameter_tensors"], manifest["trainable_parameter_elements"]],
           "trainable weights")
    body_hash = _digest(export, body=True)
    _equal(meta["sshs_model_hash"], body_hash, "export data digest")
    commit, base = meta["ss_sd_scripts_commit_hash"], meta["ss_new_sd_model_hash"]
    _require(re.fullmatch("[0-9a-f]{40}", commit) and re.fullmatch("[0-9a-f]{64}", base), "export source")
    _equal(meta["modelspec.implementation_version"], "sd-scripts/" + commit, "export revision")
    batches, accumulation = order["batches"], order["accumulation"]
    expected = dict(output_name=output_name, optimizer="DTSParameterPolicy", base_model_version="5-medium",
                    mixed_precision="bf16", network_dim=4, network_alpha=4.0, network_module="networks.lora_sd3",
                    seed=order["seed"], steps=step, epoch=epoch if final else epoch - 1, num_epochs=epochs,
                    resolution="(512, 512)", max_train_steps=manifest["scheduler_identity"]["max_train_steps"],
                    max_grad_norm=1.0, num_train_images=batches, num_batches_per_epoch=batches, batch_size_per_device=1,
                    gradient_accumulation_steps=accumulation, total_batch_size=accumulation, lr_scheduler="constant",
                    cache_latents=True, enable_bucket=False, shuffle_caption=False, flip_aug=False,
                    random_crop=False, color_aug=False, gradient_checkpointing=False, lr_warmup_steps=0)
    for k, value in expected.items():
        _equal(meta["ss_" + k], str(value), "ss_" + k)
    repeats = 2 if batches == 2 else 1
    _equal(json.loads(meta["ss_dataset_dirs"], object_pairs_hook=_unique),
           {f"{repeats}_smoke": dict(n_repeats=repeats, img_count=batches // repeats)}, "export dataset")
    fields = dict(hash="policy_hash", topology="runtime_topology_fingerprint", profiles="optimizer_profiles",
                  manifest_version="version")
    for k in ("train_type", "trainable_parameter_tensors", "trainable_parameter_elements",
              "trainable_components", "execution_signature", "scheduler_signature", "execution_identity"):
        fields[k] = k
    for src, dst in fields.items():
        raw = meta["ss_dts_parameter_policy_" + src]
        value = manifest[dst]
        if isinstance(value, (dict, list)):
            _equal(json.loads(raw, object_pairs_hook=_unique), value, src)
        else:
            _equal(raw, str(value), src)
    return dict(model_sha256=_digest(model), tensor_data_sha256=body_hash, source_commit=commit,
                base_model_sha256=base, bf16_weight_tensors=count, bf16_weight_elements=elements)


def expected_forward(reproducible: bool) -> dict:
    mode = dict(version=2, mmdit_sdpa="math") if reproducible else dict(version=1)
    return dict(**mode, schema="dts.sd3.forward-semantics", model_type_hint="5-medium", depth=_ARCH.depth,
                hidden_size=_ARCH.hidden_size, num_heads=_ARCH.num_heads, head_dim=_ARCH.head_dim,
                extra_attention_layers=_ARCH.extra_attention_layers, attention_contract="extra-attention-head-dim-v1")


def inspect_state(folder: Path, *, profile: str, step: int, epoch: int, batches: int, seed: int,
                  policy_hash: str, parent_id: str | None, reproducible: bool = False,
                  long_run: bool = False) -> dict:
    """Validate a single step or final state. Callers bind source, order and IDs across runs."""
    _require(profile in ("R1", "R2"), "profile")
    accumulation = 1 if profile == "R1" else 2
    check_accumulation(batches, accumulation)
    if long_run:
        _require(batches == 4 and reproducible is True and seed == 123456, "long-run scope")
        _require(type(step) is int and step in (32, 64, 96, 128), "long-run step")
        epochs = 128 // (batches // accumulation)
    else:
        _require(batches in ((1,) if profile == "R1" else (2, 4)), "batch count")
        epochs = 2
    _require(type(seed) is int and 0 <= seed < 2**32, "seed")
    _require(type(epoch) is int and 1 <= epoch <= epochs, "epoch")
    _equal(step, epoch * batches // accumulation, "optimizer step")
    can_resume = step > 64 if long_run else epoch == 2
    _require(parent_id is None or (can_resume and re.fullmatch("[a-f0-9]{32}", parent_id)), "resume parent")
    name = "sd35-" + profile.lower()
    final = folder.name == name + "-state"
    _require((final and epoch == epochs) or folder.name == f"{name}-step{step:08}-state", "checkpoint name")
    files = {"dts_parameter_policy_manifest.json", "dts_parameter_policy_progress.json", "dts_sd3_data_order.json",
             "dts_sd3_forward_semantics.json", "dts_sd3_resume_progress.json", "model.safetensors", "optimizer.bin",
             "random_states_0.pkl", "scheduler.bin", "train_state.json"}
    _require(not folder.is_symlink() and {p.name for p in folder.iterdir()} == files and
             all((folder / f).is_file() and not (folder / f).is_symlink() for f in files), "state files")
    reference, routes = _reference(profile, epochs * batches // accumulation, reproducible=reproducible)
    manifest = _read(folder / "dts_parameter_policy_manifest.json")
    _equal(policy_hash, reference["policy_hash"], "reference policy hash")
    _equal(manifest, reference, "policy manifest, BF16 identity or topology")
    order = _read(folder / "dts_sd3_data_order.json")
    _require(re.fullmatch("[0-9a-f]{64}", order["order_sha256"]), "order digest")
    mode = dict(schema="dts.sd3.bucket-order.v2", sd3_reproducible=True) if reproducible else dict(
        schema="dts.sd3.bucket-order.v1")
    _equal(order, dict(**mode, seed=seed, batches=batches, accumulation=accumulation,
                       order_sha256=order["order_sha256"]), "data order and attention mode")
    _equal(_read(folder / "dts_sd3_forward_semantics.json"), expected_forward(reproducible), "forward semantics")
    _equal(_read(folder / "dts_sd3_resume_progress.json"),
           dict(schema="dts.sd3.resume-progress", version=1, completed_optimizer_steps=step, current_epoch=epoch,
                dataloader_batches=batches, gradient_accumulation_steps=accumulation, num_processes=1), "resume cursor")
    _equal(_read(folder / "train_state.json"), dict(current_epoch=epoch, current_step=step), "training state")
    progress = _read(folder / "dts_parameter_policy_progress.json")
    cid = progress["checkpoint_id"]
    _require(re.fullmatch("[a-f0-9]{32}", cid) and cid != parent_id, "checkpoint ID")
    check_scheduler_clock(progress["scheduler"], step)
    expected = dict(schema="dts.parameter-policy.checkpoint-progress", version=1, train_type="sd3-lora",
                    checkpoint_id=cid, resume_source_checkpoint_id=parent_id, scheduler=progress["scheduler"],
                    optimizer_profiles={n: dict(optimizer_type=t, step_values=[step])
                                        for n, t in manifest["optimizer_profiles"].items()})
    _equal(sorted(progress["scheduler"]), ["last_epoch", "step_count"], "scheduler fields")
    for field in ("policy_hash", "execution_signature", "runtime_topology_fingerprint"):
        expected[field] = manifest[field]
    _equal(progress, expected, "policy progress / parent")
    _physical_state(folder, manifest, routes, step)
    rng = _rng(folder, seed)
    model = _model(folder, manifest, order, step, epoch, name, final, epochs=epochs)
    return dict(**model, rng=rng, checkpoint_id=cid, resume_source_checkpoint_id=parent_id, step=step, epoch=epoch,
                order=order, manifest=manifest, optimizer_parameters={k: len(v) for k, v in routes.items()},
                backend_qualification_eligible=False, production_qualification_mutated=False)
