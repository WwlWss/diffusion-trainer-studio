"""Replicated Anima full training. VisitRuntime alone owns the traversal and window clock."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from .anima_ddp_admission import anima_ddp_blockers
from .parameter_policy import load_parameter_policy_sidecar
from .parameter_policy_trainer import PARAMETER_POLICY_CHECKPOINT_MANIFEST, _scheduler_identity_from_args
from .visit_plan import fingerprint


_OBJECTIVE_FIELDS = (
    "loss_type", "huber_schedule", "huber_c", "huber_scale", "weighting_scheme",
    "timestep_sampling", "timestep_sampling_offset", "discrete_flow_shift", "sigmoid_scale",
    "logit_mean", "logit_std", "mode_scale", "ip_noise_gamma", "ip_noise_gamma_random_strength",
    "min_timestep", "max_timestep", "attn_mode", "split_attn",
)


def _require(ok, why):
    if not ok:
        raise ValueError(f"Anima Component DDP: {why}")


def _topology():
    env = os.environ
    size = int(env.get("WORLD_SIZE", 1))
    _require(size >= 1 and int(env.get("DTS_ANIMA_DDP_WORLD_SIZE", size)) == size,
             "WORLD_SIZE differs from the GPU selection")
    if size == 1:
        _require(int(env.get("RANK", 0)) == 0 and int(env.get("LOCAL_RANK", 0)) in (-1, 0)
                 and int(env.get("LOCAL_WORLD_SIZE", 1)) == 1, "invalid single-process rank")
        return size, 0
    rank = int(env.get("RANK", -1))
    _require(0 <= rank < size and int(env.get("LOCAL_RANK", -1)) == rank
             and int(env.get("LOCAL_WORLD_SIZE", size)) == size
             and int(env.get("GROUP_RANK", 0)) == 0 and int(env.get("GROUP_WORLD_SIZE", 1)) == 1,
             "single node requires LOCAL_WORLD_SIZE=WORLD_SIZE and LOCAL_RANK=RANK in range")
    return size, rank


def preflight(args, *, visit_trainer):
    """Check the actual generated tree and launcher, independently of GUI approval."""
    cfg = vars(args)
    path = cfg.get("parameter_policy_config")
    declared = os.environ.get("DTS_ANIMA_DDP_WORLD_SIZE")
    if not path:
        _require(not declared and cfg.get("optimization_mode") != "component",
                 "Component requires parameter_policy_config; refusing to fall back to Standard")
        return
    size, _ = _topology()
    if size == 1:
        _require(all(cfg.get(k) in (None, 1) for k in ("world_size", "num_processes", "local_world_size"))
                 and not cfg.get("multi_gpu"), "trainer TOML cannot launch DDP; use accelerate launch")
        return
    _require(visit_trainer, "use the generated Anima full Visit Plan trainer, not a directory trainer")
    policy, _ = load_parameter_policy_sidecar(path)
    issues = anima_ddp_blockers(policy, train_type="anima-finetune", effective_config=cfg, world_size=size)
    _require(not issues, "; ".join(issues))


@contextmanager
def stage(accelerator, name):
    """Exchange local outcomes before the next collective. Never wrap a DDP collective in here."""
    if accelerator.num_processes == 1:
        yield
        return
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{name} rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    failed = torch.tensor(int(error is not None), dtype=torch.int32, device=accelerator.device)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if failed.item():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        raise RuntimeError("Anima Component DDP failed: " + " | ".join(e for e in errors if e))


def _agree(name, identity):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, fingerprint(identity))
    _require(len(set(values)) == 1, f"ranks disagree at {name}: " +
             ", ".join(f"rank {i}={v[:12]}" for i, v in enumerate(values)))


def bind(args, visit, accelerator):
    """After process-group initialization, before opening any weights or warming latents."""
    size, rank = _topology()
    _require((size, rank) == (accelerator.num_processes, accelerator.process_index)
             == (visit.world_size, visit.rank), "launcher, Visit Plan and Accelerate topology disagree")
    if size == 1:
        return
    _require(dist.is_initialized(), "missing process group")
    with stage(accelerator, "bind"):
        preflight(args, visit_trainer=True)
        _require((dist.get_world_size(), dist.get_rank(), accelerator.local_process_index) == (size, rank, rank),
                 "process group or local rank mismatch")
        distributed = accelerator.distributed_type.value
        device = accelerator.device
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if device.type == "cuda":
            _require(distributed == "MULTI_GPU" and dist.get_backend() in ("nccl", "gloo"),
                     "requires replicated GPU DDP")
            _require(torch.cuda.device_count() == size and device.index == rank == torch.cuda.current_device(),
                     "select exactly one visible CUDA device per process, in local-rank order")
            if visible is not None:
                ids = [x.strip() for x in visible.split(",")]
                _require(len(ids) == len(set(ids)) == size and all(ids), "invalid CUDA_VISIBLE_DEVICES")
            if accelerator.mixed_precision == "bf16":
                _require(torch.cuda.is_bf16_supported(including_emulation=False),
                         "native bf16 not supported on the selected device")
        else:
            _require(not os.environ.get("DTS_ANIMA_DDP_WORLD_SIZE") and distributed == "MULTI_CPU"
                     and os.environ.get("ACCELERATE_USE_CPU", "").lower() in ("1", "true", "yes")
                     and device.type == "cpu" and dist.get_backend() == "gloo",
                     "GPU launch cannot fall back to CPU; only explicit CPU/Gloo diagnostics are supported")
        _require(accelerator.mixed_precision == (getattr(args, "mixed_precision", None) or "no")
                 and accelerator.scaler is None, "precision or scaler differs from the effective configuration")
        _require(accelerator.gradient_accumulation_steps == visit.schedule.accumulation, "accumulation mismatch")
        _, policy_hash = load_parameter_policy_sidecar(args.parameter_policy_config)
        _, scheduler_hash = _scheduler_identity_from_args(args, num_processes=1)
        visit.previous_component = None
        if getattr(args, "resume", None):
            manifest = Path(args.resume) / PARAMETER_POLICY_CHECKPOINT_MANIFEST
            data = json.loads(manifest.read_text(encoding="utf-8"))
            _require(data.get("policy_hash") == policy_hash and "anima_ddp" in data,
                     "Component policy or checkpoint format changed; load weights only for a new task")
            _require(data.get("scheduler_signature") == scheduler_hash, "scheduler configuration changed")
            visit.previous_component = data["anima_ddp"]
            _require(isinstance(visit.previous_component, dict), "missing DDP checkpoint identity")
        clip = float(getattr(args, "max_grad_norm", 0))
        _require(math.isfinite(clip) and clip >= 0, "max_grad_norm must be finite and non-negative")
        diagnostic = os.environ.get("DTS_ANIMA_DDP_DIAGNOSTIC_STEPS", "").strip()
        visit.diagnostic_steps = {int(n) for n in diagnostic.split(",")} if diagnostic else set()
        _require(all(n > 0 for n in visit.diagnostic_steps), "diagnostic steps start at 1")
        visit.component_config = {
            "policy_hash": policy_hash, "precision": accelerator.mixed_precision, "max_grad_norm": clip,
            "static_graph": bool(getattr(args, "ddp_static_graph", False)),
            "gradient_checkpointing": bool(getattr(args, "gradient_checkpointing", False)),
            "world_size": size, "schedule": visit.schedule.fingerprint,
            "objective": {k: getattr(args, k, None) for k in _OBJECTIVE_FIELDS},
            "scheduler": scheduler_hash,
        }
        if visit.previous_component is not None:
            changed = [k for k, value in visit.component_config.items() if visit.previous_component.get(k) != value]
            _require(not changed, f"manifest does not match the current run: {changed}")
    resuming = visit.previous_component is not None
    _agree("policy, execution and cache", [
        visit.component_config, visible, bool(getattr(args, "cache_latents", False)),
        visit.dataset.cache_to_disk, str(visit.dataset.cache_dir) if visit.dataset.cache_to_disk else None,
        resuming, getattr(args, "seed", None),
    ])
    if resuming:
        _agree("resume inventory", visit.resume_inventory_sha256)


def bind_encoders(visit, accelerator, qwen, vae, tokenizer, weight_dtype):
    """The frozen encoders are external to the saved DiT and must not silently change."""
    from .visit_latent_cache import encoder_identities, module_digest

    with stage(accelerator, "frozen encoders"):
        _require(not any(p.requires_grad for p in qwen.parameters()), "Qwen3 must be frozen")
        qwen.eval()
        vae.to(dtype=weight_dtype).requires_grad_(False).eval()
        ds = visit.dataset
        ids = encoder_identities(vae, ds.backend, visit.plan.variants, flip=ds.subset.flip_aug,
                                 alpha=ds.subset.alpha_mask, interpolation=ds.interpolation)
        if ds.cache_to_disk and not visit.finished:
            ds._bound_vae_ids = ids
        tokenizers = []
        for t in (tokenizer.qwen3_tokenizer, tokenizer.t5_tokenizer):
            backend = getattr(t, "backend_tokenizer", None)
            tokenizers.append(fingerprint(backend.to_str() if backend is not None else t.get_vocab()))
        identity = dict(qwen3=module_digest(qwen), vae=ids, tokenizers=tokenizers)
        if visit.previous_component is not None:
            _require(visit.previous_component.get("frozen_encoders") == identity,
                     "frozen Qwen3, VAE or tokenizer changed; start a new task from weights")
        visit.component_config["frozen_encoders"] = identity
    _agree("frozen encoders", identity)


def _ownership(session, model):
    """Audit live objects locally. Only stable names and values enter the rank digest."""
    session.assert_requires_grad_contract()
    descriptors = {d.parameter_id: d for d in session.descriptors}
    names = {a.full_name: d.parameter for d in session.descriptors for a in d.aliases}
    live = list(model.named_parameters(remove_duplicate=False))
    _require(len(live) == len(names) and all(names.get(k) is p for k, p in live),
             "DiT aliases, parameters or order changed")
    order = [(k, descriptors[id(p)].canonical_name, list(p.shape), str(p.dtype), p.requires_grad) for k, p in live]
    routes = [(a.canonical_name, a.component_id, a.route_kind, a.optimizer_profile, a.learning_rate)
              for a in session.routing_plan.assignments]
    flat = iter(session.optimizer.param_groups)
    seen = set()
    for spec, entry in zip(session.runtime_spec.optimizers, session.optimizer.entries, strict=True):
        _require(entry.profile_name == spec.profile_name and entry.optimizer_type == spec.optimizer_type
                 and spec.optimizer_type in ("Muon", "AdamW"), "child profile mismatch")
        for expected, group in zip(spec.groups, entry.optimizer.param_groups, strict=True):
            _require(next(flat, None) is group and group.get("initial_lr", group["lr"]) == expected.learning_rate,
                     "detached optimizer group or base LR drift")
            _require((entry.optimizer_type == "Muon") == (group.get("use_muon") is True), "invalid Muon route")
            for param, item in zip(group["params"], expected.parameters, strict=True):
                _require(param is item.parameter and id(param) not in seen and param.requires_grad
                         and tuple(param.shape) == item.shape and param.dtype == torch.float32,
                         f"missing, duplicate, frozen or invalid parameter {item.canonical_name}")
                seen.add(id(param))
    _require(next(flat, None) is None and seen == {id(p) for _, p in live if p.requires_grad},
             "unowned trainable parameter or additional group")
    return fingerprint([order, routes, session.runtime_spec.topology_fingerprint, session.scheduler_signature])


def before_prepare(args, visit, accelerator, session, *, model):
    if visit.world_size == 1:
        return
    with stage(accelerator, "before prepare"):
        _require(session.train_type == "anima-finetune" and session.policy_hash == visit.component_config["policy_hash"],
                 "effective Component policy changed")
        _require(session.scheduler_identity["num_processes"] == 1
                 and session.scheduler_signature == visit.component_config["scheduler"],
                 "scheduler changed or does not count global updates")
        session.anima_ddp_identity = dict(visit.component_config, version=1, ownership=_ownership(session, model))
    _agree("before DDP prepare", session.anima_ddp_identity)


def _audit(visit, accelerator, session, optimizer, lr_scheduler, model, *, resumed):
    label = "after resume" if resumed else "after prepare"
    with stage(accelerator, label):
        _require(isinstance(model, torch.nn.parallel.DistributedDataParallel), "DiT is not DDP wrapped")
        _require(bool(model.static_graph) == visit.component_config["static_graph"], "DDP static graph mismatch")
        _require(len(accelerator._models) == 1 and accelerator._optimizers == [optimizer]
                 and accelerator._schedulers == [lr_scheduler] and optimizer.optimizer is session.optimizer
                 and lr_scheduler.scheduler.optimizer is session.optimizer and lr_scheduler.split_batches,
                 "prepare exactly one CompositeOptimizer and one global-step CompositeLRScheduler")
        _require(_ownership(session, model.module) == session.anima_ddp_identity["ownership"],
                 "live routing or order changed")
        _clocks(session, lr_scheduler.scheduler, visit.global_step if resumed else 0)
        rates = session.component_lr_logs(lr_scheduler)
    _agree(label, [session.anima_ddp_identity, rates, visit.global_step])


def _clocks(session, scheduler, step_no):
    _require(scheduler.last_epoch == step_no and scheduler._step_count == step_no + 1,
             f"global scheduler clock differs from successful updates ({step_no})")
    for child, entry in zip(session.optimizer.entries, scheduler.entries, strict=True):
        sch = entry.scheduler
        _require(sch is not None and sch.optimizer is child.optimizer and entry.profile_name == child.profile_name
                 and sch.last_epoch == step_no and sch._step_count == step_no + 1,
                 f"{child.profile_name} child scheduler drift")
        rates = [g["lr"] for g in child.optimizer.param_groups]
        _require(all(math.isfinite(rate) for rate in rates) and rates == list(sch.get_last_lr()),
                 f"{child.profile_name} optimizer/scheduler learning rates disagree")
        if step_no:
            opt = child.optimizer
            for group in opt.param_groups:
                if child.optimizer_type == "Muon":
                    correct = group.get("step") == step_no
                else:
                    # The pinned AdamW uses CPU scalar clocks, even on CUDA.
                    correct = all(opt.state[p]["step"].item() == step_no for p in group["params"])
                _require(correct, f"{child.profile_name} did not advance exactly once at step {step_no}")


def after_prepare(args, visit, accelerator, session, optimizer, lr_scheduler, *, model):
    if visit.world_size == 1:
        return
    _audit(visit, accelerator, session, optimizer, lr_scheduler, model, resumed=False)
    from .anima_ddp_state import install_hooks
    install_hooks(visit, accelerator, session, lr_scheduler.scheduler)
    counts = Counter()
    for route in session.routing_plan.assignments:
        counts[route.component_id, route.route_kind, route.optimizer_profile, route.learning_rate] += route.parameter.numel()
    for (component, route, profile, lr), n in counts.items():
        accelerator.print(f"[Anima DDP] {component} {route} profile={profile} elements={n} base_lr={lr}")


def after_resume(args, visit, accelerator, session, optimizer, lr_scheduler, *, model):
    if visit.world_size == 1:
        return
    _audit(visit, accelerator, session, optimizer, lr_scheduler, model, resumed=True)
    if getattr(args, "resume", None):
        from .anima_ddp_state import verify_restored_rng
        with stage(accelerator, "restore RNG"):
            verify_restored_rng(accelerator, args.resume)
    elif getattr(args, "seed", None) is not None:
        # Keep initialization, bucket order and flip policy common. Separate
        # diffusion noise and timestep streams only after DDP has synchronized
        # the model. Never reseed a restored checkpoint, including older ones.
        from accelerate.utils import set_seed
        set_seed((args.seed + accelerator.process_index) % (2**32))
    accelerator.print(f"[Anima DDP] W={visit.world_size} step={visit.global_step} "
                      f"group LR (before Muon shape scaling)={session.component_lr_logs(lr_scheduler)}")


def _representatives(session):
    """One parameter per LR group, at most 4096 entries per parameter."""
    for spec, child in zip(session.runtime_spec.optimizers, session.optimizer.entries, strict=True):
        for group, live in zip(spec.groups, child.optimizer.param_groups, strict=True):
            item = group.parameters[0]
            weight = item.parameter.detach().view(-1)[:4096]
            grad = item.parameter.grad.detach().reshape(-1)[:4096]
            record = dict(profile=spec.profile_name, parameter=item.canonical_name, route=item.route_kind,
                          elements=weight.numel(), group_lr=live["lr"], grad_before=grad.norm().item())
            if child.optimizer_type == "Muon":
                from pytorch_optimizer.optimizer.muon import get_adjusted_lr
                record["muon_update_coefficient"] = get_adjusted_lr(live["lr"], item.shape, live["use_adjusted_lr"])
            yield weight, weight.clone(), grad, record


def step(args, visit, accelerator, session, optimizer, lr_scheduler, loss):
    """A failure poisons this run. Never publish a partially advanced optimizer."""
    visit.component_update_pending = True
    with stage(accelerator, "synchronized gradients"):
        _require(accelerator.sync_gradients and torch.isfinite(loss.detach()).all().item(),
                 "unsynchronized or nonfinite window loss")
        _require(all(p.grad is None for p in session.frozen_parameters), "frozen parameter received a gradient")
        params = session.trainable_parameters
        _require(all(p.grad is not None for p in params), "missing trainable gradient")
        index = visit.global_step + 1
        samples = list(_representatives(session)) if index in visit.diagnostic_steps else []
        # FP32 and mixed BF16 have no scaler. One norm across all profiles;
        # infinity checks finiteness without changing the unclipped result.
        norm = torch.nn.utils.clip_grad_norm_(params, visit.component_config["max_grad_norm"] or math.inf,
                                             error_if_nonfinite=True)
        for _, _, grad, record in samples:
            record["grad_after"] = grad.norm().item()
    with stage(accelerator, "optimizer and scheduler"):
        optimizer.step()
        _require(not accelerator.optimizer_step_was_skipped, "unexpected skipped optimizer step")
        # A finite input gradient does not guarantee a finite child update.
        # Reduce to one scalar per tensor without cloning the model.
        maxima = torch._foreach_norm(params, math.inf)
        _require(torch.isfinite(torch.stack(maxima)).all().item(), "nonfinite parameter after optimizer step")
        lr_scheduler.step()
        _clocks(session, lr_scheduler.scheduler, index)
        if samples:
            for weight, before, _, record in samples:
                record["relative_update"] = (weight - before).norm().item() / max(before.norm().item(), 1e-12)
            print("[Anima DDP sample]", json.dumps(dict(rank=visit.rank, step=index, global_grad_norm=norm.item(),
                  samples=[r[-1] for r in samples]), allow_nan=False), flush=True)
        optimizer.zero_grad(set_to_none=True)
    visit.component_update_pending = False
