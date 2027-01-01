"""Frozen input handoff and per-window execution for native Anima Visit Plans."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from mikazuki import anima_ddp
from mikazuki.anima_ddp_admission import anima_ddp_blockers
from mikazuki.anima_runtime import _cache_key
from mikazuki.anima_var_config import normalize_var_config
from mikazuki.parameter_policy import (load_parameter_policy_sidecar, parameter_policy_runtime_blockers,
                                       validate_parameter_policy)
from mikazuki.parameter_policy_runtime import compile_parameter_policy_runtime_spec
from mikazuki.parameter_policy_torch import build_parameter_policy_optimizer, build_parameter_policy_scheduler
from mikazuki.parameter_routing import build_parameter_routing_plan, scan_parameter_roots
from mikazuki.visit_plan import VisitPlan, _mixed_warnings
from mikazuki.visit_plan_runtime import VisitDataset, _first

from . import var_artifacts, var_checkpoint
from .checkpoint_compat import checkpoint_runtime
from .features import check_output, digest, fingerprint
from .var_model import MASK_POLICY, NATIVE_VAR, VarFeatures
from .var_schedule import costs, local_indices, make_schedule, scheduled_keys
from .var_tokens import EOS, LENGTH_POLICY

BACKEND = "anima-finetune"
DEFAULTS = dict(mixed_precision="no", gradient_checkpointing=False, seed=0, max_grad_norm=1.,
                lr_scheduler="constant", lr_scheduler_args=None, lr_scheduler_type=None, lr_warmup_steps=0,
                lr_decay_steps=0, lr_scheduler_num_cycles=1, lr_scheduler_power=1., lr_scheduler_timescale=None,
                lr_scheduler_min_lr_ratio=None, loss_type="l2", huber_c=0.1, huber_scale=1.,
                huber_schedule="snr", timestep_sampling="sigmoid", discrete_flow_shift=1.,
                weighting_scheme="none", sigmoid_scale=1., logit_mean=0., logit_std=1., mode_scale=1.29,
                ip_noise_gamma=0., ip_noise_gamma_random_strength=False, vae_chunk_size=None,
                vae_disable_cache=False, qwen_image_vae_2d=False, vae_batch_size=1,
                cache_latents=False, cache_latents_to_disk=False, ddp_gradient_as_bucket_view=False)


def _policy(cfg, supplied, world):
    policy = (validate_parameter_policy(supplied) if supplied is not None
              else load_parameter_policy_sidecar(cfg["parameter_policy_config"])[0])
    blockers = parameter_policy_runtime_blockers(
        policy, train_type=BACKEND, effective_config=cfg, integrated_train_types=(BACKEND,))
    if world > 1:
        blockers.extend(anima_ddp_blockers(policy, train_type=BACKEND, effective_config=cfg, world_size=world))
    if blockers:
        raise ValueError(" | ".join(blockers))
    return policy


def _file(cfg, key):
    value = cfg.get(key)
    if not isinstance(value, str) or not Path(value).is_file():
        raise ValueError(f"missing local {key} file")
    return digest(value)


@dataclass
class Task:
    cfg: dict
    policy: dict
    schedule: object
    store: object
    identity: dict
    resume: dict | None

    def report(self, emit=None):
        from .var_features import storage_report

        s = self.schedule
        plan = s.plan
        layout = self.store.layout
        storage = storage_report(self.store.scan, layout, self.store.identity["dtype"],
                                 table_verified=layout == "shared-e",
                                 table_reused=True if layout == "shared-e" else None)
        result = dict(backend=BACKEND, fingerprint=plan.fingerprint, source_variant=plan.source_variant,
                      cycle_counts=list(plan.cycle_counts), total_visits=len(plan), budget=s.budget(),
                      schedule_fingerprint=s.fingerprint, images_checked=True, text_cache=NATIVE_VAR,
                      features_checked=True, feature_scan=self.store.scan, identity=self.identity,
                      feature_layout=layout, feature_storage=storage,
                      step_costs=costs(s, self.store, emit=emit),
                      resume_window=self.resume["window"] if self.resume else 0,
                      training=None, hardware=None, weights_loaded=False)
        if plan.mixed:
            result["mixed"] = dict(checked=True, variants=s.mixed_report, warnings=_mixed_warnings(s.mixed_report))
        return result


@contextmanager
def open_task(config, *, world_size, policy=None, migrate=False):
    from .var_features import FeatureStore

    cfg = normalize_var_config(config)
    if not cfg.get("output_dir") and not migrate:
        raise ValueError("set output_dir to a directory outside the repository")
    canonical = _policy(cfg, policy, world_size)
    effective = {**DEFAULTS, **cfg}
    with ExitStack() as stack:
        plan = stack.enter_context(VisitPlan(cfg["visit_plan_config"]))
        s = make_schedule(plan, cfg, world_size)
        store = FeatureStore(cfg["q35_feature_manifest"], plan, cap=cfg["q35_max_tokens"],
                             required=scheduled_keys(s))
        stack.callback(store.close)
        # All text must be approved before reading any training weight file.
        if migrate:
            if cfg.get("resume"):
                raise ValueError("Stage 0 migration cannot resume training state")
            yield Task(cfg, canonical, s, store, {}, None)
            return
        base_id = _file(cfg, "pretrained_model_name_or_path")
        adapter = var_artifacts.inspect(cfg["q35_adapter_manifest"], store.identity, base_id)
        identity = dict(interface=NATIVE_VAR, mask_policy=MASK_POLICY, length_policy=LENGTH_POLICY,
                        cap=cfg["q35_max_tokens"], eos=EOS, world_size=world_size, encoder_id=store.encoder_id,
                        features=store.digest, base_id=base_id, vae=_file(cfg, "vae"), adapter=adapter,
                        policy=fingerprint(canonical), plan=plan.fingerprint, schedule=s.fingerprint,
                        settings={k: effective[k] for k in DEFAULTS},
                        runtime=checkpoint_runtime(_cache_key((NATIVE_VAR,)), store.layout),
                        torch=str(torch.__version__))
        resume = var_checkpoint.validate_state(cfg["resume"], identity, s) if cfg.get("resume") else None
        yield Task(effective, canonical, s, store, identity, resume)


def component(model, task):
    """Use the same Component classifier, ownership checks, Muon fallback and LR factory as DTS."""
    from library.optimizer import get_scheduler_fix

    plan = build_parameter_routing_plan(task.policy, train_type=BACKEND, effective_config=task.cfg,
                                        descriptors=scan_parameter_roots({"dit": model}))
    if not plan.is_valid:
        raise ValueError(f"invalid variable Component assignment: {plan.issues}")
    spec = compile_parameter_policy_runtime_spec(task.policy, plan)
    enabled = [p.parameter_id for o in spec.optimizers for g in o.groups for p in g.parameters]
    owners = set(enabled)
    if len(owners) != len(enabled) or not owners or {a.parameter_id for a in plan.assignments} != {
            id(p) for p in model.parameters()}:
        raise ValueError("missing or multiply owned Component parameters")
    for p in model.parameters():
        p.requires_grad_(id(p) in owners)
    optimizer = build_parameter_policy_optimizer(spec)
    args = SimpleNamespace(**{**task.cfg, "optimizer_type": "AdamW", "max_train_steps": task.schedule.steps})
    scheduler = build_parameter_policy_scheduler(optimizer, lambda _, child: get_scheduler_fix(args, child, 1))
    return optimizer, scheduler


class _NoLegacyTokens:
    def tokenize(self, caption):
        # BaseDataset collects input_ids_list for legacy trainers. Returning
        # an empty list makes that field None. The Visit key supplies E/H.
        return []


class InputDataset(VisitDataset):
    def set_current_strategies(self):
        from library.strategy_anima import AnimaLatentsCachingStrategy

        self.base.tokenize_strategy = _NoLegacyTokens()
        self.base.text_encoder_output_caching_strategy = None
        self.base.latents_caching_strategy = AnimaLatentsCachingStrategy(
            self.cache_to_disk, self.vae_batch, False)

    def __getitem__(self, batch):
        indices, valid = local_indices(self.schedule, batch, self.rank)
        visits = [self.plan[i] for i in indices]
        try:
            example = super().__getitem__(batch)
            if (example["visit_valid"] != valid or example["input_ids_list"] is not None
                    or example["text_encoder_outputs_list"] is not None):
                raise ValueError("legacy tokenization or visit count drift")
            return example
        except Exception as exc:
            raise ValueError(f"rank {self.rank}, input batch {batch}, visits {[v.id for v in visits]}") from exc


def _load_vae(args):
    from library.anima_train_utils import load_qwen_image_vae
    return load_qwen_image_vae(args, device="cpu", disable_mmap=True)


def input_data(task, context, start):
    from library import dataset

    cfg, s = task.cfg, task.schedule
    args = SimpleNamespace(**cfg)
    with anima_ddp.stage(context, "prepare images"):
        data = InputDataset(s, context.process_index, args, BACKEND, dataset, None)
        data.vae_batch = args.vae_batch_size
        data.set_current_strategies()
        data.start_batch = start
        dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float32
        vae = _load_vae(args).eval().requires_grad_(False).to(context.device, dtype)
        if digest(args.vae) != task.identity["vae"]:
            raise ValueError("VAE changed during preparation")
    if data.cache_enabled:
        with torch.no_grad():
            data.new_cache_latents(vae, context)
        vae = None
    workers = cfg.get("max_data_loader_n_workers", 0)
    loader = torch.utils.data.DataLoader(
        data, batch_size=1, sampler=range(start, s.stop), collate_fn=_first, num_workers=workers,
        persistent_workers=bool(workers and cfg.get("persistent_data_loader_workers")),
        generator=torch.Generator().manual_seed(s.seed))
    return loader, vae, dtype


def _features(task, ctx, number, batch):
    indices, valid = local_indices(task.schedule, number, ctx.process_index)
    pairs, tags = [], []
    if batch["visit_batch"] != number or batch["visit_valid"] != valid:
        raise ValueError("out of order Visit Plan batch")
    for ix, caption, key, flip in zip(indices, batch["captions"], batch["visit_ids"], batch["flippeds"], strict=True):
        visit = task.schedule.plan[ix]
        row = task.store[visit.id]
        text = hashlib.sha256(caption.encode("utf-8")).hexdigest()
        if (text != row["text_sha256"] or caption != visit.caption or key != (visit.id if valid else None)
                or row["length"] != len(row["e"]) or row["logical"] != max(512, row["length"])):
            raise ValueError(f"wrong feature binding at {visit.id}")
        pairs.append((row["e"].to(ctx.device), row["h"].to(ctx.device)))
        tags.append(dict(visit=visit.id, image=task.schedule.image_digest(ix), text=text, flip=bool(flip),
                         L=row["length"], S=row["logical"], real=bool(valid)))
    return VarFeatures.from_rows(pairs, cap=task.cfg["q35_max_tokens"]), tags


def losses(model, args, noise_scheduler, batch, features, vae, device, dtype):
    from library import flux_train_utils, anima_train_utils, loss
    from library.custom_train_functions import apply_masked_loss

    with torch.no_grad():
        latents = batch["latents"]
        if latents is None:
            latents = vae.encode_pixels_to_latents(batch["images"].to(device, dtype))
        # As in the pinned Anima trainer, BF16 is the VAE/autocast precision.
        # Noise, interpolation, timesteps and flow targets use the master dtype.
        latents = latents.to(device, torch.float32)
        if latents.ndim == 5:
            latents = latents.squeeze(2)
        noise = torch.randn_like(latents)
        x, t, sigma = flux_train_utils.get_noisy_model_input_and_timesteps(
            args, noise_scheduler, latents, noise, device, latents.dtype)
        t = t / 1000.
    pad = x.new_zeros(len(x), 1, *x.shape[-2:])
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        pred = model(x.unsqueeze(2), t, features, condition_type=NATIVE_VAR, padding_mask=pad).squeeze(2)
    c = loss.get_huber_threshold_if_needed(args, t, None)
    value = loss.conditional_loss(pred.float(), (noise-latents).float(), args.loss_type, "none", c)
    if batch.get("alpha_masks") is not None:
        batch["alpha_masks"] = batch["alpha_masks"].to(device)
        value = apply_masked_loss(value, batch)
    weights = anima_train_utils.compute_loss_weighting_for_anima(args.weighting_scheme, sigma)
    result = value.mean((1, 2, 3)) * weights.flatten() * batch["loss_weights"].to(device)
    if result.shape != (len(x),) or not torch.isfinite(result).all():
        raise ValueError("invalid per-visit flow loss")
    return result


def normalized_loss(values, world, window_size):
    # DDP averages grads. Each rank contributes its local sum, including
    # a connected zero for an empty rank. There is no additional /accum.
    return values.sum() * (world / window_size)


def _log(step, metrics):
    import json
    print(json.dumps(dict(step=step, **metrics), allow_nan=False), flush=True)


def _run(context, task, model, optimizer, scheduler, start, restored_rng, directory):
    from library.sd3_train_utils import FlowMatchEulerDiscreteScheduler

    world, rank, device = context.num_processes, context.process_index, context.device
    cfg, s = task.cfg, task.schedule
    args = SimpleNamespace(**cfg)
    wrapped = model if world == 1 else torch.nn.parallel.DistributedDataParallel(
        model, device_ids=None if device.type == "cpu" else [device.index],
        broadcast_buffers=False, gradient_as_bucket_view=args.ddp_gradient_as_bucket_view)
    noise_scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=args.discrete_flow_shift)
    cursor = s.ends[start-1] if start else 0
    loader, vae, dtype = input_data(task, context, cursor)
    with anima_ddp.stage(context, "start rank loader"):
        it = iter(loader)
        trainable = [p for p in model.parameters() if p.requires_grad]
        if restored_rng is not None:
            var_checkpoint.set_rng(restored_rng, device)
        else:
            from accelerate.utils import set_seed
            set_seed((s.seed + rank) % 2**32)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    step = start
    optimizer.zero_grad(set_to_none=True)
    for b in range(cursor, s.stop):
        _, end, count = s.window(b)
        last = b + 1 == end
        with (nullcontext() if last or world == 1 else wrapped.no_sync()):
            with anima_ddp.stage(context, f"input batch {b}"):
                indices, _ = local_indices(s, b, rank)
                ix = indices[0]
                bucket, _ = s.buckets.select(*s.sizes[2*ix:2*ix+2])
                keys = [s.plan[i].id for i in indices]
                lengths = [task.store.length(key) for key in keys]
                where = (f"visits={keys}, L={lengths}, M={max(512, max(lengths))}, "
                         f"bucket={bucket}, rank={rank}, torch SDPA")
                try:
                    batch = next(it)
                    features, _ = _features(task, context, b, batch)
                except Exception as exc:
                    raise RuntimeError(f"read batch {b}, {where}: {exc}") from exc
            with anima_ddp.stage(context, "forward " + where):
                try:
                    values = losses(wrapped, args, noise_scheduler, batch, features, vae, device, dtype)
                except RuntimeError as exc:
                    raise RuntimeError(f"forward {where}: {exc}") from exc
                totals[0] += values.detach().double().sum()
                totals[1] += batch["visit_valid"]
                loss = normalized_loss(values, world, count)
            try:
                loss.backward()
            except RuntimeError as exc:
                raise RuntimeError(f"backward {where}: {exc}") from exc
        if not last:
            continue
        if world > 1:
            dist.all_reduce(totals)
        with anima_ddp.stage(context, "update " + where):
            if totals[1].item() != count or not torch.isfinite(totals).all():
                raise RuntimeError("invalid global Visit Plan denominator or loss")
            if any(p.grad is None for p in trainable):
                raise RuntimeError("a trainable Component parameter is disconnected")
            norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm or math.inf, error_if_nonfinite=True)
            rates = scheduler.get_last_lr()
            optimizer.step()
            # Match the original Component guard. Finite gradients do not
            # guarantee that the optimizer left finite parameters.
            maxima = torch._foreach_norm(trainable, math.inf)
            if not torch.isfinite(torch.stack(maxima)).all().item():
                raise RuntimeError("nonfinite parameter after optimizer step")
        # No rank may advance its clock, log a successful update or save
        # until the post-step check has succeeded on every rank.
        with anima_ddp.stage(context, "scheduler " + where):
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if scheduler.last_epoch != step:
                raise RuntimeError("wrong Component LR clock")
            if rank == 0:
                _log(step, dict(loss=totals[0].item()/count, count=count, lr=rates, grad_norm=float(norm)))
            totals.zero_()
        every = cfg.get("save_every_n_steps")
        if step == s.steps or (every and step % every == 0):
            var_checkpoint.save(directory / f"step-{step:08d}", context, task.identity,
                                step, end, model, optimizer, scheduler)
    return step


def train(config, context, cache):
    """Join all ranks before allocating weights. No fallback to the legacy trainer."""
    world, rank = context.num_processes, context.process_index
    with ExitStack() as stack:
        with anima_ddp.stage(context, "admission"):
            task = stack.enter_context(open_task(config, world_size=world))
            cfg = task.cfg
            name = cfg.get("output_name") or "anima-var"
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("output_name must be a single filename")
            directory = Path(cfg["output_dir"]).expanduser().resolve() / name
            start = task.resume["window"] if task.resume else 0
            every = cfg.get("save_every_n_steps")
            if start < task.schedule.steps:
                check_output(directory / f"step-{task.schedule.steps:08d}")
                if every and directory.exists():
                    for step in range((start // every + 1) * every, task.schedule.steps, every):
                        check_output(directory / f"step-{step:08d}")
            if cfg["mixed_precision"] == "bf16" and context.device.type == "cuda" and not torch.cuda.is_bf16_supported():
                raise ValueError("selected GPU does not support BF16")
        if world > 1:
            anima_ddp._agree("preflight", [task.identity, task.resume, str(directory), cfg.get("save_every_n_steps")])
        if start == task.schedule.steps:
            return dict(updates=0, window=start)
        with anima_ddp.stage(context, "materialize and load"):
            am = var_artifacts.staged(cache)
            model = var_artifacts.build_model(am, cfg, task.store.identity, task.identity["base_id"], context.device)
            if var_artifacts.inspect(cfg["q35_adapter_manifest"], task.store.identity,
                                     task.identity["base_id"]) != task.identity["adapter"]:
                raise ValueError("adapter changed after admission")
            model.train()
            if cfg["gradient_checkpointing"]:
                model.enable_gradient_checkpointing()
            optimizer, scheduler = component(model, task)
            rng = (var_checkpoint.restore(cfg["resume"], context, task.resume, model, optimizer, scheduler)
                   if task.resume else None)
        if world > 1:
            anima_ddp._agree("Component ownership", optimizer.runtime_spec.topology_fingerprint)
        step = _run(context, task, model, optimizer, scheduler, start, rng, directory)
        return dict(updates=step-start, window=step)
