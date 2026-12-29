"""Child process implementation of the numerical and recovery acceptance probes."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator, DistributedDataParallelKwargs

from mikazuki.parameter_policy_trainer import create_parameter_policy_session, make_legacy_scheduler_factory
from mikazuki.visit_plan import fingerprint
from mikazuki.visit_plan_runtime import VisitRuntime
from tests._parameter_policy_admission_fixtures import make_test_admission_kwargs
from tests.anima_ddp_probe import BACKEND, CASES, config_for, init_gloo
from tests.anima_ddp_reference import MiniDiT, Reference, compare, digest, gradient_copy, sample_losses


class Tokens:
    def tokenize(self, caption):
        return [torch.tensor([list(sha256(caption.encode()).digest())], dtype=torch.long)]


class Encoder(torch.nn.Module):
    dtype, device = torch.float32, torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(1))

    def encode_pixels_to_latents(self, images):
        return images[:, :1, ::8, ::8].repeat(1, 16, 1, 1) * self.scale


def note(stage, **fields):
    print(f"rank={os.environ['RANK']} stage={stage}", json.dumps(fields, sort_keys=True), flush=True)


def scalar_probe(root):
    from library import dataset as native

    cfg = config_for(root, "A1")
    del cfg["parameter_policy_config"]
    args = SimpleNamespace(**{**cfg, "gradient_accumulation_steps": 2, "max_grad_norm": 0.0})
    visit = VisitRuntime(args, BACKEND, dataset_module=native, tokenizer=Tokens())
    assert list(visit.schedule.starts) == [0, 4, 5, 8]
    assert list(visit.schedule.ends) == [2, 3]
    visit.dataset.set_current_strategies()
    acc = Accelerator(cpu=True, gradient_accumulation_steps=2)
    model = torch.nn.Linear(1, 1, bias=False)
    model, opt = acc.prepare(model, torch.optim.SGD(model.parameters(), lr=0.01))
    assert isinstance(model, torch.nn.parallel.DistributedDataParallel)
    gradients = []
    samples = []
    for batch in visit.dataloader(acc):
        values = [2 * (5 * (c - 1) + i) + 1 for c, i in batch["visit_ids"]] if batch["visit_valid"] else []
        samples.append(values)
        with visit.accumulate(acc, batch, model):
            inputs = torch.tensor(values or [999.], dtype=torch.float32).reshape(-1, 1)
            acc.backward(visit.loss(model(inputs).flatten(), batch))
            if acc.sync_gradients:
                gradients.append(model.module.weight.grad.item())
                opt.step()
                opt.zero_grad()
        if acc.sync_gradients:
            visit.commit(batch, acc)
    assert samples == ([[1, 3], [9], [11, 13]] if visit.rank == 0 else [[5, 7], [], [15]])
    assert gradients == [5., 13.], gradients
    assert visit.finished and visit.global_step == 2
    note("scalar", samples=samples, gradients=gradients)
    visit.plan.close()
    acc.free_memory()
    return dict(samples=samples, gradients=gradients)


def batch_evidence(visit, batch):
    schedule = visit.schedule
    indices = schedule.local(batch["visit_batch"], visit.rank)
    entries = [visit.plan[i] for i in indices]
    assert batch["visit_valid"] == len(entries)
    assert batch["visit_ids"] == ([v.id for v in entries] or [None])
    if entries:
        assert batch["captions"] == [v.caption for v in entries]
        assert batch["flippeds"] == [int(fingerprint(["anima-flip-v1", schedule.seed, v.id])[:2], 16) < 128
                                     for v in entries]
    else:
        assert batch["loss_weights"].abs().sum().item() == 0
    expected = torch.cat([Tokens().tokenize(c)[0] for c in batch["captions"]])
    assert torch.equal(batch["input_ids_list"][0], expected)
    values = batch["latents"] if batch["latents"] is not None else batch["images"]
    mask = batch["alpha_masks"]
    for i, v in enumerate(entries):
        left, right = values[i, 0, 0, [0, -1]].tolist()
        assert (left > 0) == (visit.plan.variant(v.root) == "1024")
        assert left != right and (left > right) == batch["flippeds"][i]
        if visit.plan.mixed:
            assert (mask[i, 0, 0] > 0.5).item() == batch["flippeds"][i]
            assert (mask[i, 0, -1] < 0.5).item() == batch["flippeds"][i]
    assets = [(v.root, v.image, visit.plan.variant(v.root)) for v in entries]
    return dict(batch=batch["visit_batch"], ids=batch["visit_ids"], captions=batch["captions"],
                assets=assets, bucket_hw=batch["target_sizes_hw"].tolist(), flipped=batch["flippeds"],
                input_sha=digest([values, expected, mask]))


def global_ids(visit, number):
    schedule = visit.schedule
    start = schedule.ends[number-2] if number > 1 else 0
    end = schedule.ends[number-1]
    return [visit.plan[i].id for i in schedule.order[schedule.starts[start]:schedule.starts[end]]]


def verify_routes(session, raw, optimizer, scheduler, ref):
    """Check object identity through every facade, before and after load_state."""
    names = {p: k for k, p in raw.named_parameters()}
    actual = {}
    children = {e.profile_name: e.optimizer for e in session.optimizer.entries}
    assert children.keys() == ref.optimizers.keys()
    for profile, child in children.items():
        assert type(child) is type(ref.optimizers[profile])
    groups = []
    for spec in session.runtime_spec.optimizers:
        child = children[spec.profile_name]
        for group, live in zip(spec.groups, child.param_groups, strict=True):
            groups.append(live)
            assert live["initial_lr"] == group.learning_rate
            for p, declared in zip(live["params"], group.parameters, strict=True):
                name = names[p]
                assert p is declared.parameter and name not in actual
                actual[name] = (spec.profile_name, group.learning_rate, declared.component_id, declared.route_kind)
    assert actual == ref.routes, (actual, ref.routes)
    assert optimizer.optimizer is session.optimizer
    assert scheduler.scheduler.optimizer is session.optimizer
    for group, facade in zip(groups, optimizer.param_groups, strict=True):
        assert group is facade
    for entry in scheduler.scheduler.entries:
        assert entry.scheduler.optimizer is children[entry.profile_name]
    return children


def rates(scheduler, ref, step):
    result = {}
    for entry in scheduler.scheduler.entries:
        assert entry.scheduler.last_epoch == step
        assert entry.scheduler._step_count == step + 1
        for i, group in enumerate(entry.optimizer.param_groups):
            expected = group["initial_lr"] * ref.scale(step)
            assert entry.scheduler.get_last_lr()[i] == group["lr"] == expected
            result[f"{entry.profile_name}/{group['initial_lr']:g}"] = expected
    assert scheduler.scheduler.last_epoch == step
    return result


def cursor(visit):
    return {k: v for k, v in visit.progress().items() if k in (
        "global_step", "next_batch", "consumed_windows", "committed_visits", "remaining_visits")}


def rng_sha():
    generator, state, *rest = np.random.get_state()
    return digest([random.getstate(), generator, state.tobytes(), rest, torch.get_rng_state()])


def matrix_diagnostics(model, old, grads, clipped):
    # Only a handful of tiny matrices. Never duplicate a full production model.
    return {name: dict(gradient=grads[name].norm().item(), clipped=clipped[name].norm().item(),
                       relative_update=(p.detach() - old[name]).norm().item() / max(old[name].norm().item(), 1e-12))
            for name, p in model.named_parameters() if name in old}


def run_case(root, case, resume=0, fault=None):
    from library import dataset as native, optimizer as native_optim, strategy_anima, strategy_base
    from mikazuki import anima_ddp

    rank = dist.get_rank()
    group, version, accumulation, static, checkpoint, mode = CASES[case]
    cfg = config_for(root, case)
    if fault == "policy" and rank:
        cfg["parameter_policy_config"] = str(root / "B.json")
    state_dir = root / f"state-{case}"
    if resume:
        cfg["resume"] = str(state_dir / str(resume))
    if fault == "scheduler":
        cfg["lr_warmup_steps"] = 2
    elif fault == "objective":
        cfg["discrete_flow_shift"] = 3.0
    elif fault == "lr":
        cfg["parameter_policy_config"] = str(root / "changed-lr.json")
    elif fault == "source":
        cfg["visit_plan_config"] = str(root / "mixed" / "changed-source.json")
    elif fault == "child":
        cfg["resume"] = str(root / "damaged-state")
    args = SimpleNamespace(**cfg)
    note("admission", case=case, resume=resume, fault=fault)
    anima_ddp.preflight(args, visit_trainer=True)
    visit = VisitRuntime(args, BACKEND, dataset_module=native, tokenizer=Tokens())
    strategy_base.LatentsCachingStrategy._strategy = strategy_anima.AnimaLatentsCachingStrategy(mode == "disk", 1, False)
    visit.dataset.set_current_strategies()
    acc = Accelerator(cpu=True, gradient_accumulation_steps=accumulation,
                      kwargs_handlers=[DistributedDataParallelKwargs(static_graph=static)])
    visit.verify_ranks(acc)
    anima_ddp.bind(args, visit, acc)
    torch.manual_seed(1234)
    raw = MiniDiT(checkpoint)
    reference_model = deepcopy(raw)
    reference_model.use_checkpoint = False
    session = create_parameter_policy_session(args=args, train_type=BACKEND, roots={"dit": raw},
                                              **make_test_admission_kwargs(args, BACKEND))
    scheduler = session.build_scheduler(make_legacy_scheduler_factory(
        args=args, get_scheduler_fix=native_optim.get_scheduler_fix, num_processes=1))
    assert session.scheduler_identity["num_training_steps"] == visit.schedule.steps
    note("before_prepare", case=case)
    anima_ddp.before_prepare(args, visit, acc, session, model=raw)
    if fault == "policy":
        raise AssertionError("rank policy mismatch was not rejected before DDP wrapping")
    model, opt, sched = acc.prepare(raw, session.optimizer, scheduler)
    sched.split_batches = True
    assert isinstance(model, torch.nn.parallel.DistributedDataParallel) and model.static_graph == static
    assert len(acc._models) == len(acc._optimizers) == len(acc._schedulers) == 1
    session.finalize_after_prepare(accelerator=acc, optimizer=opt, scheduler=sched)
    inputs = (args, visit, acc, session, opt, sched)
    anima_ddp.after_prepare(*inputs, model=model)
    ref = Reference(reference_model, session.policy, visit.schedule.steps)
    verify_routes(session, raw, opt, sched, ref)
    for step in range(1, resume + 1):
        ref.advance(global_ids(visit, step), step)
    if mode != "off":
        visit.dataset.new_cache_latents(Encoder(), acc)
    stats = getattr(visit.dataset, "cache_stats", None)
    if stats:
        count = sum(1 for _ in visit.schedule.warm_indices(visit.next_batch))
        if mode == "memory":
            local_assets = set()
            schedule = visit.schedule
            for b in range(visit.next_batch, schedule.stop):
                for i in schedule.local(b, rank) or [schedule.order[schedule.starts[b]]]:
                    local_assets.add((visit.plan[i].root, visit.plan[i].image))
            count = len(local_assets)
        cold = mode == "memory" or (case == "A2" and not resume)
        assert stats == dict(assets=count, encoded=count if cold else 0, hits=0 if cold else count, invalid=0), stats
    torch.manual_seed(1700 + rank + resume)
    np.random.seed(500 + rank + resume)
    random.seed(900 + rank + resume)
    if resume:
        acc.load_state(args.resume)
        session.assert_runtime_contract(phase="post_resume", accelerator=acc, optimizer=opt, scheduler=sched)
        anima_ddp.after_resume(*inputs, model=model)
    children = verify_routes(session, raw, opt, sched, ref)
    assert visit.global_step == visit.consumed_windows == resume
    first = dict(cursor=cursor(visit), lr=rates(sched, ref, resume), rng_sha=rng_sha(),
                 state=ref.check_state(raw, children, resume)[2])
    note("prepared", case=case, first=first, cache=stats)
    calls = Counter()
    clipped = {}
    names = {p: n for n, p in raw.named_parameters()}

    def observe(child, *unused):
        calls[type(child).__name__] += 1
        for param_group in child.param_groups:
            for p in param_group["params"]:
                # Muon modifies its gradient in-place, so take a copy at entry.
                assert names[p] not in clipped and p.grad is not None
                clipped[names[p]] = p.grad.detach().clone()

    for child in children.values():
        child.register_step_pre_hook(observe)
    updates, samples = [], []
    for batch in visit.dataloader(acc):
        samples.append(batch_evidence(visit, batch))
        step = visit.global_step + 1
        with visit.accumulate(acc, batch, model):
            losses = sample_losses(model, batch["visit_ids"])
            loss = visit.loss(losses, batch)
            acc.backward(loss)
            if not acc.sync_gradients:
                assert all(p.grad is not None for p in session.trainable_parameters)
                assert sum(calls.values()) == len(children) * len(updates)
                assert scheduler.last_epoch == step - 1
                continue
            ids = global_ids(visit, step)
            expected, expected_clip, norm = ref.advance(ids, step)
            grads = gradient_copy(raw)
            errors = {"raw": compare(grads, expected, "gradient", step)}
            assert all(p.grad is None for p in session.frozen_parameters)
            old_lr = rates(sched, ref, step - 1)
            old = {n: p.detach().clone() for n, p in raw.named_parameters() if p.requires_grad and p.ndim == 2}
            clipped.clear()
            anima_ddp.step(*inputs, loss)
            assert all(p.grad is None or not p.grad.any() for p in raw.parameters())
            assert all(calls[type(child).__name__] == len(updates) + 1 for child in children.values())
            errors["clipped"] = compare(clipped, expected_clip, "post-clip", step)
            if step > 1:
                for n, p in raw.named_parameters():
                    if n in old:
                        assert grads[n].norm() > 0 and not torch.equal(old[n], p), (step, n)
        assert visit.commit(batch, acc) == step
        errors["weight"], errors["state"], state = ref.check_state(raw, children, step)
        update = dict(cursor=cursor(visit), ids=ids, lr=old_lr, next_lr=rates(sched, ref, step),
                      child_steps={e.profile_name: e.scheduler.last_epoch for e in scheduler.entries},
                      gradient_sha=digest([*grads.values(), *clipped.values()]), state=state, errors=errors,
                      expected_norm=norm, norm=torch.stack([v.norm() for v in grads.values()]).norm().item(),
                      clipped_norm=torch.stack([v.norm() for v in clipped.values()]).norm().item(),
                      matrices=matrix_diagnostics(raw, old, grads, clipped),
                      rng=[random.random(), np.random.random(), torch.rand(()).item()], rng_sha=rng_sha())
        updates.append(update)
        note("update", case=case, **update)
        if not resume and case in ("A2", "B2") and step in (1, 2, visit.schedule.steps):
            before_rng = random.getstate()
            visit.save_state(acc, state_dir / str(step))
            assert random.getstate() == before_rng, "checkpoint writing consumed training RNG"
    assert visit.finished and visit.global_step == visit.schedule.steps
    assert len(updates) == visit.schedule.steps - resume
    result = dict(case=case, first=first, cache=stats, samples=samples, updates=updates, routes=ref.routes,
                  elements={s.profile_name: s.numel for s in session.runtime_spec.optimizers},
                  final=cursor(visit), policy=session.policy_hash, topology=session.runtime_spec.topology_fingerprint)
    visit.plan.close()
    acc.free_memory()
    return result

def reject_completed(root):
    """A final cursor cannot bypass validation. Re-seal an intentionally damaged copy."""
    from mikazuki.visit_plan_runtime import STATE_FILE, _state_inventory

    original = root / "state-A2" / "4"
    before = _state_inventory(original)
    if dist.get_rank() == 0:
        manifest = json.loads((root / "mixed" / "plan.json").read_bytes())
        manifest["root_variants"]["high"] = "1024"
        (root / "mixed" / "changed-source.json").write_text(json.dumps(manifest), encoding="utf-8")
        policy = json.loads((root / "A.json").read_bytes())
        policy["components"]["dit.mlp"]["learning_rate"] *= 2
        (root / "changed-lr.json").write_text(json.dumps(policy), encoding="utf-8")
        copy = root / "damaged-state"
        shutil.copytree(original, copy)
        opt = torch.load(copy / "optimizer.bin", map_location="cpu", weights_only=True)
        del opt["children"]["muon"]
        torch.save(opt, copy / "optimizer.bin")
        progress = json.loads((copy / STATE_FILE).read_bytes())
        progress["state_files"] = _state_inventory(copy)
        del progress["progress_sha256"]
        progress["progress_sha256"] = fingerprint(progress)
        (copy / STATE_FILE).write_text(json.dumps(progress), encoding="utf-8")
    dist.barrier()
    rejected = {}
    for fault, reason in (("source", "plan fingerprint changed"), ("lr", "Component policy"),
                          ("objective", "manifest does not match"),
                          ("scheduler", "scheduler configuration"), ("child", "missing or reordered optimizer")):
        try:
            run_case(root, "A2", 4, fault)
        except (RuntimeError, ValueError) as exc:
            if reason not in str(exc):
                raise
            rejected[fault] = reason
            note("rejected", fault=fault, reason=reason)
        else:
            raise AssertionError(f"mistakenly accepted {fault} from a completed state")
        dist.barrier()
    assert _state_inventory(original) == before
    return rejected


def main(root, phase, tree):
    init_gloo()
    rank = dist.get_rank()
    note("gloo", phase=phase, world=dist.get_world_size())
    assert dist.get_backend() == "gloo"
    try:
        if phase == "exit":
            dist.barrier()
            if rank == 1:
                note("injected_exit", code=29)
                os._exit(29)
            note("waiting_for_rank_1")
            dist.barrier()
            raise AssertionError("Gloo did not notice rank 1 exit")
        sys.path.insert(0, str(tree))
        from library import accelerator_setup, strategy_base
        accelerator_setup.HIGH_VRAM = True
        strategy_base.TokenizeStrategy._strategy = Tokens()
        if phase == "continuous":
            result = {"scalar": scalar_probe(root)}
            result.update({case: run_case(root, case) for case in CASES})
        elif phase == "restart":
            result = {f"{case}/{step}": run_case(root, case, step) for case in ("A2", "B2") for step in (1, 2, 4)}
            result["rejected"] = reject_completed(root)
        elif phase == "policy":
            run_case(root, "A2", fault="policy")
            raise AssertionError("invalid policy was accepted")
        else:
            raise ValueError(phase)
        (root / phase / f"rank{rank}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
