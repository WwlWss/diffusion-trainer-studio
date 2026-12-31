"""Native Gloo check against a non-distributed, per-visit Component oracle.

Use a small attention model and seeded synthetic targets to isolate arithmetic.
The companion var_train_rank runs the complete 40-block flow-matching path.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from mikazuki.anima_conditioning import var_artifacts, var_checkpoint, var_training as training
from mikazuki.anima_conditioning.var_model import VarFeatures
from tests import anima_ddp_reference as oracle
from tests.anima_ddp_probe import init_gloo
from tests.var_train_fixture import synthetic
from tools.anima_var_train import run


def scalar_examples():
    """Old uneven accumulation, then partial row and whole rank placeholders."""
    layer = nn.Linear(1, 1, bias=False)
    nn.init.ones_(layer.weight)
    model = DistributedDataParallel(layer)
    means = []
    for batches in (
        [([1, 3], [5, 7]), ([9], [None])],
        [([11, 13], [15])],
        [([1, 3], [11, None])],
        [([None], [13])],
    ):
        count = sum(x is not None for batch in batches for local in batch for x in local)
        total = torch.zeros(2, dtype=torch.float64)
        model.zero_grad(set_to_none=True)
        for i, batch in enumerate(batches):
            local = batch[dist.get_rank()]
            x = torch.tensor([999. if x is None else float(x) for x in local])
            real = torch.tensor([x is not None for x in local])
            with model.no_sync() if i + 1 < len(batches) else nullcontext():
                losses = model(x[:, None]).flatten() * real
                training.normalized_loss(losses, 2, count).backward()
                total[0] += losses.detach().sum()
                total[1] += real.sum()
        dist.all_reduce(total)
        assert total[1].item() == count
        means.append([total[0].item() / count, layer.weight.grad.item()])
    return means


class Projections(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_proj = nn.Linear(4, 4)
        self.source_proj = nn.Linear(4, 4)
        self.out_proj = nn.Linear(4, 4)

    def forward(self, features):
        # Three tokens per row, irrespective of the local packing width.
        eos = features.mask.sum(1) - 1
        cols = torch.stack((torch.zeros_like(eos), eos - 1, eos), 1)
        rows = torch.arange(len(eos))[:, None]
        e = features.e[rows, cols, :4].float()
        h = features.h[rows, cols, :4].float()
        return self.out_proj(self.query_proj(e) + self.source_proj(h))


class Probe(oracle.MiniDiT):
    def __init__(self):
        torch.manual_seed(37)
        super().__init__(use_checkpoint=False)
        self.llm_adapter = Projections()

    def enable_gradient_checkpointing(self):
        self.use_checkpoint = True


def objective(model, features, ids):
    images, targets, times = [], [], []
    for cycle, pos in (key or (999, 999) for key in ids):
        gen = torch.Generator().manual_seed(cycle * 1000 + pos)
        images.append(torch.randn(3, 4, generator=gen))
        targets.append(torch.randn(3, 4, generator=gen))
        times.append(torch.rand(1, 1, generator=gen))
    noise = torch.stack(targets)
    pred = model(torch.stack(images), features, noise, torch.stack(times))
    return (pred - noise).square().mean((1, 2))


class Reference(oracle.Reference):
    """Reuse the original independent optimizer oracle, with two new owners."""
    def __init__(self, model, task):
        base_route = oracle.route

        def expected(name, parameter, policy):
            prefix = "dit." + name.rsplit(".", 1)[0]
            if prefix not in ("dit.llm_adapter.query_proj", "dit.llm_adapter.source_proj"):
                return base_route(name, parameter, policy)
            entry = policy["components"][prefix]
            if entry["train"]:
                return ("adamw", entry["learning_rate"], prefix, "primary")
            return None

        with patch.object(oracle, "route", expected):
            super().__init__(deepcopy(model), task.policy, task.schedule.steps)
        self.model.use_checkpoint = False
        self.task = task

    def scale(self, completed):
        return (self.steps - completed) / self.steps

    def advance(self, step, clip):
        s = self.task.schedule
        start = s.ends[step - 2] if step > 1 else 0
        end = s.ends[step - 1]
        ids = [s.plan[i].id for i in s.order[s.starts[start]:s.starts[end]]]
        self.model.zero_grad(set_to_none=True)
        total = 0.
        for key in ids:
            row = self.task.store[key]
            features = VarFeatures.from_rows([(row["e"], row["h"])])
            value = objective(self.model, features, [key]).sum()
            (value / len(ids)).backward()
            total += value.item()

        before = oracle.gradient_copy(self.model)
        assert all(p.isfinite().all() and p.count_nonzero() for p in before.values())
        threshold = self.task.cfg["max_grad_norm"]
        norm = clip(self.model.parameters(), threshold).item()
        assert norm > threshold
        clipped = oracle.gradient_copy(self.model)
        for child in self.optimizers.values():
            for group in child.param_groups:
                group["lr"] = group["initial_lr"] * self.scale(step - 1)
            child.step()
        return len(ids), total / len(ids), before, clipped, norm


def trace(config):
    steps, metrics, batches = [], {}, []
    original, clip, save = training._run, nn.utils.clip_grad_norm_, var_checkpoint.save

    def losses(wrapped, args, noise_scheduler, batch, features, *unused):
        assert isinstance(wrapped, DistributedDataParallel)
        batches.append(dict(valid=batch["visit_valid"], flips=batch["flippeds"],
                            width=max(512, features.e.size(1))))
        return objective(wrapped, features, batch["visit_ids"]) * batch["loss_weights"]

    def loop(ctx, task, model, opt, sched, *rest):
        ref = Reference(model, task)
        assert model.use_checkpoint == task.cfg["gradient_checkpointing"]
        names = {p: name for name, p in model.named_parameters()}
        children = {entry.profile_name: entry.optimizer for entry in opt.entries}
        assert set(children) == set(ref.optimizers)
        routes = {}
        for spec in opt.runtime_spec.optimizers:
            child = children[spec.profile_name]
            for group, live in zip(spec.groups, child.param_groups, strict=True):
                for p, declared in zip(live["params"], group.parameters, strict=True):
                    assert declared.parameter is p and names[p] not in routes
                    routes[names[p]] = (spec.profile_name, live["initial_lr"],
                                        declared.component_id, declared.route_kind)
        assert routes == ref.routes, (routes, ref.routes)

        def record(parameters, threshold, **kwargs):
            before = oracle.gradient_copy(model)
            norm = clip(parameters, threshold, **kwargs)
            after = oracle.gradient_copy(model)
            step = len(steps) + 1
            count, loss, raw, clipped, expected_norm = ref.advance(step, clip)
            torch.testing.assert_close(norm.item(), expected_norm, atol=1e-6, rtol=1e-5)
            lr = [g["initial_lr"] * ref.scale(step - 1) for g in opt.param_groups]
            assert lr == sched.get_last_lr() == [g["lr"] for g in opt.param_groups]
            steps.append(dict(count=count, loss=loss, norm=expected_norm, lr=lr,
                              raw=oracle.compare(before, raw, "raw", step)["absolute"],
                              clipped=oracle.compare(after, clipped, "clipped", step)["absolute"]))
            return norm

        def snapshot(path, context, identity, step, end, live, optimizer, scheduler):
            data = steps[step - 1]
            assert step == len(steps) == scheduler.last_epoch
            for entry in scheduler.entries:
                assert entry.scheduler.last_epoch == step and entry.scheduler._step_count == step + 1
                for group in entry.optimizer.param_groups:
                    assert group["lr"] == group["initial_lr"] * ref.scale(step)
            weights, state, checksum = ref.check_state(live, children, step)
            data.update(weights=weights["absolute"], state=state["absolute"], checksum=checksum)
            if context.process_index == 0:
                report = metrics[step]
                assert report["count"] == data["count"] and report["lr"] == data["lr"]
                torch.testing.assert_close(report["loss"], data["loss"], atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(report["grad_norm"], data["norm"], atol=1e-6, rtol=1e-5)
                data["loss_error"] = abs(report["loss"] - data["loss"])
            save(path, context, identity, step, end, live, optimizer, scheduler)

        with patch.object(nn.utils, "clip_grad_norm_", record), patch.object(var_checkpoint, "save", snapshot):
            return original(ctx, task, model, opt, sched, *rest)

    with synthetic(), patch.object(var_artifacts, "build_model", lambda *args: Probe()), \
            patch.object(training, "losses", losses), patch.object(training, "_run", loop), \
            patch.object(training, "_log", metrics.__setitem__):
        result = run(["--config_file", str(config)])
    assert len(steps) == result["updates"] > 0
    return dict(steps=steps, batches=batches)


def main():
    init_gloo()
    try:
        root = Path(sys.argv[1])
        report = dict(scalars=scalar_examples(), cases=[])
        staged = var_artifacts.staged
        with patch.object(var_artifacts, "staged", lambda _: staged(root / "runtime")):
            for path in sys.argv[2:]:
                report["cases"].append(trace(path))
        (root / f"rank{dist.get_rank()}.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
