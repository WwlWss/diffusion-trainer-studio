"""An instrumented synthetic invocation, also used in two native CPU processes."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.distributed as dist

from mikazuki.anima_conditioning import var_checkpoint, var_training as training
from tests.anima_ddp_probe import init_gloo
from tests.anima_ddp_reference import digest
from tests.var_train_fixture import synthetic
from tools.anima_var_train import run, parse_config


def trace(path, **options):
    features, component, save, log = training._features, training.component, var_checkpoint.save, training._log
    steps, pending, cache_stats = [], [], []
    datasets = training.input_data
    rank = int(os.environ.get("RANK", "0"))

    def data(*args):
        loader, vae, dtype = datasets(*args)
        cache_stats.append(getattr(loader.dataset, "cache_stats", {}))
        return loader, vae, dtype

    def inputs(task, ctx, index, batch):
        x, rows = features(task, ctx, index, batch)
        assert x.e.size(1) == max(r["L"] for r in rows)
        assert batch["visit_valid"] == sum(r["real"] for r in rows)
        pending.append(dict(batch=index, rows=rows, inputs=digest([x.e.float(), x.h.float()]),
                            image=digest([batch["latents"] if batch["latents"] is not None else
                                          batch["images"][:, :1, ::8, ::8].repeat(1, 16, 1, 1)])))
        return x, rows

    def owners(model, task):
        opt, schedule = component(model, task)
        frozen = [p for p in model.parameters() if not p.requires_grad]
        fixed = digest(frozen)

        def before(*_):
            assert not any(p.grad is not None for p in frozen)
            assert fixed == digest(frozen)
            grads = [p.grad for p in model.parameters() if p.requires_grad]
            assert all(g is not None for g in grads)
            steps.append(dict(rows=pending.copy(), gradients=digest(grads)))
            pending.clear()
        opt.register_step_pre_hook(before)
        return opt, schedule

    def record(step, metrics):
        steps[-1]["metrics"] = metrics
        log(step, metrics)

    def snapshot(out, ctx, identity, step, end, model, opt, sched):
        steps[-1].update(step=step, cursor=end, model=digest(model.parameters()),
                         query=digest(model.llm_adapter.query_proj.parameters()),
                         source=digest(model.llm_adapter.source_proj.parameters()),
                         rng=digest([torch.get_rng_state()]), lr=sched.get_last_lr())
        save(out, ctx, identity, step, end, model, opt, sched)

    with ExitStack() as stack:
        stack.enter_context(synthetic())
        for name, hook in (("_features", inputs), ("component", owners), ("_log", record), ("input_data", data)):
            stack.enter_context(patch.object(training, name, hook))
        stack.enter_context(patch.object(var_checkpoint, "save", snapshot))
        result = run(["--config_file", str(path), *options.get("args", ())])
    report = dict(rank=rank, steps=steps, result=result, cache=cache_stats)
    assert not pending and len(steps) == result["updates"]
    return report


def main():
    torch.set_num_threads(1)
    paired = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if paired:
        init_gloo()
    try:
        for arg in sys.argv[1:]:
            path = Path(arg)
            if arg.endswith("-fault.toml"):
                cfg = parse_config(path, {})
                try:
                    resume = path.parent / ("bad" if dist.get_rank() else "out/first/step-00000001")
                    trace(path, args=["--resume", str(resume)])
                except RuntimeError as exc:
                    if "rank-1.pt" not in str(exc) or "rank 1" not in str(exc):
                        raise
                    assert not (Path(cfg["output_dir"]) / cfg["output_name"]).exists()
                    print("Rejected corrupt rank 1 state", flush=True)
                    continue
                raise AssertionError("accepted a corrupt rank state")
            result = trace(path)
            destination = path.with_suffix(f".rank{result['rank']}.json")
            destination.write_text(json.dumps(result), encoding="utf-8")
            print(result["result"], flush=True)
    finally:
        if paired:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
