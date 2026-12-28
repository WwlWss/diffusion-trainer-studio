"""Two real Gloo ranks including empty local tails, without any diffusion model."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from tests.test_visit_plan import config, make_plan


class _Base:
    def __init__(self, **kwargs):
        pass

    def is_latent_cacheable(self):
        return True

    def __getitem__(self, k):
        import torch
        return {"captions": [i.caption for i in self.image_data.values()],
                "loss_weights": torch.ones(len(self.image_data))}


class _Image:
    def __init__(self, key, repeats, caption, reg, path):
        self.caption = caption


class _Module:
    ImageInfo = _Image
    BaseDataset = _Base


def _rank(rank, folder, launch):
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from mikazuki.visit_plan_runtime import VisitRuntime
    from accelerate.utils import GradientAccumulationPlugin
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT="29509", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      USE_LIBUV="0", ACCELERATE_USE_CPU="true")
    torch.set_num_threads(1)
    root = Path(folder)
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=80),
                            init_method=(root/("rendezvous-"+launch)).as_uri())
    try:
        for accum in (1, 2):
            args = SimpleNamespace(**(config(root/"plan.json") | {"gradient_accumulation_steps":accum}))
            if launch == "restart":
                args.resume = str(root/f"state-{accum}")
            visit = VisitRuntime(args, "anima-finetune", dataset_module=_Module)
            plugin = GradientAccumulationPlugin(num_steps=accum)
            accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=plugin)
            if launch == "continuous" and accum == 1:
                # Exactly one rank warms each image. All ranks must see all
                # resulting latent files before handing the loader to workers.
                visit.dataset.output = root

                def write_cache(items):
                    for info in items:
                        with Path(info.latents_npz).open("xb") as fp:
                            fp.write(bytes([rank]))

                visit.dataset._cache(True, rank == 0, 1, write_cache)
                dist.barrier()
                files = list(visit.dataset.disk.glob("*.npz"))
                if len(files) != 3 or {p.read_bytes() for p in files} != {b"\0", b"\1"}:
                    raise AssertionError("cache was not correctly shared across ranks")
            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(1.0)
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            model, opt = accelerator.prepare(model, opt)
            if launch == "restart":
                accelerator.load_state(args.resume)
            # Matching row counts are insufficient if a different image or
            # bucket assignment on one host changes the shuffled order.
            saved = visit.schedule.fingerprint
            if rank:
                visit.schedule.fingerprint = "different"
            try:
                visit.verify_ranks(accelerator)
            except ValueError as exc:
                if "ranks disagree" not in str(exc):
                    raise
            else:
                raise AssertionError("rank divergence was ignored")
            visit.schedule.fingerprint = saved
            output = []
            seen = []
            for batch in visit.dataloader(accelerator):
                values = [float(i[0]*10+i[1]) if i else 500.0 for i in batch["visit_ids"]]
                seen.extend(i for i in batch["visit_ids"] if i is not None)
                with visit.accumulate(accelerator,batch,model):
                    per_example = model(torch.tensor(values).reshape(-1,1)).reshape(-1)
                    accelerator.backward(visit.loss(per_example,batch))
                    if accelerator.sync_gradients:
                        grad = next(model.parameters()).grad.item()
                    opt.step()
                    opt.zero_grad()
                if accelerator.sync_gradients:
                    step = visit.commit(batch,accelerator)
                    start,end,n = visit.schedule.window(batch["visit_batch"])
                    ids = [visit.plan[i].id for i in visit.schedule.order[
                        visit.schedule.starts[start]:visit.schedule.starts[end]]]
                    target = sum(c*10+p for c,p in ids) / n
                    if abs(grad-target) > 1e-5:
                        raise AssertionError((rank,step,grad,target))
                    output.append([step,grad,visit.next_batch,seen,next(model.parameters()).item()])
                    seen=[]
                    if launch == "continuous" and step == 1:
                        visit.save_state(accelerator,root/f"state-{accum}")
            if not visit.finished:
                raise AssertionError("uncommitted last batch")
            (root/f"{launch}-{rank}-{accum}.json").write_text(json.dumps(output))
            accelerator.free_memory()
        dist.barrier()
    finally:
        dist.destroy_process_group()


class GlooCoverage(unittest.TestCase):
    def test_uneven_batches_real_two_rank_gradient_and_restart(self):
        import torch
        if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
            self.skipTest("PyTorch build does not include Gloo")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_plan(root)
            for mode in ("continuous","restart"):
                torch.multiprocessing.spawn(_rank, args=(tmp,mode), nprocs=2, join=True)
            for accum in (1,2):
                counts = Counter()
                for rank in range(2):
                    full = json.loads((root/f"continuous-{rank}-{accum}.json").read_text())
                    restart = json.loads((root/f"restart-{rank}-{accum}.json").read_text())
                    self.assertEqual(full[1:],restart)
                    counts.update(tuple(key) for step in full for key in step[3])
                self.assertEqual(counts,Counter((c,p) for c,n in enumerate((13,9),1) for p in range(n)))


if __name__=="__main__":
    unittest.main()
