"""Bind the variable feature budget to the ordinary Visit Plan schedule."""
from __future__ import annotations

from collections import Counter
import math

from mikazuki.visit_plan import VisitPlan, VisitSchedule


def scheduled_keys(schedule):
    for i in range(schedule.starts[schedule.stop]):
        yield schedule.plan[schedule.order[i]].id


def make_schedule(plan, config, world_size):
    # This path is also used by preview. Do not create a persistent size
    # index or warm any latent until feature and resume validation complete.
    cfg = dict(config, cache_latents_to_disk=False)
    return VisitSchedule(plan, cfg, "anima-finetune", world_size=world_size)


def budget(config):
    with VisitPlan(config["visit_plan_config"]) as plan:
        yield from scheduled_keys(make_schedule(plan, config, config.get("world_size", 1)))


def local_indices(schedule, batch, rank):
    real = schedule.local(batch, rank)
    return real or [schedule.order[schedule.starts[batch]]], len(real)


def batch_cost(lengths, real, bucket):
    """Work proxies for one layer. Do not mistake these for FLOPs or elapsed time."""
    if not lengths or real not in (0, len(lengths)) or (not real and len(lengths) != 1):
        raise ValueError("invalid local Visit Plan batch")
    slots = [max(512, n) for n in lengths]
    width = max(slots)
    keys = sum(slots)
    q = math.prod(bucket) // 256  # VAE stride 8 and DiT patch 2
    squares = sum(n*n for n in lengths)
    return dict(M=width, real=real, placeholder=len(lengths)-real,
                encoded_positions=sum(lengths[:real]), baseline_keys=512*real,
                ideal_keys=sum(slots[:real]), executed_keys=keys,
                physical_positions=width*len(lengths), storage_pad=width*len(lengths)-keys,
                cross_work=q*keys, ideal_cross_work=q*sum(slots[:real]),
                adapter_ideal=sum(n*n for n in lengths[:real]),
                adapter_work=len(lengths)*max(lengths)**2 if width == 512 else squares,
                long_batch=int(width > 512))


def costs(schedule, store, *, emit=None):
    """Constant space per rank. Optionally stream per-batch rows to a local observer."""
    ranks = [Counter() for _ in range(schedule.world_size)]
    long_windows = asymmetric = peak = 0
    largest = None
    for step in range(schedule.steps):
        start = schedule.ends[step-1] if step else 0
        affected = set()
        for b in range(start, schedule.ends[step]):
            for rank, counts in enumerate(ranks):
                indices, real = local_indices(schedule, b, rank)
                i = indices[0]
                target, _ = schedule.buckets.select(*schedule.sizes[2*i:2*i+2])
                row = batch_cost([store.length(schedule.plan[ix].id) for ix in indices], real, target)
                if emit:
                    emit(dict(row, batch=b, rank=rank, window=step, bucket=target))
                if row["long_batch"]:
                    affected.add(rank)
                    if row["cross_work"] > peak:
                        peak = row["cross_work"]
                        largest = dict(bucket=target, rank=rank, M=row["M"], cross_work=peak)
                counts["max_M"] = max(counts["max_M"], row.pop("M"))
                counts["batches"] += 1
                counts.update(row)
        long_windows += bool(affected)
        asymmetric += 0 < len(affected) < len(ranks)
    return dict(per_rank=[dict(v) for v in ranks], long_windows=long_windows,
                asymmetric_windows=asymmetric, peak_long=largest, image_blocks=40,
                adapter_blocks=6, unit="per layer", waiting_seconds=None, peak_vram=None)
