"""Observe the generated trainer's actual diffusion inputs and three log consumers."""
from __future__ import annotations

from contextlib import contextmanager
import math
from unittest.mock import patch


class LossTracker:
    """An offline Accelerate tracker on rank zero only, like a normal logging run."""
    name = "window-probe"

    def __init__(self, result):
        self.events = result["tracker"]

    def store_init_configuration(self, config):
        pass

    def log(self, values, step=None, **kwargs):
        for key in ("loss", "loss/epoch"):
            if key in values:
                self.events.append([key, step, values[key]])

    def finish(self):
        pass


@contextmanager
def observe_diffusion(result, digest):
    import torch
    from tqdm import tqdm
    from library import flux_train_utils, logging_util
    from mikazuki.visit_plan_runtime import VisitRuntime

    sample = flux_train_utils.get_noisy_model_input_and_timesteps
    loss = VisitRuntime.loss
    record = logging_util.LossRecorder.add
    postfix = tqdm.set_postfix

    def sampled(*args, **kwargs):
        noise = args[3]
        output = sample(*args, **kwargs)
        row = result["batches"][-1]
        assert "noise" not in row
        row.update(noise=digest([noise]), timesteps=output[1].detach().flatten().tolist(),
                   cpu_rng=digest([torch.get_rng_state()]))
        if noise.is_cuda:
            row["cuda_rng"] = digest([torch.cuda.get_rng_state(noise.device)])
        return output

    def objective(visit, per_sample, batch):
        row = result["batches"][-1]
        assert row["n"] == batch["visit_batch"] and "losses" not in row
        row["losses"] = per_sample.detach().flatten().tolist()
        return loss(visit, per_sample, batch)

    def recorded(self, *, epoch, step, loss):
        result["recorded"].append([step, loss])
        return record(self, epoch=epoch, step=step, loss=loss)

    def displayed(self, *args, **kwargs):
        if "avr_loss" in kwargs:
            result["displayed"].append(kwargs["avr_loss"])
        return postfix(self, *args, **kwargs)

    with (
        patch.object(flux_train_utils, "get_noisy_model_input_and_timesteps", sampled),
        patch.object(VisitRuntime, "loss", objective),
        patch.object(logging_util.LossRecorder, "add", recorded),
        patch.object(tqdm, "set_postfix", displayed),
    ):
        yield


def check_metrics(pair):
    """Recompute the unscaled objective from actual valid data, independently of VisitRuntime.loss."""
    first, peer = pair
    batches = list(zip(first["batches"], peer["batches"], strict=True))
    begin = first["begin"]
    assert len(batches) == 8 - begin and begin == peer["begin"]
    if begin == 0:
        both = [(a, b) for a, b in batches if a["valid"] and b["valid"]]
        assert len(both) == 2 and all(a["ids"] != b["ids"] for a, b in both)
        assert all(a["noise"] != b["noise"] for a, b in batches)
        # A discrete timestep can coincide. Reject a locked stream, not a collision.
        assert any(a["timesteps"] != b["timesteps"] for a, b in batches)
        if first["backend"] == "gloo":
            # This exact pairing is a property of the fixed seed=4 CPU fixture.
            assert all(a["timesteps"] != b["timesteps"] for a, b in both)
        else:
            assert all(a["cuda_rng"] != b["cuda_rng"] for a, b in batches)

    # G=2 and two cycles of four synchronized batches.
    windows = [(2, n) for n in (3, 2, 3, 2)]
    check_windows(pair, windows[begin // 2:])


def check_windows(pair, windows):
    """Use explicit (sync batches, effective visits) for every expected window."""
    batches = list(zip(*(r["batches"] for r in pair), strict=True))
    # The running mean restarts with this process, even within a cycle.
    recorded, displayed, events = [], [], []
    total, seen, offset = 0., 0, 0
    for step, (length, count) in enumerate(windows, pair[0]["resumed_step"] + 1):
        samples = []
        for ranks in batches[offset:offset + length]:
            for row in ranks:
                assert len(row["losses"]) == len(row["ids"])
                samples.extend(x for x, uid in zip(row["losses"], row["ids"], strict=True) if uid is not None)
        assert len(samples) == count
        offset += length
        total += math.fsum(samples)
        seen += len(samples)
        value = math.fsum(samples) / len(samples)
        recorded.append([step, value])
        displayed.append(total / seen)
        events.append(["loss", step, value])
    assert offset == len(batches)
    if seen:
        events.append(["loss/epoch", recorded[-1][0], total / seen])
    for row in pair:
        for actual, expected in zip(row["recorded"], recorded, strict=True):
            assert actual[0] == expected[0] and math.isclose(actual[1], expected[1], rel_tol=1e-6, abs_tol=1e-7)
        for actual, expected in zip(row["displayed"], displayed, strict=True):
            assert math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-7)
        for actual, expected in zip(row["tracker"], events if row["rank"] == 0 else [], strict=True):
            assert actual[:2] == expected[:2] and math.isclose(actual[2], expected[2], rel_tol=1e-6, abs_tol=1e-7)
