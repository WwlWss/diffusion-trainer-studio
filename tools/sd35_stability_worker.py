"""Single-process SD3.5 Medium diagnostic. Time includes observer overhead.

Use --backend default|math --trace NEW.json -- <sd3_train_network.py arguments>.
Samples are dataset fetches (including lookahead). Each forwards entry lists the
actual PyTorch SDPA operators in call order for one training microbatch.
"""
import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import runpy
import sys
import time

import torch


DEV = Path(__file__).resolve().parents[1] / "scripts" / "dev"
SCRIPT = DEV / "sd3_train_network.py"
TRAINER = DEV / "train_network.py"
DATA = DEV / "library" / "train_util.py"
MODEL = DEV / "library" / "sd3_models.py"
INPUTS = ("noise", "latents", "timesteps", "context", "lg_pooled")
MATH = "aten::_scaled_dot_product_attention_math"
# SD3.5 Medium has 24 joint attentions and 13 additional self-attentions.
CALLS_PER_FORWARD = 37


def digest(value):
    data = value.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(data.shape), data.dtype)).encode())
    h.update(data.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def synchronize():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


class Observer:
    def __init__(self, backend):
        self.trace = dict(backend=backend, kernels={}, samples=[], inputs=[], forwards=[],
                          train_seconds=0.0, batch_seconds=[], ok=False)
        self.active = False
        self.started = None
        self.scope = ExitStack()

    def observe(self, frame, event, value):
        if event != "call":
            return
        code = frame.f_code
        name = code.co_name
        if name == "__getitem__" and Path(code.co_filename) == DATA:
            frame.f_trace_lines = False
            return self.sample
        if name == "process_batch" and Path(code.co_filename) == TRAINER and frame.f_locals["is_train"]:
            synchronize()
            self.started = time.perf_counter()
        elif name == "zero_grad" and self.started is not None and frame.f_back.f_code.co_filename == str(TRAINER):
            frame.f_trace_lines = False
            return self.end_batch
        elif name == "get_noise_pred_and_target" and Path(code.co_filename) == SCRIPT and frame.f_locals["is_train"]:
            self.active = True
            self.trace["forwards"].append([])
            frame.f_trace_lines = False
            return self.inputs
        elif name == "attention" and self.active and Path(code.co_filename) == MODEL:
            if frame.f_locals["mode"] != "torch":
                raise RuntimeError("SD3.5 diagnostic requires torch SDPA")
            # Observe the production mode. A diagnostic must never change dispatch.
            enabled = frame.f_locals.get("sd3_reproducible")
            if enabled is not (self.trace["backend"] == "math"):
                raise RuntimeError("Production sd3_reproducible disagrees with requested backend")
            self.trace["sd3_reproducible"] = enabled
            # Keep CPU operator events for this one attention only. The output
            # grad_fn alone (e.g. ToCopyBackward0) cannot prove math dispatch.
            self.profiler = self.scope.enter_context(
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
            )
            frame.f_trace_lines = False
            return self.attention

    def sample(self, frame, event, value):
        if event == "return" and value is not None:
            env = frame.f_locals
            obj = env["self"]
            if "image_key" in env and obj.caching_mode is None and obj.current_epoch > 0:
                start = env["image_index"]
                for key in env["bucket"][start : start + env["bucket_batch_size"]]:
                    self.trace["samples"].append(dict(epoch=obj.current_epoch, key=Path(key).name))

    def inputs(self, frame, event, value):
        if event == "return":
            self.active = False
            if value is not None:
                env = frame.f_locals
                self.trace["inputs"].append({key: digest(env[key]) for key in INPUTS})
                if len(self.trace["forwards"][-1]) != CALLS_PER_FORWARD:
                    raise RuntimeError("Expected 37 SD3.5 Medium attention calls per training forward")

    def attention(self, frame, event, value):
        if event != "return":
            return
        self.scope.close()
        if value is None:
            return  # Preserve a trainer exception.
        names = [e.name for e in self.profiler.events() if e.name.startswith("aten::_scaled_dot_product_")]
        self.profiler = None
        if len(names) != 1:
            raise RuntimeError(f"Expected one SDPA implementation, observed {names}")
        name = names[0]
        self.trace["forwards"][-1].append(name)
        kernels = self.trace["kernels"]
        kernels[name] = kernels.get(name, 0) + 1
        if self.trace["backend"] == "math" and name != MATH:
            raise RuntimeError(f"Requested math SDPA, observed {name}")

    def end_batch(self, frame, event, value):
        if event == "return":
            synchronize()
            elapsed = time.perf_counter() - self.started
            self.started = None
            self.trace["train_seconds"] += elapsed
            self.trace["batch_seconds"].append(elapsed)

    def validate(self):
        count = len(self.trace["inputs"])
        if (not count or not self.trace["samples"] or len(self.trace["forwards"]) != count
                or sum(self.trace["kernels"].values()) != count * CALLS_PER_FORWARD
                or len(self.trace["batch_seconds"]) != count):
            raise RuntimeError("Incomplete SD3.5 trace. Use one process and zero data loader workers.")
        self.trace["ok"] = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("default", "math"), required=True)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if not args.args or args.args[0] != "--":
        parser.error("Expected -- followed by sd3_train_network.py arguments")

    if args.args[1:].count("--sd3_reproducible") != int(args.backend == "math"):
        parser.error("Expected exactly one --sd3_reproducible for math and none for default")
    observer = Observer(args.backend)
    old_args, old_path, old_trace = sys.argv, sys.path, sys.gettrace()
    with args.trace.open("x", encoding="utf-8") as out:
        try:
            sys.argv = [str(SCRIPT), *args.args[1:]]
            sys.path = [str(DEV), *old_path[1:]]
            sys.settrace(observer.observe)
            try:
                runpy.run_path(str(SCRIPT), run_name="__main__")
            except SystemExit as exc:
                if exc.code not in (None, 0):
                    raise
            observer.validate()
        finally:
            sys.settrace(old_trace)
            sys.argv, sys.path = old_args, old_path
            observer.scope.close()
            if torch.cuda.is_initialized():
                observer.trace.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
            json.dump(observer.trace, out, indent=2)


if __name__ == "__main__":
    main()
