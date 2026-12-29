"""Two-rank Gloo verification for mixed-source Visit Plans (v1 single source first).

CPU-only synthetic data and a stub Accelerator; no model weights or GPU.
Each phase logs every stage per rank; a rank timeout or non-zero exit stops the
runner and reports the first missing stage and both rank logs.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
RANK_TIMEOUT = int(os.environ.get("MIXED_DDP_RANK_TIMEOUT", "240"))


def _write(path, records, manifest):
    raw = b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in records)
    (path / "visits.jsonl").write_bytes(raw)
    manifest["visits_sha256"] = __import__("hashlib").sha256(raw).hexdigest()
    dst = path / "plan.json"
    dst.write_text(json.dumps(manifest), encoding="utf-8")
    return dst


PICTURES = {
    ("low", "x.png"): ((64, 64), (200, 30, 30)),
    ("low", "y.png"): ((32, 64), (210, 20, 20)),
    ("high", "x.png"): ((96, 64), (30, 30, 200)),
    ("high", "y.png"): ((64, 128), (20, 20, 210)),
}
MIXED_RECORDS = [
    dict(cycle=1, pos=0, root="low", image="x.png", caption="score 7, sky, @_@"),
    dict(cycle=1, pos=1, root="high", image="x.png", caption="best quality, cloud, @demo"),
    dict(cycle=1, pos=2, root="low", image="y.png", caption="low y one"),
    dict(cycle=1, pos=3, root="high", image="y.png", caption="high y one"),
    dict(cycle=1, pos=4, root="low", image="x.png", caption="low x two, cloud"),
    dict(cycle=2, pos=0, root="high", image="y.png", caption="high y two, cloud"),
    dict(cycle=2, pos=1, root="low", image="x.png", caption="low x three"),
    dict(cycle=2, pos=2, root="high", image="x.png", caption="high x two"),
    dict(cycle=2, pos=3, root="low", image="y.png", caption="low y two"),
    dict(cycle=2, pos=4, root="high", image="y.png", caption="high y three"),
]
V1_RECORDS = [
    dict(cycle=1, pos=0, root="low", image="x.png", caption="score 7, sky, @_@"),
    dict(cycle=1, pos=1, root="low", image="y.png", caption="low y one"),
    dict(cycle=1, pos=2, root="low", image="x.png", caption="low x two, cloud"),
    dict(cycle=2, pos=0, root="low", image="x.png", caption="low x three"),
    dict(cycle=2, pos=1, root="low", image="y.png", caption="low y two"),
]


def make_fixture(root, kind):
    from PIL import Image
    base = root / kind
    base.mkdir(parents=True, exist_ok=True)
    names = ("low", "high") if kind == "mixed" else ("low",)
    for name in names:
        (base / name).mkdir(exist_ok=True)
    for (name, image), ((w, h), colour) in PICTURES.items():
        if name not in names:
            continue
        Image.new("RGB", (w, h), colour).save(base / name / image)
        (base / name / image).with_suffix(".txt").write_text("WRONG TEXT", encoding="utf-8")
    if kind == "mixed":
        manifest = dict(format="dts.visit_plan", version=2, source_variant="mixed",
                        roots={"low": "low", "high": "high"},
                        root_variants={"low": "1024", "high": "1536"},
                        cycle_counts=[5, 5], visits="visits.jsonl")
        return _write(base, MIXED_RECORDS, manifest)
    manifest = dict(format="dts.visit_plan", version=1, source_variant="1024",
                    roots={"low": "low"}, cycle_counts=[3, 2], visits="visits.jsonl")
    return _write(base, V1_RECORDS, manifest)


def config(path, root):
    return dict(visit_plan_config=str(path), resolution="128,128", enable_bucket=True,
                bucket_no_upscale=True, min_bucket_reso=32, max_bucket_reso=128, bucket_reso_steps=32,
                seed=45, train_batch_size=1, gradient_accumulation_steps=2, max_data_loader_n_workers=0,
                persistent_data_loader_workers=False, flip_aug=True, alpha_mask=False,
                cache_latents=True, cache_latents_to_disk=True,
                visit_latent_cache_dir=str(root / "cache"), output_dir=str(root / "out"))


def _log(path, stage, msg=""):
    line = "%s %s %s" % (time.strftime("%H:%M:%S"), stage, msg)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")
    print(line, flush=True)


class GradState:
    def __init__(self):
        self.sync_gradients = False

    def _set_sync_gradients(self, value):
        self.sync_gradients = value


class StubAccelerator:
    """Only the surface VisitRuntime uses; trainer state files are synthetic."""

    def __init__(self, rank, log_path):
        import torch
        self.num_processes = 2
        self.process_index = rank
        self.device = torch.device("cpu")
        self.gradient_accumulation_steps = 2
        self.gradient_state = GradState()
        self.optimizer_step_was_skipped = False
        self._models = [object()]
        self._optimizers = [object()]
        self._schedulers = [object()]
        self.scaler = object()
        self._log = log_path
        self._rank = rank

    @property
    def sync_gradients(self):
        return self.gradient_state.sync_gradients

    def save_state(self, name):
        folder = Path(name)
        folder.mkdir(parents=True, exist_ok=True)
        if self._rank == 0:
            for item in ("model.safetensors", "optimizer.bin", "scheduler.bin", "scaler.pt"):
                (folder / item).write_bytes(b"demo")
        (folder / ("random_states_%d.pkl" % self._rank)).write_bytes(b"demo")

    def wait_for_everyone(self):
        pass

    def free_memory(self):
        pass


def rank_main(rank, root, kind, phase, tree):
    log_path = root / kind / phase / ("rank%d.log" % rank)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE="2",
                      MASTER_ADDR="127.0.0.1", MASTER_PORT="29527", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", ACCELERATE_USE_CPU="true")
    _log(log_path, "stage", "1-env")
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    _log(log_path, "stage", "2-torch")
    from datetime import timedelta
    dist.init_process_group("gloo", rank=rank, world_size=2, timeout=timedelta(seconds=60),
                            init_method=(log_path.parent / "rendezvous").as_uri())
    _log(log_path, "stage", "3-init-done")
    try:
        sys.path.insert(0, str(tree))
        sys.path.insert(0, str(REPO))
        from library import dataset as native, strategy_anima, strategy_base
        from tests.test_visit_plan_flip import _Tokenizer
        from mikazuki.visit_plan import fingerprint
        from mikazuki.visit_plan_runtime import VisitRuntime

        class Encoder(torch.nn.Module):
            device, dtype = torch.device("cpu"), torch.float32

            def __init__(self):
                super().__init__()
                self.register_buffer("scale", torch.ones(1))

            def encode_pixels_to_latents(self, images):
                return images[:, :1, ::8, ::8].repeat(1, 16, 1, 1) * self.scale

        strategy_base.TokenizeStrategy.set_strategy(_Tokenizer())
        base = root / kind
        state_dir = base / "state"
        args = dict(config(base / "plan.json", base))
        if phase == "restart":
            args["resume"] = str(state_dir)
        from types import SimpleNamespace
        ns = SimpleNamespace(**args)
        runtime = VisitRuntime(ns, "anima-finetune", dataset_module=native, tokenizer=_Tokenizer())
        _log(log_path, "stage", "4-plan",
             "next_batch=%d world=%d rank=%d" % (runtime.next_batch, runtime.world_size, runtime.rank))
        strategy_base.LatentsCachingStrategy._strategy = strategy_anima.AnimaLatentsCachingStrategy(True, 1, False)
        runtime.dataset.set_current_strategies()
        _log(log_path, "stage", "5-strategies")
        acc = StubAccelerator(rank, log_path)
        runtime.dataset.new_cache_latents(Encoder(), acc)
        stats1 = dict(runtime.dataset.cache_stats)
        runtime.dataset.new_cache_latents(Encoder(), acc)
        stats2 = dict(runtime.dataset.cache_stats)
        _log(log_path, "stage", "6-cache", "first=%s second=%s" % (stats1, stats2))
        assets = runtime.schedule.assets
        if runtime.next_batch == 0:
            assert stats1["assets"] == assets, stats1
            assert stats1["encoded"] == assets and stats1["invalid"] == 0, stats1
            assert stats2 == dict(assets=assets, hits=assets, encoded=0, invalid=0), stats2

        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.fill_(1.0)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        model_file = base / ("model_step1_rank%d.pt" % rank)
        if phase == "restart":
            model.load_state_dict(torch.load(model_file, weights_only=True))
        torch.manual_seed(700 + rank)
        batches = []
        steps = []
        loader = runtime.dataloader(acc)
        _log(log_path, "stage", "7-loader")
        for batch in loader:
            number = batch["visit_batch"]
            _, end, valid = runtime.schedule.window(number)
            local = runtime.schedule.local(number, rank)
            ids = [runtime.plan[i].id for i in local]
            valid_flag = batch["visit_valid"]
            if valid_flag:
                assert batch["visit_ids"] == ids, (batch["visit_ids"], ids)
                assert batch["captions"] == [runtime.plan[i].caption for i in local]
            else:
                assert ids == [] and batch["visit_ids"] == [None], (ids, batch["visit_ids"])
                assert batch["loss_weights"].abs().sum().item() == 0
            values = batch["latents"] if batch["latents"] is not None else batch["images"]
            if valid_flag:
                assert values is not None
                idx = local[0]
                visit = runtime.plan[idx]
                bucket = runtime.schedule.buckets.select(*runtime.schedule.sizes[2 * idx:2 * idx + 2])[0]
                if batch["latents"] is not None:
                    assert tuple(values.shape[2:]) == (bucket[1] // 8, bucket[0] // 8), (values.shape, bucket)
                else:
                    assert tuple(values.shape[2:]) == (bucket[1], bucket[0]), (values.shape, bucket)
                positive = bool(values[0, 0, 0, 0].item() > 0)
                assert positive == (runtime.plan.variant(visit.root) == "1024"), (visit.id, positive)
                flip_id = fingerprint(["anima-flip-v1", runtime.schedule.seed, visit.id])
                assert batch["flippeds"] == [int(flip_id[:2], 16) < 128], batch["flippeds"]
            values_ids = [float(i[0] * 10 + i[1]) if i else 500.0 for i in batch["visit_ids"]]
            with runtime.accumulate(acc, batch):
                pred = model(torch.tensor(values_ids, dtype=torch.float32).reshape(-1, 1)).reshape(-1)
                loss = runtime.loss(pred, batch)
                (loss / runtime.schedule.accumulation).backward()
                if acc.sync_gradients:
                    grad = model.weight.grad.item()
                    opt.step()
                    opt.zero_grad()
            if acc.sync_gradients:
                start, _, window_valid = runtime.schedule.window(number)
                local_x = []
                for b in range(start, end):
                    local_x.extend([float(i[0] * 10 + i[1]) for i in
                                    [runtime.plan[x].id for x in runtime.schedule.local(b, rank)]])
                expect_grad = runtime.world_size * sum(local_x) / window_valid
                assert abs(grad - expect_grad) < 1e-4, (grad, expect_grad)
                step = runtime.commit(batch, acc)
                steps.append(dict(step=step, grad=grad, weight=model.weight.item(), batch_end=end))
                if step == 1:
                    runtime.save_state(acc, state_dir)
                    torch.save(model.state_dict(), model_file)
                _log(log_path, "stage", "step", "step=%d grad=%.6f" % (step, grad))
            batches.append(dict(batch=number, ids=batch["visit_ids"], captions=batch["captions"],
                                valid=valid_flag, placeholder_ids=batch["visit_ids"]))
        result = dict(kind=kind, phase=phase, rank=rank, batches=batches, steps=steps,
                      stats1=stats1, stats2=stats2, next_batch=runtime.next_batch,
                      finished=runtime.finished, total_batches=runtime.total_batches)
        (log_path.parent / ("rank%d.json" % rank)).write_text(json.dumps(result), encoding="utf-8")
        _log(log_path, "stage", "8-finished", "batches=%d steps=%d" % (len(batches), len(steps)))
        runtime.plan.close()
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        _log(log_path, "stage", "9-destroyed")


def _run_phase(root, kind, phase, tree):
    phase_dir = root / kind / phase
    phase_dir.mkdir(parents=True, exist_ok=True)
    logs = []
    procs = []
    env = dict(os.environ, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", PYTHONUTF8="1")
    for rank in (0, 1):
        p = phase_dir / ("rank%d.out" % rank)
        f = open(p, "w", encoding="utf-8")
        logs.append((p, f))
        procs.append(subprocess.Popen(
            [sys.executable, "-B", "-u", "-m", "tests.test_visit_plan_mixed_ddp", "--rank",
             str(root), kind, phase, str(tree), str(rank)], cwd=str(REPO), env=env,
            stdout=f, stderr=subprocess.STDOUT))
    deadline = time.time() + RANK_TIMEOUT
    timed_out = False
    while time.time() < deadline and any(p.poll() is None for p in procs):
        time.sleep(0.5)
    if any(p.poll() is None for p in procs):
        timed_out = True
        for p in procs:
            if p.poll() is None:
                p.kill()
        for p in procs:
            try:
                p.wait(timeout=15)
            except Exception:
                pass
    for _, f in logs:
        f.close()
    for p in procs:
        if p.poll() is None:
            p.kill()
    return timed_out, [p.returncode for p in procs]


def _phase_stage(path):
    last = ""
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if " stage " in line:
                last = line.split(" stage ", 1)[1]
    except Exception:
        pass
    return last


def _tail(path, n=3):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def run(root):
    from mikazuki.anima_runtime import materialize_anima_runtime_tree
    root = Path(root)
    tree = materialize_anima_runtime_tree(("visit_plan",), source_dir=REPO / "sd-scripts",
                                          cache_root=root / "trainer-cache")
    for kind in ("v1", "mixed"):
        make_fixture(root, kind)
    summary = {}
    for kind in ("v1", "mixed"):
        for phase in ("continuous", "restart"):
            timed_out, codes = _run_phase(root, kind, phase, tree)
            stage0 = _phase_stage(root / kind / phase / "rank0.log")
            stage1 = _phase_stage(root / kind / phase / "rank1.log")
            summary[f"{kind}|{phase}"] = dict(timed_out=timed_out, codes=codes,
                                              rank0_last_stage=stage0, rank1_last_stage=stage1)
            print("phase", kind, phase, "timeout", timed_out, "codes", codes,
                  "last stages", stage0, "|", stage1, flush=True)
            if timed_out or any(c != 0 for c in codes):
                for r in (0, 1):
                    for suffix in ("log", "out"):
                        print("--- %s/%s rank%d.%s tail ---" % (kind, phase, r, suffix))
                        print(_tail(root / kind / phase / ("rank%d.%s" % (r, suffix)), 8))
                return 2 if timed_out else 1
    # compare continuous and restart results
    for kind in ("v1", "mixed"):
        for rank in (0, 1):
            cont = json.loads((root / kind / "continuous" / ("rank%d.json" % rank)).read_text(encoding="utf-8"))
            rest = json.loads((root / kind / "restart" / ("rank%d.json" % rank)).read_text(encoding="utf-8"))
            resume_next = rest["batches"][0]["batch"] if rest["batches"] else cont["total_batches"]
            expected = [b for b in cont["batches"] if b["batch"] >= resume_next]
            assert [b["batch"] for b in rest["batches"]] == [b["batch"] for b in expected], (kind, rank)
            assert [b["ids"] for b in rest["batches"]] == [b["ids"] for b in expected], (kind, rank)
            assert [b["captions"] for b in rest["batches"]] == [b["captions"] for b in expected], (kind, rank)
            expected_steps = [s for s in cont["steps"] if s["step"] > 1]
            assert [(s["step"], round(s["grad"], 6)) for s in rest["steps"]] == \
                   [(s["step"], round(s["grad"], 6)) for s in expected_steps], (kind, rank)
            assert rest["steps"][-1]["weight"] == cont["steps"][-1]["weight"], (kind, rank)
            summary[f"{kind}|rank{rank}"] = dict(continuous_batches=len(cont["batches"]),
                                                 restart_batches=len(rest["batches"]),
                                                 steps=[s["step"] for s in cont["steps"]],
                                                 placeholder_batches=sum(1 for b in cont["batches"] if not b["valid"]),
                                                 cache_first=cont["stats1"], cache_second=cont["stats2"])
    (root / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print("mixed DDP checks passed", json.dumps(summary, sort_keys=True), flush=True)
    return 0


class MixedDDP(unittest.TestCase):
    def test_two_rank_gloo_v1_then_mixed(self):
        import importlib.util
        if not all(importlib.util.find_spec(m) for m in ("torch", "accelerate", "PIL")):
            self.skipTest("torch/accelerate/PIL unavailable")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = dict(os.environ, PYTHONPATH=str(REPO), CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", PYTHONUTF8="1")
        timeout = int(os.environ.get("VISIT_MIXED_DDP_TIMEOUT", "600"))
        try:
            proc = subprocess.run([sys.executable, "-B", "-u", "-m", "tests.test_visit_plan_mixed_ddp",
                                   tmp.name], cwd=str(REPO), env=env, text=True, capture_output=True,
                                  encoding="utf-8", timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            self.fail("mixed DDP runner timed out: %s" % (exc,))
        self.assertEqual(proc.returncode, 0, proc.stdout[-6000:] + proc.stderr[-4000:])


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--rank":
        rank_main(int(args[5]), Path(args[1]), args[2], args[3], args[4])
    else:
        raise SystemExit(run(args[0]))
