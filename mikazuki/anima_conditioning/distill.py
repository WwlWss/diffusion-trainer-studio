"""0A single-process, deterministic updates from immutable offline records."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random

import torch
from torch.nn.utils.rnn import pad_sequence

from .adapter import PROJECTIONS, source_only_probe
from .features import canonical, check_output, digest, fingerprint, publish, read_json, write_json
from .local import environment, single_process
from .losses import Metrics, bridge_terms, response_terms


@dataclass(frozen=True)
class Budget:
    stage: str
    steps: int
    batch: int = 32
    micro: int = 2
    interval: int = 50
    seed: int = 20261230
    source_lr: float = 1e-4
    query_lr: float = 1e-4
    core_lr: float = 0.
    pair_weight: float = .5
    warmup: float = .05
    clip: float = 1.
    blank_pairs: bool = True

    def __post_init__(self):
        if self.stage not in ("source", "native") or type(self.blank_pairs) is not bool:
            raise ValueError("unknown stage or blank policy")
        if (any(type(x) is not int or x < 1 for x in (self.steps, self.batch, self.micro, self.interval))
                or self.batch < self.micro or type(self.seed) is not int or not 0 <= self.seed < 1 << 63):
            raise ValueError("invalid steps, batch, interval or seed")
        if (any(not math.isfinite(x) or x < 0 for x in (self.source_lr, self.query_lr, self.core_lr,
                                                        self.warmup, self.pair_weight, self.clip))
                or min(self.source_lr, self.query_lr, self.clip) <= 0 or self.warmup > 1
                or (self.stage == "source" and self.core_lr)):
            raise ValueError("invalid optimizer or loss settings")

    def scale(self, completed):
        return min(1., (completed + 1) / max(1, math.ceil(self.steps * self.warmup)))


def _pack(groups, limit):
    packet = []
    for group in groups:
        if len(group) > limit:
            raise ValueError("microbatch must fit each contrast pair")
        if len(packet) + len(group) > limit:
            yield packet
            packet = []
        packet.extend(group)
    if packet:
        yield packet


class Examples:
    """A pair never straddles a microbatch. Empty is a reference only, never a scored example."""
    def __init__(self, split, native, teacher, probes=None):
        self.split, self.native, self.teacher, self.probes = split, native, teacher, probes
        self.blank = next((r["key"] for r in split.rows if r["split"] == "calibration"), None)
        self.rows = {r["key"]: r for r in split.rows}

    def groups(self, part, budget):
        groups, contrast = [], {}
        for r in self.split.rows:
            if r["split"] != part or not r["trusted"]:
                continue
            if budget.stage == "native" and "pair" in r:
                contrast.setdefault(r["pair"], []).append(r)
            else:
                groups.append([r["key"]])
        for rows in contrast.values():
            keys = [r["key"] for r in rows]
            if len(keys) == 2 and all(r.get("pair_trusted", True) for r in rows):
                groups.append(keys)
            else:
                groups.extend([k] for k in keys)
        if not groups or any(len(g) > budget.micro for g in groups):
            raise ValueError(f"no trusted {part} samples or pair exceeds microbatch")
        if budget.stage == "native" and (self.probes is None or not self.probes.parts.get(part)):
            raise ValueError(f"missing {part} probes")
        return groups

    def batches(self, groups, budget):
        for keys in _pack(groups, budget.micro):
            pairs = []
            if budget.stage == "native":
                first = {}
                for i, k in enumerate(keys):
                    row = self.rows[k]
                    if "pair" in row and row.get("pair_trusted", True):
                        pair = row["pair"]
                        if pair in first:
                            pairs.append((first[pair], i))
                        first[pair] = i
                if self.blank is not None and budget.blank_pairs:
                    pairs.extend((i, len(keys)) for i in range(len(keys)))
            yield keys, pairs

    def forward(self, model, budget, keys, pairs, probes, metrics, totals):
        device = model.source_proj.weight.device
        selected = keys + ([self.blank] if any(b == len(keys) for _, b in pairs) else [])
        native = [self.native[k] for k in selected]
        old = [self.teacher[k] for k in selected]
        lengths = [len(n["ids"]) for n in native]

        def pad(rows, field, size=None):
            tensors = [r[field] for r in rows]
            if size:
                tensors[0] = torch.nn.functional.pad(tensors[0], (0, 0, 0, size - len(tensors[0])))
            return pad_sequence(tensors, batch_first=True).to(device=device, dtype=torch.float32)

        def mask(ns):
            return (torch.arange(max(ns)) < torch.tensor(ns)[:, None]).to(device)

        h, m, c = pad(native, "h"), mask(lengths), pad(old, "c", 512)
        if budget.stage == "source":
            mt = mask([len(r["x"]) for r in old])
            bridge = source_only_probe(model, pad(old, "x"), mt, h, m)
            terms = bridge_terms(bridge, c, mt)
            metrics.observe("source", terms, lengths)
            return terms["loss"].sum() / totals[0]

        student = model(pad(native, "e"), h, m)
        # Reuse only within this graph. Even the teacher response uses this exact Z.
        loss = 0.
        for probe in probes:
            with torch.no_grad():
                rt = self.probes.read(probe, c)
            rs = self.probes.read(probe, student)
            absolute, delta = response_terms(rs, rt, pairs)
            absolute = {k: v[:len(keys)] for k, v in absolute.items()}
            metrics.observe("absolute", absolute, lengths[:len(keys)], probe[0])
            metrics.observe("pair", delta, [max(lengths[a], lengths[b]) for a, b in pairs], probe[0])
            if pairs:
                for tag, want_blank in (("blank", True), ("contrast", False)):
                    indices = [i for i, (_, b) in enumerate(pairs) if (b == len(keys)) == want_blank]
                    if indices:
                        metrics.observe(tag, {k: v[indices] for k, v in delta.items()},
                                        [max(lengths[pairs[i][0]], lengths[pairs[i][1]]) for i in indices])
            loss = loss + absolute["loss"].sum() / totals[0]
            if pairs:
                loss = loss + budget.pair_weight * delta["loss"].sum() / totals[1]
        return loss / len(probes)


@torch.no_grad()
def evaluate(model, data, budget, part="dev"):
    if part not in {"dev", "test"}:
        raise ValueError("select a held-out partition")
    groups = data.groups(part, budget)
    batches = list(data.batches(groups, budget))
    metrics = Metrics()
    probes = data.probes.parts[part] if budget.stage == "native" else ()
    for keys, pairs in batches:
        data.forward(model, budget, keys, pairs, probes, metrics, (len(keys), len(pairs)))
    return dict(partition=part, trusted=sum(map(len, groups)),
                excluded=sum(1 for r in data.rows.values() if r["split"] == part and not r["trusted"]),
                probes=len(probes), metrics=metrics.report())


class Windows:
    """Checkpoint the next unconsumed group. End-of-epoch tails are genuine smaller updates."""
    def __init__(self, groups, budget):
        self.groups, self.budget = groups, budget
        self.epoch = self.offset = 0
        self.order = None

    def next(self):
        if self.order is None:
            self.order = self.groups.copy()
            random.Random(self.budget.seed + self.epoch).shuffle(self.order)
        groups, n = [], 0
        while self.offset < len(self.order):
            group = self.order[self.offset]
            if n + len(group) > self.budget.batch:
                break
            groups.append(group)
            n += len(group)
            self.offset += 1
        if self.offset == len(self.order):
            self.offset = 0
            self.epoch += 1
            self.order = None
        return groups

    def cursor(self):
        return [self.epoch, self.offset]


def _optimizer(model, budget):
    model.eval()
    model.train_inputs(query=budget.stage == "native", source=True, core=budget.core_lr > 0)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if any(v.dtype != torch.float32 for v in params.values()):
        raise ValueError("0A optimizer requires FP32 weights")
    groups = []
    for name, lr in (("source_proj", budget.source_lr), ("query_proj", budget.query_lr), ("core", budget.core_lr)):
        entries = [v for k, v in params.items() if (k not in PROJECTIONS if name == "core" else k == name + ".weight")]
        if entries:
            groups.append(dict(name=name, params=entries, lr=lr, peak_lr=lr))
    if len(params) != sum(len(g["params"]) for g in groups):
        raise ValueError("optimizer ownership mismatch")
    return params, torch.optim.AdamW(groups, weight_decay=0., foreach=False)


def _norm(tensors):
    return torch.stack([x.detach().norm() for x in tensors]).norm().item()


def _lr(optimizer, budget, step):
    return {g["name"]: g["peak_lr"] * budget.scale(step) for g in optimizer.param_groups}


def _save(path, binding, params, opt, budget, step, windows, baseline, device):
    with publish(path) as dst:
        state = dict(parameters={k: v.detach().cpu() for k, v in params.items()}, optimizer=opt.state_dict(),
                     python=random.getstate(), torch=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        progress = dict(step=step, cursor=windows.cursor(), next_lr=_lr(opt, budget, step),
                        baseline=baseline, binding=binding)
        state["progress"] = fingerprint(progress)
        file = dst / "state.pt"
        torch.save(state, file)
        if torch.load(file, weights_only=True, map_location="cpu")["progress"] != state["progress"]:
            raise ValueError("checkpoint readback failed")
        write_json(dst / "complete.json", dict(**progress, sha256=digest(file)))


def _restore(path, binding, params, opt, budget, windows, device):
    path = Path(path)
    info = read_json(path / "complete.json")
    sha = info.pop("sha256")
    if info["binding"] != binding:
        raise ValueError("incompatible stage, frozen inputs, optimizer, code or environment")
    step = info["step"]
    if type(step) is not int or not 1 <= step <= budget.steps or info["next_lr"] != _lr(opt, budget, step):
        raise ValueError("invalid update or scheduler cursor")
    for _ in range(step):
        windows.next()
    if windows.cursor() != info["cursor"] or digest(path / "state.pt") != sha:
        raise ValueError("incorrect checkpoint cursor or digest")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    if state["progress"] != fingerprint(info) or state["parameters"].keys() != params.keys():
        raise ValueError("incompatible checkpoint inventory")
    expected = opt.state_dict()["param_groups"]
    actual = state["optimizer"]["param_groups"]
    for old, new in zip(actual, expected, strict=True):
        if old != dict(new, lr=new["peak_lr"] * budget.scale(step - 1)):
            raise ValueError("optimizer parameter groups changed")
    for key, p in params.items():
        t = state["parameters"][key]
        if t.shape != p.shape or t.dtype != p.dtype or not torch.isfinite(t).all():
            raise ValueError("incompatible trainable state")
    moments = state["optimizer"]["state"]
    if set(moments) != {k for group in expected for k in group["params"]}:
        raise ValueError("incorrect Adam inventory")
    for group, saved in zip(opt.param_groups, expected):
        for p, index in zip(group["params"], saved["params"], strict=True):
            item = moments[index]
            if (item.keys() != {"step", "exp_avg", "exp_avg_sq"} or item["step"].item() != step
                    or (item["exp_avg_sq"] < 0).any() or any(
                        item[k].shape != p.shape or item[k].dtype != p.dtype or not torch.isfinite(item[k]).all()
                        for k in ("exp_avg", "exp_avg_sq"))):
                raise ValueError("incorrect Adam state")
    opt.load_state_dict(state["optimizer"])
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state["parameters"][k])
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    return step, info["baseline"]


def fit(model, origin, data, budget, out, *, resume=None, stop_after=None):
    """Always resume from the same starting artifact. Only trainable deltas are checkpointed."""
    single_process()
    out = check_output(out)
    if (origin["encoder_id"] != data.native.encoder_id or origin["base_id"] != data.teacher.identity["base_id"]
            or data.native.info["split_id"] != data.split.id or data.teacher.info["split_id"] != data.split.id):
        raise ValueError("incompatible base, native tower or partition")
    end = budget.steps if stop_after is None else stop_after
    if type(end) is not int or not 1 <= end <= budget.steps:
        raise ValueError("stop-after outside schedule")
    device = model.source_proj.weight.device
    params, opt = _optimizer(model, budget)
    windows = Windows(data.groups("train", budget), budget)
    data.groups("dev", budget)
    binding = dict(schema="q35.0a.v1", interface="q35_native_v1", world=1, origin=origin["sha256"],
                   base_id=origin["base_id"], encoder_id=data.native.encoder_id, teacher_id=data.teacher.encoder_id,
                   split=data.split.id, native=data.native.id, teacher=data.teacher.id,
                   probes=data.probes.id if data.probes else None, trainable=list(params),
                   budget=asdict(budget), environment=environment(device), optimizer="AdamW-wd0",
                   scheduler="linear-warmup-constant", loss="masked-source-or-image-response-v1")
    step = 0
    if resume:
        step, baseline = _restore(resume, binding, params, opt, budget, windows, device)
        if end <= step:
            raise ValueError("no remaining updates before requested stop")
    else:
        random.seed(budget.seed)
        torch.manual_seed(budget.seed)
        baseline = evaluate(model, data, budget)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "run.json", dict(binding=binding, baseline=baseline))
    with (out / "curve.jsonl").open("x", encoding="utf8", newline="\n") as curve:
        while step < end:
            groups = windows.next()
            packets = list(data.batches(groups, budget))
            totals = [sum(len(x[i]) for x in packets) for i in (0, 1)]
            probes = []
            if budget.stage == "native":
                library = data.probes.parts["train"]
                probes = [library[step % len(library)]]
            lr = _lr(opt, budget, step)
            for g in opt.param_groups:
                g["lr"] = lr[g["name"]]
            opt.zero_grad(set_to_none=True)
            metrics = Metrics()
            for keys, pairs in packets:
                loss = data.forward(model, budget, keys, pairs, probes, metrics, totals)
                loss.backward()
            if any(p.grad is None for p in params.values()):
                raise ValueError("disconnected trainable parameter")
            grad = {g["name"]: _norm(p.grad for p in g["params"]) for g in opt.param_groups}
            if not all(math.isfinite(v) and v > 0 for v in grad.values()):
                raise ValueError("zero or non-finite gradient on a trainable group")
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), budget.clip, error_if_nonfinite=True)
            before = {k: v.detach().clone() for k, v in params.items()}
            opt.step()
            if any(not torch.isfinite(p).all() for p in params.values()):
                raise ValueError("non-finite update")
            updates = {}
            for group in opt.param_groups:
                owners = {id(p) for p in group["params"]}
                keys = [k for k, v in params.items() if id(v) in owners]
                updates[group["name"]] = (_norm(params[k] - before[k] for k in keys)
                                           / max(_norm(before[k] for k in keys), 1e-12))
            del before
            if not all(math.isfinite(v) and v > 0 for v in updates.values()):
                raise ValueError("empty or non-finite optimizer update")
            step += 1
            record = dict(step=step, groups=groups, next_cursor=windows.cursor(), probe=probes[0][0] if probes else None,
                          samples=totals[0], pairs=totals[1], lr=lr, grad=grad, norm=norm.item(),
                          relative_update=updates, metrics=metrics.report())
            if step % budget.interval == 0 or step == end:
                record["dev"] = evaluate(model, data, budget)
                _save(out / f"step-{step:06d}", binding, params, opt, budget, step, windows, baseline, device)
            curve.write(canonical(record) + "\n")
            curve.flush()
    return dict(step=step, complete=step == budget.steps, baseline=baseline, dev=record["dev"],
                binding=fingerprint(binding))
