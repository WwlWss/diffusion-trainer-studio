"""Single-process FP32 oracle over *the same* global visit windows.

No VisitRuntime.loss, Accelerate, distributed calls, policy router, composite
optimizer or scheduler here. All expected group assignments follow from this
tiny model's structure. Muon's Newton-Schulz internally uses BF16 on both
sides, using the pinned implementation. Never loosen the FP32 tolerances for
an observed mismatch. Same-topology replay is additionally bitwise checked.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tests.anima_ddp_probe import CLIP


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(4, 4, bias=False)
        self.k = nn.Linear(4, 4, bias=False)
        self.v = nn.Linear(4, 4)
        self.norm = nn.RMSNorm(4)

    def forward(self, x, context):
        q = self.norm(self.q(x))
        weights = (q @ self.k(context).transpose(-2, -1) / 2).softmax(-1)
        return weights @ self.v(context)


class MiniDiT(nn.Module):
    def __init__(self, use_checkpoint):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.input = nn.Linear(4, 4)
        self.llm_adapter = nn.Linear(4, 4)
        self.self_attn = Attention()
        self.cross_attn = Attention()
        self.mlp = nn.Sequential(nn.Linear(4, 8), nn.SiLU(), nn.Linear(8, 4))
        self.adaln_modulation = nn.Linear(4, 4)

    def block(self, x, context):
        x = x + self.self_attn(x, x)
        x = x + self.cross_attn(x, context)
        return x + self.mlp(x)

    def forward(self, x, context, noise, time):
        x = self.input(x + time * noise)
        context = self.llm_adapter(context)
        if self.use_checkpoint:
            out = checkpoint(self.block, x, context, use_reentrant=False)
        else:
            out = self.block(x, context)
        return out + self.adaln_modulation(time.expand_as(out))


def sample_losses(model, ids):
    # No global RNG consumption. The dummy sample has a real nonzero objective.
    samples = []
    for identity in ids:
        seed = (identity[0] * 1000 + identity[1]) if identity is not None else 999
        g = torch.Generator().manual_seed(seed)
        samples.append((torch.randn(3, 3, 4, generator=g), torch.rand(1, 1, generator=g)))
    tensors, times = zip(*samples)
    x, context, noise = torch.stack(tensors).unbind(1)
    result = model(x, context, noise, torch.stack(times))
    return (result - noise).square().mean((1, 2))


def digest(values):
    h = sha256()
    for value in values:
        if isinstance(value, torch.Tensor):
            h.update(str((value.dtype, tuple(value.shape))).encode())
            h.update(value.detach().cpu().numpy().tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def gradient_copy(model):
    return {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.requires_grad}


def compare(actual, expected, stage, step):
    assert actual.keys() == expected.keys(), (stage, step, set(actual) ^ set(expected))
    worst = dict(absolute=0., relative=0., parameter=None)
    for name, ref in expected.items():
        value = actual[name]
        torch.testing.assert_close(value, ref, atol=1e-6, rtol=1e-5,
                                   msg=lambda s: f"step {step}, {stage}, {name}: {s}")
        delta = (value - ref).abs()
        absolute = delta.max().item()
        if absolute > worst["absolute"]:
            worst.update(absolute=absolute, parameter=name)
        worst["relative"] = max(worst["relative"], (delta / ref.abs().clamp_min(1e-6)).max().item())
    return worst


def route(name, p, policy):
    component = {
        "self_attn": "dit.self_attention", "cross_attn": "dit.cross_attention",
        "adaln_modulation": "dit.modulation", "mlp": "dit.mlp",
        "llm_adapter": "dit.llm_adapter", "input": "dit.base_other",
    }[name.split(".")[0]]
    entry = policy["components"][component]
    if not entry["train"]:
        return None
    fallback = entry["optimizer_profile"] == "muon" and p.ndim != 2
    prefix = "fallback_" if fallback else ""
    return (entry[prefix + "optimizer_profile"], entry[prefix + "learning_rate"],
            component, "fallback" if fallback else "primary")


def optimizer_tensors(optimizers, model, step):
    """Validate per-parameter state coverage and exact step counters."""
    names = {p: name for name, p in model.named_parameters() if p.requires_grad}
    stats = {}
    seen = set()
    for profile, child in optimizers.items():
        for group in child.param_groups:
            muon = profile == "muon"
            if muon:
                assert group["use_muon"] and group.get("step", 0) == step
            for p in group["params"]:
                assert p in names and p not in seen
                seen.add(p)
                if step:
                    record = child.state[p]
                    if muon:
                        assert set(record) == {"momentum_buffer"}
                    else:
                        assert set(record) == {"exp_avg", "exp_avg_sq", "step"}
                        assert record["step"].item() == step
                    for key, tensor in record.items():
                        stats[names[p] + "." + key] = tensor
        assert set(child.state) == ({p for g in child.param_groups for p in g["params"]} if step else set())
    assert seen == set(names)
    return stats


class Reference:
    def __init__(self, model, policy, steps):
        from pytorch_optimizer import Muon

        self.model, self.steps = model, steps
        self.routes = {}
        self.frozen = {}
        groups = defaultdict(dict)
        for name, p in model.named_parameters():
            target = route(name, p, policy)
            p.requires_grad_(target is not None)
            if target is None:
                self.frozen[name] = p.detach().clone()
                continue
            self.routes[name] = target
            profile, rate = target[:2]
            item = groups[profile].setdefault(rate, dict(params=[], lr=rate, initial_lr=rate))
            if profile == "muon":
                item["use_muon"] = True
            item["params"].append(p)
        classes = {"muon": Muon, "adamw": torch.optim.AdamW}
        self.optimizers = {profile: classes[profile](list(rates.values()), **policy["optimizer_profiles"][profile]["args"])
                           for profile, rates in groups.items()}

    def scale(self, completed):
        # The real scheduler is sd-scripts linear with one warm-up step.
        if completed == 0:
            return 0.
        return max(0., (self.steps - completed) / (self.steps - 1))

    def advance(self, ids, step):
        for child in self.optimizers.values():
            child.zero_grad(set_to_none=True)
        # Independent arithmetic mean, directly over the effective global batch.
        sample_losses(self.model, ids).mean().backward()
        before = gradient_copy(self.model)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), CLIP).item()
        assert math.isfinite(norm) and norm > CLIP
        clipped = gradient_copy(self.model)
        for child in self.optimizers.values():
            for group in child.param_groups:
                group["lr"] = group["initial_lr"] * self.scale(step - 1)
            child.step()
        return before, clipped, norm

    def check_state(self, model, children, step):
        params = dict(model.named_parameters())
        for name, original in self.frozen.items():
            live = params[name]
            assert not live.requires_grad and live.grad is None and torch.equal(original, live), name
        expected = optimizer_tensors(self.optimizers, self.model, step)
        states = optimizer_tensors(children, model, step)
        weights = compare(params, dict(self.model.named_parameters()), "weight", step)
        state = compare(states, expected, "optimizer", step)
        return weights, state, digest([*params.values(), *(states[k] for k in sorted(states))])
