"""FP32 per-example terms. Only the calibration bridge has a shared token grid."""
from collections import defaultdict

import torch
import torch.nn.functional as F


def bridge_terms(student, teacher, mask):
    if (student.shape != teacher.shape or student.shape[1:] != (512, 1024)
            or mask.ndim != 2 or mask.dtype != torch.bool or not 1 <= mask.size(1) <= 512
            or mask.size(0) != student.size(0) or not mask.any(1).all()):
        raise ValueError("invalid teacher query grid")
    n = mask.size(1)
    a, b = student[:, :n].float(), teacher[:, :n].detach().float()

    def average(value):
        return (value * mask).sum(1) / mask.sum(1)

    energy = average(b.square().mean(-1)).clamp_min(1e-8)
    cosine = average(F.cosine_similarity(a, b, dim=-1))
    mse = average((a - b).square().mean(-1)) / energy
    return dict(loss=mse + .1 * (1 - cosine), relative_mse=mse, cosine=cosine,
                amplitude=(average(a.square().mean(-1)) / energy).sqrt())


def response_terms(student, teacher, pairs):
    """The rows are image positions, never token indices. Indices are local to a microbatch."""
    if student.ndim != 3 or student.shape != teacher.shape or not student.numel():
        raise ValueError("incompatible image responses")
    s, t = student.float(), teacher.detach().float()

    def power(x):
        return x.square().mean((1, 2))

    def stats(x, y, denominator):
        return dict(loss=power(x - y) / denominator,
                    amplitude=(power(x) / power(y).clamp_min(1e-8)).sqrt(),
                    cosine=F.cosine_similarity(x.flatten(1), y.flatten(1), dim=1))

    e = power(t).clamp_min(1e-8)
    absolute = stats(s, t, e)
    if not pairs:
        return absolute, {}
    if any(i == j or min(i, j) < 0 or max(i, j) >= len(s) for i, j in pairs):
        raise ValueError("contrast pair outside microbatch")
    left, right = torch.tensor(pairs, dtype=torch.long, device=s.device).T
    ds, dt = s[left] - s[right], t[left] - t[right]
    floor = .01 * (e[left] + e[right]) / 2
    delta = stats(ds, dt, (power(dt) + floor).clamp_min(1e-8))
    delta["weak"] = (power(dt) <= floor).float()
    return absolute, delta


class Metrics:
    """Keep sums/counts separately, including tails, per probe and by native length."""
    def __init__(self):
        self.groups = defaultdict(lambda: defaultdict(float))

    def observe(self, term, values, lengths, probe=None):
        if not values:
            return
        data = torch.stack([v.detach() for v in values.values()], dim=1)
        if data.size(0) != len(lengths) or not torch.isfinite(data).all():
            raise ValueError("non-finite or incomplete metrics")
        for n, row in zip(lengths, data.tolist()):
            tags = [term, f"{term}/length/{'1-64' if n <= 64 else '65-256' if n <= 256 else '257-512'}"]
            if probe:
                tags += [f"{term}/layer/{probe['layer']}", f"{term}/sigma/{probe['sigma']}"]
            for tag in tags:
                target = self.groups[tag]
                target["count"] += 1
                for name, value in zip(values, row):
                    target[name] += value

    def report(self):
        return {tag: {k: int(v) if k in ("count", "weak") else v / group["count"]
                      for k, v in group.items()} for tag, group in self.groups.items()}
