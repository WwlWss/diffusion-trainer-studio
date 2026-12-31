"""Optional, train-only native query initialization with a held-out decision."""
from __future__ import annotations

from math import isfinite, sqrt
import re

import torch


def _spans(row, ids, text, reserved):
    # Exporters mark unverified round trips (-1, -1). Reject overlaps again,
    # before considering IDs, so even special tokens invalidate a shared span.
    spans = [(a, b, i) for i, (a, b) in enumerate(row["offsets"].tolist()) if 0 <= a < b <= len(text)]
    spans.sort()
    result, covered = {}, 0
    for j, (a, b, i) in enumerate(spans):
        if (covered <= a and (j + 1 == len(spans) or b <= spans[j+1][0])
                and int(row[ids][i]) not in reserved and re.fullmatch(r" ?[@a-zA-Z0-9_-]+", text[a:b])
                and any(c.isalnum() for c in text[a:b])):
            result[(a, b)] = i
        covered = max(covered, b)
    return result


def _pairs(row, n, t, reserved):
    text = row["caption"]
    if n["truncated"] or t["truncated"] or row.get("teacher", text) != text:
        return
    source = _spans(n, "ids", text, reserved[0])
    target = _spans(t, "t5_ids", text, reserved[1])
    for span, i in source.items():
        if span in target:
            j = target[span]
            yield (int(n["ids"][i]), int(t["t5_ids"][j])), n["e"][i], t["x"][j]


def _blocks(split, native, teacher, part, seen, report, *, baseline=None, enabled=True):
    # Use one observation per token pair. While scoring dev, 'seen' already
    # includes every fitted pair. Repeated text and punctuation cannot dominate.
    reserved = (set(native.identity["reserved_ids"]), set(teacher.identity["reserved_ids"]))
    inputs, targets = [], []
    energy = target_energy = 0.
    rows = matched = inputs_n = targets_n = occurrences = 0
    start = len(seen)
    for row in split.rows:
        if row["split"] != part or not row["trusted"]:
            continue
        key = row["key"]
        n, t = native[key], teacher[key]
        rows += 1
        if baseline is not None:
            # All effective train rows supply scale, even with no alignable
            # token. The two sequences need not have equal lengths.
            pred = n["e"].double() @ baseline.T
            energy += float(pred.square().sum())
            inputs_n += pred.numel()
            target_energy += float(t["x"].double().square().sum())
            targets_n += t["x"].numel()
        if not enabled:
            continue
        eligible = False
        for pair, e, x in _pairs(row, n, t, reserved):
            eligible = True
            occurrences += 1
            if pair in seen:
                continue
            seen.add(pair)
            inputs.append(e.double())
            targets.append(x.double())
            if len(inputs) == 256:
                yield torch.stack(inputs), torch.stack(targets)
                inputs.clear()
                targets.clear()
        matched += int(eligible)
    if inputs:
        yield torch.stack(inputs), torch.stack(targets)
    report[part] = dict(rows=rows, matched_rows=matched, coverage=matched / max(1, rows),
                        occurrences=occurrences, independent_pairs=len(seen)-start)
    if baseline is not None:
        if not (energy > 0 and target_energy > 0 and isfinite(energy) and isfinite(target_energy)):
            raise ValueError("need finite nonzero training data to calibrate the random query projection")
        report["train_rms"] = sqrt(target_energy / targets_n)
        report["random_scale"] = report["train_rms"] / sqrt(energy / inputs_n)


def _solve(gram, cross, alpha, report):
    if report["train"]["independent_pairs"] == 0:
        report.update(rank=0, reason="no_reliable_pairs")
        return None
    try:
        eigen = torch.linalg.eigvalsh(gram)
        if not torch.isfinite(eigen).all():
            report.update(reason="nonfinite_solution")
            return None
        rank = int((eigen > eigen[-1] * gram.size(0) * torch.finfo(gram.dtype).eps).sum())
        report.update(rank=rank)
        if rank < gram.size(0):
            report.update(reason="rank_deficient")
            return None
        penalty = alpha * float(gram.trace()) / gram.size(0)
        if not isfinite(penalty):
            report.update(reason="nonfinite_solution")
            return None
        report.update(regularization=penalty, gram_condition=float(eigen[-1] / eigen[0]))
        gram.diagonal().add_(penalty)
        return torch.linalg.solve(gram, cross).T
    except torch.linalg.LinAlgError:
        report.update(reason="solve_failed")
        return None


@torch.no_grad()
def initialize_query(student, split, native, teacher, *, enabled=True, seed=20261230, alpha=1e-3):
    """Set only query_proj.weight. Never fit a sample or RMS statistic on dev."""
    if (type(enabled) is not bool or type(seed) is not int or not 0 <= seed < 2**63
            or type(alpha) not in (float, int) or not isfinite(alpha) or alpha <= 0):
        raise ValueError("invalid query initialization policy")
    weight = student.query_proj.weight
    out, width = weight.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    baseline = torch.empty(out, width, dtype=torch.float64, device="cpu")
    baseline.uniform_(-1 / sqrt(width), 1 / sqrt(width), generator=gen)
    report = dict(method="random_rms", seed=seed, enabled=enabled, alpha=alpha)
    seen = set()
    if enabled:
        gram = baseline.new_zeros(width, width)
        cross = baseline.new_zeros(width, out)
    for e, x in _blocks(split, native, teacher, "train", seen, report, baseline=baseline, enabled=enabled):
        gram.addmm_(e.T, e)
        cross.addmm_(e.T, x)
    # Compare the matrices at their eventual storage precision.
    result = (baseline * report["random_scale"]).to(weight.dtype).double()
    if not torch.isfinite(result).all() or not result.any():
        raise ValueError("cannot represent calibrated projection at student precision")
    if not enabled:
        report.update(reason="disabled")
    else:
        candidate = _solve(gram, cross, alpha, report)
        if candidate is not None:
            candidate = candidate.to(weight.dtype).double()
            if not torch.isfinite(candidate).all():
                candidate = None
                report.update(reason="nonfinite_solution")
        initial_error = fitted_error = 0.
        count = 0
        for e, x in _blocks(split, native, teacher, "dev", seen, report):
            count += x.numel()
            initial_error += float((e @ result.T - x).square().sum())
            if candidate is not None:
                fitted_error += float((e @ candidate.T - x).square().sum())
        report["dev_random_mse"] = initial_error / count if count and isfinite(initial_error) else None
        report["dev_ridge_mse"] = (
            fitted_error / count if count and candidate is not None and isfinite(fitted_error) else None
        )
        if candidate is not None:
            if not count:
                report.update(reason="no_independent_dev_pairs")
            elif not (isfinite(initial_error) and isfinite(fitted_error)):
                report.update(reason="nonfinite_validation")
            elif fitted_error >= initial_error:
                report.update(reason="no_validation_improvement")
            else:
                result = candidate
                report.update(method="ridge", reason="improved")
    weight.copy_(result)
    return report
