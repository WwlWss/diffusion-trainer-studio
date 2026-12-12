"""Read-only CPU comparison of SD3.5 Medium Full-BF16 stability checkpoints."""

from itertools import combinations
import math
from pathlib import Path

from safetensors.torch import load_file
import torch

from tools.sd35_stability_state import ADAPTER_SHAPES, MODULES


_COMPONENTS = ("attention", "mlp", "modulation_norm")


def _validate_values(value, where):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or not torch.isfinite(value).all().item():
            raise ValueError(f"{where}: invalid state tensor")
    elif isinstance(value, dict):
        for key, child in value.items():
            _validate_values(child, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for child in value:
            _validate_values(child, where)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where}: non-finite scalar")


def _equal(left, right):
    """Compare decoded payloads, including tensor bits and Python scalar types."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                                right.contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, dict):
        keys = {(type(k), k) for k in left}
        return keys == {(type(k), k) for k in right} and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return left.hex() == right.hex()
    return left == right


def _read(folder):
    weights = load_file(str(folder / "model.safetensors"), device="cpu")
    if weights.keys() != ADAPTER_SHAPES.keys():
        raise ValueError(f"{folder}: unexpected adapter tensor inventory")
    for key, shape in ADAPTER_SHAPES.items():
        t = weights[key]
        if t.dtype != torch.bfloat16 or tuple(t.shape) != shape or not torch.isfinite(t).all().item():
            raise ValueError(f"{folder}: invalid BF16 adapter tensor {key}")
        if key.endswith(".alpha") and t.item() != 4:
            raise ValueError(f"{folder}: expected alpha=rank=4 for {key}")

    def state(name):
        path = folder / (name + ".bin")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or not payload:
            raise ValueError(f"{path}: expected a nonempty state dictionary")
        _validate_values(payload, path)
        return payload

    return weights, state("optimizer"), state("scheduler")


def _component(left, right, component):
    changed = different_bits = different_tensors = changed_products = elements = modules = 0
    squared = absolute = maximum = product_squared = 0.0
    for name, group in MODULES.items():
        if group != component:
            continue
        modules += 1
        up, down = name + ".lora_up.weight", name + ".lora_down.weight"
        a, b = left[up].double(), left[down].double()
        new_b = right[down].double()
        da, db = right[up].double() - a, new_b - b
        for key, delta in ((up, da), (down, db)):
            different_bits += (left[key].view(torch.int16) != right[key].view(torch.int16)).sum().item()
            elements += delta.numel()
            count = torch.count_nonzero(delta).item()
            if count:
                different_tensors += 1
                changed += count
                squared += delta.square().sum().item()
                magnitude = delta.abs()
                maximum = max(maximum, magnitude.max().item())
                absolute += magnitude.sum().item()

        # alpha/rank = 1. The effective update is da @ new_b + a @ db.
        # Its squared Frobenius norm needs only two 8x8 Gram matrices.
        u = torch.cat((da, a), dim=1)
        v = torch.cat((new_b, db), dim=0)
        value = ((u.T @ u) * (v @ v.T)).sum().item()
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name}: invalid squared product distance")
        product_squared += value
        changed_products += int(value > 0)

    return dict(modules=modules, elements=elements, different_tensors=different_tensors,
                different_elements=changed, bitwise_different_elements=different_bits,
                weight_l2=math.sqrt(squared), effective_frobenius=math.sqrt(product_squared),
                effective_modules_changed=changed_products, max_abs=maximum, sum_abs=absolute)


def _measure(left, right, *, update=None):
    components = {key: _component(left[0], right[0], key) for key in _COMPONENTS}
    parts = components.values()
    if update is not None:
        for key, part in components.items():
            if not part["different_elements"] or not part["effective_modules_changed"]:
                raise ValueError(f"{update}: no effective update for {key}")
    totals = {k: sum(p[k] for p in parts) for k in (
        "modules", "elements", "different_tensors", "different_elements",
        "bitwise_different_elements", "effective_modules_changed",
    )}
    l2 = math.hypot(*(p["weight_l2"] for p in parts))
    return dict(**totals, components=components, weight_l2=l2,
                effective_frobenius=math.hypot(*(p["effective_frobenius"] for p in parts)),
                max_abs=max(p["max_abs"] for p in parts),
                mean_abs=sum(p["sum_abs"] for p in parts) / totals["elements"],
                rmse=l2 / math.sqrt(totals["elements"]),
                weights_equal=totals["bitwise_different_elements"] == 0,
                optimizer_equal=_equal(left[1], right[1]), scheduler_equal=_equal(left[2], right[2]))


def check_final_buffers(step: Path, final: Path):
    """Train-end serialization must preserve the last update, not just its clock."""
    for name in ("optimizer.bin", "scheduler.bin"):
        left = torch.load(step / name, map_location="cpu", weights_only=True)
        right = torch.load(final / name, map_location="cpu", weights_only=True)
        if not _equal(left, right):
            raise ValueError(f"Last step and final {name} differ")


def compare_runs(runs: dict[str, tuple[Path, Path]]) -> dict:
    """Compare (parent, final) state directories for A/C or A/B/C/D.

    A and B train continuously. C and D both resume from A's parent. All
    distances use A's parent-to-final update in the corresponding space.
    State structure and provenance are audited separately by the caller.
    """
    labels = sorted(runs)
    if labels not in (["A", "C"], ["A", "B", "C", "D"]):
        raise ValueError("expected runs A/C or A/B/C/D")
    for label in set(labels) & {"C", "D"}:
        if runs[label][0].resolve() != runs["A"][0].resolve():
            raise ValueError(f"{label}: expected A's parent")

    parents = {k: _read(runs[k][0]) for k in labels if k in ("A", "B")}
    ends = {k: _read(runs[k][1]) for k in labels}
    updates = {k: _measure(parents.get(k, parents["A"]), ends[k], update=k) for k in labels}
    pairs = {a + b: _measure(ends[a], ends[b]) for a, b in combinations(labels, 2)}
    parent_ab = _measure(parents["A"], parents["B"]) if "B" in parents else None
    for row in [*updates.values(), *pairs.values(), parent_ab]:
        if row is not None:
            row["weight_ratio"] = row["weight_l2"] / updates["A"]["weight_l2"]
            row["effective_ratio"] = row["effective_frobenius"] / updates["A"]["effective_frobenius"]
    return dict(updates=updates, pairs=pairs, parent_AB=parent_ab)
