"""Extract pre-Q states and frozen readouts once. No full image model is used during 0A."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from .features import digest, fingerprint, publish, read_json, write_json

# One-based, deliberately disjoint depth, seed and spatial holdouts.
LAYERS = {"train": (1, 10, 19, 24, 33, 40), "dev": (5, 14, 22, 28, 36, 39),
          "test": (4, 12, 21, 26, 34, 38)}
SIGMAS = (.2, .5, .8)
TOL = 1e-5


def response(am, frozen_ca, z, condition):
    if (frozen_ca.training or any(p.requires_grad for p in frozen_ca.parameters())
            or z.ndim != 3 or z.size(2) != frozen_ca.query_dim or not z.size(1)
            or condition.shape != (z.size(0), 512, 1024)):
        raise ValueError("expected frozen readout, sampled image queries and 512 physical context rows")
    params = am.attention.AttentionParams.create_attention_params("torch", False)
    return frozen_ca(z.detach(), params, condition)


def _verify(actual, target):
    error = (actual - target).abs().max().item()
    if actual.shape != target.shape or not torch.isfinite(actual).all() or not error <= TOL:
        raise ValueError(f"cross-attention replay mismatch ({error})")
    return error


@torch.no_grad()
def capture(am, dit, x, t, context, layers, positions):
    """Do not register on q_proj. It would be too late to replay the original module."""
    if len(dit.blocks) != 40 or dit.training or any(p.requires_grad for p in dit.parameters()):
        raise ValueError("expected a frozen 40-block image model")
    hooks, result = [], {}

    def record(layer):
        def save(_module, inputs, output):
            if layer in result or inputs[0].ndim != 3 or not torch.equal(inputs[2], context):
                raise ValueError("ambiguous probe boundary")
            result[layer] = inputs[0][:, positions].clone(), output[:, positions].clone()
        return save

    try:
        for layer in layers:
            hooks.append(dit.blocks[layer - 1].cross_attn.register_forward_hook(record(layer)))
        pad = x.new_zeros(x.size(0), 1, x.size(-2), x.size(-1))
        route = {"condition_type": "precomputed_final"} if getattr(dit, "_dts_q35_native_v1", False) else {}
        dit(x=x, timesteps=t, context=context, padding_mask=pad, **route)
    finally:
        for hook in hooks:
            hook.remove()
    if set(result) != set(layers):
        raise ValueError("missing probe layers")
    for layer, (z, expected) in result.items():
        ca = dit.blocks[layer - 1].cross_attn
        result[layer] = z, expected, _verify(response(am, ca, z, context), expected)
    return result


def _context(teacher, key, device):
    c = teacher[key]["c"]
    return F.pad(c.float().to(device)[None], (0, 0, 0, 512 - len(c)))


def _positions(size, count, part, seed):
    # One permutation, disjoint slices for all partitions, even if the shapes differ.
    rank = list(LAYERS).index(part)
    pool = torch.arange(rank, size, len(LAYERS))
    if len(pool) < count:
        raise ValueError("too few independent positions for the requested holdouts")
    return pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:count]].tolist()


def anchors(split, *, count, seed, per_partition, shape=None, latents=None, latents_sha256=None, base_id=None):
    """Only use explicitly supplied, already scaled latents. No VAE or training data discovery."""
    if not (16 <= count <= 64 and 1 <= per_partition <= 1024 and 0 <= seed < 1 << 63):
        raise ValueError("invalid K, seed or number of probe anchors")
    if (shape is None) == (latents is None) or bool(latents) != bool(latents_sha256):
        raise ValueError("choose synthetic dimensions or one pinned latent archive")
    data = {}
    if latents is not None:
        from .zero_b import read_latents
        approved = {r["key"]: r["split"] for r in split.rows if r["trusted"] and r["split"] in LAYERS}
        data = read_latents(latents, checksum=latents_sha256, split_id=split.id, base_id=base_id,
                            approved=approved, require_pair=False)
        assets = {}
        for key, (_, meta) in data.items():
            if assets.setdefault(meta["asset_id"], approved[key]) != approved[key]:
                raise ValueError("probe asset crosses partitions")
    elif len(shape) != 2 or any(d % 2 or not 2 <= d <= 512 for d in shape):
        raise ValueError("expected even latent height and width up to 512")
    result = []
    for rank, part in enumerate(LAYERS):
        rows = [r for r in split.rows if r["split"] == part and r["trusted"]
                and (latents is None or r["key"] in data)]
        if part == "test" and not rows:
            continue
        if len(rows) < per_partition:
            raise ValueError(f"insufficient trusted {part} anchors")
        for index, row in enumerate(rows[:per_partition]):
            key = row["key"]
            local_seed = seed + rank + index * len(LAYERS)
            rng = torch.Generator().manual_seed(local_seed)
            if latents is None:
                z = torch.randn(1, 16, 1, *shape, generator=rng)
            else:
                z = data[key][0].unsqueeze(2).float()
            noise = torch.randn(z.shape, generator=rng)
            positions = _positions(z.size(-1) * z.size(-2) // 4, count, part, local_seed)
            result.append((dict(key=key, part=part, seed=local_seed, positions=positions,
                                shape=list(z.shape)), z, noise))
    return result


@torch.no_grad()
def export_probes(am, dit, teacher, records, out, *, latent_id=None):
    """Use FP32 and the same normalized t=sigma as Anima's t/1000 path."""
    p = next(dit.parameters())
    if p.dtype != torch.float32:
        raise ValueError("probe reference export requires FP32")
    items, layers, files = [], {}, {}
    with publish(out) as dst:
        for anchor, z, noise in records:
            part = anchor["part"]
            c = _context(teacher, anchor["key"], p.device)
            for sigma in SIGMAS:
                x = z.lerp(noise, sigma).to(p.device)
                frames = capture(am, dit, x, c.new_tensor([sigma]), c, LAYERS[part], anchor["positions"])
                for layer, (query, full, error) in frames.items():
                    if layer not in layers:
                        ca = dit.blocks[layer - 1].cross_attn
                        name = f"layer-{layer}.safetensors"
                        save_file({k: t.cpu().contiguous() for k, t in ca.state_dict().items()}, str(dst / name))
                        files[name] = digest(dst / name)
                        layers[layer] = [ca.query_dim, ca.context_dim, ca.n_heads, ca.head_dim]
                    name = f"frame-{len(items)}.safetensors"
                    save_file({"z": query.cpu().contiguous(), "full": full.cpu().contiguous()}, str(dst / name))
                    files[name] = digest(dst / name)
                    items.append(dict(**anchor, layer=layer, sigma=sigma, t=sigma, file=name, replay_max=error))
        info = dict(schema="q35.probes.v1", teacher=teacher.id, base_id=teacher.identity["base_id"],
                    latent_id=latent_id, synthetic_latents=latent_id is None, items=items, layers=layers, files=files)
        write_json(dst / "manifest.json", info)
    return info


class ProbeBank:
    """Only sampled states and the frozen cross attention layers live here."""
    def __init__(self, am, path, split, teacher, device, *, expected=(2048, 1024, 16, 128), include_test=False):
        root = Path(path)
        if root.name == "manifest.json":
            root = root.parent
        info = read_json(root / "manifest.json")
        if (info["schema"] != "q35.probes.v1" or info["teacher"] != teacher.id
                or info["base_id"] != teacher.identity["base_id"]):
            raise ValueError("incompatible probe library")
        self.id, self.am = fingerprint(info), am
        self.parts, self.layers = defaultdict(list), {}
        self.synthetic = info["synthetic_latents"]
        self.replay_max = 0.
        approved = {r["key"]: r["split"] for r in split.rows if r["trusted"]}
        seen, positions, seeds, layouts = defaultdict(set), {}, {}, {}
        consumed, declared = set(), set()

        def tensors(name):
            consumed.add(name)
            path = root / name
            if path.is_symlink() or digest(path) != info["files"][name]:
                raise ValueError("probe file digest mismatch")
            return load_file(str(path), device="cpu")

        for i, row in enumerate(info["items"]):
            part, layer, sigma = row["part"], row["layer"], row["sigma"]
            k, seed = len(row["positions"]), row["seed"]
            if (part not in LAYERS or layer not in LAYERS[part] or approved.get(row["key"]) != part
                    or sigma not in SIGMAS or row["t"] != sigma or row["file"] != f"frame-{i}.safetensors"
                    or not 16 <= k <= 64 or len(set(row["positions"])) != k
                    or seeds.setdefault(seed, part) != part or not 0 <= row["replay_max"] <= TOL):
                raise ValueError("invalid probe partition, position or schedule")
            shape = row["shape"]
            if (len(shape) != 5 or shape[:3] != [1, 16, 1] or type(seed) is not int
                    or any(type(d) is not int or d % 2 or not 2 <= d <= 512 for d in shape[-2:])
                    or row["positions"] != _positions(shape[-2] * shape[-1] // 4, k, part, seed)
                    or layouts.setdefault(seed, (shape, k, row["key"])) != (shape, k, row["key"])):
                raise ValueError("inconsistent probe metadata")
            for pos in row["positions"]:
                if not 0 <= pos < row["shape"][-2] * row["shape"][-1] // 4 or positions.setdefault(pos, part) != part:
                    raise ValueError("invalid or reused probe position")
            group = (part, seed, row["key"])
            if (layer, sigma) in seen[group]:
                raise ValueError("duplicate probe")
            seen[group].add((layer, sigma))
            declared.add(str(layer))
            if part == "test" and not include_test:
                # Do not consult locked responses or load their readouts during fitting.
                consumed.update((row["file"], f"layer-{layer}.safetensors"))
                continue
            if layer not in self.layers:
                dims = info["layers"][str(layer)]
                if tuple(dims) != expected:
                    raise ValueError("unexpected probe architecture")
                with torch.device("meta"):
                    ca = am.Attention(*dims, qkv_format="bshd")
                state = tensors(f"layer-{layer}.safetensors")
                if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()):
                    raise ValueError("invalid readout weight")
                ca.load_state_dict(state, strict=True, assign=True)
                self.layers[layer] = ca.to(device).requires_grad_(False).eval()
            frame = tensors(row["file"])
            z = frame["z"].to(device)
            if (set(frame) != {"z", "full"} or z.shape != (1, k, expected[0]) or frame["full"].shape != z.shape
                    or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in frame.values())):
                raise ValueError("invalid probe")
            c = _context(teacher, row["key"], device)
            with torch.no_grad():
                actual = response(am, self.layers[layer], z, c)
                self.replay_max = max(self.replay_max, _verify(actual, frame["full"].to(device)))
            self.parts[part].append((row, z))
        if consumed != info["files"].keys() or declared != info["layers"].keys():
            raise ValueError("unexpected probe files or layers")
        if not {"train", "dev"} <= self.parts.keys() or any(
                len(values) != len(LAYERS[g[0]]) * len(SIGMAS) for g, values in seen.items()):
            raise ValueError("incomplete depth/noise coverage")

    def read(self, probe, condition):
        row, z = probe
        return response(self.am, self.layers[row["layer"]], z.expand(condition.size(0), -1, -1), condition)
