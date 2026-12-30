"""Read-only, same-input velocity and attention comparisons on the 40-block DiT."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re

from safetensors import safe_open
import torch

from .adapter import FLOATS, NativeAdapter, pad_condition
from .contract import NATIVE
from .features import _unique, canonical, digest, fingerprint
from .runtime import NativeFeatures, attach_native


LAYERS = (1, 10, 19, 24, 33, 40)
SIGMAS = (0.2, 0.5, 0.8)


@dataclass(frozen=True)
class Case:
    key: str
    trusted: bool
    blank: str
    peer: str | None


def cases(split, partition):
    if partition not in ("dev", "test"):
        raise ValueError("0B accepts only held-out dev or test rows")
    blanks = [r["key"] for r in split.rows if r["split"] == "calibration"]
    if len(blanks) != 1:
        raise ValueError("0B requires one approved blank prompt")
    rows = [r for r in split.rows if r["split"] == partition]
    pairs = {}
    for r in rows:
        if "pair" in r and r["trusted"] and r.get("pair_trusted", True):
            pairs.setdefault(r["pair"], []).append(r["key"])
    peers = {}
    for keys in pairs.values():
        if len(keys) == 2:
            a, b = keys
            peers[a], peers[b] = b, a
    if not peers:
        raise ValueError("0B needs at least one trusted pair in the requested partition")
    return {r["key"]: Case(r["key"], r["trusted"], blanks[0], peers.get(r["key"])) for r in rows}


def _latent(z):
    if z.ndim == 5 and z.size(2) == 1:
        z = z.squeeze(2)
    if (z.ndim != 4 or z.shape[:2] != (1, 16) or z.dtype not in FLOATS
            or any(n % 2 or not 2 <= n <= 512 for n in z.shape[2:]) or not torch.isfinite(z).all()):
        raise ValueError("expected finite [1,16,h,w] or [1,16,1,h,w] normalized Anima latent")
    return z


def read_latents(path, *, checksum, split_id, base_id, approved, require_pair=True):
    """No file discovery or image transformations. The caller pins one approved archive."""
    if not re.fullmatch("[0-9a-f]{64}", checksum or "") or digest(path) != checksum:
        raise ValueError("wrong latent archive SHA-256")
    items = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (set(meta) != {"schema", "split_id", "base_id", "vae_id", "records"}
                or meta["schema"] != "q35.latents.v1" or meta["split_id"] != split_id
                or meta["base_id"] != base_id or not re.fullmatch("[0-9a-f]{64}", meta["vae_id"])):
            raise ValueError("incompatible latent metadata")
        entries = json.loads(meta["records"], object_pairs_hook=_unique)
        if not isinstance(entries, list) or not entries or len(entries) != len(f.keys()):
            raise ValueError("invalid latent record count")
        for r in entries:
            if (not isinstance(r, dict) or set(r) != {"key", "asset_id", "crop", "flip"}
                    or not isinstance(r["key"], str) or r["key"] not in approved or r["key"] in items
                    or type(r["flip"]) is not bool or not isinstance(r["asset_id"], str)
                    or not re.fullmatch("[0-9a-f]{64}", r["asset_id"])
                    or not isinstance(r["crop"], list) or len(r["crop"]) != 4
                    or any(type(v) is not int or v < 0 for v in r["crop"])
                    or r["crop"][0] >= r["crop"][2] or r["crop"][1] >= r["crop"][3]):
                raise ValueError("unapproved or invalid latent entry")
            items[r["key"]] = r
        if items.keys() != set(f.keys()) or (require_pair and not any(approved[k].peer for k in items)):
            raise ValueError("missing latent binding or trusted pair comparison")
        return {k: (_latent(f.get_tensor(k)), r) for k, r in items.items()}


def _sample(seed, key, role, shape):
    # Per-row streams make a subset or a change in file order replayable.
    stream = int(fingerprint([seed, key, role])[:15], 16)
    return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(stream), dtype=torch.float32)


def synthetic_latents(approved, seed, height, width):
    """Exercise one approved contrast and at most one untrusted example."""
    first = next(c for c in approved.values() if c.peer)
    keys = [first.key, first.peer] + [c.key for c in approved.values() if not c.trusted][:1]
    return {k: (_sample(seed, k, "latent", (1, 16, height, width)), {"synthetic": True}) for k in keys}


def _tensor_id(x):
    data = x.detach().cpu().contiguous().view(torch.uint8).numpy()
    return fingerprint([list(x.shape), str(x.dtype), sha256(data).hexdigest()])


def _condition(store, key, device, dtype, *, teacher):
    row = store[key]
    if teacher:
        c = row["c"].to(device=device, dtype=dtype).unsqueeze(0)
        return pad_condition(c, torch.ones(c.shape[:2], dtype=torch.bool, device=device))
    e = row["e"].to(device).unsqueeze(0)
    return NativeFeatures(e, row["h"].to(device).unsqueeze(0),
                          torch.ones(e.shape[:2], dtype=torch.bool, device=device))


def _metrics(student, teacher):
    s, t = student.flatten(), teacher.flatten()
    ns, nt = s.norm(), t.norm()
    return dict(mse=float((s - t).square().mean()), amplitude=float(ns / nt) if nt > 0 else None,
                cosine=float(torch.dot(s / ns, t / nt)) if nt > 0 and ns > 0 else None)


def _compare(pred, ref=None):
    s, t = pred
    if ref is not None:
        return {k: _metrics(s[k] - ref[0][k], t[k] - ref[1][k]) for k in s}
    return {k: _metrics(s[k], t[k]) for k in s}


def _positions(height, width):
    """Centers of up to sixteen cells in the single-frame row-major patch grid."""
    if min(height, width) < 1:
        raise ValueError("empty patch grid")
    count = min(16, height * width)
    rows = min(height, max(4, (count + width - 1) // width))
    base, extra = divmod(count, rows)
    result = []
    for i in range(rows):
        y = (2 * i + 1) * height // (2 * rows)
        cols = base + int(i < extra)
        result.extend(y * width + (2 * j + 1) * width // (2 * cols) for j in range(cols))
    return result


def _predict(trainer, model, x, t, padding, condition, *, teacher):
    # Read the same image positions at each selected original layer. These
    # layer diagnostics follow the full path, unlike fixed-Z text-only probes.
    outputs = {}
    height, width = (n // model.patch_spatial for n in x.shape[-2:])
    positions = torch.tensor(_positions(height, width), device=x.device)

    def capture(number):
        def hook(module, inputs, y):
            if number in outputs or y.ndim != 3:
                raise ValueError("unexpected cross-attention output")
            if y.size(1) != height * width:
                raise ValueError("cross-attention patch grid mismatch")
            outputs[number] = y.index_select(1, positions).float().clone()
        return hook

    handles = [model.blocks[n - 1].cross_attn.register_forward_hook(capture(str(n))) for n in LAYERS]
    try:
        velocity = trainer.stage0_forward(model, x, t, condition, padding_mask=padding,
                                           condition_type="precomputed_final" if teacher else NATIVE)
    finally:
        for h in handles:
            h.remove()
    if len(outputs) != len(LAYERS) or velocity.shape != x.shape or not torch.isfinite(velocity).all():
        raise ValueError("incomplete or invalid velocity prediction")
    outputs["velocity"] = velocity.squeeze(2).float()
    return outputs


def _versions(model):
    return [(id(p), p._version) for p in (*model.parameters(), *model.buffers())]


@torch.no_grad()
def evaluate(trainer, model, native, teacher, approved, latents, *, seed):
    """The teacher archive contains only the effective rows of its frozen final C."""
    if model.training or any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError("0B validation requires all modules frozen in eval mode")
    versions = _versions(model)
    device, dtype = model.device, model.dtype
    scores = []
    for key, (latent, metadata) in latents.items():
        case = approved[key]
        z = _latent(latent).to(device=device, dtype=dtype)
        noise = _sample(seed, key, "noise", z.shape).to(device=device, dtype=dtype)
        padding = torch.zeros(1, 1, *z.shape[2:], device=device, dtype=dtype)
        target = (noise - z).float()
        prompts = [key]
        if case.trusted:
            prompts.append(case.blank)
            if case.peer:
                prompts.append(case.peer)
        contexts = {p: _condition(native, p, device, dtype, teacher=False) for p in prompts}
        targets = {p: _condition(teacher, p, device, dtype, teacher=True) for p in prompts if case.trusted}
        grid = [n // model.patch_spatial for n in z.shape[-2:]]
        inputs = dict(key=key, patch_grid_hw=grid, attention_positions=_positions(*grid),
                      geometry=metadata, latent=_tensor_id(z), noise=_tensor_id(noise),
                      padding=_tensor_id(padding), shape_4d=list(z.shape), trusted=case.trusted, peer=case.peer)
        for sigma in SIGMAS:
            # DTS uniform flow at a fixed sigma, without input perturbation.
            s = torch.tensor([sigma], dtype=torch.float32, device=device)
            t = (s * 1000).to(dtype) / 1000.0
            s = s.view(1, 1, 1, 1)
            x = ((1 - s) * z + s * noise).to(dtype).unsqueeze(2)
            row = dict(**inputs, sigma=sigma, timestep=t.item(), noisy_input=_tensor_id(x), shape_5d=list(x.shape))
            state = (x._version, t._version, padding._version)
            outputs = {}
            for prompt in prompts:
                if case.trusted:
                    old = _predict(trainer, model, x, t, padding, targets[prompt], teacher=True)
                new = _predict(trainer, model, x, t, padding, contexts[prompt], teacher=False)
                if prompt == key:
                    row["fm_mse"] = float((new["velocity"] - target).square().mean())
                if case.trusted:
                    outputs[prompt] = new, old
                if state != (x._version, t._version, padding._version):
                    raise ValueError("condition path mutated shared inputs")
            if case.trusted:
                row["teacher_fm_mse"] = float((outputs[key][1]["velocity"] - target).square().mean())
                row["absolute"] = _compare(outputs[key])
                row["minus_blank"] = _compare(outputs[key], outputs[case.blank])
                if case.peer:
                    row["minus_peer"] = _compare(outputs[key], outputs[case.peer])
            scores.append(row)
    if versions != _versions(model):
        raise ValueError("validation changed weights or buffers")
    canonical(scores)  # reject non-finite metrics before publishing
    untrusted_fm = []
    for sigma in SIGMAS:
        errors = [r["fm_mse"] for r in scores if not r["trusted"] and r["sigma"] == sigma]
        if errors:
            untrusted_fm.append(dict(sigma=sigma, count=len(errors), mean=sum(errors) / len(errors)))
    return dict(scores=scores, untrusted_fm=untrusted_fm, updates=0, shared_backbone=True, cfg=False, seed=seed,
                sigmas=list(SIGMAS), layers=list(LAYERS), dtype=str(dtype))


def synthetic_fm_kd(vs, vt, noise, latent, lam):
    """Per-sample, unweighted synthetic control only. No training reduction."""
    if vs.shape != noise.shape or vs.shape != latent.shape or not 0 <= lam <= 1:
        raise ValueError("invalid velocity control")
    target = noise.detach().float() - latent.detach().float()
    fm = (vs.float() - target).square().flatten(1).mean(1)
    if lam == 0:
        return fm
    if vt is None or vt.shape != vs.shape:
        raise ValueError("missing same-input teacher prediction")
    return fm + lam * (vs.float() - vt.detach().float()).square().flatten(1).mean(1)


def self_test(trainer, seed):
    """Full-width bridge and 40 narrow image blocks. No checkpoints or external data."""
    torch.random.default_generator.manual_seed(seed)
    am = trainer.anima_models
    model = am.Anima(
        max_img_h=16, max_img_w=16, max_frames=4, in_channels=16, out_channels=16, patch_spatial=2,
        patch_temporal=1, model_channels=32, num_blocks=40, num_heads=2, mlp_ratio=2.0, pos_emb_cls="rope3d",
        use_adaln_lora=True, adaln_lora_dim=8, rope_enable_fps_modulation=False,
    )
    for name, p in model.named_parameters():
        if "adaln_modulation" in name:
            torch.nn.init.normal_(p, std=0.2)
    student = NativeAdapter(am)
    attach_native(model, student).requires_grad_(False).eval()
    native = {k: dict(e=torch.randn(i, 2560), h=torch.randn(i, 2560)) for i, k in enumerate("0ABU", 1)}
    teacher = {k: dict(c=torch.randn(i, 1024)) for i, k in enumerate("0BA", 1)}
    approved = {k: Case(k, k != "U", "0", peer) for k, peer in zip("ABU", ("B", "A", None))}
    latents = synthetic_latents(approved, seed, 4, 4)
    result = evaluate(trainer, model, native, teacher, approved, latents, seed=seed)
    # Test autograd only on synthetic tensors. No optimizer, .grad write or parameter update.
    case = result["scores"][0]
    z = latents["A"][0]
    noise = _sample(seed, "A", "noise", z.shape)
    x = ((1 - case["sigma"]) * z + case["sigma"] * noise).unsqueeze(2)
    if _tensor_id(x) != case["noisy_input"]:
        raise ValueError("synthetic gradient input mismatch")
    features = _condition(native, "A", "cpu", torch.float32, teacher=False)
    t, padding = torch.tensor([case["timestep"]]), torch.zeros(1, 1, 4, 4)
    with torch.no_grad():
        c = _condition(teacher, "A", "cpu", torch.float32, teacher=True)
        ref = trainer.stage0_forward(model, x, t, c, condition_type="precomputed_final", padding_mask=padding)
    student.train_inputs(query=True, source=True)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if set(params) != {"llm_adapter.query_proj.weight", "llm_adapter.source_proj.weight"}:
        raise ValueError("wrong synthetic gradient ownership")
    versions = _versions(model)
    y = trainer.stage0_forward(model, x, t, features, condition_type=NATIVE, padding_mask=padding)
    loss = synthetic_fm_kd(y.squeeze(2), None, noise, z, 0.).mean()
    combined = synthetic_fm_kd(y.squeeze(2), ref.squeeze(2), noise, z, .25).mean()
    grads = torch.autograd.grad(loss, tuple(params.values()), retain_graph=True)
    both = torch.autograd.grad(combined, tuple(params.values()))
    student.requires_grad_(False)
    if (not all(torch.isfinite(g).all() and g.norm() > 0 for g in (*grads, *both))
            or versions != _versions(model) or float(loss.detach()) != case["fm_mse"]):
        raise ValueError("failed synthetic same-input gradient comparison")
    return dict(**result, gradient_norms={k: float(g.norm()) for k, g in zip(params, grads)},
                fm_kd_gradient_norms={k: float(g.norm()) for k, g in zip(params, both)})
