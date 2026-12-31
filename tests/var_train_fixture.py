"""Generate the tiny offline Visit Plan for the real variable training loop."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image
import toml
import torch
from torch import nn

from mikazuki.anima_conditioning import var_artifacts, var_training
from mikazuki.anima_conditioning.features import digest
from mikazuki.anima_conditioning.var_model import NATIVE_VAR, VariableAdapter, VarCondition, attach_variable
from mikazuki.visit_plan import VisitPlan
from tests.anima_ddp_cases import policy_for
from tests.test_q35_runtime import narrow_image
from tests.var_feature_fixture import build_synthetic


class TinyAdapter(VariableAdapter):
    """Keep transport, grouping and ownership. Full Adapter coverage lives in test_var_model."""
    def __init__(self):
        nn.Module.__init__(self)
        self.query_proj = nn.Linear(8, 8)
        self.source_proj = nn.Linear(8, 8)
        self.out_proj = nn.Linear(8, 1024)

    def forward(self, e, h, mask):
        x = self.query_proj(e[..., :8].float()) + self.source_proj(h[..., :8].float())
        out = self.out_proj(x).masked_fill(~mask[..., None], 0.)
        lengths = tuple(mask.sum(1).tolist())
        return VarCondition(nn.functional.pad(out, (0, 0, 0, max(0, 512-out.size(1)))), lengths)


class Encoder(nn.Module):
    dtype, device = torch.float32, torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.ones(1))

    def encode_pixels_to_latents(self, images):
        return images[:, :1, ::8, ::8].repeat(1, 16, 1, 1) * self.scale


def build(am, cfg, identity, base_id, device):
    torch.manual_seed(735)
    model = narrow_image(am)
    for name, p in model.named_parameters():
        if "adaln_modulation" in name:
            nn.init.normal_(p, std=0.1)
    return attach_variable(model, TinyAdapter()).to(device)


@contextmanager
def synthetic():
    """No training, data loader or optimizer replacements. Never load external weights."""
    def inspect(path, identity, base_id):
        return dict(sha256=digest(path), base_id=base_id)
    with patch.object(var_artifacts, "inspect", inspect), patch.object(var_artifacts, "build_model", build), \
            patch.object(var_training, "_load_vae", lambda args: Encoder()):
        yield


def make_fixture(root: Path, *, mixed=True, muon=True, cache="disk", accumulation=2,
                 checkpoint=False, freeze=(), suffix="X", short_run=False):
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    roots = {"lo": "1024", "other": "1024", "hi": "1536" if mixed else "1024"}
    for i, key in enumerate(roots):
        folder = root / key
        folder.mkdir()
        w = 64 if i == 2 else 32
        image = Image.new("RGBA", (w, 32), color=(28+i, 6, 9, 32))
        image.paste((172+i, 60, 140, 230), (w//2, 0, w, 32))
        image.save(folder / "x.png")
        (folder / "x.txt").write_bytes(b"\xffnot a caption")
    short = " abc\n"
    long = "a" * 511 + suffix
    cycles = [
        [("lo", short), ("other", "a" * 511), ("lo", "b"), ("lo", short), ("lo", "C")],
        [("lo", long), ("lo", short), ("other", "b"), ("lo", short), ("hi", short)],
        [("lo", "a" * 511 + "Y"), ("lo", short), ("lo", long), ("hi", short), ("lo", "b"),
         ("lo", short), ("other", "b"), ("lo", "C"), ("lo", short), ("lo", short)],
    ]
    if short_run:
        cycles = [[("lo", long), ("lo", short)]]
        roots = {"lo": "1024"}
        mixed = False
    visits = root / "visits.jsonl"
    with visits.open("wb") as f:
        for c, cycle in enumerate(cycles, 1):
            for i, (key, text) in enumerate(cycle):
                row = dict(cycle=c, pos=i, root=key, image="x.png", caption=text)
                f.write((json.dumps(row) + "\n").encode())
    meta = dict(format="dts.visit_plan", version=1, source_variant="1024", roots={k:k for k in roots},
                cycle_counts=list(map(len, cycles)), visits=visits.name, visits_sha256=digest(visits))
    if mixed:
        meta.update(version=2, source_variant="mixed", root_variants=roots)
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(meta), encoding="utf-8")
    features = root / "features.json"
    with VisitPlan(plan_path) as plan, build_synthetic(features, plan) as store:
        assert store.encoder_id
    policy = policy_for("C" if muon else "D")
    comps = policy["components"]
    del comps["qwen3"]
    for key in ("query_proj", "source_proj"):
        comps["dit.llm_adapter." + key] = dict(train=True, optimizer_profile="adamw", learning_rate=1.e-4)
    for key in freeze:
        comps["dit.llm_adapter" + ("." + key if key else "")] = dict(train=False)
    sidecar = root / "policy.json"
    sidecar.write_text(json.dumps(policy), encoding="utf-8")
    for key in ("base", "adapter", "vae"):
        (root / key).write_bytes(("synthetic " + key).encode())
    cfg = dict(condition_type=NATIVE_VAR, q35_max_tokens=2048, q35_overflow="error",
               visit_plan_config=str(plan_path), q35_feature_manifest=str(features),
               parameter_policy_config=str(sidecar), q35_adapter_manifest=str(root / "adapter"),
               pretrained_model_name_or_path=str(root / "base"), vae=str(root / "vae"),
               output_dir=str(root / "out"), output_name="first", save_every_n_steps=1,
               resolution="128,128", enable_bucket=True, bucket_no_upscale=True, min_bucket_reso=32,
               max_bucket_reso=128, bucket_reso_steps=32, flip_aug=True, alpha_mask=True,
               train_batch_size=2, seed=4, gradient_accumulation_steps=accumulation,
               gradient_checkpointing=checkpoint, cache_latents=cache != "off",
               cache_latents_to_disk=cache == "disk", max_grad_norm=0.04, lr_scheduler="linear")
    if cache == "disk":
        cfg["visit_latent_cache_dir"] = str(root / "cache")
    path = root / "train.toml"
    path.write_text(toml.dumps(cfg), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(make_fixture(Path(sys.argv[1])))
