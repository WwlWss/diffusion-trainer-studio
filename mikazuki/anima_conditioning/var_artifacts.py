"""Explicit, lossless migration. No Stage 0 optimizer state is accepted here."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys

import torch
from safetensors import safe_open

from . import artifacts
from .features import digest, fingerprint, publish, read_json, write_json
from .var_model import NATIVE_VAR, MASK_POLICY, VariableAdapter, attach_variable
from .var_tokens import stage0_identity, LENGTH_POLICY

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "manifest.json"


def _check_origins(tree, phase):
    for name, module in tuple(sys.modules.items()):
        if name != "library" and not name.startswith("library."):
            continue
        path = getattr(module, "__file__", None)
        reason = "missing"
        if path:
            try:
                origin = Path(path).resolve(strict=True)
                if origin.is_relative_to(tree) and origin.is_file():
                    continue
                reason = "outside" if not origin.is_relative_to(tree) else "not_file"
            except (OSError, RuntimeError, TypeError, ValueError):
                reason = "unresolved"
        # DDP propagates this exception across ranks. Do not include local paths.
        label = name if all(part.isidentifier() for part in name.split(".")) else "library.<other>"
        loader = type(getattr(module, "__loader__", None)).__name__
        extended = str(path).startswith("\\\\?\\")
        raise RuntimeError(
            f"Conflicting sd-scripts imports. phase={phase} module={label} reason={reason} "
            f"loader={loader} source_extended={extended} tree={tree.name}. "
            "Run the variable trainer in a new process."
        )


def staged(cache):
    """Each process uses exactly one pinned set of Anima modules."""
    from mikazuki.anima_runtime import _CACHE_ROOT, materialize_anima_runtime_tree

    published = materialize_anima_runtime_tree((NATIVE_VAR,), ROOT / "sd-scripts", cache)
    # On Windows a non-strict resolve concurrent with parent creation can retain
    # an extended path prefix. Re-open the original spelling once the root exists.
    # Confirm the published directory identity before using the new spelling.
    root = _CACHE_ROOT if cache is None else Path(cache)
    tree = root.resolve(strict=True) / published.name
    if tree.resolve(strict=True) != tree or not tree.samefile(published):
        raise RuntimeError("Staged sd-scripts directory identity changed during publication.")
    _check_origins(tree, "before")
    if str(tree) not in sys.path:
        sys.path.insert(0, str(tree))
    from library import anima_models as am
    _check_origins(tree, "after")
    return am


def _binding(identity, base_id, original):
    legacy_id = fingerprint(stage0_identity(identity))
    if (original["base_id"] != base_id or original["encoder_id"] != legacy_id
            or original["stage"] not in ("native_aligned", "image_adapted")):
        raise ValueError("expected an aligned Stage 0 adapter for this base, tower and extraction identity")
    return dict(schema="anima.variable.adapter.v1", interface=NATIVE_VAR, stage=original["stage"],
                base_id=base_id, encoder_id=fingerprint(identity), source_encoder_id=legacy_id,
                source_manifest_sha256=fingerprint(original), source_weights_sha256=original["sha256"],
                depth=40, minimum_slots=512, max_tokens=identity["max_length"],
                length_policy=LENGTH_POLICY, mask_policy=MASK_POLICY, eos=identity["eos_token_id"])


def inspect(path, identity, base_id):
    """The original archived metadata still authenticates the exact old weight file."""
    path = Path(path)
    src = path.parent / "source"
    original = artifacts.read_manifest(src)
    record = _binding(identity, base_id, original)
    if (path.name != MANIFEST or fingerprint(read_json(path)) != fingerprint(record)
            or digest(src / "adapter.safetensors") != original["sha256"]):
        raise ValueError("variable adapter provenance or weights changed")
    return record


def _load(am, directory, record):
    return artifacts.load_adapter(am, directory, base_id=record["base_id"],
                                  encoder_id=record["source_encoder_id"])[0]


def migrate(am, source, out, *, identity, base):
    info = artifacts.inspect_base(am, base, image_only=True)
    directory = artifacts._directory(source)
    if Path(out).resolve().is_relative_to(directory.resolve()):
        raise ValueError("keep variable artifacts outside the read-only Stage 0 directory")
    original = artifacts.read_manifest(directory)
    record = _binding(identity, info["sha256"], original)
    # Verify the source via the unmodified loader, including all tensor records.
    _load(am, directory, record)
    with publish(out) as dest:
        target = dest / "source"
        target.mkdir()
        for name in (MANIFEST, "adapter.safetensors"):
            shutil.copyfile(directory / name, target / name)
        write_json(dest / MANIFEST, record)
        inspect(dest / MANIFEST, identity, info["sha256"])
        load_adapter(am, dest / MANIFEST, identity, info["sha256"])
    return record


def load_adapter(am, path, identity, base_id):
    record = inspect(path, identity, base_id)
    source = _load(am, Path(path).parent / "source", record)
    with torch.random.fork_rng(devices=[]):
        result = VariableAdapter(am).to(dtype=next(source.parameters()).dtype)
    result.load_state_dict(source.state_dict(), strict=True)
    if (len(result.state_dict()) != 119 or sum(p.numel() for p in result.parameters()) != 107_007_488
            or len(result.blocks) != 6 or not all(torch.equal(t, result.state_dict()[k])
                                                  for k, t in source.state_dict().items())):
        raise ValueError("variable adapter must preserve every tensor")
    return result


def build_model(am, config, identity, base_id, device):
    from .runtime import image_model

    adapter = load_adapter(am, config["q35_adapter_manifest"], identity, base_id)
    image = image_model(am, config["pretrained_model_name_or_path"], base_id=base_id,
                        device=device, dtype=torch.float32)
    # FP32 masters for ordinary mixed precision. The migrated artifact retains its original dtype.
    adapter.to(device=device, dtype=torch.float32)
    # inv_freq is nonpersistent. A BF16 round trip would leave rounded
    # frequencies in memory while a cold reload reconstructs FP32 frequencies.
    adapter.rotary_emb = am.AdapterRotaryEmbedding(64).to(device=device)
    return attach_variable(image, adapter)


def reload_model(am, directory, *, encoder_id, device="cpu"):
    """Load the trained 40-block model and its current Adapter without optimizer/RNG state."""
    from .var_checkpoint import validate_state

    record = validate_state(directory)
    signature = record["identity"]
    if (signature["encoder_id"] != encoder_id or signature["mask_policy"] != MASK_POLICY
            or signature["interface"] != NATIVE_VAR):
        raise ValueError("incompatible variable model identity")
    with torch.device("meta"):
        image = artifacts.base_model(am, use_llm_adapter=False)
    image = attach_variable(image, VariableAdapter(am))
    with safe_open(str(Path(directory) / "model.safetensors"), framework="pt", device="cpu") as f:
        weights = {k: f.get_tensor(k).to(device) for k in f.keys()}
    image.load_state_dict(weights, strict=True, assign=True)
    return image.to(device).requires_grad_(False).eval(), signature
