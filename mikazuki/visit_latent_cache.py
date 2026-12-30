"""Content-addressed, restartable Visit Plan VAE cache. No text data or source paths on disk."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
import json
import os
from pathlib import Path
import uuid
import zipfile

from .visit_plan import fingerprint

# Bump whenever preprocessing, sampling or native archive semantics change.
FORMAT = "visit-vae-v1"
_COMMENT = b"DTS-VAE1:"


def cache_root(config):
    custom = config.get("visit_latent_cache_dir")
    path = Path(custom) if custom else Path(config.get("output_dir") or ".") / ".visit-latents"
    return path.expanduser().resolve()


def _library_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def module_digest(model):
    """Hash the loaded parameters and persistent buffers of a frozen encoder."""
    import torch

    state = model.state_dict()
    if not state:
        raise ValueError("Visit Plan: cannot fingerprint an encoder with no parameters or buffers")
    digest = sha256()
    for name, tensor in sorted(state.items()):
        if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
            raise ValueError(f"Visit Plan: cannot verify encoder tensor {name}")
        digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        # Transfer only one tensor at a time. Byte views also support BF16.
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        digest.update(raw)
        del raw
    return digest.hexdigest()


def _identity_material(model, backend, *, flip, alpha, interpolation):
    """Encoder identity fields shared by all source variants (VAE hashed once)."""
    import torch
    import PIL

    cls = type(model)
    config = getattr(model, "config", {})
    if hasattr(config, "items"):
        config = {k: v for k, v in config.items() if not k.startswith("_")}
    options = {k: getattr(model, k, None) for k in (
        "latents_mean", "latents_std", "use_slicing", "use_tiling", "tile_sample_min_size",
        "tile_latent_min_size", "tile_overlap_factor", "spatial_chunk_size", "cache_disabled",
        "tile_sample_min_height", "tile_sample_min_width", "tile_sample_stride_height", "tile_sample_stride_width",
    )}
    options["attention_processors"] = {
        name: [type(proc).__module__, type(proc).__qualname__]
        for name, proc in getattr(model, "attn_processors", {}).items()
    }
    return {
        "version": FORMAT, "backend": backend,
        "vae": module_digest(model), "class": [cls.__module__, cls.__qualname__],
        "config": json.dumps([config, options], sort_keys=True, default=str),
        "dtype": str(getattr(model, "dtype", None)),
        "flip": flip, "alpha": alpha, "resize_interpolation": interpolation,
        "torch": torch.__version__, "pillow": PIL.__version__, "diffusers": _library_version("diffusers"),
        "opencv": _library_version("opencv-python") or _library_version("opencv-python-headless"),
    }


def encoder_identity(model, backend, variant, *, flip, alpha, interpolation):
    """Independent of the training plan, captions, worker count and step limit."""
    material = _identity_material(model, backend, flip=flip, alpha=alpha, interpolation=interpolation)
    return fingerprint({**material, "variant": variant})


def encoder_identities(model, backend, variants, *, flip, alpha, interpolation):
    """One identity per source variant; the expensive VAE digest is computed once.
    Each per-variant value is byte-identical to encoder_identity(...) for that variant."""
    material = _identity_material(model, backend, flip=flip, alpha=alpha, interpolation=interpolation)
    return {variant: fingerprint({**material, "variant": variant}) for variant in dict.fromkeys(variants)}


def _validate_npz(path, info, *, anima, flip, alpha):
    """Only native, finite tensors with the right geometry may be published."""
    import numpy as np

    w, h = info.bucket_reso
    iw, ih = info.image_size
    suffix = f"_{h//8}x{w//8}" if anima else ""
    shape = (16 if anima else 4, h//8, w//8)
    arrays = {"latents": shape}
    if flip:
        arrays["latents_flipped"] = shape
    if alpha:
        arrays["alpha_mask"] = (h, w)
    with np.load(path, allow_pickle=False) as data:
        expected = {k + suffix for k in (*arrays, "original_size", "crop_ltrb")}
        if len(data.files) != len(expected) or set(data.files) != expected:
            raise ValueError("unexpected latent fields")
        original = data["original_size" + suffix]
        if original.dtype.kind not in "iu" or original.tolist() != [iw, ih]:
            raise ValueError("wrong latent source dimensions")
        # Both trainers use Stability AI crop coordinates, including fractional edges.
        ratio = iw / ih
        rw, rh = (h * ratio, h) if w / h > ratio else (w, w / ratio)
        left, top = (w - rw) // 2, (h - rh) // 2
        crop = data["crop_ltrb" + suffix]
        if crop.shape != (4,) or not np.allclose(crop, [left, top, left + rw, top + rh], rtol=0, atol=1e-5):
            raise ValueError("wrong latent crop coordinates")
        for name, sizes in arrays.items():
            value = data[name + suffix]
            if value.shape != sizes or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid {name} shape, dtype or non-finite values")


def latent_key(identity, info, asset, image_digest):
    """Stable v1 key for both posterior sampling and the native disk archive."""
    return fingerprint([identity, asset, image_digest, info.image_size, info.bucket_reso, info.resized_size])


@dataclass(frozen=True)
class LatentStore:
    """A single sealed NPZ per asset, sharded by key. Picklable by spawn workers."""
    directory: Path
    anima: bool
    flip: bool
    alpha: bool

    def path_for(self, key):
        return self.directory / key[:2] / (key + ".npz")

    @staticmethod
    def verified_image(info, image_digest, alpha):
        # Native loaders accept an in-memory PIL image. Hash and decode the
        # very same bytes, even when a source is replaced during warm-up.
        from PIL import Image

        raw = Path(info.absolute_path).read_bytes()
        if sha256(raw).hexdigest() != image_digest:
            raise ValueError("source image changed after Visit Plan indexing")
        with Image.open(BytesIO(raw)) as image:
            return image.convert("RGBA" if alpha else "RGB")

    @staticmethod
    def temporary(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # Native Anima tries to load files that exist already. Use a fresh path.
        return path.with_name("." + uuid.uuid4().hex + ".part.npz")

    @staticmethod
    def hit(path):
        # The final 64 hex digits cover the entire validated archive, including
        # its key. Rehash on reuse even if skip_cache_check was requested.
        try:
            with path.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                marker = _COMMENT + path.stem.encode("ascii") + b":"
                if size <= len(marker) + 64:
                    return False
                stream.seek(-len(marker) - 64, os.SEEK_END)
                if stream.read(len(marker)) != marker:
                    return False
                expected = stream.read(64)
                stream.seek(0)
                digest = sha256()
                remaining = size - 64
                while remaining:
                    chunk = stream.read(min(remaining, 1 << 20))
                    if not chunk:
                        return False
                    digest.update(chunk)
                    remaining -= len(chunk)
                return digest.hexdigest().encode("ascii") == expected
        except FileNotFoundError:
            return False

    def publish(self, temp, path, info):
        _validate_npz(temp, info, anima=self.anima, flip=self.flip, alpha=self.alpha)
        # ZIP comments leave all native .npy members and their names untouched.
        # Keep integrity and compatibility in the same atomic file as the tensors.
        with zipfile.ZipFile(temp, "a") as archive:
            archive.comment = _COMMENT + path.stem.encode("ascii") + b":" + b"0"*64
        with temp.open("r+b") as stream:
            size = os.fstat(stream.fileno()).st_size
            digest = sha256(stream.read(size - 64))
            stream.write(digest.hexdigest().encode("ascii"))
        os.replace(temp, path)
