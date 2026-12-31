"""Portable, ordered visit plans. No torch, model, private adapter or user code imports."""
from __future__ import annotations

from array import array
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate
import json
import math
import mmap
import os
from pathlib import Path, PureWindowsPath
import random
import re


SCHEMA = "dts.visit_plan"
ALGORITHM = "cycle-buckets-v1"
BACKENDS = {"anima-finetune", "sdxl-finetune"}
MAX_LINE = 4 * 1024 * 1024


def _require(ok, message):
    if not ok:
        raise ValueError(f"Visit Plan: {message}")


def _active(value):
    if isinstance(value, str):
        return value.strip().lower() not in ("", "false", "no", "0", "off", "none")
    return bool(value)


def validate_config(config: dict, train_type: str) -> None:
    """Shared validation *after* custom args and GUI normalization. No path access."""
    from mikazuki.anima_var_config import validate_condition_request

    validate_condition_request(config, train_type, {})
    path = config.get("visit_plan_config")
    cache_dir = config.get("visit_latent_cache_dir")
    if cache_dir is not None:
        _require(isinstance(cache_dir, str) and cache_dir.strip() and "\0" not in cache_dir,
                 "visit_latent_cache_dir 需要填写有效目录路径或删除此字段")
        _require(path, "visit_latent_cache_dir 仅适用于 visit_plan_config")
        mode = config.get("anima_latent_cache_mode") if train_type == "anima-finetune" else None
        disk = config.get("cache_latents_to_disk")
        _require((disk is True and mode in (None, "", "disk")) or (disk is None and mode == "disk"),
                 "visit_latent_cache_dir 需要磁盘缓存，请开启 cache_latents_to_disk 或删除目录设置")
    if path is None and config.get("dataset_source") != "visit_plan":
        return
    _require(train_type in BACKENDS, f"{train_type} 暂不支持，需使用 Anima 或 SDXL 全参微调")
    names = ("sdxl-full", "sdxl-finetune") if train_type == "sdxl-finetune" else ("anima-finetune",)
    for field in ("train_type", "page_train_type", "model_train_type"):
        _require(config.get(field) in (None, "", *names), f"this backend requires {field}={train_type}")
    if train_type == "anima-finetune":
        _require(config.get("anima_training_mode") in (None, "", "finetune"),
                 "anima_training_mode must be finetune")
    _require(config.get("dataset_source") in (None, "", "visit_plan"),
             "dataset_source conflicts with visit_plan_config")
    _require(isinstance(path, (str, os.PathLike)) and str(path).strip(), "请指定 visit_plan_config 清单")
    groups = (
        ("只能保留计划数据源", "train_data_dir dataset_config in_json reg_data_dir dataset_class "
         "conditioning_data_dir multi_caption_config validation_data_dir"),
        ("请关闭文本编码输出缓存，包括磁盘缓存", "cache_text_encoder_outputs cache_text_encoder_outputs_to_disk "
         "cache_text_encoder_outputs_to_disk_legacy"),
        ("必须使用计划原文，请关闭文本改写", "enable_wildcard shuffle_caption caption_dropout_rate caption_tag_dropout_rate "
         "caption_dropout_every_n_epochs token_warmup_step caption_prefix caption_suffix secondary_separator "
         "weighted_captions caption_replacement replace_caption caption_replacements"),
        ("此模式无法确保逐次展示语义，请关闭", "deepspeed fused_backward_pass fused_optimizer_groups "
         "resume_from_huggingface save_state_to_huggingface train_inpainting masked_loss skip_until_initial_step "
         "initial_epoch initial_step skip_first_n_batches split_batches skip_image_resolution face_crop_aug_range"),
    )
    errors = []
    for advice, names in groups:
        keys = [k for k in names.split() if bool(config.get(k))]
        if keys:
            errors.append(f"{', '.join(keys)} {advice}")
    if config.get("caption_mode") not in (None, "", "standard", "visit_plan"):
        errors.append("caption_mode 不能同时使用 Multi-Caption")
    if config.get("anima_text_encoder_cache_mode") not in (None, "", "off"):
        errors.append("anima_text_encoder_cache_mode 请设为 off")
    length = config.get("max_token_length")
    if train_type == "sdxl-finetune" and length is not None and (type(length) is not int or length not in (75, 150, 225)):
        errors.append("max_token_length 只支持 75/150/225")
    if train_type == "anima-finetune":
        for key in ("qwen3_max_token_length", "t5_max_token_length"):
            if config.get(key) is not None and (type(config[key]) is not int or config[key] < 1):
                errors.append(f"{key} 需要正整数")
    # TOML values supplied via an argparse namespace bypass the parser's
    # numeric type conversion. Validate them before preview/export as well.
    for key in ("train_batch_size", "gradient_accumulation_steps", "max_train_steps",
                "bucket_reso_steps", "min_bucket_reso", "max_bucket_reso",
                "save_every_n_steps", "save_every_n_epochs"):
        value = config.get(key)
        if value is not None and (type(value) is not int or value <= 0):
            errors.append(f"{key} 需要正整数")
    for key in ("dataset_repeats", "num_repeats", "subset_repeats", "max_train_epochs"):
        value = config.get(key)
        if value is not None and (type(value) is not int or value != 1):
            errors.append(f"{key} 只能为 1，一次遍历包含全部 cycle")
    if any(config.get(k) for k in ("cache_latents", "cache_latents_to_disk")):
        for key in ("color_aug", "random_crop"):
            if config.get(key):
                errors.append(f"cache_latents 不能和 {key} 同时使用")
    _require(not errors, "；".join(errors))
    if config.get("resolution") is not None:
        # The native parsers accept "size" or "width,height" and replace
        # them with an integer pair before building the actual dataset.
        BucketSettings.create(config, None, train_type)


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _json(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_object)


def _relative(path):
    # Check Windows drive/UNC semantics even when preparing on POSIX.
    _require(isinstance(path, str) and path.strip() and "\0" not in path and ":" not in path,
             "invalid relative path")
    parts = path.replace("\\", "/").split("/")
    _require(all(part and part.rstrip(" .") and part not in (".", "..") for part in parts)
             and not PureWindowsPath(path).is_absolute(), "absolute/traversal path")
    return parts


def _inside(root: Path, name: str) -> Path:
    path = root.joinpath(*_relative(name)).resolve(strict=True)
    _require(path.is_relative_to(root) and path.is_file(), "file resolves outside its declared root or is not a file")
    return path


def fingerprint(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Visit:
    cycle: int
    pos: int
    root: str
    image: str
    caption: str

    @property
    def id(self):
        return self.cycle, self.pos


class VisitPlan:
    """One verified byte-offset table, no resident caption dictionary.

    Read-only mappings are opened separately by each worker, including after fork.
    Offsets are rebuilt from the verified stream, never unpickled from the data directory.
    """
    def __init__(self, path):
        self.manifest = Path(path).expanduser().resolve(strict=True)
        _require(self.manifest.stat().st_size <= MAX_LINE, "manifest too large")
        data = _json(self.manifest.read_bytes())
        _require(isinstance(data, dict) and data.get("format") == SCHEMA and
                 type(data.get("version")) is int and data["version"] in (1, 2), "invalid format/version")
        version = data["version"]
        self.version = version
        self.source_variant = data.get("source_variant")
        counts = data.get("cycle_counts")
        _require(isinstance(counts, list) and counts and all(type(n) is int and n >= 0 for n in counts)
                 and sum(counts) > 0, "invalid cycle_counts")
        self.cycle_counts = tuple(counts)
        self.ends = tuple(accumulate(counts))
        parent = self.manifest.parent
        roots = data.get("roots")
        _require(isinstance(roots, dict) and roots, "missing roots")
        self.roots = {}
        for key, value in roots.items():
            _require(key.strip() and isinstance(value, str) and value.strip() and "\0" not in value, "invalid root")
            self.roots[key] = (parent / value).resolve()
        if version == 1:
            _require(self.source_variant in ("1024", "1536"), "source_variant must be '1024' or '1536'")
            _require("root_variants" not in data, "root_variants requires version 2")
            self.root_variants = None
            variant_signature = None
        else:
            _require(self.source_variant == "mixed", "version 2 requires source_variant 'mixed'")
            raw_variants = data.get("root_variants")
            _require(isinstance(raw_variants, dict), "mixed plan requires a root_variants mapping")
            _require(set(raw_variants) == set(self.roots), "root_variants must cover exactly the declared roots")
            for root_id in raw_variants:
                _require(isinstance(raw_variants[root_id], str) and raw_variants[root_id] in ("1024", "1536"),
                         "root_variants values must be '1024' or '1536'")
            # Normalise ordering so JSON object key order alone never changes identity.
            self.root_variants = {key: raw_variants[key] for key in sorted(raw_variants)}
            variant_signature = [[key, self.root_variants[key]] for key in sorted(self.root_variants)]
        self.mixed = version == 2
        self.path = _inside(parent, data.get("visits"))
        expected = data.get("visits_sha256")
        _require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected), "invalid visits_sha256")
        self._mapping = None
        self._pid = None
        self._stamp = self._signature()
        self.offsets = array("Q", [0])
        self.checks = array("Q")
        self.root_cycle_visits = {key: [0] * len(counts) for key in self.roots}
        digest = sha256()
        with self.path.open("rb", buffering=1024 * 1024) as f:
            for cycle, count in enumerate(counts, 1):
                for pos in range(count):
                    raw = f.readline(MAX_LINE + 1)
                    _require(0 < len(raw) <= MAX_LINE, f"({cycle}, {pos}) missing/oversized record")
                    visit = self._decode(raw, cycle, pos)
                    self.root_cycle_visits[visit.root][cycle - 1] += 1
                    digest.update(raw)
                    self.checks.append(int.from_bytes(sha256(raw).digest()[:8], "big"))
                    self.offsets.append(self.offsets[-1] + len(raw))
            _require(not f.read(1), "extra records after cycle_counts")
        _require(digest.hexdigest() == expected and self._signature() == self._stamp, "visits_sha256 mismatch or file changed")
        identity = [SCHEMA, version, self.source_variant, counts, sorted(roots), expected]
        if variant_signature is not None:
            identity.append(variant_signature)
        self.fingerprint = fingerprint(identity)

    def variant(self, root):
        """Resolved source version of one declared root. Explicit mapping only."""
        if self.root_variants is None:
            _require(root in self.roots, "unknown root")
            return self.source_variant
        _require(root in self.root_variants, "unknown root")
        return self.root_variants[root]

    @property
    def variants(self):
        seen = sorted(set(self.root_variants.values()) if self.root_variants is not None
                      else {self.source_variant})
        return seen

    def _signature(self):
        st = self.path.stat()
        return st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino

    def _decode(self, raw, cycle, pos):
        try:
            row = _json(raw)
            if not isinstance(row, dict) or set(row) != {"cycle", "pos", "root", "image", "caption"}:
                raise ValueError("expected exactly cycle, pos, root, image, caption")
            visit = Visit(**row)
            _require(type(visit.cycle) is int and type(visit.pos) is int and visit.id == (cycle, pos),
                     "duplicate, missing or unordered cycle/pos")
            _require(isinstance(visit.root, str) and visit.root in self.roots, "unknown root")
            _relative(visit.image)
            _require(isinstance(visit.caption, str) and visit.caption.strip() and "\0" not in visit.caption,
                     "empty/invalid caption")
            visit.caption.encode("utf-8")
            visit.image.encode("utf-8")
            return visit
        except (ValueError, TypeError, UnicodeError) as exc:
            raise ValueError(f"Visit Plan ({cycle}, {pos}): {exc}") from exc

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        return dict(self.__dict__, _mapping=None, _pid=None)

    def close(self):
        if self._mapping is not None:
            self._mapping.close()
            self._mapping = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __getitem__(self, index: int) -> Visit:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._mapping is None or self._pid != os.getpid():
            self.close()
            _require(self._stamp == self._signature(), "visits file changed after indexing")
            with self.path.open("rb") as f:
                self._mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._pid = os.getpid()
        c = bisect_right(self.ends, index)
        pos = index - (self.ends[c-1] if c else 0)
        raw = self._mapping[self.offsets[index]:self.offsets[index+1]]
        _require(int.from_bytes(sha256(raw).digest()[:8], "big") == self.checks[index],
                 f"({c+1}, {pos}) record changed after indexing")
        return self._decode(raw, c+1, pos)

    def at(self, cycle, pos):
        _require(type(cycle) is int and type(pos) is int and 1 <= cycle <= len(self.ends)
                 and 0 <= pos < self.cycle_counts[cycle-1], f"invalid ID ({cycle}, {pos})")
        return self[(self.ends[cycle-2] if cycle > 1 else 0) + pos]

    def locate(self, visit):
        try:
            return _inside(self.roots[visit.root], visit.image)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Visit Plan {visit.id}: image missing or outside root: {exc}") from exc


@dataclass(frozen=True)
class BucketSettings:
    resolution: tuple
    enabled: bool
    minimum: int
    maximum: int
    stride: int
    no_upscale: bool

    @classmethod
    def create(cls, config, variant, backend):
        raw = config.get("resolution")
        if raw is None:
            _require(variant != "mixed", "mixed plan requires an explicit resolution")
            raw = variant
        if isinstance(raw, str):
            _require(re.fullmatch(r"\s*\d+\s*(,\s*\d+\s*)?", raw),
                     'resolution must be "size" or "width,height"')
            raw = tuple(map(int, raw.split(",")))
        _require(isinstance(raw, tuple) and all(type(n) is int for n in raw),
                 'resolution must be "size" or "width,height"')
        res = raw
        if len(res) == 1:
            res = res * 2
        align = 16 if backend == "anima-finetune" else 32
        _require(len(res) == 2 and all(v > 0 and v % align == 0 for v in res), f"resolution must align to {align}")
        stride = int(config.get("bucket_reso_steps") or 64)
        _require(stride > 0 and stride % align == 0, f"bucket_reso_steps must be divisible by {align}")
        lo = int(config.get("min_bucket_reso") or 256)
        hi = int(config.get("max_bucket_reso") or 1024)
        _require(0 < lo <= hi, "invalid min_bucket_reso / max_bucket_reso")
        if _active(config.get("enable_bucket")) and not _active(config.get("bucket_no_upscale")):
            _require(stride <= min(res) and lo <= min(res) and hi >= max(res),
                     "resolution must be within min_bucket_reso / max_bucket_reso and at least bucket_reso_steps")
        return cls(res, _active(config.get("enable_bucket")), max(stride, lo // stride * stride),
                   math.ceil(hi / stride) * stride, stride, _active(config.get("bucket_no_upscale")))

    @lru_cache(maxsize=32)
    def sizes(self):
        if not self.enabled:
            return [self.resolution]
        area = math.prod(self.resolution)
        sizes = {(math.isqrt(area) // self.stride * self.stride,) * 2}
        for w in range(self.minimum, self.maximum + 1, self.stride):
            h = min(self.maximum, area // w // self.stride * self.stride)
            if h >= self.minimum:
                sizes.update(((w, h), (h, w)))
        return sorted(sizes)

    @lru_cache(maxsize=32768)
    def select(self, w, h):
        """Use the same area-limited grid for preview and both consumers."""
        ratio = w / h
        area = math.prod(self.resolution)
        if self.enabled and self.no_upscale:
            def rounded(x):
                return max(self.stride, int(x + 0.5) // self.stride * self.stride)
            resized = (w, h)
            if w * h > area:
                width, height = rounded(math.sqrt(area * ratio)), rounded(math.sqrt(area / ratio))
                if abs(width / rounded(width / ratio) - ratio) < abs(rounded(height * ratio) / height - ratio):
                    resized = width, round(width / ratio)
                else:
                    resized = round(height * ratio), height
            target = tuple(x // self.stride * self.stride for x in resized)
        else:
            target = min(self.sizes(), key=lambda size: abs(size[0] / size[1] - ratio))
            scale = max(target[0] / w, target[1] / h)
            resized = int(w * scale + .5), int(h * scale + .5)
        _require(min(target) > 0, "image too small for bucket_no_upscale / bucket_reso_steps")
        return target, resized


def _mixed_counters(n_cycles):
    """Include declared variants even if this particular plan never visits them."""
    return dict(
        visits=[0] * n_cycles, assets=0, bucket_assets=defaultdict(int), bucket_visits=defaultdict(int),
        file_pixels_visits=0, bucket_pixels_visits=0, asset_file_pixels=0, asset_bucket_pixels=0,
        asset_resized_gt_file=0, visit_resized_gt_file=0, asset_resized_changed=0, visit_resized_changed=0,
        asset_bucket_changed=0, visit_bucket_changed=0, asset_area_lt90=0, visit_area_lt90=0,
        asset_short_le128=0, visit_short_le128=0, asset_aspect_gt5=0, visit_aspect_gt5=0,
        file_axis_min=None, file_axis_max=None, file_short_min=None, file_aspect_max=0.0)


def _mixed_observe(m, cycle, size, target, resized, is_new):
    """Accumulate mixed-source preflight statistics while the schedule is built."""
    m['visits'][cycle - 1] += 1
    fw, fh = size
    bw, bh = target
    rw, rh = resized
    f_area, b_area = fw * fh, bw * bh
    m['file_pixels_visits'] += f_area
    m['bucket_pixels_visits'] += b_area
    dims = '%dx%d' % (bw, bh)
    m['bucket_visits'][dims] += 1
    enlarged = rw > fw or rh > fh
    resized_changed = (rw, rh) != (fw, fh)
    bucket_changed = (bw, bh) != (fw, fh)
    loss = b_area * 10 < f_area * 9
    short = min(bw, bh) <= 128
    aspect = 20 * abs(bw * fh - bh * fw) > bh * fw
    m['visit_resized_gt_file'] += enlarged
    m['visit_resized_changed'] += resized_changed
    m['visit_bucket_changed'] += bucket_changed
    m['visit_area_lt90'] += loss
    m['visit_short_le128'] += short
    m['visit_aspect_gt5'] += aspect
    f_aspect = max(fw / fh, fh / fw)
    m['file_short_min'] = min(fw, fh) if m['file_short_min'] is None else min(m['file_short_min'], fw, fh)
    m['file_axis_min'] = min(fw, fh) if m['file_axis_min'] is None else min(m['file_axis_min'], fw, fh)
    m['file_axis_max'] = max(fw, fh) if m['file_axis_max'] is None else max(m['file_axis_max'], fw, fh)
    m['file_aspect_max'] = max(m['file_aspect_max'], f_aspect)
    if is_new:
        m['assets'] += 1
        m['asset_file_pixels'] += f_area
        m['asset_bucket_pixels'] += b_area
        m['bucket_assets'][dims] += 1
        m['asset_resized_gt_file'] += enlarged
        m['asset_resized_changed'] += resized_changed
        m['asset_bucket_changed'] += bucket_changed
        m['asset_area_lt90'] += loss
        m['asset_short_le128'] += short
        m['asset_aspect_gt5'] += aspect


def _mixed_finalise(mixed, buckets):
    """Turn the accumulator into a JSON-plain, sorted summary for preflight/WebUI."""
    out = {}
    for variant in sorted(mixed):
        m = mixed[variant]
        dims_assets = m.pop('bucket_assets')
        dims_visits = m.pop('bucket_visits')
        axes = [tuple(int(x) for x in dims.split('x')) for dims in dims_assets]
        out[variant] = dict(
            visits=sum(m['visits']), cycle_visits=list(m['visits']), assets=m['assets'],
            bucket_dims_assets=dict(sorted(dims_assets.items())),
            bucket_dims_visits=dict(sorted(dims_visits.items())),
            bucket_axis_min=min(min(w, h) for w, h in axes) if axes else None,
            bucket_axis_max=max(max(w, h) for w, h in axes) if axes else None,
            bucket_short_min=min(min(w, h) for w, h in axes) if axes else None,
            bucket_aspect_max=round(max(max(w / h, h / w) for w, h in axes), 4) if axes else None,
            assets_bucket_long_gt_maximum=sum(
                count for dims, count in dims_assets.items() if max(int(x) for x in dims.split('x')) > buckets.maximum),
            assets_bucket_long_gt_resolution=sum(
                count for dims, count in dims_assets.items()
                if max(int(x) for x in dims.split('x')) > max(buckets.resolution)),
            file_axis_min=m['file_axis_min'], file_axis_max=m['file_axis_max'],
            file_short_min=m['file_short_min'],
            file_aspect_max=round(m['file_aspect_max'], 4) if m['assets'] else None,
            asset_file_pixels=m['asset_file_pixels'], asset_bucket_pixels=m['asset_bucket_pixels'],
            visit_file_pixels=m['file_pixels_visits'], visit_bucket_pixels=m['bucket_pixels_visits'],
            asset_area_ratio=round(m['asset_bucket_pixels'] / m['asset_file_pixels'], 6) if m['asset_file_pixels'] else None,
            visit_area_ratio=round(m['bucket_pixels_visits'] / m['file_pixels_visits'], 6) if m['file_pixels_visits'] else None,
            asset_resized_gt_file=m['asset_resized_gt_file'], visit_resized_gt_file=m['visit_resized_gt_file'],
            asset_resized_changed=m['asset_resized_changed'], visit_resized_changed=m['visit_resized_changed'],
            asset_bucket_changed=m['asset_bucket_changed'], visit_bucket_changed=m['visit_bucket_changed'],
            asset_area_lt90pct=m['asset_area_lt90'], visit_area_lt90pct=m['visit_area_lt90'],
            asset_bucket_short_le128=m['asset_short_le128'], visit_bucket_short_le128=m['visit_short_le128'],
            asset_bucket_aspect_gt5pct=m['asset_aspect_gt5'], visit_bucket_aspect_gt5pct=m['visit_aspect_gt5'],
        )
    return out


def _mixed_warnings(report):
    """Visible warnings for settings that would enlarge the low variant or shrink the high one."""
    warnings = []
    for variant, row in report.items():
        if row['visits'] == 0:
            continue
        if row['asset_resized_gt_file']:
            warnings.append(
                f"{variant} variant: {row['asset_resized_gt_file']} assets ({row['visit_resized_gt_file']} visits) "
                f"are enlarged by the resize step")
        if row['asset_area_lt90pct']:
            warnings.append(
                f"{variant} variant: {row['asset_area_lt90pct']} assets ({row['visit_area_lt90pct']} visits) lose "
                f">10% bucket area (asset bucket/file area ratio {row['asset_area_ratio']})")
        if row['assets_bucket_long_gt_maximum']:
            warnings.append(
                f"{variant} variant: {row['assets_bucket_long_gt_maximum']} assets have a bucket axis above "
                f"max_bucket_reso; in bucket_no_upscale mode the maximum only bounds the upscaling grid")
        if row['visit_bucket_short_le128']:
            warnings.append(f"{variant} variant: {row['visit_bucket_short_le128']} visits keep a bucket short edge <=128")
        if row['visit_bucket_aspect_gt5pct']:
            warnings.append(f"{variant} variant: {row['visit_bucket_aspect_gt5pct']} visits change aspect by more than 5%")
    return warnings


def _positive(config, key, default=1):
    value = config.get(key)
    if value is None or value == "":
        return default
    _require(type(value) is int or isinstance(value, str) and value.isdecimal(), f"invalid {key}")
    _require(int(value) > 0, f"{key} must be positive")
    return int(value)


class VisitSchedule:
    """One deterministic global list of same-shape batches. No distributed resampling."""

    @staticmethod
    def _legacy_resume(config):
        # Old capped checkpoints signed *all* assets. This hint selects the
        # algorithm only. VisitRuntime still checks the whole snapshot.
        if not config.get("resume"):
            return False
        progress = Path(config["resume"]) / "dts_visit_progress.json"
        if not progress.is_file():
            return False
        state = json.loads(progress.read_text(encoding="utf-8"))
        schedule = state.get("schedule") if isinstance(state, dict) else None
        return isinstance(schedule, dict) and "inputs_scope" not in schedule

    @staticmethod
    def _read_image(path, sources, verify_pixels):
        from PIL import Image

        digest = sha256()
        with path.open("rb") as f:
            with Image.open(f) as img:
                size = img.size
                img.verify()
            if verify_pixels:
                # JPEG verify() is a no-op for truncated pixel data.
                f.seek(0)
                with Image.open(f) as img:
                    img.load()
            f.seek(0)
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
                if sources is not None:
                    sources.update(block)
        return size, digest.digest()

    def __init__(self, plan, config, backend, *, world_size=1, verify_pixels=False):
        from PIL import Image

        self.plan = plan
        self.batch = _positive(config, "train_batch_size")
        self.accumulation = _positive(config, "gradient_accumulation_steps")
        self.world_size = world_size
        self.seed = int(config.get("seed") or 0)
        self.buckets = BucketSettings.create(config, plan.source_variant, backend)
        if plan.mixed:
            _require(self.buckets.enabled and self.buckets.no_upscale,
                     "mixed plan requires enable_bucket and bucket_no_upscale")
            _require(backend == "anima-finetune", "mixed Visit Plan is verified for anima-finetune only")
        _require(type(world_size) is int and world_size >= 1, "invalid world size")
        self.width = world_size * self.batch
        self.order = array("Q")
        self.starts = array("Q", [0])
        self.cycle_ends = []
        self.sizes = array("I")
        # One-based IDs let zero mark assets outside a truncated schedule.
        self._image_ids = array("I")
        self._digests = bytearray()
        capped = config.get("max_train_steps") not in (None, "") and not self._legacy_resume(config)
        defer = capped and not verify_pixels
        headers = None
        if defer and config.get("cache_latents_to_disk"):
            from .visit_latent_cache import cache_root
            from .visit_plan_index import HeaderIndex
            headers = HeaderIndex(cache_root(config), plan)
        sources = sha256()
        assets = {}
        mixed = ({v: _mixed_counters(len(plan.cycle_counts)) for v in plan.variants}
                 if plan.mixed else None)
        offset = 0
        for cycle, n in enumerate(plan.cycle_counts, 1):
            bins = defaultdict(lambda: array("Q"))
            for index in range(offset, offset + n):
                v = plan[index]
                key = (v.root, v.image)
                is_new = False
                try:
                    first = assets.get(key)
                    if first is None:
                        path = plan.locate(v)
                        if not defer:
                            size, digest = self._read_image(path, sources, verify_pixels)
                            self._digests.extend(digest)
                        elif headers is not None:
                            size = headers.size(len(assets), path)
                        else:
                            with Image.open(path) as img:
                                size = img.size
                        asset = len(assets) + 1
                        assets[key] = index
                        is_new = True
                    else:
                        size = tuple(self.sizes[2*first:2*first+2])
                        asset = self._image_ids[first]
                    target, resized = self.buckets.select(*size)
                except Exception as exc:
                    raise ValueError(f"Visit Plan {v.id}: cannot inspect image: {exc}") from exc
                self.sizes.extend(size)
                self._image_ids.append(asset)
                bins[target].append(index)
                if mixed is not None:
                    _mixed_observe(mixed[plan.variant(v.root)], cycle, size, target, resized, is_new)
            # Compact bucket slices, with a single seeded permutation per cycle.
            keys = sorted(bins)
            groups = array("Q", (b << 40 | i for b, key in enumerate(keys) for i in range(0, len(bins[key]), self.width)))
            random.Random(self.seed + cycle).shuffle(groups)
            for token in groups:
                start = token & ((1 << 40) - 1)
                self.order.extend(bins[keys[token >> 40]][start:start + self.width])
                self.starts.append(len(self.order))
            offset += n
            self.cycle_ends.append(len(self))
        self.assets = len(assets)
        del assets
        self.mixed_report = _mixed_finalise(mixed, self.buckets) if mixed is not None else None
        self.ends = array("Q")
        start = 0
        for last in self.cycle_ends:
            self.ends.extend(min(i + self.accumulation, last) for i in range(start, last, self.accumulation))
            start = last
        self.steps = _positive(config, "max_train_steps", len(self.ends))
        _require(self.steps <= len(self.ends), f"max_train_steps exceeds one plan ({len(self.ends)}); replay is disabled")
        self.stop = self.ends[self.steps - 1]
        truncated = capped and self.stop < len(self)
        if defer or truncated:
            sources = self._scheduled_sources(defer, truncated)
        if headers is not None:
            headers.save()
        self.inputs_digest = sources.hexdigest()
        self.details = dict(algorithm=ALGORITHM, backend=backend, seed=self.seed, batch=self.batch,
                            world_size=world_size, gradient_accumulation_steps=self.accumulation, max_train_steps=self.steps,
                            buckets=vars(self.buckets), source_variant=plan.source_variant, inputs_sha256=self.inputs_digest,
                            order_sha256=sha256(self.order).hexdigest(), boundaries_sha256=sha256(self.starts).hexdigest(),
                            component=bool(config.get("parameter_policy_config")),
                            settings={k: config.get(k) for k in ("flip_aug", "color_aug", "random_crop", "alpha_mask",
                                       "train_qwen3_text_encoder", "train_text_encoder", "train_text_encoder1", "train_text_encoder2",
                                       "resize_interpolation", "max_token_length", "t5_max_token_length", "qwen3_max_token_length")})
        if plan.mixed:
            self.details["root_variants"] = [[key, plan.root_variants[key]] for key in sorted(plan.root_variants)]
        if truncated:
            self.details["inputs_scope"] = "scheduled-v1"
        self.fingerprint = fingerprint(self.details)

    def _scheduled_sources(self, defer, truncated):
        # A cap equal to the full budget must still produce the old fingerprint:
        # raw bytes concatenated in manifest order. For a true prefix, sign each
        # distinct scheduled digest in first-use order across *all* ranks.
        sources = sha256()
        slots = array("I", [0]) * (self.assets + 1)
        for pos in range(self.starts[self.stop]):
            index = self.order[pos] if truncated else pos
            asset = self._image_ids[index]
            if slots[asset]:
                continue
            if defer:
                visit = self.plan[index]
                try:
                    size, digest = self._read_image(self.plan.locate(visit), None if truncated else sources, False)
                    _require(size == tuple(self.sizes[2*index:2*index+2]), "image dimensions changed during indexing")
                except Exception as exc:
                    raise ValueError(f"Visit Plan {visit.id}: cannot inspect image: {exc}") from exc
                self._digests.extend(digest)
                slots[asset] = len(self._digests) // 32
            else:
                # Explicit preflight already verified and hashed every image.
                digest = self._digests[(asset-1)*32:asset*32]
                slots[asset] = asset
            if truncated:
                sources.update(digest)
        if defer:
            self._image_ids = array("I", (slots[i] for i in self._image_ids))
        return sources

    def image_digest(self, index):
        """SHA-256 of the image bytes, shared by visits to the same asset."""
        if not 0 <= index < len(self._image_ids):
            raise IndexError(index)
        end = self._image_ids[index] * 32
        _require(end, "image outside the scheduled budget")
        return self._digests[end-32:end].hex()

    def warm_indices(self, next_batch):
        """One entry per remaining image in global order, including DDP tails."""
        _require(0 <= next_batch <= self.stop, "invalid latent cache cursor")
        seen = bytearray(self.assets + 1)
        for pos in range(self.starts[next_batch], self.starts[self.stop]):
            index = self.order[pos]
            slot = self._image_ids[index]
            if not seen[slot]:
                seen[slot] = 1
                yield index

    def memory_assets(self, next_batch, rank):
        """Bitmap of assets this rank will read, including its zero-weight placeholders."""
        needed = bytearray(self.assets + 1)
        for batch in range(next_batch, self.stop):
            for index in self.local(batch, rank) or (self.order[self.starts[batch]],):
                needed[self._image_ids[index]] = 1
        return needed

    def asset_slot(self, index):
        return self._image_ids[index]

    def __len__(self):
        return len(self.starts) - 1

    def local(self, batch, rank):
        _require(0 <= rank < self.world_size and 0 <= batch < len(self), "invalid rank/batch")
        start = self.starts[batch] + rank * self.batch
        stop = min(start + self.batch, self.starts[batch+1])
        return self.order[start:stop]

    def window(self, batch):
        step = bisect_right(self.ends, batch)
        start = self.ends[step-1] if step else 0
        end = self.ends[step]
        return start, end, self.starts[end] - self.starts[start]

    def budget(self):
        # Derive both the full and capped figures from the actual global
        # boundaries. A partial final window is never carried into a new cycle.
        cycles = []
        first = 0
        for cycle, last in enumerate(self.cycle_ends, 1):
            stop = max(first, min(last, self.stop))
            empty = sum(
                self.world_size - math.ceil((self.starts[i+1] - self.starts[i]) / self.batch)
                for i in range(first, stop)
            )
            cycles.append(dict(
                cycle=cycle, total_visits=self.starts[last] - self.starts[first],
                scheduled_visits=self.starts[stop] - self.starts[first],
                sync_batches=stop - first, full_sync_batches=last - first,
                optimizer_steps=bisect_right(self.ends, stop) - bisect_right(self.ends, first),
                full_optimizer_steps=bisect_right(self.ends, last) - bisect_right(self.ends, first),
                placeholders=empty,
            ))
            first = last
        return dict(total_visits=len(self.plan), unique_images=self.assets, world_size=self.world_size,
                    per_device_batch_size=self.batch, gradient_accumulation_steps=self.accumulation,
                    nominal_effective_batch=self.width * self.accumulation, cycles=cycles,
                    cycle_batch_ends=self.cycle_ends, batches_per_rank=len(self),
                    planned_batches_per_rank=self.stop, optimizer_steps=self.steps,
                    full_optimizer_steps=len(self.ends), scheduled_visits=self.starts[self.stop],
                    remaining_visits=len(self.plan)-self.starts[self.stop], truncated=self.stop < len(self),
                    placeholders=sum(row["placeholders"] for row in cycles))


def preflight(config: dict, train_type: str, *, inspect_images: bool = True) -> dict:
    validate_config(config, train_type)
    with VisitPlan(config["visit_plan_config"]) as plan:
        result = dict(fingerprint=plan.fingerprint, cycle_counts=list(plan.cycle_counts), total_visits=len(plan),
                      source_variant=plan.source_variant, backend=train_type, budget=None,
                      images_checked=inspect_images, text_cache="off")
        if plan.mixed:
            _require(train_type == "anima-finetune", "mixed Visit Plan is verified for anima-finetune only")
            buckets = BucketSettings.create(config, "mixed", train_type)
            _require(buckets.enabled and buckets.no_upscale, "mixed plan requires enable_bucket and bucket_no_upscale")
            result["root_variants"] = {key: plan.root_variants[key] for key in sorted(plan.root_variants)}
            cycle_visits = {variant: [0] * len(plan.cycle_counts) for variant in plan.variants}
            for root, counts in plan.root_cycle_visits.items():
                target = cycle_visits[plan.root_variants[root]]
                for i, n in enumerate(counts):
                    target[i] += n
            result["mixed"] = {
                "checked": False,
                "variants": {variant: {"visits": sum(counts), "cycle_visits": list(counts), "assets": None}
                             for variant, counts in sorted(cycle_visits.items())},
                "warnings": [],
                "note": "metadata-only: images were not inspected; unique assets, bucket dims and enlargement/area "
                        "statistics are not checked (未核对)",
            }
        if inspect_images:
            schedule = VisitSchedule(plan, config, train_type, world_size=_positive(config, "world_size"),
                                     verify_pixels=True)
            result.update(budget=schedule.budget(), schedule_fingerprint=schedule.fingerprint)
            if plan.mixed:
                result["mixed"] = {"checked": True, "variants": schedule.mixed_report,
                                   "warnings": _mixed_warnings(schedule.mixed_report)}
        return result
