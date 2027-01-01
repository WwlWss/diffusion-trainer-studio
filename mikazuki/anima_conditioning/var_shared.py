"""Immutable, content-addressed BF16 embedding tables for variable-text archives."""
from __future__ import annotations

from hashlib import sha256
import mmap
import os
from pathlib import Path
import stat
import sys

import numpy as np
import torch

from .features import digest, fingerprint
from .var_tokens import CAP, WEIGHTS_SHA256, WIDTH

SCHEMA = "q35.visit_features.v2"
LAYOUT = "ids_i32_offsets_i32_h_bf16_shared_e_le_v2"
ROWS = 248320
TABLE_BYTES = ROWS * WIDTH * 2
_CHUNK = 1024
_ROW_BYTES = WIDTH * 2


def _row_digests(data):
    """Bind a private copy of each row to the bytes checked at open time."""
    view = memoryview(data).cast("B")
    return b"".join(sha256(view[i:i + _ROW_BYTES]).digest()
                    for i in range(0, len(view), _ROW_BYTES))


def check_layout(layout, dtype):
    if layout not in ("v1", "shared-e") or dtype not in ("bf16", "fp32"):
        raise ValueError("unsupported feature layout or dtype")
    if layout == "shared-e" and (dtype != "bf16" or sys.byteorder != "little"):
        raise ValueError("shared-e requires little-endian BF16")


def storage_report(scan, layout="v1", dtype="bf16", *, table_verified=False, table_reused=None):
    """Separate storage projections from the immutable scan included in v1 identities."""
    check_layout(layout, dtype)
    shared = layout == "shared-e"
    table = TABLE_BYTES if shared else 0
    if table_reused and not table_verified:
        raise ValueError("cannot claim reuse of an unverified table")

    def scope(stats):
        count, unique, positions = (stats[key] for key in ("visits", "unique", "unique_positions"))
        if (any(type(n) is not int for n in (count, unique, positions))
                or not 0 <= unique <= count or not unique <= positions <= unique * CAP
                or bool(unique) != bool(count)):
            raise ValueError("invalid unique feature counts")
        row = WIDTH * (2 if dtype == "bf16" else 4)
        index = 1024 * unique + 256 * count + 12 * positions
        h = row * positions
        e = 0 if shared else h
        original = index + 2 * h
        steady = index + e + h + table
        new_table = 0 if table_reused else table
        # A same-volume hard link publishes the staged table; no second table copy.
        temporary = index + 2 * scan["cap"] * (12 + row * (1 if shared else 2))
        reserve = (steady + 4) // 5
        return dict(visits=count, unique=unique, unique_positions=positions,
                    ids_offsets_and_index=index, e_bytes=e, h_bytes=h, table_bytes=table,
                    new_table_bytes=new_table, steady_bytes=steady, temporary_bytes=temporary,
                    reserve_bytes=reserve, peak_bytes=steady + temporary + reserve,
                    v1_bytes=original, saved_bytes=original - steady,
                    new_bytes_if_no_rows_reused=steady - table + new_table,
                    new_bytes_if_all_rows_reused=1024 * unique + 256 * count + new_table)

    return dict(layout=layout, dtype=dtype, table_verified=table_verified if shared else None,
                table_reused=table_reused if shared else None,
                **{key: scope(scan[key]) for key in ("full", "budget", "archive_budget") if key in scan})


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _descriptor(encoder_id, content):
    if not _hex(encoder_id) or not _hex(content):
        raise ValueError("invalid shared embedding digest")
    return dict(schema="q35.embedding_table.v1", layout="row_major_le", rows=ROWS, width=WIDTH,
                dtype="bf16", size=TABLE_BYTES, sha256=content, encoder_id=encoder_id,
                weights_sha256=WEIGHTS_SHA256)


def validate_descriptor(desc, table_id, encoder_id):
    if (not isinstance(desc, dict) or fingerprint(desc) != table_id
            or table_id != fingerprint(_descriptor(encoder_id, desc.get("sha256")))):
        raise ValueError("incompatible shared embedding table descriptor")


def check_path(path):
    """Reject symlinks and Windows reparse points, including junctions in ancestors."""
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("parent traversal in shared feature path")
    for entry in (path, *path.parents):
        try:
            info = entry.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("linked shared feature path")


def table_path(directory, table_id):
    if not _hex(table_id):
        raise ValueError("invalid shared table identifier")
    return directory / f"table-{table_id}.bf16"


def _stream(weight, output=None):
    h = sha256()
    for chunk in weight.detach().split(_CHUNK):
        # No full CPU cast or second GPU table. Copy strided views on the host.
        cpu = chunk.to(device="cpu").contiguous()
        if not torch.isfinite(cpu).all():
            raise ValueError("non-finite shared embedding")
        data = memoryview(cpu.view(torch.uint8).numpy()).cast("B")
        h.update(data)
        if output is not None and output.write(data) != len(data):
            raise OSError("incomplete shared embedding write")
    return h.hexdigest()


def publish(directory, staging, encoder, encoder_id, *, check_library):
    """Under the build lock, stage, then publish without replacing existing content."""
    weight = encoder.native.table.weight
    if (not isinstance(weight, torch.Tensor) or weight.requires_grad or weight.dtype != torch.bfloat16
            or weight.layout != torch.strided or weight.shape != (ROWS, WIDTH)):
        raise ValueError("expected a frozen 248320 x 2560 BF16 embedding")
    # On a cold library stream directly into staging. With other tables present,
    # compute identity first so a reusable table costs no additional disk space.
    temp = staging / "embedding.tmp"
    if any(directory.glob("table-*.bf16")):
        content = _stream(weight)
    else:
        with temp.open("xb") as output:
            content = _stream(weight, output)
    desc = _descriptor(encoder_id, content)
    table_id = fingerprint(desc)
    target = table_path(directory, table_id)
    check_path(target)
    reused = target.exists()
    check_library(directory, encoder_id, table_id, reused)
    if not reused:
        if any(directory.glob(f"shared-e-{table_id}-*.sqlite")):
            raise ValueError("missing shared table for existing feature shards")
        if not temp.exists():
            with temp.open("xb") as output:
                if _stream(weight, output) != content:
                    raise ValueError("shared embedding changed during publication")
        if temp.stat().st_size != TABLE_BYTES:
            raise ValueError("incorrect staged embedding size")
        os.link(temp, target)
        temp.unlink()
    return desc, table_id, reused


class Table:
    """One read-only mapping per process. The caller validates token IDs before lookup."""

    def __init__(self, directory, desc, table_id, encoder_id):
        validate_descriptor(desc, table_id, encoder_id)
        self.path = table_path(directory, table_id)
        check_path(self.path)
        info = self.path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != TABLE_BYTES:
            raise ValueError("invalid shared embedding file or size")
        with self.path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(opened, info) or opened.st_size != TABLE_BYTES:
                raise ValueError("shared embedding file changed")
            h = sha256()
            # An mmap sees in-place edits even if the writer preserves mtime.
            # Use the same bytes for the full digest and a process-local 7.58 MiB
            # row index. No new on-disk format or full table copy per worker.
            checks = bytearray()
            for block in iter(lambda: stream.read(_CHUNK * _ROW_BYTES), b""):
                h.update(block)
                checks.extend(_row_digests(block))
            if h.hexdigest() != desc["sha256"]:
                raise ValueError("shared embedding checksum mismatch")
            self._rows = np.frombuffer(checks, dtype=np.uint8).reshape(ROWS, 32)
            self._stamp = self._signature(opened)
            self._check()
            self._map = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)

    @staticmethod
    def _signature(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    def _check(self):
        if self._signature(self.path.stat()) != self._stamp:
            raise ValueError("shared embedding file changed while open")

    def gather(self, ids):
        self._check()
        # Advanced indexing copies the requested rows, including duplicates,
        # before exposing writable tensor storage. Preserve even signed zero.
        view = np.ndarray((ROWS, WIDTH * 2), dtype=np.uint8, buffer=self._map)
        indices = ids.numpy()
        rows = view[indices]
        if _row_digests(rows) != self._rows[indices].tobytes():
            raise ValueError("shared embedding row changed while open")
        return torch.from_numpy(rows).view(torch.bfloat16)

    def verify_publication(self, expected):
        """Check all rows again just before exposing the manifest, after closing mmap."""
        check_path(self.path)
        self._check()
        if digest(self.path) != expected:
            raise ValueError("shared embedding checksum mismatch before publication")
        self._check()

    def close(self):
        self._map.close()
