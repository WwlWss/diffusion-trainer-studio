"""Disposable image dimensions for capped Visit Plan runs. Never caches content hashes."""
from hashlib import sha256
import os
from struct import Struct
from tempfile import NamedTemporaryFile

from PIL import Image


# Fixed-size records in first-occurrence order. No captions, paths or executable
# serialization. Every lookup still goes through VisitPlan.locate and stat.
_ROW = Struct(">32sII")
_CHECKSUM = 32


class HeaderIndex:
    def __init__(self, root, plan):
        self.path = root / "headers-v1" / (plan.fingerprint + ".bin")
        self.rows = bytearray()
        try:
            size = self.path.stat().st_size - _CHECKSUM
            if 0 < size <= _ROW.size * len(plan) and size % _ROW.size == 0:
                with self.path.open("rb") as stream:
                    rows = bytearray(size)
                    if stream.readinto(rows) == size and stream.read(_CHECKSUM + 1) == sha256(rows).digest():
                        self.rows = rows
        except OSError:
            pass  # Missing or inaccessible hints never replace inspection.
        self.dirty = False

    def size(self, asset, path):
        st = path.stat()
        stamp = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        key = sha256(os.fsencode(path) + b"\0" + str(stamp).encode("ascii")).digest()
        offset = asset * _ROW.size
        if offset < len(self.rows):
            cached, w, h = _ROW.unpack_from(self.rows, offset)
            if key == cached and w and h:
                return w, h
        with Image.open(path) as image:
            w, h = image.size
        self.rows[offset:offset + _ROW.size] = _ROW.pack(key, w, h)
        self.dirty = True
        return w, h

    def save(self):
        if not self.dirty:
            return
        # Each rank builds the complete index. Publish only complete files,
        # allowing concurrent readers and independent jobs sharing a cache.
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
                tmp = stream.name
                stream.write(self.rows)
                stream.write(sha256(self.rows).digest())
            os.replace(tmp, self.path)
        except OSError:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
