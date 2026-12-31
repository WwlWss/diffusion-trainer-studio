"""Read-only full-caption verification. Does not resolve images or initialize a model."""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import sqlite3
import struct

from .var_tokens import CaptionError, WIDTH


BANDS = ((1, 512), (513, 768), (769, 1024), (1025, 1536), (1537, 1792), (1793, 2048))
BOUNDARIES = (1, 511, 512, 513, 768, 769, 1024, 1025, 1536, 1537, 1792, 1793, 2048, 2049)


def selection(plan, required):
    """One bit per visit would suffice. Use byte flags to keep duplicate checks cheap."""
    if required is None:
        return bytearray(b"\1") * len(plan)
    flags = bytearray(len(plan))
    for cycle, pos in required:
        if (type(cycle) is not int or type(pos) is not int or not 1 <= cycle <= len(plan.cycle_counts)
                or not 0 <= pos < plan.cycle_counts[cycle - 1]):
            raise ValueError(f"invalid scheduled visit {(cycle, pos)}")
        flags[(plan.ends[cycle-2] if cycle > 1 else 0) + pos] = 1
    if not any(flags):
        raise ValueError("empty feature selection")
    return flags


def update_digest(h, visit, digest):
    h.update(struct.pack("<QQ", *visit.id) + bytes.fromhex(digest))


def _summary(histogram, shift):
    """Nearest-rank exact quantiles on integer counts, including rejected rows."""
    result = {}
    count = sum(histogram.values())
    if not count:
        return None
    seen = 0
    for length, rows in sorted(histogram.items()):
        seen += rows
        for q in (50, 95, 99):
            if seen * 100 >= count * q:
                result.setdefault(f"p{q}", length + shift)
    return dict(min=min(histogram) + shift, **result, max=max(histogram) + shift)


def _stats(h, cap):
    return dict(
        visits=sum(h.values()), n=_summary(h, -1), L=_summary(h, 0),
        over_512=sum(v for k, v in h.items() if k > 512), over_cap=sum(v for k, v in h.items() if k > cap),
        at_cap=h[cap], boundaries={str(k): h[k] for k in BOUNDARIES},
        bands={f"{lo}-{hi}": sum(v for k, v in h.items() if lo <= k <= hi)
               for lo, hi in BANDS} | {">2048": sum(v for k, v in h.items() if k > 2048)},
    )


class _Stats:
    def __init__(self, cap):
        self.cap = cap
        self.all = Counter()
        self.cycles = defaultdict(Counter)
        self.variants = defaultdict(Counter)
        self.errors = Counter()
        self.text = sha256()
        self.tokens = sha256()
        self.unique_positions = self.unique = 0
        self.examples = []

    def add(self, visit, variant, length, text_sha, ids_sha, reason, first):
        self.all[length] += 1
        self.cycles[str(visit.cycle)][length] += 1
        self.variants[variant][length] += 1
        if first:
            self.unique += 1
            self.unique_positions += length
        update_digest(self.text, visit, text_sha)
        if reason:
            self.errors[reason] += 1
            if len(self.examples) < 10:
                self.examples.append(dict(cycle=visit.cycle, pos=visit.pos, n=length - 1, L=length,
                                          cap=self.cap, reason=reason))
        else:
            update_digest(self.tokens, visit, ids_sha)

    def report(self):
        total = sum(n * rows for n, rows in self.all.items())
        count = sum(self.all.values())
        # Estimates explicitly separate tensor data from binary offsets/IDs,
        # SQLite indexes, an atomic-publication work copy and free-space reserve.
        index = 1024 * self.unique + 256 * count + 12 * self.unique_positions
        eh = self.unique_positions * WIDTH * 4
        temporary = index + 2 * self.cap * (WIDTH * 4 + 12)
        return dict(
            **_stats(self.all, self.cap), unique=self.unique, unique_positions=self.unique_positions,
            repeated_references=count - self.unique, visit_positions=total,
            saved_positions=total - self.unique_positions,
            cycles={k: _stats(h, self.cap) for k, h in sorted(self.cycles.items())},
            variants={k: _stats(h, self.cap) for k, h in sorted(self.variants.items())},
            rejected=sum(self.errors.values()), reserved=self.errors["reserved"], invalid_id=self.errors["invalid ID"],
            error_counts=dict(self.errors), examples=self.examples, text_sha256=self.text.hexdigest(),
            token_sha256=None if self.errors else self.tokens.hexdigest(), truncated=0, skipped=0, rewritten=0,
            estimated_bytes=dict(e_h_bf16=eh, e_h_fp32=2 * eh, ids_offsets_and_index=index, temporary_bf16=temporary,
                                 bf16_reserve_20_percent=(eh + index + 4) // 5),
        )


def scan_plan(plan, tokenizer, flags):
    """Bound RAM even with millions of captions. The temporary index holds hashes and counts only."""
    full, selected = _Stats(tokenizer.cap), _Stats(tokenizer.cap)
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE seen (text_sha TEXT PRIMARY KEY, n INTEGER, ids_sha TEXT, reason TEXT, "
                   "selected INTEGER) WITHOUT ROWID")
        for i, visit in enumerate(plan):
            text_sha = sha256(visit.caption.encode("utf-8")).hexdigest()
            prior = db.execute("SELECT n,ids_sha,reason,selected FROM seen WHERE text_sha=?", (text_sha,)).fetchone()
            if prior is None:
                try:
                    row = tokenizer.tokenize(visit.caption, key=visit.id, offsets=False)
                    length, ids_sha, reason = row.length, row.ids_sha256, None
                except CaptionError as exc:
                    length, ids_sha, reason = exc.body + 1, None, exc.reason
                db.execute("INSERT INTO seen VALUES(?,?,?,?,?)", (text_sha, length, ids_sha, reason, flags[i]))
                included = 0
            else:
                length, ids_sha, reason, included = prior
                if flags[i] and not included:
                    db.execute("UPDATE seen SET selected=1 WHERE text_sha=?", (text_sha,))
            args = (visit, plan.variant(visit.root), length, text_sha, ids_sha, reason)
            full.add(*args, prior is None)
            if flags[i]:
                selected.add(*args, not included)
    return dict(
        schema="q35.text_scan.v1", plan_sha256=plan.fingerprint, cap=tokenizer.cap, eos=tokenizer.eos,
        ok=not full.errors, full=full.report(), budget=selected.report(),
        verified=dict(text=not full.errors, image_metadata=None, buckets=None, features=None, training=None,
                      hardware=None),
    )


def check_plan(plan, tokenizer, *, required=None):
    return scan_plan(plan, tokenizer, selection(plan, required))
