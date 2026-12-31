"""Stage 1 synthetic cost accounting. No GPU speedup or activation-size inference."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from mikazuki.anima_conditioning.var_schedule import batch_cost, costs, make_schedule
from mikazuki.visit_plan import VisitPlan
from tests.var_feature_fixture import build_synthetic


@contextmanager
def _schedule(lengths):
    """Two sizes, two full batches and a tail using one zero-weight placeholder."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for size in (1024, 1536):
            directory = root / str(size)
            directory.mkdir()
            Image.new("RGB", (size, size), color=(4, 16, 128)).save(directory / "fixture.png")
        h = sha256()
        with (root / "visits.jsonl").open("wb") as f:
            for i, length in enumerate(lengths):
                record = dict(cycle=1, pos=i, root="small" if i < 5 else "large", image="fixture.png",
                              caption="a" * (length - 1))
                line = (json.dumps(record) + "\n").encode()
                h.update(line)
                f.write(line)
        meta = dict(format="dts.visit_plan", version=2, visits="visits.jsonl", cycle_counts=[len(lengths)],
                    visits_sha256=h.hexdigest(), source_variant="mixed",
                    roots={"small": "1024", "large": "1536"}, root_variants={"small": "1024", "large": "1536"})
        path = root / "plan.json"
        path.write_text(json.dumps(meta), encoding="utf-8")
        cfg = dict(resolution="1536", enable_bucket=True, bucket_no_upscale=True,
                   train_batch_size=2, gradient_accumulation_steps=2, seed=14)
        with VisitPlan(path) as plan, build_synthetic(root / "archive.json", plan) as store:
            schedule = make_schedule(plan, cfg, world_size=2)
            yield schedule, store


class CostTests(unittest.TestCase):
    def test_headroom_and_attention_math(self):
        rows = {}
        for sample, lengths, logical, packed, adapter in (
                ("short", [118, 512], 1024, 1024, 2 * 512**2),
                ("short_padded", [118, 19], 1024, 1024, 2 * 118**2),
                ("single_long", [1790], 1790, 1790, 1790**2),
                ("mixed", [118, 1790], 2302, 3580, 118**2 + 1790**2),
                ("boundary", [512, 513], 1025, 1026, 512**2 + 513**2),
                ("maximum", [2048], 2048, 2048, 2048**2)):
            cost = rows[sample] = batch_cost(lengths, len(lengths), (1024, 1024))
            self.assertEqual(cost["encoded_positions"], sum(lengths))
            self.assertEqual(cost["adapter_work"], adapter)
            self.assertEqual(cost["cross_work"], 4096 * logical)
            self.assertEqual(cost["ideal_keys"], logical)
            self.assertEqual(cost["physical_positions"], packed)
            self.assertEqual(cost["storage_pad"], packed - logical)
            self.assertEqual(cost["M"], packed // len(lengths))
        print("VARLEN_BATCH_COSTS", json.dumps(rows, sort_keys=True))

    def test_streaming_two_rank_accounting(self):
        measurements = {}
        schedules = []
        for case, tail in (("all_short", 118), ("one_rank_long", 1790)):
            # Same assets, rank layout, bucket settings and seed. Only rank 1
            # in the 1536 bucket encounters the long prompt.
            lengths = [118] * 7 + [tail, 118]
            with _schedule(lengths) as (schedule, store):
                emitted = []
                result = costs(schedule, store, emit=emitted.append)
                self.assertEqual((schedule.steps, schedule.stop), (2, 3))
                self.assertEqual(len(emitted), 6)
                self.assertEqual(sum(x["real"] for x in emitted), 9)
                self.assertEqual(sum(x["placeholder"] for x in emitted), 1)
                self.assertEqual(sum(x["encoded_positions"] for x in emitted), sum(lengths))
                self.assertEqual(sum(x["physical_positions"] for x in emitted), 8 * 512 + 2 * max(512, tail))
                self.assertEqual(sum(x["ideal_keys"] for x in emitted), 8 * 512 + max(512, tail))
                self.assertEqual(sum(x["executed_keys"] for x in emitted), 9 * 512 + max(512, tail))
                self.assertEqual(sum(x["storage_pad"] for x in emitted), max(0, tail - 512))
                self.assertEqual(sum(x["ideal_cross_work"] for x in emitted),
                                 5 * 4096 * 512 + 9216 * (3 * 512 + max(512, tail)))
                self.assertEqual(sum(x["cross_work"] for x in emitted),
                                 6 * 4096 * 512 + 9216 * (3 * 512 + max(512, tail)))
                self.assertEqual(sum(x["adapter_ideal"] for x in emitted), sum(n*n for n in lengths))
                self.assertEqual(sum(x["adapter_work"] for x in emitted), sum(n*n for n in lengths) + 118**2)
                self.assertEqual(result["long_windows"], int(tail > 512))
                self.assertEqual(result["asymmetric_windows"], int(tail > 512))
                self.assertEqual(result["per_rank"][0]["max_M"], 512)
                self.assertEqual(result["per_rank"][1]["max_M"], max(512, tail))
                if tail > 512:
                    self.assertEqual(result["peak_long"]["rank"], 1)
                    self.assertEqual(result["peak_long"]["bucket"], (1536, 1536))
                    self.assertEqual(result["peak_long"]["cross_work"], (512 + tail) * 9216)
                else:
                    self.assertIsNone(result["peak_long"])
                self.assertEqual(store.scan["full"]["unique_positions"], sum(set(lengths)))
                schedules.append((tuple(schedule.order), tuple(schedule.starts), tuple(schedule.ends)))
                measurements[case] = dict(
                    report=result, batches=emitted,
                    unique_positions=store.scan["full"]["unique_positions"],
                    tensor_payload_bytes=sum(set(lengths)) * 10240, index_bytes=store.path.stat().st_size,
                    feature_shards_bytes=sum(p.stat().st_size for p in store.path.parent.glob("features-*.sqlite")),
                )
        self.assertEqual(schedules[0], schedules[1])
        print("VARLEN_SCHEDULE_COSTS", json.dumps(measurements, sort_keys=True))
