"""Native CPU/Gloo acceptance, with synthetic-only, isolated state and rank logs."""
from __future__ import annotations

from collections import Counter
from itertools import product
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from mikazuki.visit_plan import VisitPlan, VisitSchedule
from tests.anima_ddp_probe import BACKEND, CASES, config_for, make_plans, run_pair, write_policy
from tests.test_visit_plan_mixed_ddp import _write


class GlobalSchedule(unittest.TestCase):
    def test_assignment_and_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_plans(root)
            folder = root / "mixed"
            records = []
            sizes = (23, 7, 3)
            for cycle, n in enumerate(sizes, 1):
                for i in range(n):
                    name = "high" if i % 4 == 3 or i == n - 1 else "low"
                    records.append(dict(cycle=cycle, pos=i, root=name, image="x.png" if i % 3 else "y.png",
                                        caption="duplicate caption"))
            manifest = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
            manifest["cycle_counts"] = list(sizes)
            with VisitPlan(_write(folder, records, manifest)) as plan:
                for w, b, g in product((2, 4, 8), (1, 2), (1, 2, 3)):
                    cfg = config_for(root, "B2")
                    cfg.update(train_batch_size=b, gradient_accumulation_steps=g, resolution="1536")
                    full = VisitSchedule(plan, cfg, BACKEND, world_size=w)
                    # Each distinct root/image in this fixture is a different bucket.
                    bins = [Counter((r["root"], r["image"]) for r in records if r["cycle"] == c)
                            for c in range(1, len(sizes) + 1)]
                    counts = [sum(math.ceil(n / (w * b)) for n in cycle.values()) for cycle in bins]
                    self.assertEqual(full.cycle_ends, [sum(counts[:c+1]) for c in range(len(counts))])
                    self.assertEqual(full.steps, sum(math.ceil(n / g) for n in counts))
                    for cap in (1, full.steps - 1, full.steps):
                        with self.subTest(w=w, b=b, g=g, steps=cap):
                            schedule = VisitSchedule(plan, dict(cfg, max_train_steps=cap), BACKEND, world_size=w)
                            self.assertEqual(schedule.stop, full.ends[cap - 1])
                            consumed = []
                            empty = 0
                            for number in range(schedule.stop):
                                start, end, count = schedule.window(number)
                                self.assertLessEqual(end - start, g)
                                self.assertLessEqual(end, schedule.stop)
                                window = full.order[full.starts[start]:full.starts[end]]
                                self.assertEqual(count, len(window))
                                self.assertEqual(len({plan[i].cycle for i in window}), 1)
                                owners = [list(schedule.local(number, rank)) for rank in range(w)]
                                self.assertTrue(all(len(ids) <= b for ids in owners))
                                consumed.extend(i for ids in owners for i in ids)
                                empty += sum(not ids for ids in owners)
                            self.assertEqual(consumed, list(full.order[:full.starts[schedule.stop]]))
                            self.assertEqual(len(set(consumed)), len(consumed))
                            self.assertEqual(schedule.budget()["placeholders"], empty)
                            if cap == full.steps:
                                self.assertEqual(sorted(consumed), list(range(len(plan))))
                                self.assertGreater(empty, 0)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(case, rows):
    updates = rows[0]["updates"]
    nonzero = [u for u in updates if any(u["lr"].values())]
    maximum = {key: {metric: max(u["errors"][key][metric] for u in updates)
                     for metric in ("absolute", "relative")} for key in updates[0]["errors"]}
    difference = next(((u["cursor"]["global_step"], k, v["parameter"]) for u in updates
                       for k, v in u["errors"].items() if v["absolute"]), None)
    return dict(config=CASES[case], elements=rows[0]["elements"], cache=rows[0]["cache"],
                visits=sum(len(u["ids"]) for u in updates),
                empty_rank_batches=sum(b["ids"] == [None] for row in rows for b in row["samples"]),
                first=updates[0], first_nonzero=nonzero[0], last=updates[-1], first_roundoff=difference,
                maximum=maximum, routes=rows[0]["routes"])


class TwoRankGloo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        if folder := os.environ.get("DTS_DDP_LOG_DIR"):
            self.addCleanup(self.archive, Path(folder) / "oracle")

    def archive(self, output):
        # Only rank transcripts, no weights, images, policies or runtime copies.
        output.mkdir(parents=True, exist_ok=True)
        for p in [*self.root.glob("*/rank*.log"), *self.root.glob("*/rank*.json"),
                  *self.root.glob("summary.json")]:
            dest = output / p.relative_to(self.root)
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(p, dest)

    def phase(self, name):
        folder = self.root / name
        codes = run_pair(folder, "tests.anima_ddp_probe_rank", [str(self.root), name, str(self.tree)])
        print("phase", name, "rank exits", codes, flush=True)
        logs = [(folder / f"rank{r}.log").read_text(encoding="utf-8", errors="replace") for r in (0, 1)]
        if name == "policy":
            for code, log in zip(codes, logs):
                self.assertNotEqual(code, 0)
                self.assertIn("ranks disagree at policy", log)
                self.assertIn("rank 1=", log)
                self.assertNotIn("stage=update", log)
        elif name == "exit":
            self.assertNotEqual(codes[0], 0)
            self.assertEqual(codes[1], 29, logs[1][-1600:])
            self.assertIn("stage=injected_exit", logs[1])
            self.assertIn("stage=waiting_for_rank_1", logs[0])
            self.assertNotIn("Gloo did not notice", logs[0])
        else:
            self.assertEqual(codes, (0, 0), "\n".join(log[-3200:] for log in logs))
        return codes

    def test_reference_restarts_and_faults(self):
        from mikazuki.anima_runtime import materialize_anima_runtime_tree

        self.tree = materialize_anima_runtime_tree(("parameter_policy_runtime", "visit_plan"),
                                                   cache_root=self.root / "tree")
        make_plans(self.root)
        for group in "ABCD":
            write_policy(self.root / (group + ".json"), group)
        summary = dict(tolerance=dict(atol=1e-6, rtol=1e-5, relative_denominator="max(abs(reference),1e-6)"),
                       exits={}, resumes={})
        for name in ("continuous", "restart", "policy", "exit"):
            summary["exits"][name] = self.phase(name)
        baseline = [read(self.root / "continuous" / f"rank{r}.json") for r in (0, 1)]
        restart = [read(self.root / "restart" / f"rank{r}.json") for r in (0, 1)]
        self.assertTrue(all(r["scalar"]["gradients"] == [5., 13.] for r in baseline))
        summary["scalar"] = [r["scalar"] for r in baseline]
        self.assertEqual(restart[0]["rejected"], restart[1]["rejected"])
        self.assertEqual(set(restart[0]["rejected"]), {"scheduler", "child", "lr", "source", "objective"})
        summary["rejected_final"] = restart[0]["rejected"]
        for case in CASES:
            rows = [r[case] for r in baseline]
            for key in ("policy", "topology", "elements", "routes", "final"):
                self.assertEqual(rows[0][key], rows[1][key])
            for first, second in zip(rows[0]["updates"], rows[1]["updates"], strict=True):
                self.assertNotEqual(first["rng"], second["rng"])
                self.assertEqual(dict(first, rng=None, rng_sha=None), dict(second, rng=None, rng_sha=None))
            visits = [tuple(i) for row in rows for batch in row["samples"] for i in batch["ids"] if i]
            expected = [tuple(i) for update in rows[0]["updates"] for i in update["ids"]]
            self.assertCountEqual(visits, expected)
            self.assertEqual(len(visits), 8 if case == "A1" else 10)
            self.assertEqual(len(visits), len(set(visits)))
            summary[case] = summarize(case, rows)
            print(case, summary[case]["maximum"], "visits", len(visits), flush=True)
        for case in ("A2", "B2"):
            # The two 4-batch cycles both span two windows for G=2 and G=3.
            for step in (1, 2, 4):
                label = f"{case}/{step}"
                for rank in (0, 1):
                    base, row = baseline[rank][case], restart[rank][label]
                    saved = base["updates"][step - 1]
                    boundary = saved["cursor"]["next_batch"]
                    self.assertEqual(row["first"]["cursor"], saved["cursor"])
                    self.assertEqual(row["first"]["lr"], saved["next_lr"])
                    self.assertEqual(row["first"]["state"], saved["state"])
                    self.assertEqual(row["first"]["rng_sha"], saved["rng_sha"])
                    self.assertEqual(row["samples"], base["samples"][boundary:])
                    self.assertEqual(row["updates"], base["updates"][step:])
                    self.assertEqual(row["final"], base["final"])
                    self.assertEqual(row["topology"], base["topology"])
                    summary["resumes"][label] = dict(cursor=saved["cursor"], remaining=len(row["updates"]),
                                                     cache=row["cache"])
        (self.root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
