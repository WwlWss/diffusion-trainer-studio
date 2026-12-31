"""Exercise the production variable-length update loop under native CPU DDP."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tests.anima_ddp_probe import run_pair
from tests.var_train_fixture import make_fixture


class VariableNumerics(unittest.TestCase):
    def test_global_updates_vs_single_visit_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [(False, 1, False, ()), (True, 2, True, ()),
                     (True, 3, False, ("query_proj",)), (False, 2, True, ("source_proj",)),
                     (True, 2, True, ("",))]
            configs = [make_fixture(root / str(i), muon=muon, accumulation=acc, checkpoint=ckpt,
                                    freeze=frozen, cache="off")
                       for i, (muon, acc, ckpt, frozen) in enumerate(cases)]
            codes = run_pair(root, "tests.var_numerics_rank", [str(root), *map(str, configs)])
            if codes != (0, 0):
                self.fail(f"ranks returned {codes}\n" + "\n".join(
                    (root / f"rank{r}.log").read_text(encoding="utf-8")[-4000:] for r in range(2)))
            reports = [json.loads((root / f"rank{r}.json").read_text(encoding="utf-8")) for r in range(2)]
            for report in reports:
                self.assertEqual(report["scalars"], [[5., 5.], [13., 13.]] * 2)
            # Three independent cycles (5, 5, 10), with one wide image bucket
            # in each of the last two. Never carry a partial window into the next.
            counts = {1: [4, 1, 1, 4, 1, 4, 4, 1], 2: [5, 5, 5, 5], 3: [5, 5, 9, 1]}
            for case, left, right in zip(cases, *(report["cases"] for report in reports), strict=True):
                with self.subTest(case=case):
                    steps = left["steps"]
                    self.assertEqual([s["checksum"] for s in steps], [s["checksum"] for s in right["steps"]])
                    self.assertEqual([s["count"] for s in steps], counts[case[1]])
                    pairs = list(zip(left["batches"], right["batches"], strict=True))
                    self.assertTrue(any(a["valid"] and b["valid"] and {a["width"], b["width"]} == {512, 513}
                                        for a, b in pairs))
                    self.assertTrue(any(b["valid"] == 0 for _, b in pairs))
                    self.assertEqual({f for pair in pairs for batch in pair for f in batch["flips"]}, {True, False})
                    self.assertEqual(sum(a["valid"] + b["valid"] for a, b in pairs), 20)
                    maxima = {k: max(s[k] for s in steps) for k in ("loss_error", "raw", "clipped", "weights", "state")}
                    print(case, "counts", [s["count"] for s in steps], "max abs", maxima, flush=True)


if __name__ == "__main__":
    unittest.main()
