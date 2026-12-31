"""Train-only 0A query alignment, holdout and random fallback controls."""
from __future__ import annotations

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from mikazuki.anima_conditioning.query_init import initialize_query


class Store(dict):
    def __init__(self, reserved):
        super().__init__()
        self.identity = {"reserved_ids": reserved}


class QueryInit(unittest.TestCase):
    def setUp(self):
        self.student = nn.Module()
        self.student.query_proj = nn.Linear(2, 3, bias=False)
        self.student.source_proj = nn.Linear(2, 3, bias=False)
        self.transform = torch.tensor([[1., 2.], [-.5, 1.], [.25, -.5]])
        self.native, self.teacher = Store([0]), Store([1, 2])
        self.rows = []
        self.add("ab", "train", torch.eye(2))
        self.add("cd", "dev", torch.tensor([[.2, -.4], [.3, .7]]))
        # Any attempt to read these rows from the stores is an error.
        self.rows += [dict(key="test", split="test", trusted=True), dict(key="bad", split="train", trusted=False)]

    def add(self, text, split, e, *, translated=False, truncated=False):
        key = str(len(self.rows))
        row = dict(key=key, split=split, caption=text, trusted=True)
        if translated:
            row["teacher"] = "translated"
        self.rows.append(row)
        offsets = torch.tensor([[i, i+1] for i in range(len(text))])
        self.native[key] = dict(e=e, ids=torch.tensor([ord(c) + 3 for c in text]),
                                offsets=offsets, truncated=truncated)
        self.teacher[key] = dict(x=e @ self.transform.T, t5_ids=torch.tensor([ord(c) + 8 for c in text]),
                                 offsets=offsets.clone(), truncated=False)

    def run_init(self, **kwargs):
        source = self.student.source_proj.weight.detach().clone()
        rng = torch.get_rng_state()
        result = initialize_query(self.student, SimpleNamespace(rows=self.rows), self.native, self.teacher, **kwargs)
        json.dumps(result, allow_nan=False)
        self.assertTrue(torch.equal(source, self.student.source_proj.weight))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        return result, self.student.query_proj.weight.detach().clone()

    def test_ridge_unique_holdout_and_exact_solution(self):
        self.add("aaaa", "train", torch.tensor([[1., 0.]] * 4))
        self.add("ab", "dev", torch.eye(2))
        with patch("torch.linalg.inv", side_effect=AssertionError):
            r, w = self.run_init()
        self.assertEqual(r["method"], "ridge")
        self.assertEqual(r["rank"], 2)
        self.assertEqual(r["train"]["independent_pairs"], 2)
        self.assertEqual(r["train"]["occurrences"], 6)
        self.assertEqual(r["dev"]["independent_pairs"], 2)
        self.assertLess(r["dev_ridge_mse"], r["dev_random_mse"])
        torch.testing.assert_close(w, self.transform / 1.001)

    def test_multi_block_accumulation(self):
        n = 300
        text = "z" * n
        self.add(text, "train", torch.eye(2).repeat(n//2, 1))
        key = self.rows[-1]["key"]
        self.native[key]["ids"] = torch.arange(1000, 1000+n)
        self.teacher[key]["t5_ids"] = torch.arange(2000, 2000+n)
        r, w = self.run_init()
        self.assertEqual(r["train"]["independent_pairs"], 302)
        torch.testing.assert_close(w, self.transform / 1.001)

    def test_full_width_blockwise_solution(self):
        self.student.query_proj = nn.Linear(2560, 1024, bias=False)
        self.rows.clear()
        basis = torch.eye(2560)
        dev = torch.randn((5, 2560), generator=torch.Generator().manual_seed(20261230))
        for start in range(0, 2561, 320):
            key = str(start)
            train = start < 2560
            e = basis[start:start+320] if train else dev
            ids = torch.arange(start, start + len(e))
            text = " ".join(f"t{i:04d}" for i in ids.tolist())
            offsets = torch.tensor([[6*i, 6*i+5] for i in range(len(e))])
            self.rows.append(dict(key=key, split="train" if train else "dev", caption=text, trusted=True))
            self.native[key] = dict(e=e, ids=ids+100, offsets=offsets, truncated=False)
            self.teacher[key] = dict(x=e[:, :1024], t5_ids=ids+200, offsets=offsets, truncated=False)
        report, matrix = self.run_init()
        self.assertEqual(report["rank"], 2560)
        self.assertEqual(report["method"], "ridge")
        self.assertLess(report["dev_ridge_mse"], 2e-6)
        torch.testing.assert_close(matrix, basis[:1024] / 1.001)

    def test_unmatched_special_truncated_overlapping_and_translated(self):
        for text in ("@,", "标签", "ef", "gh", "ij", "kl", "mn", "op", "qr", "st"):
            self.add(text, "train", torch.eye(2), translated=text == "ef", truncated=text == "gh")
            key = self.rows[-1]["key"]
            t = self.teacher[key]
            if text == "ij":
                t["truncated"] = True
            elif text == "kl":
                t["t5_ids"][:] = 2
            elif text == "mn":
                t["offsets"][:] = -1
            elif text == "op":
                t["offsets"][0] = torch.tensor([0, 2])
            elif text == "qr":
                self.native[key]["offsets"][:] = torch.tensor([1, 2])
            elif text == "st":
                self.native[key]["ids"][:] = 0
        r, _ = self.run_init()
        self.assertEqual(r["train"]["matched_rows"], 1)
        self.assertEqual(r["train"]["independent_pairs"], 2)

    def test_disabled_no_offsets_and_train_only_rms(self):
        self.teacher["0"]["offsets"][:] = -1
        self.teacher["0"]["x"] = torch.cat((self.teacher["0"]["x"], torch.ones(1, 3)))
        r, fallback = self.run_init()
        self.assertEqual(r["reason"], "no_reliable_pairs")
        self.assertAlmostEqual(float(fallback.square().mean()), float(self.teacher["0"]["x"].square().mean()), places=6)
        self.teacher["1"]["x"] *= 99.
        disabled, same = self.run_init(enabled=False)
        self.assertEqual(disabled["reason"], "disabled")
        self.assertTrue(torch.equal(fallback, same))
        self.assertFalse(torch.equal(fallback, self.run_init(seed=123)[1]))

    def test_holdout_required_and_rejection_of_worse_fit(self):
        self.teacher["1"]["x"].neg_()
        r, w = self.run_init()
        self.assertEqual(r["reason"], "no_validation_improvement")
        self.assertTrue(torch.equal(w, self.run_init(enabled=False)[1]))
        self.rows.pop(1)
        self.assertEqual(self.run_init()[0]["reason"], "no_independent_dev_pairs")

    def test_singular_nonfinite_and_bad_policy(self):
        with patch("torch.linalg.solve", return_value=torch.full((2, 3), torch.nan)):
            r, w = self.run_init()
        self.assertEqual(r["reason"], "nonfinite_solution")
        self.assertTrue(torch.isfinite(w).all())
        self.native["0"]["e"][1] = self.native["0"]["e"][0]
        self.assertEqual(self.run_init()[0]["reason"], "rank_deficient")
        for args in (dict(alpha=0), dict(alpha=float("nan")), dict(seed=True), dict(enabled=1)):
            with self.assertRaises(ValueError):
                self.run_init(**args)
        self.teacher["0"]["x"].zero_()
        with self.assertRaisesRegex(ValueError, "calibrate"):
            self.run_init()


if __name__ == "__main__":
    unittest.main()
