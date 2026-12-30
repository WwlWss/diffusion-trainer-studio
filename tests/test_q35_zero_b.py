"""Synthetic, offline Stage 0B acceptance."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from mikazuki.anima_conditioning import features, zero_b
from tools import anima_q35_validate as cli


ROOT = Path(__file__).resolve().parents[1]


class ZeroBTests(unittest.TestCase):
    def test_spatial_coverage(self):
        for h, w in [(64,64), (96,96), (52,76), (48,84), (76,52), (2,2), (3,5),
                     (1,1), (2,7), (3,6), (1,96), (96,1), (90,2), (4,192)]:
            positions = zero_b._positions(h, w)
            self.assertEqual(len(positions), min(h*w, 16))
            self.assertEqual(positions, sorted(set(positions)))
            self.assertTrue(all(0 <= x < h*w for x in positions))
            if min(h, w) >= 4:
                self.assertEqual(len({x // w for x in positions}), 4)
                self.assertEqual(len({x % w for x in positions}), 4)
            if h*w <= 16:
                self.assertEqual(positions, list(range(h*w)))
        self.assertEqual({i % 64 for i in zero_b._positions(64, 64)}, {8, 24, 40, 56})

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [
            dict(key="A", split="dev", pair="swap", trusted=True),
            dict(key="B", split="dev", pair="swap", trusted=True),
            dict(key="blank", split="calibration", trusted=True),
            dict(key="new", split="dev", trusted=False),
            dict(key="other", split="test", trusted=True),
        ]
        self.split = features.Split(self.rows, "a" * 64)
        self.approved = zero_b.cases(self.split, "dev")

    def test_contrasts_respect_partition_and_teacher_trust(self):
        self.assertEqual(set(self.approved), {"A", "B", "new"})
        self.assertEqual(self.approved["B"].peer, "A")
        self.assertIsNone(self.approved["new"].peer)
        with self.assertRaisesRegex(ValueError, "held-out"):
            zero_b.cases(self.split, "train")
        with self.assertRaisesRegex(ValueError, "trusted pair"):
            zero_b.cases(self.split, "test")
        self.rows[0]["pair_trusted"] = False
        with self.assertRaisesRegex(ValueError, "trusted pair"):
            zero_b.cases(self.split, "dev")
        del self.rows[2]
        with self.assertRaisesRegex(ValueError, "blank"):
            zero_b.cases(self.split, "dev")

    def test_authorized_latent_binding_and_layout(self):
        base_id = "b" * 64
        path = self.root / "latents.safetensors"
        z = torch.randn(1, 16, 4, 8)

        def archive(key="A", value=z, **fields):
            row = dict(key=key, asset_id="c" * 64, flip=True, crop=[0, 0, 64, 32])
            row.update(fields)
            meta = dict(schema="q35.latents.v1", split_id=self.split.id, base_id=base_id,
                        vae_id="e" * 64, records=json.dumps([row]))
            save_file({key: value}, str(path), metadata=meta)
            return dict(checksum=features.digest(path), split_id=self.split.id, base_id=base_id,
                        approved=self.approved)

        for value in (z, z.unsqueeze(2)):
            args = archive(value=value)
            batch = zero_b.read_latents(path, **args)
            self.assertTrue(torch.equal(batch["A"][0], z))
            self.assertTrue(batch["A"][1]["flip"])
            del batch
        for key in ("checksum", "base_id", "split_id"):
            with self.assertRaises(ValueError):
                zero_b.read_latents(path, **dict(args, **{key: "f" * 64}))
        for bad in [dict(key="other"), dict(flip=1), dict(crop=[0, 0, 0, 0]),
                    dict(value=torch.zeros(1, 16, 2, 4, 8)), dict(value=z * float("nan"))]:
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                zero_b.read_latents(path, **archive(**bad))

    def test_reject_conflicting_assets_before_backbone_load(self):
        info = dict(stage="native_aligned", base_id="b" * 64, encoder_id="n", provenance={"teacher_id": "t"})
        archive = SimpleNamespace(identity={}, encoder_id="n")
        teacher = SimpleNamespace(identity={}, encoder_id="t")
        args = SimpleNamespace(split="s", native="n", teacher="t", adapter="a", partition="dev")
        with patch.object(cli, "read_split", return_value=self.split), \
                patch.object(cli.artifacts, "read_manifest", return_value=info), \
                patch.object(cli, "FeatureStore", side_effect=[archive, teacher] * 2), \
                patch.object(cli, "check_teacher") as check_teacher, patch.object(cli, "check_native"), \
                patch.object(cli, "staged_trainer", side_effect=AssertionError("late check")):
            for archive in (archive, teacher):
                identity = archive.encoder_id
                archive.encoder_id = "different"
                with self.assertRaisesRegex(ValueError, "identities"):
                    cli._real(args, self.root, "cpu")
                archive.encoder_id = identity
            check_teacher.assert_called_with(teacher.identity, base_id=info["base_id"])

    def test_command_refuses_ddp_and_invalid_modes(self):
        out = self.root / "out"
        for args in [["--self-test", "--partition", "test"], ["--synthetic-latent", "5", "4"],
                     ["--latents", "absent"], ["--self-test", "--seed", "-1"]]:
            with self.assertRaises(ValueError):
                cli.run(args + ["--out", str(out)])
        with patch.object(os, "environ", dict(os.environ, WORLD_SIZE="2")), self.assertRaisesRegex(ValueError, "single-process"):
            cli.run(["--self-test", "--out", str(out)])
        self.assertFalse(out.exists())

    def test_scalar_kd_and_zero_lambda(self):
        s = torch.tensor([[2.], [3.]], requires_grad=True)
        t = torch.tensor([[5.], [0.]], requires_grad=True)
        eps, z = torch.full_like(s, 3.), torch.ones_like(s)
        value = zero_b.synthetic_fm_kd(s, t, eps, z, .25)
        self.assertEqual(value.tolist(), [2.25, 3.25])
        self.assertEqual(zero_b.synthetic_fm_kd(s, None, eps, z, 0.).tolist(), [0., 1.])
        value.sum().backward()
        self.assertIsNone(t.grad)
        self.assertEqual(s.grad.tolist(), [[-1.5], [3.5]])

    def test_staged_cli_same_noise_and_synthetic_backward(self):
        out = self.root / "run"
        env = dict(os.environ, XFORMERS_FORCE_DISABLE_TRITON="1", CUDA_VISIBLE_DEVICES="-1")
        result = subprocess.run([sys.executable, "-B", "-m", "tools.anima_q35_validate", "--self-test",
                                 "--out", str(out)], cwd=ROOT, env=env, capture_output=True, timeout=240)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace")[-2500:])
        self.assertTrue(json.loads(result.stdout)["ok"])
        report = features.read_json(out / "result.json")
        self.assertEqual(report["updates"], 0)
        self.assertFalse(report["cfg"])
        self.assertEqual(len(report["scores"]), 9)
        self.assertEqual(report["untrusted_fm"], [
            dict(sigma=r["sigma"], count=1, mean=r["fm_mse"]) for r in report["scores"] if r["key"] == "U"
        ])
        self.assertEqual(len(report["gradient_norms"]), 2)
        self.assertEqual(len(report["fm_kd_gradient_norms"]), 2)
        self.assertTrue(all(n > 0 for n in report["fm_kd_gradient_norms"].values()))
        self.assertTrue(all(n > 0 for n in report["gradient_norms"].values()))
        for key in "ABU":
            rows = [r for r in report["scores"] if r["key"] == key]
            self.assertEqual([r["sigma"] for r in rows], list(zero_b.SIGMAS))
            self.assertEqual(len({(r["noise"], r["latent"], r["padding"]) for r in rows}), 1)
            self.assertEqual(len({r["noisy_input"] for r in rows}), 3)
            for row in rows:
                self.assertEqual(row["shape_5d"], [1, 16, 1, 4, 4])
                self.assertEqual(row["shape_4d"], [1, 16, 4, 4])
                self.assertEqual(row["patch_grid_hw"], [2, 2])
                self.assertEqual(row["attention_positions"], [0, 1, 2, 3])
                self.assertGreater(row["fm_mse"], 0)
                self.assertEqual("teacher_fm_mse" in row, key != "U")
                for name in ("absolute", "minus_blank", "minus_peer"):
                    if key == "U":
                        self.assertNotIn(name, row)
                    else:
                        self.assertEqual(set(row[name]), {"velocity", *map(str, zero_b.LAYERS)})
                        self.assertGreater(row[name]["velocity"]["mse"], 0)
