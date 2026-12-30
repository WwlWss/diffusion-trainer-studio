"""Resume the 0A-3 tool in another interpreter with distinct global RNG state."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from mikazuki.anima_conditioning import artifacts, probes
from mikazuki.anima_conditioning.adapter import NativeAdapter
from mikazuki.anima_conditioning.features import read_json
from mikazuki.anima_conditioning.local import ROOT, anima
from tests.test_q35_distill import fixture, bank_fixture
from tools.anima_condition_distill import run


def child(path, phase):
    # The only change to the production CLI is the expected image dimensions
    # of the synthetic probe library. Native adapter dimensions are unchanged.
    bank = probes.ProbeBank
    torch.manual_seed(101 if phase != "resumed" else 202)
    args = ["fit-native", "--adapter", str(path/"start"), "--split", str(path/"split"),
            "--native", str(path/"native"), "--teacher", str(path/"teacher"), "--probes", str(path/"bank"),
            "--steps", "3", "--micro", "2", "--batch", "2", "--interval", "1", "--out", str(path/phase)]
    if phase == "partial":
        args.extend(["--stop-after", "1"])
    elif phase == "resumed":
        args.extend(["--resume", str(path/"partial"/"step-000001")])
    with patch.object(probes, "ProbeBank", lambda *args, **kw: bank(*args, expected=(32, 1024, 2, 16), **kw)):
        result = run(args)
    if result["complete"] != (phase != "partial"):
        raise AssertionError("incorrect completion flag")


class FreshProcess(unittest.TestCase):
    def test_real_stop_and_relaunch(self):
        with tempfile.TemporaryDirectory() as tmp:
            torch.manual_seed(113)
            root = Path(tmp)
            am = anima()
            model = NativeAdapter(am)
            split, native, teacher = fixture(root, model)
            bank_fixture(root, am, split, teacher)
            artifacts.save_adapter(model, root/"start", stage="source_calibrated",
                                   base_id=teacher.identity["base_id"], encoder_id=native.encoder_id)
            del model
            for phase in ("continuous", "partial", "resumed"):
                p = subprocess.run([sys.executable, "-B", "-m", "tests.test_q35_restart", tmp, phase],
                                   cwd=ROOT, capture_output=True, text=True, encoding="utf8", timeout=300,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2",
                                            MKL_NUM_THREADS="2", PYTHONUTF8="1", HF_HUB_OFFLINE="1"))
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])

            def curve(label):
                return [json.loads(row) for row in (root/label/"curve.jsonl").read_bytes().splitlines()]

            self.assertFalse((root/"partial"/"adapter").exists())
            self.assertEqual(curve("continuous"), curve("partial") + curve("resumed"))
            self.assertEqual(read_json(root/"continuous"/"result.json"), read_json(root/"resumed"/"result.json"))
            self.assertEqual(artifacts.read_manifest(root/"continuous"/"adapter"),
                             artifacts.read_manifest(root/"resumed"/"adapter"))


if __name__ == "__main__":
    child(Path(sys.argv[1]), sys.argv[2])
