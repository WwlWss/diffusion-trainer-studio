"""CPU-only checks for the standalone SD3.5 stability diagnostic."""
from contextlib import nullcontext
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tools import sd35_stability_worker as worker
from tests.test_sd3_attention_math import _production_classes


def from_file(path):
    """Give a fixture the same trace location as a trainer function."""
    def decorate(function):
        function.__code__ = function.__code__.replace(co_filename=str(path))
        return function
    return decorate


attention = _production_classes()["attention"]


def fixture(count=37):
    q = torch.ones(1, 1, 2, 8, requires_grad=True)

    enabled = "--sd3_reproducible" in sys.argv

    @from_file(worker.SCRIPT)
    def get_noise_pred_and_target(is_train=True):
        noise = latents = context = timesteps = lg_pooled = q
        for _ in range(count):
            attention(q[0], q[0], q[0], head_dim=8, mode="torch", sd3_reproducible=enabled)
        return noise, latents, context, timesteps, lg_pooled

    class Dataset:
        caching_mode = None
        current_epoch = 3

        @from_file(worker.DATA)
        def __getitem__(self, i):
            bucket = ["sub/a.png", "sub/b.png"]
            image_key, image_index, bucket_batch_size = bucket[-1], 0, 2
            return image_key, image_index, bucket_batch_size

    @from_file(worker.TRAINER)
    def process_batch(is_train=True):
        get_noise_pred_and_target(is_train)

    def zero_grad():
        pass

    @from_file(worker.TRAINER)
    def train():
        Dataset()[0]
        process_batch(False)
        process_batch()
        zero_grad()

    train()


class WorkerTests(unittest.TestCase):
    def invoke(self, backend, run):
        args, path, trace = sys.argv, sys.path, sys.gettrace()
        flash = torch.backends.cuda.flash_sdp_enabled()
        output = io.StringIO()
        try:
            with (patch.object(worker.runpy, "run_path", run),
                  patch.object(Path, "open", return_value=nullcontext(output))):
                mode = ["--sd3_reproducible"] if backend == "math" else []
                worker.main(["--backend", backend, "--trace", "unused", "--", "--seed", "4", *mode])
        finally:
            self.assertIs(sys.argv, args)
            self.assertIs(sys.path, path)
            self.assertIs(sys.gettrace(), trace)
            self.assertEqual(torch.backends.cuda.flash_sdp_enabled(), flash)
            self.data = json.loads(output.getvalue())

    def test_dispatch(self):
        def train(script, run_name):
            self.assertEqual((script, run_name), (str(worker.SCRIPT), "__main__"))
            self.assertEqual(sys.argv[:3], [script, "--seed", "4"])
            self.assertEqual("--sd3_reproducible" in sys.argv, backend == "math")
            fixture()
            raise SystemExit(0)

        for backend in ("default", "math"):
            with self.subTest(backend=backend):
                self.invoke(backend, train)
                data = self.data
                self.assertTrue(data["ok"])
                self.assertIs(data["sd3_reproducible"], backend == "math")
                self.assertEqual(data["samples"], [{"epoch": 3, "key": "a.png"}, {"epoch": 3, "key": "b.png"}])
                expected = worker.digest(torch.ones(1, 1, 2, 8))
                self.assertEqual(data["inputs"], [dict.fromkeys(worker.INPUTS, expected)])
                self.assertEqual(len(data["forwards"][0]), 37)
                self.assertGreater(data["train_seconds"], 0)
                if backend == "math":
                    self.assertEqual(data["kernels"], {worker.MATH: 37})

    def test_ignored_switch_is_fatal(self):
        def ignores_switch(*args, **kwargs):
            sys.argv.remove("--sd3_reproducible")
            fixture()
        with self.assertRaisesRegex(RuntimeError, "Production sd3_reproducible"):
            self.invoke("math", ignores_switch)
        self.assertFalse(self.data["ok"])

    def test_unexpected_dispatch_is_fatal(self):
        event = SimpleNamespace(name="aten::_scaled_dot_product_efficient_attention")
        with patch.object(torch.profiler.profile, "events", return_value=[event]):
            with self.assertRaisesRegex(RuntimeError, "Requested math"):
                self.invoke("math", lambda *a, **kw: fixture(1))
        self.assertFalse(self.data["ok"])

    def test_incomplete_forward_is_fatal(self):
        with self.assertRaisesRegex(RuntimeError, "Expected 37"):
            self.invoke("default", lambda *a, **kw: fixture(1))
        self.assertFalse(self.data["ok"])

    def test_failed_training_preserves_exit(self):
        def fail(*args, **kwargs):
            raise SystemExit(9)

        with self.assertRaises(SystemExit) as error:
            self.invoke("math", fail)
        self.assertEqual(error.exception.code, 9)
        self.assertFalse(self.data["ok"])

    def test_digest_includes_dtype_and_shape(self):
        value = torch.ones(2, 2, dtype=torch.bfloat16)
        self.assertNotEqual(worker.digest(value), worker.digest(value.view(torch.int16)))
        self.assertNotEqual(worker.digest(value), worker.digest(value.flatten()))


if __name__ == "__main__":
    unittest.main()
