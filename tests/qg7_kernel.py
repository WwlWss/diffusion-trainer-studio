"""CPU checks for the SD3 trainer parser, model wiring and real PyTorch SDPA dispatch."""
import argparse
import ast
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, mock_open, patch

import torch
from torch.nn import attention, functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from tests.qg2mr_sr1_contract import _parser, _reader
from tests.test_sd3_attention_math import _production_classes


DEV = Path(__file__).resolve().parents[1] / "scripts" / "dev"
SCRIPT = DEV / "sd3_train_network.py"


def trainer_code(*names):
    """Execute actual trainer functions without importing model-loading dependencies."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    if "__main__" in names:
        nodes.extend(node for node in tree.body if isinstance(node, ast.If))
    return compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec")


def backend_flags():
    cuda = torch.backends.cuda
    return (cuda.math_sdp_enabled(), cuda.flash_sdp_enabled(),
            cuda.mem_efficient_sdp_enabled(), cuda.cudnn_sdp_enabled())


class ReproducibleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.object(sys, "path", [str(DEV), *sys.path]))
        cls.production = _production_classes()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.q = torch.ones(1, 2, 8, requires_grad=True)
        self.before = backend_flags()

    def tearDown(self):
        self.assertEqual(backend_flags(), self.before)

    def call(self, **kwargs):
        return self.production["attention"](self.q, self.q, self.q, head_dim=8, **kwargs)

    def test_final_cli_and_toml_boolean(self):
        code = trainer_code("setup_parser", "__main__")
        read_config = _reader("scripts/dev/library/train_util.py")
        util = Mock(read_config_from_file=read_config)
        path = SimpleNamespace(exists=lambda _: True, splitext=os.path.splitext)
        base = Mock(setup_parser=_parser)
        flag = ["--sd3_reproducible"]
        for config, flags, expected in (
            ("", [], False), ("", flag, True),
            ("sd3_reproducible = true", [], True), ("sd3_reproducible = false", [], False),
            ("sd3_reproducible = false", flag, True),
            ('sd3_reproducible = "false"', [], None), ('sd3_reproducible = "true"', [], None),
            ("sd3_reproducible = 0", [], None), ("sd3_reproducible = 1", [], None),
            ('sd3_reproducible = "false"', flag, None),
            ("[training]\nsd3_reproducible = true", [], None),
            ("sd3_reproducible = true\n[training]\nsd3_reproducible = false", flag, None),
        ):
            args = ["sd3_train_network.py", *flags]
            if config:
                args.extend(["--config_file", "test.toml"])
            env = dict(__name__="__main__", argparse=argparse, train_network=base, train_util=util,
                       sd3_train_utils=Mock(), Sd3NetworkTrainer=Mock())
            toml = mock_open(read_data=config)
            with (self.subTest(config=config, cli=flags), patch.object(sys, "argv", args),
                  patch.dict(read_config.__globals__, os=SimpleNamespace(path=path), open=toml)):
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "sd3_reproducible"):
                        exec(code, env)
                    env["Sd3NetworkTrainer"].assert_not_called()
                else:
                    exec(code, env)
                    self.assertIs(env["args"].sd3_reproducible, expected)

    def model(self):
        block = self.production["MMDiTBlock"]
        blocks = [block(8, 1, attn_mode="torch", pre_only=i == 23, x_block_self_attn=i < 13)
                  for i in range(24)]
        return SimpleNamespace(model_type="5-medium", joint_blocks=blocks, set_pos_emb_random_crop_rate=Mock())

    def load(self, model, enabled):
        assets = Mock(load_mmdit=Mock(return_value=model))
        env = dict(sd3_utils=assets, utils=Mock(), logger=Mock())
        exec(trainer_code("load_target_model"), env)
        args = SimpleNamespace(sd3_reproducible=enabled, fp8_base=False, pretrained_model_name_or_path="model",
                               disable_mmap_load_safetensors=False, pos_emb_random_crop_rate=0,
                               enable_scaled_pos_embed=False, blocks_to_swap=0, clip_l=None,
                               clip_g=None, t5xxl=None, vae=None)
        return env["load_target_model"](SimpleNamespace(), args, torch.bfloat16, None)

    def test_actual_model_uses_37_math_calls_and_leaves_other_models_alone(self):
        _, encoders, vae, model = self.load(self.model(), True)
        other = self.load(self.model(), False)[-1]
        for obj in [*encoders, vae, *other.joint_blocks]:
            self.assertFalse(vars(obj).get("sd3_reproducible", False))
        x, ctx, c = self.q, self.q[:, :1], self.q[:, 0]
        flags = []
        sdpa = F.scaled_dot_product_attention

        def record(*args):
            flags.append(backend_flags())
            return sdpa(*args)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            prior = backend_flags()
            with (patch.object(F, "scaled_dot_product_attention", record),
                  torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile):
                for block in model.joint_blocks:
                    ctx, x = block(ctx, x, c)
                    self.assertEqual(backend_flags(), prior)
            x.sum().backward()
            self.assertTrue(self.q.grad.isfinite().all())
            self.assertEqual(backend_flags(), prior)
        kernels = [e.name for e in profile.events() if e.name.startswith("aten::_scaled_dot_product_")]
        self.assertEqual(kernels, ["aten::_scaled_dot_product_attention_math"] * 37)
        self.assertEqual(flags, [(True, False, False, False)] * 37)

    def test_default_dispatch_does_not_select_a_backend(self):
        with patch.object(attention, "sdpa_kernel", side_effect=AssertionError("backend changed")):
            expected = F.scaled_dot_product_attention(self.q, self.q, self.q)
            self.assertTrue(torch.equal(self.call(mode="torch"), expected))
            self.assertTrue(torch.equal(self.call(mode="torch", sd3_reproducible=False), expected))

    def test_wrong_model_or_attention_fails_before_any_block_changes(self):
        model = self.model()
        model.model_type = "5-large"
        with self.assertRaisesRegex(ValueError, "SD3.5 Medium"):
            self.load(model, True)
        model.model_type = "5-medium"
        model.joint_blocks[-1].mode = "xformers"
        with self.assertRaisesRegex(ValueError, "torch SDPA"):
            self.load(model, True)
        self.assertFalse(any(block.sd3_reproducible for block in model.joint_blocks))
        for mode in ("math", "xformers", "unknown"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "torch SDPA"):
                self.call(mode=mode, sd3_reproducible=True)

    def test_missing_backend_api_never_dispatches(self):
        for key, value in (("SDPBackend", SimpleNamespace()), ("sdpa_kernel", None)):
            with (self.subTest(key=key), patch.object(attention, key, value),
                  patch.object(F, "scaled_dot_product_attention") as sdpa):
                with self.assertRaisesRegex(RuntimeError, "sd3_reproducible"):
                    self.call(mode="torch", sd3_reproducible=True)
                sdpa.assert_not_called()

    def test_rejects_missing_math_and_each_competing_backend(self):
        for backend in (None, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION):
            active = [] if backend is None else [SDPBackend.MATH, backend]
            with (self.subTest(backend=backend), sdpa_kernel(active),
                  patch.object(attention, "sdpa_kernel", return_value=nullcontext()),
                  patch.object(F, "scaled_dot_product_attention") as sdpa):
                with self.assertRaisesRegex(RuntimeError, "isolate"):
                    self.call(mode="torch", sd3_reproducible=True)
                sdpa.assert_not_called()

    def test_kernel_failure_and_oom_restore_and_never_retry(self):
        for failure, text in ((RuntimeError("unavailable"), "No fallback"),
                              (torch.OutOfMemoryError("oom"), "Free GPU memory")):
            with (self.subTest(failure=failure), sdpa_kernel(SDPBackend.FLASH_ATTENTION),
                  patch.object(F, "scaled_dot_product_attention", side_effect=failure) as sdpa):
                prior = backend_flags()
                with self.assertRaisesRegex(type(failure), text) as error:
                    self.call(mode="torch", sd3_reproducible=True)
                self.assertIs(error.exception.__cause__, failure)
                sdpa.assert_called_once()
                self.assertEqual(backend_flags(), prior)


if __name__ == "__main__":
    unittest.main()
