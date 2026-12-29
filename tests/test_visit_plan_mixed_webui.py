"""WebUI import / reload / export and CLI consistency for mixed-source Visit Plans."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import toml

from mikazuki.app import training_api as api
from tests.test_visit_plan_gui_api import form_values, request

ROOT = Path(__file__).resolve().parents[1]


def write_mixed_plan(root):
    (root / "low").mkdir(parents=True, exist_ok=True)
    (root / "high").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (200, 30, 30)).save(root / "low" / "a.png")
    Image.new("RGB", (96, 64), (30, 30, 200)).save(root / "high" / "a.png")
    rows = [
        dict(cycle=1, pos=0, root="low", image="a.png", caption="score 7, sky, @_@"),
        dict(cycle=1, pos=1, root="high", image="a.png", caption="best quality, cloud, @demo"),
        dict(cycle=2, pos=0, root="low", image="a.png", caption="low two, cloud"),
        dict(cycle=2, pos=1, root="high", image="a.png", caption="high two, score 8"),
    ]
    data = b"".join((json.dumps(r) + "\n").encode() for r in rows)
    (root / "visits.jsonl").write_bytes(data)
    manifest = dict(format="dts.visit_plan", version=2, source_variant="mixed",
                    roots={"low": "./low", "high": "./high"},
                    root_variants={"low": "1024", "high": "1536"},
                    cycle_counts=[2, 2], visits="visits.jsonl", visits_sha256=sha256(data).hexdigest())
    path = root / "plan.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path.as_posix()


MIXED_BUCKET = {"resolution": "1536", "enable_bucket": True, "bucket_no_upscale": True,
                "min_bucket_reso": 256, "max_bucket_reso": 1536, "bucket_reso_steps": 32}


class MixedWebUI(unittest.TestCase):
    def success(self, handler, page, raw):
        result = request(handler, page, raw)
        self.assertEqual(result.status, "success", result.message)
        return result.data

    def test_import_reload_export_and_cli_consistency(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            plan = write_mixed_plan(root / "混合 计划")
            cache = root / "公用 缓存"
            output = root / "输出"
            raw = form_values("anima-finetune", visit_plan_config=plan, output_dir=str(output),
                              max_train_steps=1, anima_latent_cache_mode="disk",
                              visit_latent_cache_dir=str(cache), **MIXED_BUCKET)
            with patch.object(api, "materialize_sidecars"):
                preflight = self.success(api.preflight_visit_plan, "anima-finetune", raw)
                preview = self.success(api.preview_training_config, "anima-finetune", raw)
                exported = self.success(api.export_training_config, "anima-finetune", raw)
            self.assertFalse(cache.exists(), "preflight/export must not create the cache directory")
            self.assertFalse(output.exists(), "preflight/export must not create the output directory")
            report = preflight["visit_plan"]
            expected = preview["visit_plan"]
            self.assertTrue(report["checked"])
            self.assertEqual(report["source_variant"], "mixed")
            self.assertEqual(report["root_variants"], {"high": "1536", "low": "1024"})
            self.assertFalse(expected["checked"])
            self.assertIsNone(expected["root_variants"])
            self.assertIsNone(expected["mixed"])
            self.assertIn("未检查", expected["summary"])
            self.assertTrue(report["mixed"]["checked"])
            self.assertEqual(report["mixed"]["variants"]["1024"]["visits"], 2)
            self.assertEqual(report["mixed"]["variants"]["1536"]["visits"], 2)
            self.assertEqual(report["mixed"]["variants"]["1024"]["cycle_visits"], [1, 1])
            self.assertEqual(report["mixed"]["variants"]["1536"]["cycle_visits"], [1, 1])
            self.assertIn("根版本", report["summary"])
            self.assertIn("1024 档", report["summary"])
            self.assertIn("1536 档", report["summary"])
            self.assertNotIn("低档二次放大类", report["summary"])
            self.assertEqual(report["summary"].count("桶面积/文件面积"), 2)
            # Export toml is the same config used by preview and preflight.
            self.assertEqual(exported["toml"], preview["toml"])
            self.assertIn("visit_plan_config", exported["toml"])
            toml_path = root / "exported.toml"
            toml_path.write_text(exported["toml"], encoding="utf-8")
            # CLI check with the exported toml equals the WebUI preflight result.
            env = dict(__import__("os").environ, PYTHONPATH=str(ROOT), PYTHONUTF8="1",
                       CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            proc = subprocess.run(
                [sys.executable, "-m", "tools.visit_plan", "check", plan, "--config", str(toml_path),
                 "--backend", "anima-finetune"], cwd=str(ROOT), env=env, text=True, capture_output=True,
                encoding="utf-8", timeout=180)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            cli = json.loads(proc.stdout)
            for key in ("fingerprint", "cycle_counts", "total_visits", "source_variant", "backend",
                        "images_checked", "text_cache", "root_variants", "mixed", "budget"):
                self.assertEqual(cli[key], report[key], key)
            # Import the portable bundle, reload the page, and re-run preflight.
            with patch.object(api, "materialize_sidecars"):
                gui = self.success(api.rehydrate_training_config, "anima-finetune",
                                   json.loads(preview["bundle"]))["gui_state"]
                reloaded = self.success(api.preview_training_config, "anima-finetune", gui)
                again = self.success(api.preflight_visit_plan, "anima-finetune", gui)
            self.assertEqual(toml.loads(reloaded["toml"]), toml.loads(preview["toml"]))
            self.assertEqual(reloaded["effective_config"], preview["effective_config"])
            self.assertEqual(reloaded["visit_plan"], preview["visit_plan"])
            for key in ("fingerprint", "cycle_counts", "total_visits", "source_variant", "root_variants",
                        "mixed", "budget", "summary"):
                self.assertEqual(again["visit_plan"][key], report[key], key)
            self.assertFalse(cache.exists())


if __name__ == "__main__":
    unittest.main()
