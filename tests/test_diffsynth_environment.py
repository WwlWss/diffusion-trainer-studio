"""Host diagnostics, installer isolation and compatibility of the production locks."""
from __future__ import annotations

from importlib import metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from packaging.requirements import Requirement

from mikazuki import diffsynth_environment as env
from tools import install_diffsynth as installer


def requirements(path, target):
    items = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line or line.startswith(("#", "-r ")):
            continue
        req = Requirement(line)
        if req.marker and not req.marker.evaluate({"sys_platform": target}):
            continue
        if req.name in items:
            raise AssertionError(f"Repeated lock entry for {req.name}")
        items[req.name] = req
    return items


class WorkerInstallTests(unittest.TestCase):
    def test_locks_cover_direct_dependencies_and_both_platforms(self):
        self.assertIn("-r requirements-diffsynth.lock", env.CUDA.read_text().splitlines())
        for target in ("win32", "linux"):
            base = requirements(env.COMMON, target)
            gpu = requirements(env.CUDA, target)
            direct = requirements(env.ROOT / "requirements-diffsynth.txt", target)
            self.assertEqual(set(base) & set(gpu), {"torch", "torchvision"})
            self.assertEqual("colorama" in base, target == "win32")
            self.assertEqual("triton" in gpu, target == "linux")
            self.assertEqual(len(base | gpu), 59 if target == "win32" else 76)
            for name, req in (base | gpu).items():
                if name == "diffsynth":
                    self.assertEqual(req.url, direct[name].url)
                    self.assertRegex(req.url, r"/[0-9a-f]{40}\.zip$")
                    continue
                self.assertRegex(str(req.specifier), r"^==[0-9][a-z0-9.+]*$")
                if name in direct:
                    self.assertTrue(direct[name].specifier.contains(str(req.specifier)[2:]))
            for name, req in direct.items():
                self.assertEqual(req.specifier, base[name].specifier)
            for name in ("torch", "torchvision"):
                self.assertEqual(str(gpu[name].specifier), str(base[name].specifier) + "+cu128")

    def test_installer_checks_venv_before_writing_and_uses_locked_packages(self):
        with tempfile.TemporaryDirectory() as d, patch.object(installer.shutil, "which", return_value="uv"), \
                patch.object(installer.subprocess, "run") as run:
            root = Path(d).resolve()
            folder = root / ".venv-diffsynth"
            python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            folder.mkdir()
            with self.assertRaises(SystemExit):
                installer.install(root)
            run.assert_not_called()
            (folder / "pyvenv.cfg").touch()
            python.parent.mkdir()
            python.touch()
            run.return_value.returncode = 1
            with self.assertRaises(SystemExit):
                installer.install(root)
            self.assertEqual(run.call_count, 1)
            run.reset_mock()
            run.return_value.returncode = 0
            with io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as output, \
                    patch.object(sys, "stdout", output), \
                    patch.dict(os.environ, DTS_DIFFSYNTH_PYTHON="external-python"):
                installer.install(root)
                output.flush()
                self.assertIn("DTS_DIFFSYNTH_PYTHON", output.buffer.getvalue().decode("utf-8"))
            verify, install, check, smoke = [c.args[0] for c in run.call_args_list]
            self.assertEqual(verify[0], python)
            self.assertEqual(install[:5], ["uv", "pip", "install", "--python", python])
            self.assertIn("--no-deps", install)
            self.assertIn("cu128", install)
            self.assertEqual(install[-1], env.CUDA)
            self.assertEqual(check, ["uv", "pip", "check", "--python", python])
            self.assertEqual(smoke[0], python)
            self.assertEqual(smoke[-1], "--check")

    def test_docs_show_both_install_paths(self):
        for file in ("README.md", "README-zh.md"):
            text = (env.ROOT / file).read_text(encoding="utf-8")
            for item in ("requirements.txt", "install.ps1 -WithDiffSynth",
                         "install-cn.ps1 -WithDiffSynth", "install.bash --with-diffsynth",
                         "python tools/install_diffsynth.py", ".venv-diffsynth"):
                self.assertIn(item, text)


class WorkerDiagnosticsTests(unittest.TestCase):
    def test_package_versions_transitive_dependencies_and_source_are_checked(self):
        def dist(name):
            if name == "jinja2":
                raise metadata.PackageNotFoundError(name)
            if name == "diffsynth":
                return SimpleNamespace(read_text=lambda _: '{"url":"wrong"}')
            return SimpleNamespace(version="0.0.1")
        with patch.object(env.metadata, "distribution", side_effect=dist):
            issues = env._lock_issues(cpu_build=False)
        self.assertTrue(any("jinja2" in line for line in issues))
        self.assertTrue(any("diffsynth" in line and "源码" in line for line in issues))
        self.assertTrue(any("torch " in line and "+cu128" in line for line in issues))

    def test_device_and_native_bf16_required_after_imports(self):
        cuda = Mock()
        cuda.get_device_name.return_value = "Example GPU"
        torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12.8"))
        models = SimpleNamespace(Qwen3VLForConditionalGeneration=object, Qwen3_5TextModel=object)
        with patch.dict(sys.modules, {"torch": torch, "peft": Mock(), "transformers": models,
                                      "mikazuki.diffsynth_engine": SimpleNamespace(train=object)}), \
                patch.object(env, "_lock_issues", return_value=[]), \
                patch.object(env.sys, "version_info", (3, 11, 9)):
            for available, native, status in (
                (False, False, "no_cuda"), (True, False, "no_bf16"), (True, True, "ready")
            ):
                cuda.is_available.return_value = available
                cuda.is_bf16_supported.return_value = native
                self.assertEqual(env.probe_worker()["status"], status)
            cuda.is_bf16_supported.assert_called_with(including_emulation=False)
        with patch.object(env.sys, "version_info", (3, 10, 13)):
            self.assertEqual(env.probe_worker()["status"], "incompatible")

    def test_redirected_check_works_with_windows_legacy_encoding(self):
        for status, code in (("no_cuda", 0), ("incompatible", 1)):
            with io.TextIOWrapper(io.BytesIO(), encoding="cp1252") as output, \
                    patch.object(env.sys, "stdout", output), \
                    patch.object(env, "probe_worker", return_value=env._result(status)):
                self.assertEqual(env.check_worker(as_json=False), code)
                output.flush()
                self.assertIn(env.MESSAGES[status], output.buffer.getvalue().decode("utf-8"))

    def test_refresh_cache_and_worker_change(self):
        with patch.object(env, "_cached", None), patch.object(env, "_inspect") as inspect, \
                patch.object(env, "worker_python", return_value=Path("first")) as worker:
            inspect.side_effect = [env._result(s) for s in ("missing", "no_cuda", "error", "no_bf16")]
            self.assertEqual(env.environment_status()["status"], "missing")
            self.assertEqual(env.environment_status()["status"], "missing")
            self.assertEqual(env.environment_status(refresh=True)["status"], "no_cuda")
            worker.return_value = Path("second")
            self.assertEqual(env.environment_status()["status"], "error")
            with patch.object(env.time, "monotonic", return_value=env._cached[1] + 61):
                self.assertEqual(env.environment_status()["status"], "no_bf16")
            self.assertEqual(inspect.call_count, 4)

    def test_missing_invalid_timed_out_or_false_positive_worker(self):
        with patch.object(env.subprocess, "run") as run:
            with tempfile.TemporaryDirectory() as d:
                self.assertEqual(env._inspect(Path(d) / "absent")["status"], "missing")
            run.assert_not_called()
            for output in (b"secret-path", b"[]", b'{"status":"ready","versions":{},"issues":[]}'):
                run.return_value = SimpleNamespace(stdout=output, returncode=0)
                result = env._inspect(Path(sys.executable))
                self.assertEqual(result["status"], "error")
                self.assertNotIn("secret-path", str(result))
            run.side_effect = subprocess.TimeoutExpired("private path", 90)
            result = env._inspect(Path(sys.executable))
            self.assertEqual(result["status"], "error")
            self.assertNotIn("private path", str(result))
            self.assertIn("-I", run.call_args.args[0])
            self.assertIn("--check-json", run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["timeout"], 90)

    def test_unreadable_worker_reports_a_safe_error(self):
        from fastapi.testclient import TestClient
        from mikazuki.app.application import app
        python = Mock(spec=Path)
        python.is_file.side_effect = PermissionError("private-directory")
        with patch.object(env, "worker_python", return_value=python), \
                patch.object(env, "_cached", None), patch.object(env.subprocess, "run") as run:
            response = TestClient(app).get("/api/diffsynth/status?refresh=true")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["data"]["status"], "error")
            self.assertNotIn("private-directory", response.text)
            run.assert_not_called()

    def test_status_endpoint_is_read_only_and_cannot_set_interpreter(self):
        from fastapi.testclient import TestClient
        from mikazuki.app.application import app
        with patch.dict(os.environ, DTS_DIFFSYNTH_PYTHON=sys.executable), \
                patch.object(env, "_cached", None), patch.object(env.subprocess, "run") as run:
            result = env._result("ready", versions={"python": "3.11"}, cuda_available=True, bf16_supported=True)
            run.return_value = SimpleNamespace(stdout=json.dumps(result).encode(), returncode=0)
            client = TestClient(app)
            response = client.get("/api/diffsynth/status?python=untrusted&refresh=true")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["data"], result)
            self.assertEqual(run.call_args.args[0][0], str(Path(sys.executable).absolute()))
            self.assertNotIn("untrusted", str(run.call_args))
            routes = [r for r in app.routes if r.path == "/api/diffsynth/status"]
            self.assertEqual([r.methods for r in routes], [{"GET"}])
            run.assert_called_once()
