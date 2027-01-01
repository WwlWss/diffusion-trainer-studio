"""Exercise the common Anima pinned archive writer without any model weights."""
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from mikazuki import anima_runtime as rt


SOURCE = Path(__file__).resolve().parents[1] / "sd-scripts"


class Archive(unittest.TestCase):
    def test_exact_tar_with_and_without_config_filter(self):
        for feature in (rt._VARIABLE, rt.NATIVE, rt._FEATURE_VISIT):
            with self.subTest(feature=feature), tempfile.TemporaryDirectory() as folder:
                path = Path(folder).resolve(strict=True) / "runtime archive.tar"
                if os.name == "nt" and not str(path).startswith("\\\\"):
                    path = Path("\\\\?\\" + str(path))
                cmd = ["git", "-C", str(SOURCE), "archive", "--format=tar",
                       rt.qwen_patch.EXPECTED_SD_SCRIPTS_HEAD]
                if feature != rt._FEATURE_VISIT:
                    cmd += ["--", ".", ":(exclude)configs"]
                expected = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
                rt._write_pinned_archive(SOURCE, path, (feature,))
                self.assertGreater(len(expected), 0)
                self.assertEqual(path.stat().st_size, len(expected))
                self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), hashlib.sha256(expected).digest())
                with tarfile.open(path, "r") as tf:
                    self.assertEqual(any(n.startswith("configs/") for n in tf.getnames()),
                                     feature == rt._FEATURE_VISIT)

    def test_does_not_replace_an_existing_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "existing.tar"
            out.write_bytes(b"keep")
            with patch.object(rt.subprocess, "run") as run, self.assertRaises(FileExistsError):
                rt._write_pinned_archive(SOURCE, out, (rt._VARIABLE,))
            run.assert_not_called()
            self.assertEqual(out.read_bytes(), b"keep")

    def test_git_failure_discards_partial_tar_before_extraction(self):
        captured = []

        def fail(cmd, **kwargs):
            self.assertFalse(any(str(a).startswith("--output") for a in cmd))
            self.assertFalse(any(".pinned-source.tar" in str(a) for a in cmd))
            self.assertIs(kwargs["stderr"], subprocess.PIPE)
            captured.append(kwargs["stdout"])
            captured[-1].write(b"\x00\xffpartial")
            return subprocess.CompletedProcess(cmd, 128, None, b"archive failed\xff")

        with tempfile.TemporaryDirectory() as folder, patch.object(rt.subprocess, "run", fail), \
                patch.object(rt.tarfile, "open") as extract:
            with self.assertRaisesRegex(RuntimeError, "git exit 128.*archive failed"):
                rt._stage_tree(Path(folder) / "target", SOURCE, (rt._VARIABLE,))
            self.assertTrue(captured[0].closed)
            extract.assert_not_called()
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_invalid_tar_and_spawn_error_never_publish(self):
        for spawn in (False, True):
            def invalid(cmd, **kwargs):
                if spawn:
                    raise OSError("cannot launch git")
                kwargs["stdout"].write(b"not a tar")
                return subprocess.CompletedProcess(cmd, 0, None, b"")

            with self.subTest(spawn=spawn), tempfile.TemporaryDirectory() as folder, \
                    patch.object(rt.subprocess, "run", invalid):
                with self.assertRaises(OSError if spawn else tarfile.ReadError):
                    rt._stage_tree(Path(folder) / "target", SOURCE, (rt._VARIABLE,))
                self.assertEqual(list(Path(folder).iterdir()), [])
