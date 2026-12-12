"""Run the installer entry points with mock Python/uv, without network or pip."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")
if os.name == "nt" and shutil.which("git"):
    git_bash = Path(shutil.which("git")).parent.parent / "bin/bash.exe"
    BASH = str(git_bash) if git_bash.exists() else None
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


# Restrict executable lookup to the fixture. The mock logs argument boundaries
# to catch unquoted paths and use of the caller's directory instead of the repo.
PS_HARNESS = r"""
$ErrorActionPreference = "Stop"
$env:PATH = $PSScriptRoot
$repo = Join-Path $PSScriptRoot "test repo"
$venv = Join-Path $repo "venv"
function Invoke-InstallerTestPython {
    $global:LASTEXITCODE = 0
    if ($args[0] -eq "-c") { return "3.11" }
    Write-Output "CALL $($args -join '|')"
    if ($args[1] -eq "venv") {
        $scripts = Join-Path $args[2] "Scripts"
        New-Item -ItemType Directory -Path $scripts -Force | Out-Null
        New-Item -ItemType File -Path (Join-Path $scripts "Activate.ps1") | Out-Null
    }
    if ($args[0] -like "*install_diffsynth.py") { $global:LASTEXITCODE = [int]$env:TEST_RC }
}
Set-Alias python Invoke-InstallerTestPython
Set-Alias "$venv\Scripts\python.exe" Invoke-InstallerTestPython
& (Join-Path $repo $env:TEST_SCRIPT) -WithDiffSynth:($env:TEST_OPT_IN -eq "1")
exit $LASTEXITCODE
"""

BASH_HARNESS = r"""
set -e
dircmd=$(command -v dirname)
grepcmd=$(command -v grep)
awkcmd=$(command -v awk)
dirname() { "$dircmd" "$@"; }
grep() { "$grepcmd" "$@"; }
awk() { "$awkcmd" "$@"; }
nvidia-smi() { echo 'CUDA Version: 12.8'; }
python() {
    if [[ $1 == -c ]]; then echo 3.11; return; fi
    local IFS='|'
    echo "CALL $*"
    if [[ $1 == *install_diffsynth.py ]]; then return "$TEST_RC"; fi
}
python3() { python "$@"; }
PATH="$PWD"
source "test repo/install.bash" "$@"
"""


class DiffSynthInstallEntrypoints(unittest.TestCase):
    def exercise(self, script, shell_cmd, flag):
        for opt_in, has_uv, worker_rc in [(False, False, 0), (True, True, 0),
                                         (True, False, 0), (True, True, 2)]:
            with self.subTest(script=script, opt_in=opt_in, uv=has_uv, worker_rc=worker_rc):
                with tempfile.TemporaryDirectory() as temp:
                    work = Path(temp)
                    repo = work / "test repo"
                    fresh = opt_in and has_uv and worker_rc == 0
                    repo.mkdir()
                    if script.endswith(".bash"):
                        (repo / "venv/bin").mkdir(parents=True)
                        (repo / "venv/bin/activate").touch()
                    elif not fresh:
                        (repo / "venv/Scripts").mkdir(parents=True)
                        (repo / "venv/Scripts/Activate.ps1").touch()
                    # A Windows checkout can have core.autocrlf enabled.
                    source = (ROOT / script).read_text(encoding="utf8")
                    (repo / script).write_text(source, encoding="utf8", newline="\n")
                    (work / "invoke.ps1").write_text(PS_HARNESS, encoding="ascii")
                    if has_uv:
                        stub = work / ("uv.exe" if os.name == "nt" and script.endswith(".ps1") else "uv")
                        stub.touch(mode=0o755)
                    cmd = list(shell_cmd)
                    if script.endswith(".bash"):
                        if not fresh:
                            cmd.append("--disable-venv")
                        if opt_in:
                            cmd.append(flag)
                    result = subprocess.run(
                        cmd, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, timeout=45, text=True, errors="replace",
                        env=dict(os.environ, TEST_SCRIPT=script, TEST_OPT_IN=str(int(opt_in)),
                                 TEST_RC=str(worker_rc), PIP_NO_INDEX="1"),
                    )
                    output = result.stdout.replace("\\", "/")
                    calls = [line for line in output.splitlines() if line.startswith("CALL ")]
                    self.assertEqual(result.returncode == 0, not opt_in or (has_uv and worker_rc == 0), output)
                    self.assertNotIn("requirements-diffsynth", "".join(calls))
                    if opt_in and not has_uv:
                        self.assertIn("uv", output)
                        self.assertEqual(calls, [], output)
                        continue
                    self.assertEqual(any("-m|venv|" in c for c in calls), fresh, output)
                    self.assertIn("CALL -m|pip|check", calls, output)
                    worker = [line for line in calls if "install_diffsynth.py" in line]
                    if not opt_in:
                        self.assertIn(flag, output)
                        self.assertIn("python tools/install_diffsynth.py", output)
                        self.assertEqual(worker, [])
                    else:
                        self.assertEqual(len(worker), 1, output)
                        self.assertTrue(worker[0].endswith("/test repo/tools/install_diffsynth.py"), output)
                        self.assertEqual(calls[-1], worker[0])

    @unittest.skipUnless(POWERSHELL, "PowerShell required")
    def test_windows_entrypoints(self):
        for script in ("install.ps1", "install-cn.ps1"):
            cmd = [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", "invoke.ps1"]
            self.exercise(script, cmd, "-WithDiffSynth")

    @unittest.skipUnless(BASH, "Bash required")
    def test_linux_entrypoint(self):
        self.exercise("install.bash", [BASH, "--noprofile", "--norc", "-c", BASH_HARNESS, "test"], "--with-diffsynth")


if __name__ == "__main__":
    unittest.main()
