"""Install the locked single-GPU worker without modifying the WebUI environment."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def install(project: Path = ROOT) -> None:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("请先安装 uv，再运行此脚本。")
    env = project.resolve() / ".venv-diffsynth"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if env.resolve() != env:
        raise SystemExit("请勿将 .venv-diffsynth 链接到其他环境。")
    if not env.exists():
        subprocess.run([uv, "venv", "--python", "3.11", env], check=True)
    if not python.is_file() or not (env / "pyvenv.cfg").is_file():
        raise SystemExit(f"独立环境不完整，请检查 {env}。")
    # Refuse an existing interpreter that resolves to the main environment or
    # a different Python version before asking uv to change any packages.
    verify = (
        "import os,sys; sys.exit(0 if sys.implementation.name == 'cpython' "
        "and sys.version_info[:2] == (3,11) and sys.prefix != sys.base_prefix "
        "and os.path.samefile(sys.prefix,sys.argv[1]) else 1)"
    )
    if subprocess.run([python, "-I", "-c", verify, env]).returncode:
        raise SystemExit("独立环境必须使用 CPython 3.11，请检查 .venv-diffsynth。")
    # Resolve no extra runtime packages beyond the two lock files. pip check
    # catches any missing transitive requirements or incompatible upgrades.
    subprocess.run([
        uv, "pip", "install", "--python", python, "--torch-backend", "cu128",
        "--no-deps", "-r", ROOT / "requirements-diffsynth-cu128.lock",
    ], check=True)
    subprocess.run([uv, "pip", "check", "--python", python], check=True)
    subprocess.run([python, "-I", "-X", "utf8", ROOT / "scripts/diffsynth_train.py", "--check"], check=True)
    if os.environ.get("DTS_DIFFSYNTH_PYTHON"):
        # Match the worker's UTF-8 diagnostics when Windows redirects the installer log.
        if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
            sys.stdout.reconfigure(encoding="utf-8")
        print("注意：WebUI 设置了 DTS_DIFFSYNTH_PYTHON，将优先使用指定的 Python。")


if __name__ == "__main__":
    try:
        install()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"独立环境安装或校验失败（退出码 {exc.returncode}）。请检查上方输出和 uv 版本。")
