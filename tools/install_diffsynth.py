"""Install the optional single-GPU trainer without changing the WebUI environment."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("请先安装 uv，再运行此脚本。")
    env = ROOT / ".venv-diffsynth"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        if env.exists():
            raise SystemExit(f"缺少 Python 解释器，请先检查已有目录 {env}")
        subprocess.run([uv, "venv", "--python", "3.11", env], check=True)
    install = [uv, "pip", "install", "--python", python]
    subprocess.run(install + [
        "--index-url", "https://download.pytorch.org/whl/cu128",
        "torch==2.10.0+cu128", "torchvision==0.25.0+cu128",
    ], check=True)
    subprocess.run(install + ["-r", ROOT / "requirements-diffsynth.txt"], check=True)
    subprocess.run([uv, "pip", "check", "--python", python], check=True)
    subprocess.run([python, "-I", "-X", "utf8", ROOT / "scripts/diffsynth_train.py", "--check"], check=True)


if __name__ == "__main__":
    main()
