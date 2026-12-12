"""Read-only DiffSynth diagnostics. Heavy imports only run in the worker."""
from __future__ import annotations

from contextlib import redirect_stdout
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

from mikazuki.diffsynth_standard import TRAINER, worker_python

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "requirements-diffsynth.lock"
CUDA = ROOT / "requirements-diffsynth-cu128.lock"
DISPLAY = ("diffsynth", "torch", "torchvision", "transformers", "peft", "accelerate")
MESSAGES = {
    "missing": "未找到独立训练环境。仍可编辑、预览和导出配置。",
    "incompatible": "独立环境的依赖与当前版本不匹配，请检查下列项目。",
    "error": "无法完成环境检测，请在终端运行独立环境的依赖检查。",
    "no_cuda": "未检测到可用的 CUDA 设备，请检查驱动、GPU 可见性和 PyTorch 构建。",
    "no_bf16": "默认可见 GPU 不支持原生 BF16，请使用支持 BF16 的 CUDA GPU。",
    "ready": "独立环境和默认可见 GPU 通过检查。未验证模型文件或显存容量。",
}


def _result(status: str, **values) -> dict:
    return {"status": status, "message": MESSAGES[status], "versions": {}, "issues": [],
            "device": None, "cuda_version": None, "cuda_available": None, "bf16_supported": None,
            **values}


def _lock_issues(cpu_build: bool) -> list[str]:
    """Check both exact versions and the pinned archive, even for equal distribution versions."""
    from packaging.requirements import Requirement

    issues = []
    requirements = {}
    for path in ([COMMON] if cpu_build else [COMMON, CUDA]):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith(("#", "-r ")):
                continue
            req = Requirement(line)
            if not req.marker or req.marker.evaluate():
                requirements[req.name] = req
    for name, req in requirements.items():
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            issues.append(f"缺少 {name}{req.specifier}")
            continue
        if req.url:
            source = json.loads(dist.read_text("direct_url.json") or "{}")
            if source.get("url") != req.url:
                issues.append(f"{name} 的源码提交与锁文件不一致")
        elif not req.specifier.contains(dist.version):
            issues.append(f"{name} 需要 {req.specifier}，当前为 {dist.version}")
    return issues


def probe_worker() -> dict:
    """Run inside the isolated Python only. Never load weights, install or download packages."""
    versions = {"python": platform.python_version()}
    for name in DISPLAY:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    if sys.version_info[:2] != (3, 11) or sys.implementation.name != "cpython":
        return _result("incompatible", versions=versions, issues=["需要 CPython 3.11"])
    try:
        cpu = all(versions.get(name, "").endswith("+cpu") for name in ("torch", "torchvision"))
        issues = _lock_issues(cpu)
    except ImportError:
        issues = ["缺少依赖检查工具 packaging"]
    if issues:
        return _result("incompatible", versions=versions, issues=issues)
    # Check the actual pipeline imports and lazy text encoder classes as well as metadata.
    import torch
    import peft
    from transformers import Qwen3VLForConditionalGeneration, Qwen3_5TextModel
    from mikazuki.diffsynth_engine import train

    available = torch.cuda.is_available()
    info = dict(versions=versions, cuda_available=available, cuda_version=torch.version.cuda)
    if not available:
        return _result("no_cuda", **info)
    info["device"] = torch.cuda.get_device_name(0)
    info["bf16_supported"] = torch.cuda.is_bf16_supported(including_emulation=False)
    return _result("ready" if info["bf16_supported"] else "no_bf16", **info)


def check_worker(*, as_json: bool) -> int:
    # Some dependencies print warnings to stdout. Keep the machine interface single-document.
    with redirect_stdout(sys.stderr):
        try:
            result = probe_worker()
        except Exception:
            if not as_json:
                raise
            result = _result("error")
    if as_json:
        print(json.dumps(result, ensure_ascii=True))
    else:
        # Isolated Python ignores PYTHONUTF8. Windows pipes may default to
        # cp1252, which cannot encode the localized diagnostics.
        if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
            sys.stdout.reconfigure(encoding="utf-8")
        print(result["message"])
        for issue in result["issues"]:
            print(issue)
        print(" ".join(f"{k}={v}" for k, v in result["versions"].items()))
        print(f"CUDA={result['cuda_available']} BF16={result['bf16_supported']}")
    # CPU CI checks installation/imports. Its explicit no_cuda result is never training readiness.
    return int(result["status"] in {"error", "incompatible"})


def _inspect(python: Path) -> dict:
    try:
        if not python.is_file():
            if os.environ.get("DTS_DIFFSYNTH_PYTHON"):
                return _result("missing", issues=["请检查 WebUI 的 DTS_DIFFSYNTH_PYTHON 设置。"])
            return _result("missing")
        proc = subprocess.run(
            [str(python), "-I", "-B", "-X", "utf8", str(ROOT / TRAINER), "--check-json"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=90, check=False,
        )
        result = json.loads(proc.stdout)
        if not isinstance(result, dict):
            return _result("error")
        status = result.get("status")
        if (status not in MESSAGES or proc.returncode != int(status in {"error", "incompatible"})
                or not isinstance(result.get("versions"), dict)
                or not isinstance(result.get("issues"), list)):
            return _result("error")
        if status == "ready" and not (
            result.get("cuda_available") is True and result.get("bf16_supported") is True
        ):
            return _result("error")
        public = _result(status)
        for key in public.keys() - {"message", "status"}:
            if key in result:
                public[key] = result[key]
        return public
    except subprocess.TimeoutExpired:
        return _result("error", issues=["检测超过 90 秒，请稍后重试。"])
    except (OSError, ValueError, TypeError):
        pass
    # Never forward subprocess output, tracebacks or local interpreter paths to a browser.
    return _result("error")


# All four pages use the same operator-selected executable. Coalesce overlapping requests,
# including manual refreshes, so navigation cannot start multiple CUDA probes concurrently.
_lock = threading.Lock()
_cached: tuple[Path, float, dict] | None = None


def environment_status(*, refresh: bool = False) -> dict:
    global _cached
    python = worker_python()
    observed = _cached
    with _lock:
        if _cached and _cached[0] == python:
            _, completed, result = _cached
            if observed is not _cached or (not refresh and time.monotonic() - completed < 60):
                return result
        result = _inspect(python)
        _cached = (python, time.monotonic(), result)
        return result
