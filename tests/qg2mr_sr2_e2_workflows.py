"""Structural checks for the QG-2 workflows. Only CI contract jobs need PyYAML."""
from __future__ import annotations

import ast
import shlex

import yaml

from tests.qg2mr_sr2_e2_deferred import ANIMA_MODULES, LATE_MODULE


class WorkflowLoader(yaml.BaseLoader):
    """Keep Actions keys such as 'on' literal and reject ambiguous mappings."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value) or "<<" in result:
            raise AssertionError("Duplicate key or YAML merge in workflow")
        return result


def workflow(text):
    try:
        data = yaml.load(text, Loader=WorkflowLoader)
    except (yaml.YAMLError, TypeError) as exc:
        raise AssertionError("Invalid workflow YAML") from exc
    if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
        raise AssertionError("Missing workflow jobs")
    return data


def active_job(data, name):
    job = data["jobs"].get(name)
    if not isinstance(job, dict) or not isinstance(job.get("steps"), list) or not job["steps"]:
        raise AssertionError(f"Missing executable job: {name}")
    for entry in [job, *job["steps"]]:
        if not isinstance(entry, dict) or {"if", "continue-on-error"} & entry.keys():
            raise AssertionError(f"Conditional or tolerated execution in {name}")
    for entry in (data, job):
        if "defaults" in entry:
            raise AssertionError(f"Unreviewed execution defaults in {name}")
    if any("working-directory" in step for step in job["steps"]):
        raise AssertionError(f"Unexpected working directory in {name}")
    return job


def named_step(job, name):
    steps = [step for step in job["steps"] if step.get("name") == name]
    if len(steps) != 1 or not isinstance(steps[0].get("run"), str):
        raise AssertionError(f"Expected a unique run step: {name}")
    return steps[0]


def require_runtime_owners(anima_text, late_text):
    anima = active_job(workflow(anima_text), "parameter-policy-runtime-smoke")
    step = named_step(anima, "Run Parameter Policy real runtime smoke")
    if (anima.get("needs") != "validate" or step.get("env", {}).get("CUDA_VISIBLE_DEVICES") != ""
            or step.get("shell", "bash") != "bash"):
        raise AssertionError("Inactive Anima CPU runtime")
    command = step["run"].replace("\\\n", " ").strip()
    tokens = shlex.split(command)
    if ("\n" in command or tokens[:3] != ["python", "-m", "unittest"]
            or tokens[-1:] != ["-v"] or any(not t.startswith("tests.") for t in tokens[3:-1])
            or any(tokens.count("tests." + module) != 1 for module in ANIMA_MODULES)):
        raise AssertionError("Anima CPU command lost an inherited runtime module")

    late = active_job(workflow(late_text), "real-cpu-torch-red")
    step = named_step(late, "Six genuine imported Late Session pre-scan CPU safety checks")
    lines = step["run"].strip().splitlines()
    if step.get("shell") != "bash" or lines[:1] != ["python - <<'PY'"] or lines[-1:] != ["PY"]:
        raise AssertionError("Late Session CPU invocation changed")
    statements = ast.parse("\n".join(lines[1:-1])).body
    required = [
        "import unittest",
        f"name = 'tests.{LATE_MODULE}'",
        "suite = unittest.defaultTestLoader.loadTestsFromName(name)",
        "result = unittest.TextTestRunner(verbosity=2).run(suite)",
    ]
    calls = [ast.unparse(node) for node in statements if isinstance(node, (ast.Import, ast.Assign))]
    if (calls != [ast.unparse(ast.parse(item)) for item in required]
            or [type(s) for s in statements] != [
                ast.Import, ast.Assign, ast.Assign, ast.If, ast.Assign, ast.If, ast.Expr
            ]
            or any(not any(isinstance(child, ast.Raise) for child in s.body)
                   for s in statements if isinstance(s, ast.If))):
        raise AssertionError("Late Session CPU suite is not loaded and executed directly")


def require_execution(data, name, *, dual_os=True, submodules="false"):
    job = active_job(data, name)
    if dual_os:
        matrix = job.get("strategy", {}).get("matrix")
        if (job.get("runs-on") != "${{ matrix.os }}"
                or matrix != {"os": ["ubuntu-latest", "windows-latest"]}):
            raise AssertionError(f"Expected both unmodified OS lanes: {name}")
    elif job.get("runs-on") != "ubuntu-latest":
        raise AssertionError(f"Unexpected runtime platform: {name}")
    steps = job["steps"]
    checkouts = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
    if len(checkouts) != 1 or checkouts[0] is not steps[0]:
        raise AssertionError(f"Expected a single initial checkout: {name}")
    inputs = checkouts[0].get("with", {})
    if set(inputs) - {"submodules", "fetch-depth"} or inputs.get("submodules", "false") != submodules:
        raise AssertionError(f"Expected the event commit, root and reviewed submodules: {name}")
    versions = [s.get("with", {}).get("python-version") for s in steps
                if s.get("uses", "").startswith("actions/setup-python@")]
    if versions != ["3.11"]:
        raise AssertionError(f"Missing pinned Python: {name}")
    return job


def require_commands(job, commands):
    for command in commands:
        matches = [s for s in job["steps"] if s.get("run") == command]
        if len(matches) != 1 or set(matches[0]) - {"name", "run", "timeout-minutes"}:
            raise AssertionError(f"Missing or overridden direct execution: {command}")
