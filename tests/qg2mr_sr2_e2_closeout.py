"""Final SR1 regression checks for Host deferrals and live Actions workflows."""
from __future__ import annotations

import fnmatch
import io
import json
import unittest

from tests import qg2mr_sr2_e2_contract as e2
from tests import qg2mr_sr2_e2_c1_contract as partition
from tests import qg2mr_sr2_e2_c3_contract as lifecycle
from tests import qg2mr_sr2_e2_c4_contract as integrated
from tests import qg2mr_sr2_e2_runner as runner
from tests import qg2mr_sr2_e2_sr1_contract as frozen
from tests import qg2mr_sr2_e2_sr1_c1_contract as fix_a
from tests import qg2mr_sr2_e2_sr1_c2_contract as fix_b
from tests import qg2mr_sr2_e2_test_results as results
from tests.qg2mr_sr2_e2_deferred import ANIMA_MODULES, DEFERRED, LATE_MODULE
from tests.qg2mr_sr2_e2_workflows import (
    require_commands, require_execution, require_runtime_owners, workflow,
)

SR1 = "qg2-mr-sr2-e2-sr1-contract.yml"
COMMAND = "python -m tests.qg2mr_sr2_e2_closeout"


class CloseoutBehavior(unittest.TestCase):
    def test_all_deferrals_match_reviewed_id_reason_pairs_and_owner(self):
        self.assertEqual(sorted(DEFERRED.items()), sorted(map(tuple, frozen.HISTORICAL_SKIPS)))
        self.assertEqual(len(DEFERRED), 70)
        self.assertEqual(len(ANIMA_MODULES), 6)
        self.assertEqual(sum(i.startswith(LATE_MODULE + ".") for i in DEFERRED), 6)

        class DeferredCase(unittest.TestCase):
            def __init__(self, ident):
                super().__init__()
                self.ident = ident

            def id(self):
                return self.ident

            def runTest(self):
                self.skipTest(DEFERRED[self.ident])

        suite = unittest.TestSuite(DeferredCase(i) for i in DEFERRED)
        result = results.run_recorded_suite(suite, stream=io.StringIO())
        row = runner.result_record(result, result.discovered_ids)
        self.assertTrue(runner.strict_host_success(row))
        self.assertFalse(runner.strict_cpu_success(row, list(DEFERRED)))
        row["skipped"][0][1] = "wrong reason"
        self.assertFalse(runner.strict_host_success(row))

    def test_owner_commands_cannot_be_removed_disabled_or_commented_out(self):
        anima = e2.source(e2.ANIMA)
        late = e2.source("qg2b3c-sr1-cpu-runtime.yml")
        require_runtime_owners(anima, late)
        for module in ANIMA_MODULES:
            with self.subTest(module=module), self.assertRaises(AssertionError):
                require_runtime_owners(anima.replace("tests." + module + " ", "# tests." + module + " "), late)
        with self.assertRaises(AssertionError):
            require_runtime_owners(anima, late.replace("tests." + LATE_MODULE, "tests.unrelated"))
        with self.assertRaises(AssertionError):
            require_runtime_owners(anima.replace("    needs: validate", "    needs: validate\n    if: false"), late)

    def test_execution_overrides_rejected_in_all_integrated_jobs(self):
        text = e2.source(e2.E2)
        for name in ("host-contract", "host-partition", "r2-cpu"):
            head, body = text.split("\n  " + name + ":\n")
            for old, new in (
                ("        os: [ubuntu-latest, windows-latest]", "        os: [ubuntu-latest]"),
                ("        os: [ubuntu-latest, windows-latest]", "        os: [ubuntu-latest, windows-latest]\n        include: []"),
                ("          submodules:", "          path: elsewhere\n          submodules:"),
                ("          submodules:", "          ref: main\n          submodules:"),
                ("    steps:", "    defaults: {run: {working-directory: tests}}\n    steps:"),
                ("    steps:", "    steps: []\n    steps:"),
            ):
                with self.subTest(job=name, change=new):
                    changed = body.replace(old, new, 1)
                    self.assertNotEqual(changed, body)
                    with self.assertRaises(AssertionError):
                        integrated.require_integrated_workflow(head + "\n  " + name + ":\n" + changed)

    def test_missing_cpu_rerun_and_inert_lookalike_rejected(self):
        text = e2.source(e2.E2)
        command = "python -m tests.qg2mr_sr2_e2_runner inherited-cpu"
        for replacement in ("echo done", "echo " + command, "false # " + command):
            with self.assertRaises(AssertionError):
                integrated.require_integrated_workflow(frozen.replace_once(text, command, replacement))

    def test_missing_live_job_rejected_even_if_name_remains_in_comment(self):
        name = "qg2a1-request-intent-host.yml"
        changed = frozen.replace_once(e2.source(name), "  request-intent:", "  substitute: # request-intent:")
        with self.assertRaises(AssertionError):
            lifecycle.require_live(name, changed)

    def test_closeout_runs_for_push_and_pr_with_real_history(self):
        text = e2.source(SR1)
        data = workflow(text)
        job = require_execution(data, "exact-red", submodules="recursive")
        require_commands(job, [COMMAND])
        self.assertEqual(job["steps"][0]["with"]["fetch-depth"], "0")
        self.assertIn('python -m pip install "PyYAML==6.0.2"', [s.get("run") for s in job["steps"]])
        events = e2.events(text)
        self.assertEqual(set(events["push"]), {"branches", "paths"})
        self.assertEqual(set(events["push"]["branches"]), e2.INTEGRATION_BRANCHES)
        self.assertEqual(set(events["pull_request"]), {"paths"})
        self.assertEqual(set(events["push"]["paths"]), set(events["pull_request"]["paths"]))
        self.assertEqual(events["workflow_dispatch"], {})
        required = {".github/workflows/" + SR1, "docs/qualification-gate-qg2-closeout.md",
                    "mikazuki/frontend_training_patch.py", "mikazuki/training_request.py",
                    "mikazuki/training_config.py", "frontend", "sd-scripts",
                    "mikazuki/dataset-tag-editor", ".gitmodules"}
        required.update(p.relative_to(e2.ROOT).as_posix()
                        for p in e2.TESTS.glob("qg2mr_sr2_e2*.py"))
        for event in ("push", "pull_request"):
            patterns = events[event]["paths"]
            for path in required:
                self.assertTrue(any(fnmatch.fnmatchcase(path, p) for p in patterns), (event, path))

    def test_imported_modules_and_runner_files_trigger_both_events(self):
        for name in ("qg2a1-request-intent-host.yml", "qg2a1-sr1-host.yml",
                     "qg2b3a-policy-snapshot-host.yml", e2.E2, e2.ANIMA):
            text = e2.source(name)
            events = e2.events(text)
            if name in (e2.E2, e2.ANIMA):
                files = list(e2.TESTS.glob("test_parameter_policy*.py"))
                inputs = {e2.RUNNER, "tests/qg2mr_sr2_e2_deferred.py",
                          "tests/qg2mr_sr2_e2_test_results.py", "mikazuki/utils/train_utils.py"}
            else:
                files = [e2.ROOT / p for p in lifecycle.direct_inputs(text)
                         if p.startswith("tests/test_parameter_policy")]
                inputs = set()
            self.assertTrue(files, name)
            for path in files:
                inputs.update(p for p in frozen.direct_imports(path.name) if (e2.ROOT / p).is_file())
            for event in ("push", "pull_request"):
                self.assertFalse(e2.covers(events[event], inputs), (name, event))


def run_exact(cls, numbers):
    names = unittest.TestLoader().getTestCaseNames(cls)
    if len(names) != len(numbers) or any(
            sum(n.startswith(f"test_d{i}_") for n in names) != 1 for i in numbers):
        raise RuntimeError(f"Unexpected SR1 test identities: {names}")
    result = results.run_recorded_suite(unittest.TestSuite(cls(n) for n in names))
    record = results.result_record(result, result.discovered_ids)
    print("DTS_SR1_CLOSEOUT_JSON " + json.dumps(record), flush=True)
    return results.exact_result(result, len(numbers))


def main():
    partition.require_no_torch()
    if frozen.yaml.__version__ != "6.0.2":
        raise RuntimeError("Install PyYAML==6.0.2 for the workflow contracts")
    if not fix_b.run_behavior(fix_a.ResultBehavior, "a", 8):
        return 1
    if not fix_b.run_behavior(fix_b.CheckoutPartitionBehavior, "b", 9):
        return 1
    behavior = results.run_recorded_suite(unittest.TestLoader().loadTestsFromTestCase(CloseoutBehavior))
    if not results.exact_result(behavior, 7):
        return 1
    if len(frozen.TARGET_NUMBERS) != 19 or len(frozen.BASE_NUMBERS) != 12:
        raise RuntimeError("SR1 must retain 19 targets and 12 independent baselines")
    targets = run_exact(frozen.Targets, frozen.TARGET_NUMBERS)
    baselines = run_exact(frozen.Baselines, frozen.BASE_NUMBERS)
    if not (targets and baselines):
        return 1
    print("SR1 GREEN: 19/19 targets, 12/12 baselines, 8+9+7 behavior PASS; no CUDA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
