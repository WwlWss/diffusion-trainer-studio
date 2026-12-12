"""Final SR1 regression checks for Host deferrals and live Actions workflows."""
from __future__ import annotations

import io
import unittest

from tests import qg2mr_sr2_e2_contract as e2
from tests import qg2mr_sr2_e2_c3_contract as lifecycle
from tests import qg2mr_sr2_e2_c4_contract as integrated
from tests import qg2mr_sr2_e2_runner as runner
from tests import qg2mr_sr2_e2_sr1_contract as frozen
from tests import qg2mr_sr2_e2_test_results as results
from tests.qg2mr_sr2_e2_deferred import ANIMA_MODULES, DEFERRED, LATE_MODULE
from tests.qg2mr_sr2_e2_workflows import require_runtime_owners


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
