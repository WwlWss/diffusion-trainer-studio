"""Run the offline Stage 0 suite from the repository root in one of two runtimes."""

import argparse
from collections import Counter
from importlib.metadata import version
import unittest


# Minimum successful tests per module, including the singleton export regressions. New tests run automatically.
DTS = dict(adapter=6, distill=6, encoder=18, features=16, query=7, restart=1,
           runtime=3, teacher=5, zero_b=7)
HF_SMALL = {
    "test_q35_encoder.HFSmall.test_4b_structure_on_meta",
    "test_q35_encoder.HFSmall.test_real_native_small_architecture",
}
Q35 = dict(encoder=DTS["encoder"] + len(HF_SMALL), features=DTS["features"])


class Stage0Result(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id().removeprefix("tests."))


def check_results(runtime, result, discovered):
    passed = set(result.passed)
    skipped = {test.id().removeprefix("tests.") for test, _ in result.skipped}
    if (not result.wasSuccessful() or result.expectedFailures or result.testsRun != discovered
            or len(passed) != len(result.passed) or len(skipped) != len(result.skipped)
            or len(passed | skipped) != discovered):
        raise SystemExit("Failed, duplicate, missing or incomplete Stage 0 tests")
    allowed = HF_SMALL if runtime == "dts" else set()
    if skipped != allowed or (runtime == "q35" and not HF_SMALL <= passed):
        raise SystemExit(f"Unexpected HFSmall coverage or skips: {sorted(skipped)}")
    counts = Counter(name.split(".")[0] for name in passed)
    for module, minimum in (DTS if runtime == "dts" else Q35).items():
        actual = counts[f"test_q35_{module}"]
        if actual < minimum:
            raise SystemExit(f"{module}: expected at least {minimum} successes, got {actual}")
    for name in sorted(passed):
        print(f"Q35 PASS {name}")
    for name in sorted(skipped):
        print(f"Q35 SKIP {name}")
    print(f"Q35 {runtime} discovered={discovered} passed={len(passed)} skipped={len(skipped)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=("dts", "q35"))
    runtime = parser.parse_args().runtime
    for package in ("torch", "transformers", "tokenizers", "safetensors"):
        print(package, version(package), flush=True)
    loader = unittest.TestLoader()
    if runtime == "dts":
        suite = loader.discover("tests", pattern="test_q35_*.py")
    else:
        suite = loader.loadTestsFromNames([f"tests.test_q35_{module}" for module in Q35])
    discovered = suite.countTestCases()
    result = unittest.TextTestRunner(resultclass=Stage0Result, verbosity=2).run(suite)
    check_results(runtime, result, discovered)


if __name__ == "__main__":
    main()
