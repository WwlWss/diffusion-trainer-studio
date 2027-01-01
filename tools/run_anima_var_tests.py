"""Run one isolated group. Do not count skips or change the Stage 0 coverage contract."""
import argparse
import unittest

GROUPS = {
    "q35": {"tokens": 7},
    "storage": {"features": 10, "costs": 2},
    "shared": {"shared": 18},
    "shared_training": {"shared_training": 2},
    "model": {"model": 5},
    "migration": {"migration": 8, "archive": 4},
    "integration": {"integration": 1},
    "numerics": {"numerics": 1},
    "train": {"train": 8},
    "gui": {"gui": 8},
    "browser": {"browser": 1},
}


class Results(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    requirements = GROUPS[parser.parse_args().group]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName("tests.test_var_" + name)
                               for name in requirements)
    total = suite.countTestCases()
    result = unittest.TextTestRunner(verbosity=2, resultclass=Results).run(suite)
    if (not result.wasSuccessful() or result.skipped or result.expectedFailures
            or result.testsRun != total or len(set(result.passed)) != total):
        raise SystemExit("Variable text suite failed or did not execute every test")
    for name, minimum in requirements.items():
        if sum(k.startswith("tests.test_var_" + name + ".") for k in result.passed) < minimum:
            raise SystemExit(f"{name}: expected at least {minimum} successes")
    for name in sorted(result.passed):
        print("VAR PASS", name)


if __name__ == "__main__":
    main()
