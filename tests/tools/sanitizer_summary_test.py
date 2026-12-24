#!/usr/bin/env python3
"""The nightly sanitizer run's summary names the failed tests and quotes the first report."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ci"))
from sanitizer_summary import summary  # noqa: E402

PREFIX = "check-tests-sanitizer> "


def log(*lines):
    return "\n".join(PREFIX + line for line in lines)


class SummaryTest(unittest.TestCase):
    def test_failed_tests_and_the_first_report(self):
        text = summary(log(
            "==41==ERROR: AddressSanitizer: stack-use-after-scope on address 0x7f",
            "    #0 0x55 in memcpy",
            "==42==ERROR: AddressSanitizer: heap-use-after-free on address 0x60",
            "99% tests passed, 2 tests failed out of 919",
            "  7/930 Test #300: embed_scenario_test ........***Failed    0.23 sec",
            "  8/930 Test #287: qwen3_asr_audio_test .......***Skipped   0.01 sec",
            "  9/930 Test #193: tp_control_test ............***Timeout 300.02 sec"))
        self.assertIn("2 tests failed:", text)
        self.assertIn("- `embed_scenario_test (Failed)`", text)
        self.assertIn("(Timeout)", text)
        self.assertLess(text.index("stack-use-after-scope"), text.index("heap-use-after-free"))
        self.assertNotIn(PREFIX, text)

    def test_undefined_behavior_counts_as_a_report(self):
        self.assertIn("First report", summary(log("a.cpp:3:1: runtime error: signed integer overflow")))

    def test_a_clean_or_broken_build_has_no_report(self):
        text = summary(log("100% tests passed, 0 tests failed out of 919"))
        self.assertIn("No test failed.", text)
        self.assertIn("the build failed or reached its time limit", text)

    def test_a_run_cut_short_says_so(self):
        text = summary(log("        Start 545: sampling_test", "  9/930 Test #193: tp_control_test ....   Passed    6.37 sec"))
        self.assertIn("stopped during the tests, probably at its time limit", text)


if __name__ == "__main__":
    sys.exit(unittest.main())
