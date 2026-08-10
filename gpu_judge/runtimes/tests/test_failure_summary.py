from __future__ import annotations

import unittest

from gpu_judge.runtimes.registry import _smallest_failure_case


class FailureSummaryTests(unittest.TestCase):
    def test_selects_smallest_failure_and_truncates_buffers(self):
        cases = [
            {
                "name": "large",
                "purpose": "large case",
                "logical": (40, 1, 1),
                "params": {"n": 40},
                "buffers": {"x": list(range(40)), "out": [0] * 40},
                "expected": {"out": list(range(40))},
            },
            {
                "name": "small",
                "purpose": "boundary case",
                "logical": (3, 1, 1),
                "params": {"n": 3},
                "buffers": {"x": [3, 1, 2], "out": [0, 0, 0]},
                "expected": {"out": [3, 1, 2]},
            },
        ]
        result = {
            "success": False,
            "tests": [
                {"passed": False, "error_msg": "large mismatch"},
                {"passed": False, "error_msg": "small mismatch"},
            ],
        }

        summary = _smallest_failure_case(result, cases)

        assert summary is not None
        self.assertEqual(summary["name"], "small")
        self.assertEqual(summary["error"], "small mismatch")
        self.assertEqual(summary["inputs"]["x"]["values"], [3, 1, 2])

    def test_preview_is_bounded_to_twenty_four_values(self):
        case = {
            "name": "bounded",
            "purpose": "preview",
            "logical": (100, 1, 1),
            "params": {"n": 100},
            "buffers": {"x": list(range(100)), "out": [0] * 100},
            "expected": {"out": list(range(100))},
        }
        summary = _smallest_failure_case(
            {"success": False, "tests": [{"passed": False}]},
            [case],
        )

        assert summary is not None
        self.assertEqual(len(summary["inputs"]["x"]["values"]), 24)
        self.assertEqual(summary["inputs"]["x"]["truncated"], 76)


if __name__ == "__main__":
    unittest.main()
