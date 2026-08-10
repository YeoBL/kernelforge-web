from __future__ import annotations

import unittest

from api.isolated_checker import IsolatedCheckerError, run_isolated_checker
from api.parser import get_all_solutions
from gpu_judge import get_gpu_task
from gpu_judge.runtimes import variant_for


class IsolatedCheckerTests(unittest.TestCase):
    def test_pytorch_model_solution_runs_in_child(self):
        result = run_isolated_checker("pytorch", "relu", get_all_solutions()["relu"])
        self.assertTrue(result["success"])
        self.assertEqual(result["passed"], result["total"])
        self.assertGreater(result["checker_wall_time_ms"], 0)

    def test_cuda_model_solution_runs_in_child(self):
        task = get_gpu_task("vector_copy")
        source = variant_for("vector_copy", "cuda", task["initial_code"], task["solution"])["solution"]
        result = run_isolated_checker("gpu", "vector_copy", source, "cuda")
        self.assertTrue(result["success"])
        self.assertEqual(result["passed"], result["total"])

    def test_unknown_checker_returns_structured_failure(self):
        result = run_isolated_checker("unknown", "relu", "")
        self.assertFalse(result["success"])
        self.assertIn("Unknown isolated checker", result["error"])

    def test_timeout_raises_clear_error(self):
        with self.assertRaisesRegex(IsolatedCheckerError, "exceeded"):
            run_isolated_checker(
                "pytorch",
                "relu",
                "while True:\n    pass",
                timeout_seconds=0.1,
            )


if __name__ == "__main__":
    unittest.main()
