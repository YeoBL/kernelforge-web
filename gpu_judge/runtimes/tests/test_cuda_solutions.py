from __future__ import annotations

import unittest

from gpu_judge import list_gpu_tasks
from gpu_judge.runtimes.cuda_emulator import execute_cuda_code
from gpu_judge.runtimes.cuda_native import _validate_native_source
from gpu_judge.runtimes.cuda_solutions import NATIVE_ORCHESTRATED_OPERATIONS, model_cuda_code
from gpu_judge.engine import _SPECS_BY_ID


class CudaModelSolutionTests(unittest.TestCase):
    def test_exclusive_scan_uses_declared_scratch_intermediate(self):
        source = model_cuda_code("exclusive_scan")

        self.assertIn("int* output = scratch;", source)
        self.assertIn(">(scratch, out, n);", source)
        self.assertNotIn("inclusive_values", source)
        _validate_native_source(source)

    def test_every_cuda_solution_passes(self):
        supported = list_gpu_tasks()
        self.assertEqual(len(supported), 110)

        for task in supported:
            with self.subTest(task=task["id"], difficulty=task["difficulty"]):
                source = model_cuda_code(task["id"])
                self.assertTrue(source)
                if _SPECS_BY_ID[task["id"]].operation in NATIVE_ORCHESTRATED_OPERATIONS:
                    self.assertGreaterEqual(source.count("__global__ void"), 1)
                    self.assertGreaterEqual(source.count("<<<"), 1)
                    _validate_native_source(source)
                    continue
                result = execute_cuda_code(task["id"], source)
                self.assertTrue(result["success"], result)

    def test_hard_cuda_solutions_are_available(self):
        for task in list_gpu_tasks():
            if task["difficulty"] == "Hard":
                with self.subTest(task=task["id"]):
                    self.assertTrue(model_cuda_code(task["id"]))


if __name__ == "__main__":
    unittest.main()
