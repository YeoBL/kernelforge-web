from __future__ import annotations

import unittest

from gpu_judge import list_gpu_tasks
from gpu_judge.runtimes.cuda_emulator import execute_cuda_code
from gpu_judge.runtimes.cuda_solutions import model_cuda_code


class CudaModelSolutionTests(unittest.TestCase):
    def test_every_cuda_solution_passes(self):
        supported = list_gpu_tasks()
        self.assertEqual(len(supported), 110)

        for task in supported:
            with self.subTest(task=task["id"], difficulty=task["difficulty"]):
                source = model_cuda_code(task["id"])
                self.assertTrue(source)
                result = execute_cuda_code(task["id"], source)
                self.assertTrue(result["success"], result)

    def test_hard_cuda_solutions_are_available(self):
        for task in list_gpu_tasks():
            if task["difficulty"] == "Hard":
                with self.subTest(task=task["id"]):
                    self.assertTrue(model_cuda_code(task["id"]))


if __name__ == "__main__":
    unittest.main()
