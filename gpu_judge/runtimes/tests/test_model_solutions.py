from __future__ import annotations

import unittest

from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.runtimes.registry import execute_runtime, variant_for


class DialectModelSolutionTests(unittest.TestCase):
    def test_every_non_cuda_model_solution_passes_every_shared_case(self) -> None:
        for runtime_id in ("triton", "pytorch", "jax", "mojo", "cute"):
            for summary in list_gpu_tasks():
                task = get_gpu_task(summary["id"])
                assert task is not None
                with self.subTest(runtime=runtime_id, task=summary["id"]):
                    variant = variant_for(
                        summary["id"],
                        runtime_id,
                        task["initial_code"],
                        task["solution"],
                    )
                    self.assertEqual(variant["solution_status"], "available")
                    self.assertTrue(variant["solution"])
                    result = execute_runtime(
                        summary["id"], variant["solution"], runtime_id
                    )
                    self.assertTrue(
                        result["success"],
                        f"{runtime_id}/{summary['id']}: {result}",
                    )


if __name__ == "__main__":
    unittest.main()
