from __future__ import annotations

import unittest

from gpu_judge.engine import _SPECS_BY_ID, _make_cases
from gpu_judge.runtimes.cute_compat import execute_cute_compat
from gpu_judge.runtimes.cute_should_tunables import authored_program


TASK_CONSTANTS = {
    "interleave_vectors": ("BLOCK_THREADS",),
    "matrix_transpose": ("TILE_M", "TILE_N"),
    "matrix_vector": ("ROW_THREADS",),
    "categorical_nll": ("ROW_THREADS",),
    "logistic_predictions": ("ROW_THREADS",),
    "feature_batch_norm": ("FEATURE_REDUCTION_THREADS",),
    "channel_group_norm": ("GROUP_THREADS",),
    "group_relative_objective": ("GROUP_THREADS",),
}


class CuteShouldTunablesTests(unittest.TestCase):
    def test_exact_owned_map_has_source_visible_launch_constants(self) -> None:
        self.assertEqual(len(TASK_CONSTANTS), 8)
        operations = {_SPECS_BY_ID[task_id].operation for task_id in TASK_CONSTANTS}
        self.assertEqual(len(operations), 8)
        for task_id, constants in TASK_CONSTANTS.items():
            source = authored_program(_SPECS_BY_ID[task_id].operation)
            with self.subTest(task=task_id):
                self.assertIsNotNone(source)
                compile(source or "", task_id, "exec")
                self.assertIn("@cute.kernel", source)
                self.assertIn("@cute.jit\ndef solve(", source)
                self.assertEqual((source or "").count(".launch("), 1)
                for constant in constants:
                    self.assertIn(f"{constant} = ", source)
                    self.assertGreaterEqual((source or "").count(constant), 3)

        self.assertIsNone(authored_program("not_owned"))

    def test_each_source_passes_all_local_compatibility_cases(self) -> None:
        for task_id in TASK_CONSTANTS:
            operation = _SPECS_BY_ID[task_id].operation
            result = execute_cute_compat(
                authored_program(operation) or "",
                _make_cases(_SPECS_BY_ID[task_id]),
                task_id=task_id,
            )
            with self.subTest(task=task_id):
                self.assertTrue(result["success"], result)
                self.assertEqual((result["passed"], result["total"]), (30, 30))


if __name__ == "__main__":
    unittest.main()
