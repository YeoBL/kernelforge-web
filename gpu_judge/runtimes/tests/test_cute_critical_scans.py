from __future__ import annotations

import unittest

from gpu_judge.engine import _SPECS_BY_ID
from gpu_judge.runtimes.cute_critical_scans import authored_program
from gpu_judge.runtimes.model_solutions import model_solution_for
from gpu_judge.runtimes.registry import execute_runtime


TASK_IDS = (
    "inclusive_scan", "exclusive_scan", "stream_compaction", "parallel_sort",
    "top_k", "range_sum_1d", "range_sum_2d", "range_sum_3d",
    "fixed_window_max_sum", "nucleus_filter", "merge_sorted_buffers", "dft2d",
    "unsigned_radix_sort", "fft1d", "grid_shortest_path", "all_pairs_paths",
)


class CuteCriticalScansTests(unittest.TestCase):
    def test_every_owned_operation_has_a_complete_performance_source(self) -> None:
        for task_id in TASK_IDS:
            operation = _SPECS_BY_ID[task_id].operation
            with self.subTest(task_id=task_id):
                source = authored_program(operation)
                self.assertIsNotNone(source)
                compile(source or "", task_id, "exec")
                self.assertIn("@cute.kernel", source)
                self.assertIn("@cute.jit\ndef solve(", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)

    def test_focused_compatibility_cases(self) -> None:
        for task_id in TASK_IDS:
            with self.subTest(task_id=task_id):
                result = execute_runtime(
                    task_id, model_solution_for(task_id, "cute"), "cute"
                )
                self.assertTrue(result["success"], result)

    def test_structured_algorithms_replace_catastrophic_serial_references(self) -> None:
        scan = authored_program("inclusive_scan") or ""
        sort = authored_program("sort") or ""
        fft = authored_program("fft1d") or ""
        graph = authored_program("apsp") or ""
        self.assertIn("scan_chunk_sums", scan)
        self.assertIn("for bit in range(32)", sort)
        self.assertIn("butterfly", fft)
        self.assertIn("for middle in range(n)", graph)
        self.assertIn("block=(16, 16, 1)", graph)


if __name__ == "__main__":
    unittest.main()
