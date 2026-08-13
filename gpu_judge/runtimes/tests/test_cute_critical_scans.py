from __future__ import annotations

import unittest

from gpu_judge.engine import _SPECS_BY_ID
from gpu_judge.runtimes.cute_compat import execute_cute_compat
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
    @staticmethod
    def _case(*, name, buffers, params, expected):
        return {
            "name": name,
            "buffers": buffers,
            "params": params,
            "expected": expected,
            "grid": (1, 1, 1),
            "block": (1, 1, 1),
            "logical": (1, 1, 1),
        }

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
        self.assertIn("def radix_four_bits(", sort)
        self.assertIn("cutlass.range_constexpr(4)", sort)
        self.assertIn("cute.arch.sync_threads()", sort)
        self.assertEqual(sort.count("radix_four_bits("), 9)
        self.assertEqual(sort.count(".launch("), 9)
        self.assertIn(">> bit", sort)
        self.assertNotIn("** bit", sort)
        self.assertNotIn("range_constexpr(32)", sort)
        self.assertIn("butterfly", fft)
        self.assertIn("for middle in cutlass.range_constexpr(n)", graph)
        self.assertIn("block=(16, 16, 1)", graph)

    def test_scan_and_sort_cross_a_chunk_boundary(self) -> None:
        n = 513
        scan_case = self._case(
            name="513-value scan",
            buffers={"x": [1] * n, "out": [0] * n},
            params={"n": n},
            expected={"out": list(range(1, n + 1))},
        )
        scan_result = execute_cute_compat(
            authored_program("inclusive_scan") or "", [scan_case],
            task_id="inclusive_scan",
        )
        self.assertTrue(scan_result["success"], scan_result)

        values = list(range(256, -257, -1))
        sort_case = self._case(
            name="513-value signed sort",
            buffers={"x": values, "out": [0] * n},
            params={"n": n},
            expected={"out": sorted(values)},
        )
        sort_result = execute_cute_compat(
            authored_program("sort") or "", [sort_case],
            task_id="parallel_sort",
        )
        self.assertTrue(sort_result["success"], sort_result)

        k = 256
        topk_case = self._case(
            name="256 outputs exceed one CTA width",
            buffers={"x": values, "out": [0] * k},
            params={"n": n, "k": k},
            expected={"out": sorted(values, reverse=True)[:k]},
        )
        topk_result = execute_cute_compat(
            authored_program("topk") or "", [topk_case], task_id="top_k"
        )
        self.assertTrue(topk_result["success"], topk_result)

    def test_radix2_fft_ping_pong_finishes_in_public_output(self) -> None:
        n = 8
        fft_case = self._case(
            name="8-value impulse FFT",
            buffers={
                "real": [1.0] + [0.0] * (n - 1),
                "imag": [0.0] * n,
                "out_real": [0.0] * n,
                "out_imag": [0.0] * n,
            },
            params={"n": n},
            expected={"out_real": [1.0] * n, "out_imag": [0.0] * n},
        )
        result = execute_cute_compat(
            authored_program("fft1d") or "", [fft_case], task_id="fft1d"
        )
        self.assertTrue(result["success"], result)


if __name__ == "__main__":
    unittest.main()
