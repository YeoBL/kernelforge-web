from __future__ import annotations

import unittest

from gpu_judge.engine import _SPECS_BY_ID, _base_cases
from gpu_judge.runtimes.cute_compat import execute_cute_compat
from gpu_judge.runtimes.cute_should_gemm import (
    authored_program,
    integer_scratch_names,
    scratch_sizes,
)


TASK_IDS = (
    "matrix_multiply",
    "batched_matmul",
    "int8_matmul",
    "fp16_batched_matmul",
    "int4_weight_matmul",
    "integer_matrix_power",
)


class CuteShouldGemmTests(unittest.TestCase):
    @staticmethod
    def _with_scratch(operation, cases):
        integers = integer_scratch_names(operation)
        for case in cases:
            for name, size in scratch_sizes(operation, case["params"]).items():
                case["buffers"][name] = [0 if name in integers else 0.0] * size
        return cases

    def test_exact_rewrite_set_has_cooperative_tiled_sources(self) -> None:
        for task_id in TASK_IDS:
            operation = _SPECS_BY_ID[task_id].operation
            with self.subTest(task_id=task_id):
                source = authored_program(operation)
                self.assertIsNotNone(source)
                compile(source or "", task_id, "exec")
                self.assertIn("cute.make_layout((8, 8), stride=(8, 1))", source)
                self.assertIn("cutlass.range_constexpr(8)", source)
                self.assertIn("cute.arch.sync_threads()", source)
                self.assertIn("block=(8, 8, 1)", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)
                self.assertNotIn("TODO", source)

    def test_all_owned_programs_pass_focused_compatibility_cases(self) -> None:
        for task_id in TASK_IDS:
            spec = _SPECS_BY_ID[task_id]
            cases = self._with_scratch(spec.operation, _base_cases(spec))
            with self.subTest(task_id=task_id):
                result = execute_cute_compat(authored_program(spec.operation) or "", cases)
                self.assertTrue(result["success"], result)
                self.assertEqual((result["passed"], result["total"]), (2, 2))

    def test_float_tile_reuse_crosses_m_n_and_k_boundaries(self) -> None:
        m, k, n = 9, 10, 11
        a = [float((index * 3) % 13 - 6) for index in range(m * k)]
        b = [float((index * 5) % 17 - 8) / 2.0 for index in range(k * n)]
        expected = [
            sum(a[row * k + inner] * b[inner * n + col] for inner in range(k))
            for row in range(m)
            for col in range(n)
        ]
        case = {
            "name": "multi-tile rectangular product",
            "buffers": {"a": a, "b": b, "out": [0.0] * (m * n)},
            "params": {"m": m, "k": k, "n": n},
            "expected": {"out": expected},
            "grid": (1, 1, 1),
            "block": (1, 1, 1),
            "logical": (1, 1, 1),
        }
        result = execute_cute_compat(
            authored_program("matmul") or "",
            self._with_scratch("matmul", [case]),
        )
        self.assertTrue(result["success"], result)

    def test_quantized_tiles_preserve_integer_and_nibble_semantics(self) -> None:
        int8_source = authored_program("int8_matmul") or ""
        int4_source = authored_program("int4_matmul") or ""
        self.assertIn("total = cutlass.Int64(0)", int8_source)
        self.assertIn("cutlass.Float32(total) * scale_a * scale_b", int8_source)
        self.assertIn("nibble - 16 if nibble >= 8 else nibble", int4_source)
        self.assertIn("cutlass.Float32(signed_weight)", int4_source)

    def test_matrix_power_ping_pongs_without_intermediate_full_copies(self) -> None:
        source = authored_program("matrix_power") or ""
        self.assertIn("exponent: cutlass.Constexpr[int]", source)
        self.assertIn("while cutlass.const_expr(power > 0):", source)
        self.assertIn("destination_slot", source)
        loop = source[source.index("while cutlass.const_expr(power > 0):"):]
        final_copy = loop.index("count = n * n")
        self.assertNotIn("copy_square(", loop[:final_copy])


if __name__ == "__main__":
    unittest.main()
