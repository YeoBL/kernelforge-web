from __future__ import annotations

import unittest

from gpu_judge.engine import _SPECS_BY_ID, _make_cases
from gpu_judge.runtimes.cute_compat import execute_cute_compat
from gpu_judge.runtimes.cute_should_reductions import authored_program


TASK_IDS = (
    "reduce_sum",
    "reduce_max",
    "dot_product",
    "histogram",
    "count_matches",
    "monte_carlo_circle",
    "mean_squared_error",
    "sampled_integral",
    "count_grid_value",
    "count_volume_value",
    "fp16_dot",
    "ppo_clipped_objective",
)


class CuteShouldReductionsTests(unittest.TestCase):
    def test_owned_programs_are_native_multistage_sources(self) -> None:
        for task_id in TASK_IDS:
            operation = _SPECS_BY_ID[task_id].operation
            with self.subTest(task_id=task_id, operation=operation):
                source = authored_program(operation)
                self.assertIsNotNone(source)
                compile(source or "", task_id, "exec")
                self.assertIn("@cute.kernel", source)
                self.assertIn("@cute.jit\ndef solve(", source)
                self.assertIn("block=(128, 1, 1)", source)
                self.assertIn("cutlass.range_constexpr(4)", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)
                self.assertNotIn("TODO", source)

        self.assertIsNone(authored_program("not_owned"))

    def test_scalar_reductions_use_cta_partials(self) -> None:
        for task_id in TASK_IDS:
            if task_id == "histogram":
                continue
            source = authored_program(_SPECS_BY_ID[task_id].operation) or ""
            with self.subTest(task_id=task_id):
                self.assertIn("scratch_partials: cute.Tensor", source)
                self.assertIn("def clear_reduction(", source)
                self.assertIn("def partial_reduce(", source)
                self.assertIn("def finish_reduction(", source)
                self.assertIn("partials = (", source)
                self.assertEqual(source.count(".launch("), 3)

    def test_histogram_has_clear_and_parallel_atomic_stages(self) -> None:
        source = authored_program("histogram") or ""
        self.assertIn("def clear_histogram(", source)
        self.assertIn("def accumulate_histogram(", source)
        self.assertIn("cute.arch.atomic_add(out.iterator + x[index]", source)
        self.assertEqual(source.count(".launch("), 2)

    def test_all_owned_programs_pass_compatibility_cases(self) -> None:
        for task_id in TASK_IDS:
            spec = _SPECS_BY_ID[task_id]
            with self.subTest(task_id=task_id):
                result = execute_cute_compat(
                    authored_program(spec.operation) or "",
                    _make_cases(spec),
                    task_id=task_id,
                )
                self.assertTrue(result["success"], result)
                self.assertEqual((result["passed"], result["total"]), (30, 30))

    def test_reduction_crosses_multiple_cta_tiles(self) -> None:
        n = 1025
        values = [float((index % 17) - 8) for index in range(n)]
        case = {
            "name": "three CTA partials",
            "buffers": {"x": values, "out": [99.0]},
            "params": {"n": n},
            "expected": {"out": [sum(values)]},
            "grid": (1, 1, 1),
            "block": (1, 1, 1),
            "logical": (1, 1, 1),
        }
        result = execute_cute_compat(
            authored_program("reduce_sum") or "",
            [case],
            task_id="reduce_sum",
        )
        self.assertTrue(result["success"], result)


if __name__ == "__main__":
    unittest.main()
