from __future__ import annotations

import unittest

from gpu_judge.engine import _SPECS_BY_ID, _make_cases
from gpu_judge.runtimes.cute_compat import execute_cute_compat
from gpu_judge.runtimes.cute_should_scans import SCRATCH_CONTRACTS, authored_program


TASKS = {
    "expert_router": "moe_topk",
    "decimal_digit_adder": "digit_adder",
    "selective_state_scan": "ssm_scan",
    "gae_reverse_scan": "gae",
}


class CuteShouldScansTests(unittest.TestCase):
    def test_sources_are_complete_and_stage_based(self) -> None:
        for task_id, operation in TASKS.items():
            with self.subTest(task_id=task_id):
                source = authored_program(operation)
                self.assertIsNotNone(source)
                compile(source or "", task_id, "exec")
                self.assertIn("@cute.kernel", source)
                self.assertIn("@cute.jit\ndef solve(", source)
                self.assertIn(operation, SCRATCH_CONTRACTS)
                for scratch_name in SCRATCH_CONTRACTS[operation]:
                    self.assertIn(f"{scratch_name}: cute.Tensor", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)
                self.assertNotIn("TODO", source)

        router = authored_program("moe_topk") or ""
        self.assertIn("scratch_ranks[item] = rank", router)
        self.assertIn("indices[token * topk + rank] = expert", router)
        self.assertEqual(router.count("for other in range(experts)"), 1)

        carry = authored_program("digit_adder") or ""
        self.assertIn("def compose_carry_stage(", carry)
        self.assertIn("while cutlass.const_expr(offset < n):", carry)
        self.assertIn("combined_generate = right_generate + right_propagate * left_generate", carry)

        for operation in ("ssm_scan", "gae"):
            source = authored_program(operation) or ""
            self.assertIn("def compose_affine_stage(", source)
            self.assertIn("destination_b[item] = right_a * left_b + right_b", source)
            self.assertIn("while cutlass.const_expr(offset < length):", source)
        self.assertIn("step = length - reverse_step - 1", authored_program("gae") or "")

    def test_all_task_cases_pass_compatibility(self) -> None:
        for task_id, operation in TASKS.items():
            with self.subTest(task_id=task_id):
                result = execute_cute_compat(
                    authored_program(operation) or "",
                    _make_cases(_SPECS_BY_ID[task_id]),
                    task_id=task_id,
                )
                self.assertTrue(result["success"], result)
                self.assertEqual((result["passed"], result["total"]), (30, 30))

    def test_decimal_carry_crosses_many_scan_stages(self) -> None:
        n = 257
        a = [9] * n
        b = [0] * n
        a[0] = 8
        b[0] = 2
        case = {
            "name": "257-digit carry propagation",
            "buffers": {"a": a, "b": b, "out": [0] * (n + 1)},
            "params": {"n": n},
            "expected": {"out": [0] * n + [1]},
            "grid": (1, 1, 1),
            "block": (1, 1, 1),
            "logical": (1, 1, 1),
        }
        result = execute_cute_compat(
            authored_program("digit_adder") or "", [case],
            task_id="decimal_digit_adder",
        )
        self.assertTrue(result["success"], result)


if __name__ == "__main__":
    unittest.main()
