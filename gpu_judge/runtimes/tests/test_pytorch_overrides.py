from __future__ import annotations

import random
import unittest
from unittest.mock import patch

import torch

from gpu_judge.engine import _SPECS_BY_ID, _make_cases, _relationship_constraints
from gpu_judge.runtimes.model_solutions import model_solution_for
from gpu_judge.runtimes.registry import execute_runtime


def _solve(task_id: str, buffers: dict, params: dict):
    namespace: dict = {}
    exec(model_solution_for(task_id, "pytorch"), namespace)
    return namespace["solve"](buffers, params)


class PyTorchOverrideTests(unittest.TestCase):
    def test_high_memory_algorithms_use_bounded_or_sparse_forms(self) -> None:
        spmv = model_solution_for("sparse_matvec", "pytorch")
        spmm = model_solution_for("sparse_dense_product", "pytorch")
        nearest = model_solution_for("nearest_point", "pytorch")
        sliding = model_solution_for("sliding_attention", "pytorch")

        self.assertIn("scatter_add_", spmv)
        self.assertNotIn("row_membership", spmv)
        self.assertIn("sparse_csr_tensor", spmm)
        self.assertNotIn("row_membership", spmm)
        self.assertIn("chunk_size", nearest)
        self.assertIn("xp.cdist", nearest)
        self.assertIn("key_window", sliding)
        self.assertNotIn("query @ key.T", sliding)

        for task_id in ("nbody_acceleration", "flocking_step"):
            source = model_solution_for(task_id, "pytorch")
            self.assertIn("CHUNK_SIZE = 256", source)
            self.assertIn("range(0,", source)

    def test_fused_native_primitives_are_visible_in_model_solutions(self) -> None:
        expected = {
            "sigmoid_kernel": "xp.sigmoid",
            "gelu_kernel": "functional.gelu",
            "row_softmax": "xp.softmax",
            "layer_norm": "functional.layer_norm",
            "dense_attention": "scaled_dot_product_attention",
            "causal_attention": "is_causal=True",
            "grouped_query_attention": "enable_gqa=True",
            "multihead_attention": "scaled_dot_product_attention",
            "channel_group_norm": "functional.group_norm",
            "group_relative_objective": "xp.var_mean",
        }
        for task_id, fragment in expected.items():
            with self.subTest(task=task_id):
                self.assertIn(fragment, model_solution_for(task_id, "pytorch"))

    def test_jacobi_uses_only_interior_slices(self) -> None:
        source = model_solution_for("jacobi2d", "pytorch")
        self.assertIn("out[1:-1, 1:-1]", source)
        self.assertNotIn("functional.pad", source)
        self.assertNotIn("xp.arange", source)

        matrix = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        expected = matrix.clone()
        expected[1:-1, 1:-1] = 0.25 * (
            matrix[:-2, 1:-1] + matrix[2:, 1:-1]
            + matrix[1:-1, :-2] + matrix[1:-1, 2:]
        )
        actual = _solve(
            "jacobi2d",
            {"x": matrix.reshape(-1), "out": torch.zeros(20)},
            {"rows": 4, "cols": 5},
        )["out"].reshape(4, 5)
        torch.testing.assert_close(actual, expected)

    def test_dtype_and_device_sensitive_references_are_explicit(self) -> None:
        int8_source = model_solution_for("int8_matmul", "pytorch")
        dequant_source = model_solution_for("groupwise_dequant", "pytorch")
        self.assertIn("xp._int_mm", int8_source)
        self.assertIn("to(xp.int8)", int8_source)
        self.assertIn("padded_m = max(32", int8_source)
        self.assertIn("((k + 31) // 32) * 32", int8_source)
        self.assertIn("((n + 31) // 32) * 32", int8_source)
        self.assertIn("xp._int_mm(left, right)[:m, :n]", int8_source)
        self.assertIn("device=values.device", dequant_source)

    def test_int8_matmul_satisfies_native_cuda_shape_requirements(self) -> None:
        original_int_mm = torch._int_mm
        observed_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

        def cuda_restricted_int_mm(left: torch.Tensor, right: torch.Tensor):
            # Mirror the guards in ATen's CUDA implementation. This catches the
            # small-matrix failure even when this regression runs on a CPU host.
            self.assertGreater(left.shape[0], 16)
            self.assertGreater(left.shape[1], 0)
            self.assertEqual(left.shape[1] % 8, 0)
            self.assertEqual(left.shape[1], right.shape[0])
            self.assertGreater(right.shape[1], 0)
            self.assertEqual(right.shape[1] % 8, 0)
            # Modal's T4 rejected the ATen-legal 24x8 @ 8x8 shape, so this
            # regression requires complete INT8 tensor-core tiles as well.
            self.assertGreaterEqual(left.shape[0], 32)
            self.assertGreaterEqual(left.shape[1], 32)
            self.assertGreaterEqual(right.shape[1], 32)
            self.assertEqual(left.shape[0] % 32, 0)
            self.assertEqual(left.shape[1] % 32, 0)
            self.assertEqual(right.shape[1] % 32, 0)
            self.assertEqual(left.dtype, torch.int8)
            self.assertEqual(right.dtype, torch.int8)
            observed_shapes.append((tuple(left.shape), tuple(right.shape)))
            return original_int_mm(left, right)

        shapes = ((2, 3, 2), (3, 2, 3), (16, 7, 9), (17, 8, 8), (23, 9, 15))
        with patch.object(torch, "_int_mm", side_effect=cuda_restricted_int_mm):
            for m, k, n in shapes:
                with self.subTest(shape=(m, k, n)):
                    a = (torch.arange(m * k) % 13 - 6).reshape(m, k)
                    b = (torch.arange(k * n) % 11 - 5).reshape(k, n)
                    scale_a, scale_b = 0.125, 0.25
                    actual = _solve(
                        "int8_matmul",
                        {"a": a, "b": b, "out": torch.zeros(m * n)},
                        {
                            "m": m,
                            "k": k,
                            "n": n,
                            "scale_a": scale_a,
                            "scale_b": scale_b,
                        },
                    )["out"].reshape(m, n)
                    expected = (
                        a.to(torch.int32) @ b.to(torch.int32)
                    ).float() * scale_a * scale_b
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        self.assertEqual(len(observed_shapes), len(shapes))

    def test_vectorized_segmented_scan_matches_serial_reference(self) -> None:
        rng = random.Random(20260811)
        for n in (1, 2, 7, 31):
            for _ in range(12):
                values = [rng.randint(-9, 9) for _ in range(n)]
                starts = [int(index == 0 or rng.random() < 0.25) for index in range(n)]
                expected, running = [], 0
                for value, start in zip(values, starts):
                    if start:
                        running = 0
                    expected.append(running)
                    running += value
                result = _solve(
                    "segmented_exclusive_scan",
                    {
                        "values": torch.tensor(values),
                        "starts": torch.tensor(starts),
                        "out": torch.zeros(n),
                    },
                    {"n": n},
                )["out"]
                self.assertEqual(result.tolist(), expected)

    def test_vectorized_decimal_carry_matches_schoolbook_addition(self) -> None:
        rng = random.Random(20260812)
        for n in (1, 2, 9, 37):
            for _ in range(12):
                left = [rng.randrange(10) for _ in range(n)]
                right = [rng.randrange(10) for _ in range(n)]
                expected, carry = [], 0
                for a, b in zip(left, right):
                    total = a + b + carry
                    expected.append(total % 10)
                    carry = total // 10
                expected.append(carry)
                result = _solve(
                    "decimal_digit_adder",
                    {
                        "a": torch.tensor(left),
                        "b": torch.tensor(right),
                        "out": torch.zeros(n + 1, dtype=torch.int64),
                    },
                    {"n": n},
                )["out"]
                self.assertEqual(result.tolist(), expected)

    def test_changed_references_pass_shared_cases(self) -> None:
        tasks = (
            "stream_compaction", "sliding_attention", "sparse_matvec",
            "int8_matmul", "nearest_point", "segmented_exclusive_scan",
            "sparse_dense_product", "decimal_digit_adder",
            "grouped_query_attention", "multihead_attention",
            "least_squares_fit", "rotary_pairs", "draft_token_verification",
            "linear_recurrence", "selective_state_scan", "gae_reverse_scan",
            "grid_shortest_path", "all_pairs_paths",
            "jacobi2d", "nbody_acceleration", "group_relative_objective",
            "flocking_step",
        )
        for task_id in tasks:
            with self.subTest(task=task_id):
                result = execute_runtime(
                    task_id, model_solution_for(task_id, "pytorch"), "pytorch"
                )
                self.assertTrue(result["success"], result)

    def test_edge_case_contracts_are_explicit_and_implemented(self) -> None:
        ols_constraints = " ".join(_relationship_constraints(
            _SPECS_BY_ID["least_squares_fit"], {"n": 3}
        ))
        rope_constraints = " ".join(_relationship_constraints(
            _SPECS_BY_ID["rotary_pairs"], {"seq": 2, "dim": 3}
        ))
        verify_constraints = " ".join(_relationship_constraints(
            _SPECS_BY_ID["draft_token_verification"], {"n": 3}
        ))
        self.assertIn("variance is nonzero", ols_constraints)
        self.assertIn("dim", rope_constraints)
        self.assertIn("strictly positive", verify_constraints)

        ols = _solve(
            "least_squares_fit",
            {
                "x": torch.tensor([3.0, 3.0, 3.0]),
                "y": torch.tensor([1.0, 4.0, 7.0]),
                "out": torch.zeros(2),
            },
            {"n": 3},
        )["out"]
        torch.testing.assert_close(ols, torch.tensor([0.0, 4.0]))

        rope_input = torch.tensor([1.0, 2.0, 9.0, 3.0, 4.0, 8.0])
        rope = _solve(
            "rotary_pairs",
            {"x": rope_input, "out": torch.zeros_like(rope_input)},
            {"seq": 2, "dim": 3},
        )["out"].reshape(2, 3)
        self.assertEqual(rope[:, -1].tolist(), [9.0, 8.0])

        verified = _solve(
            "draft_token_verification",
            {
                "draft": torch.tensor([0.0, 0.0, 0.5]),
                "target": torch.tensor([0.0, 0.2, 0.25]),
                "uniform": torch.tensor([0.0, 0.9, 0.49]),
                "out": torch.zeros(3, dtype=torch.int64),
            },
            {"n": 3},
        )["out"]
        self.assertEqual(verified.tolist(), [0, 1, 1])

    def test_recurrences_use_device_associative_scans(self) -> None:
        for task_id in (
            "linear_recurrence", "selective_state_scan", "gae_reverse_scan"
        ):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "pytorch")
                self.assertIn("_higher_order_ops.associative_scan", source)
                self.assertIn("combine_mode='pointwise'", source)
                self.assertNotIn("for step in range", source)

        coefficients = torch.tensor([[0.5, 0.0, -0.25, 1.0]])
        inputs = torch.tensor([[1.0, 2.0, -3.0, 4.0]])
        result = _solve(
            "linear_recurrence",
            {
                "a": coefficients.reshape(-1),
                "x": inputs.reshape(-1),
                "out": torch.zeros(4),
            },
            {"batch": 1, "length": 4},
        )["out"]
        torch.testing.assert_close(result, torch.tensor([1.0, 2.0, -3.5, 0.5]))

    def test_graph_algorithms_use_captured_device_control_flow(self) -> None:
        grid = model_solution_for("grid_shortest_path", "pytorch")
        apsp = model_solution_for("all_pairs_paths", "pytorch")
        self.assertIn("xp.while_loop", grid)
        self.assertIn("next_frontier", grid)
        self.assertNotIn("for _ in range(total)", grid)
        self.assertIn("xp.while_loop", apsp)
        self.assertIn("xp.index_select", apsp)
        self.assertNotIn("for middle in range(n)", apsp)

    def test_transformer_constant_rows_ignore_layernorm_reduction_drift(self) -> None:
        case = _make_cases(_SPECS_BY_ID["transformer_residual_block"])[12]
        self.assertTrue(
            all(
                len(set(case["buffers"]["x"][start:start + case["params"]["dim"]])) == 1
                for start in range(
                    0, len(case["buffers"]["x"]), case["params"]["dim"]
                )
            )
        )
        buffers = {
            name: torch.tensor(values)
            for name, values in case["buffers"].items()
        }
        original_layer_norm = torch.nn.functional.layer_norm

        def noisy_constant_layer_norm(input_tensor, *args, **kwargs):
            normalized = original_layer_norm(input_tensor, *args, **kwargs)
            constant = (input_tensor == input_tensor[:, :1]).all(dim=1, keepdim=True)
            # Reproduce the small nonzero residue observed in native CUDA case 13.
            return torch.where(constant, normalized + 1.0e-5, normalized)

        with patch.object(
            torch.nn.functional,
            "layer_norm",
            side_effect=noisy_constant_layer_norm,
        ):
            actual = _solve(
                "transformer_residual_block", buffers, dict(case["params"])
            )["out"]

        expected = torch.tensor(case["expected"]["out"], dtype=actual.dtype)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        source = model_solution_for("transformer_residual_block", "pytorch")
        self.assertIn("constant_rows", source)
        self.assertIn("xp.zeros_like(normalized)", source)


if __name__ == "__main__":
    unittest.main()
