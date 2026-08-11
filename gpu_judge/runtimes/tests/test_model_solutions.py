from __future__ import annotations

import ast
import unittest

import numpy as np

from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.engine import _SPECS_BY_ID
from gpu_judge.runtimes.model_solutions import model_solution_for
from gpu_judge.runtimes.registry import execute_runtime, variant_for


class DialectModelSolutionTests(unittest.TestCase):
    def test_cute_matrix_power_uses_exponentiation_by_squaring(self) -> None:
        source = model_solution_for("integer_matrix_power", "cute")

        # Matrix powers need host-side orchestration: one cooperative matrix
        # product per set bit/square, never one serial path per output value.
        self.assertIn("exponent: cutlass.Constexpr[int]", source)
        self.assertIn("scratch_base: cute.Tensor", source)
        self.assertIn("scratch_result: cute.Tensor", source)
        self.assertIn("def multiply_square(", source)
        self.assertIn("while cutlass.const_expr(power > 0):", source)
        self.assertIn("if cutlass.const_expr(power % 2 == 1):", source)
        self.assertIn("power = power // 2", source)
        self.assertIn("block=(16, 16, 1)", source)
        self.assertNotIn("path_count", source)

        result = execute_runtime("integer_matrix_power", source, "cute")
        self.assertTrue(result["success"], result)
        self.assertEqual((result["passed"], result["total"]), (30, 30))

    def test_cute_flat_kernels_use_native_safe_coordinates(self) -> None:
        for task_id in ("vector_copy", "vector_add", "matrix_add", "matrix_multiply"):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                # Runtime tensors already carry their dynamic one-dimensional
                # layout. Re-wrapping them with a dynamic authored layout made
                # local_tile produce an invalid coordinate profile natively.
                self.assertNotIn("cute.make_tensor", source)
                self.assertNotIn("cute.local_tile", source)
                self.assertIn("cute.arch.thread_idx()", source)

        matrix_source = model_solution_for("matrix_multiply", "cute")
        self.assertIn("block=(16, 16, 1)", matrix_source)
        self.assertIn("a[global_y * k + inner]", matrix_source)

    def test_cute_integer_tensor_accumulators_are_int64(self) -> None:
        # Native correctness tensors created from integer fixtures are Int64;
        # loop-carried accumulators must join at that same MLIR type.
        for task_id in (
            "inclusive_scan", "exclusive_scan", "range_sum_1d",
            "range_sum_2d", "range_sum_3d", "fixed_window_max_sum",
            "segmented_exclusive_scan", "int8_matmul",
        ):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertIn("cutlass.Int64(0)", source)

    def test_cute_mixed_integer_float_paths_cast_before_arithmetic(self) -> None:
        expected_casts = {
            "rgb_grayscale": "cutlass.Float32(buffer_rgb[base])",
            "int8_matmul": "cutlass.Float32(accumulator)",
            "fixed_window_max_sum": "cutlass.Float32(total)",
            "groupwise_dequant": "cutlass.Float32(values[global_x] - zeros[",
            "int4_weight_matmul": "cutlass.Float32(weight)",
            "quantized_cache_attention": "cutlass.Float32(buffer_keys[",
        }
        for task_id, fragment in expected_casts.items():
            with self.subTest(task=task_id):
                self.assertIn(fragment, model_solution_for(task_id, "cute"))

        digit_source = model_solution_for("decimal_digit_adder", "cute")
        self.assertIn("carry = cutlass.Int64(0)", digit_source)
        self.assertIn("cutlass.Int64(10)", digit_source)

        rope_source = model_solution_for("rotary_pairs", "cute")
        self.assertIn("frequency = cute.exp", rope_source)
        self.assertNotIn("10000 **", rope_source)

    def test_cute_sources_avoid_native_dynamic_python_constructs(self) -> None:
        # CuTe traces a Python subset: dynamic containers, generators, and
        # data-dependent loop control are rejected by the native frontend.
        forbidden_nodes = (
            ast.Break, ast.Continue, ast.GeneratorExp, ast.Lambda,
            ast.List, ast.ListComp, ast.Set,
        )
        forbidden_calls = {"enumerate", "list", "reversed", "set", "sorted", "sum"}
        for task_id in _SPECS_BY_ID:
            with self.subTest(task=task_id):
                tree = ast.parse(model_solution_for(task_id, "cute"))
                self.assertFalse(
                    any(isinstance(node, forbidden_nodes) for node in ast.walk(tree))
                )
                calls = {
                    node.func.id
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                }
                self.assertTrue(calls.isdisjoint(forbidden_calls), calls & forbidden_calls)

    def test_cute_attention_launch_has_single_logical_z_owner(self) -> None:
        for task_id in (
            "dense_attention", "causal_attention", "sliding_attention",
            "decayed_causal_attention", "sink_augmented_attention",
        ):
            with self.subTest(task=task_id):
                launch = model_solution_for(task_id, "cute").split(".launch(grid=", 1)[1]
                self.assertIn("((1) + 0) // 1", launch)
                self.assertNotIn("sink_count) +", launch)
                self.assertNotIn("window) +", launch)

    def test_cute_reductions_use_cooperative_strided_ctas(self) -> None:
        for task_id in (
            "reduce_sum", "reduce_max", "dot_product", "count_matches",
            "mean_squared_error", "sampled_integral", "fp16_dot",
        ):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertIn("block=(128, 1, 1)", source)
                self.assertIn("index += block_dim_x", source)
                self.assertTrue(
                    "cute.arch.atomic_add" in source
                    or "cute.arch.atomic_fmax" in source
                )
                self.assertNotIn("for global_x in range", source)

    def test_cute_rowwise_and_teaching_reference_markers(self) -> None:
        for task_id in ("row_softmax", "layer_norm", "rms_norm", "residual_rms_fusion"):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertNotIn("cute.local_tile", source)
                self.assertIn("out[row * cols + col]", source)
                self.assertIn("block=(128, 1, 1)", source)
                self.assertIn("KF_TEACHING_REFERENCE", source)
        for task_id in ("inclusive_scan", "dense_attention", "sparse_matvec"):
            with self.subTest(task=task_id):
                self.assertIn(
                    "KF_TEACHING_REFERENCE",
                    model_solution_for(task_id, "cute"),
                )

    def test_high_impact_jax_references_use_compiled_primitives(self) -> None:
        expected_primitives = {
            "histogram": "jax.ops.segment_sum",
            "conv1d": "jax.lax.conv_general_dilated",
            "conv2d": "jax.lax.conv_general_dilated",
            "conv3d": "jax.lax.conv_general_dilated",
            "sparse_matvec": "jax.ops.segment_sum",
            "gaussian_blur2d": "jax.lax.conv_general_dilated",
            "int8_matmul": "astype(xp.int8)",
            "layer_norm": "constant_row = xp.all(offset == 0",
            "top_k": "jax.lax.top_k",
            "expert_router": "jax.lax.top_k",
            "segmented_exclusive_scan": "jax.lax.scan",
            "sparse_dense_product": "jax.ops.segment_sum",
            "decimal_digit_adder": "jax.lax.scan",
            "linear_recurrence": "jax.lax.scan",
            "causal_depthwise_filter": "jax.lax.conv_general_dilated",
            "selective_state_scan": "jax.lax.scan",
            "gae_reverse_scan": "jax.lax.scan",
            "grid_shortest_path": "jax.lax.while_loop",
            "all_pairs_paths": "jax.lax.fori_loop",
            "transformer_residual_block": "constant_row = xp.all(offset == 0",
        }
        for task_id, primitive in expected_primitives.items():
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "jax")
                self.assertIn(primitive, source)
                self.assertFalse(
                    any(isinstance(node, ast.For) for node in ast.walk(ast.parse(source))),
                    source,
                )

    def test_jax_overrides_pass_compatibility_cases(self) -> None:
        task_ids = (
            "histogram", "conv1d", "blur1d", "conv2d", "conv3d", "gaussian_blur2d",
            "int8_matmul", "top_k", "expert_router", "unsigned_radix_sort",
            "grid_shortest_path", "layer_norm", "transformer_residual_block",
        )
        for task_id in task_ids:
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "jax")
                result = execute_runtime(task_id, source, "jax")
                self.assertTrue(result["success"], result)

    def test_jax_histogram_has_static_shape_and_integer_counts(self) -> None:
        source = model_solution_for("histogram", "jax")
        self.assertIn("num_segments=bins", source)
        self.assertIn("xp.ones_like(indices, dtype=xp.int32)", source)
        self.assertNotIn("xp.bincount", source)

        result = execute_runtime("histogram", source, "jax")
        self.assertTrue(result["success"], result)

    def test_jax_transformer_constant_row_regression(self) -> None:
        source = model_solution_for("transformer_residual_block", "jax")
        result = execute_runtime("transformer_residual_block", source, "jax")
        case = result["tests"][12]
        self.assertEqual(case["name"], "Case 13 · repeated and tied values")
        self.assertTrue(case["passed"], case)
        self.assertIn("offset = matrix - anchor", source)
        self.assertIn("xp.where(constant_row, xp.zeros_like(centered), centered)", source)

        # Reproduce JAX's default FP32 inputs: shifted centering must keep the
        # degenerate row exact before the epsilon-scaled normalization.
        matrix = np.full((2, 3), -5 / 3, dtype=np.float32)
        offset = matrix - matrix[:, :1]
        centered = offset - offset.mean(axis=1, keepdims=True)
        centered = np.where(
            np.all(offset == 0, axis=1, keepdims=True),
            np.zeros_like(centered),
            centered,
        )
        self.assertTrue(np.array_equal(centered, np.zeros_like(centered)))

    def test_tensor_references_never_round_trip_through_python_values(self) -> None:
        forbidden = (".cpu().tolist()", ".detach().cpu()", ".tolist()")
        for runtime_id in ("pytorch", "jax"):
            for summary in list_gpu_tasks():
                with self.subTest(runtime=runtime_id, task=summary["id"]):
                    source = model_solution_for(summary["id"], runtime_id)
                    self.assertTrue(source)
                    for fragment in forbidden:
                        self.assertNotIn(fragment, source)

    def test_independent_dsl_outputs_are_dispatched_in_parallel(self) -> None:
        # Elementwise outputs should never regress to one GPU program/thread
        # looping over the complete logical domain.
        examples = ("vector_add", "matrix_multiply", "row_softmax")
        for task_id in examples:
            with self.subTest(runtime="triton", task=task_id):
                source = model_solution_for(task_id, "triton")
                self.assertIn("tl.program_id", source)
                self.assertNotIn("KF_SINGLE_PROGRAM", source)
                if task_id == "row_softmax":
                    self.assertIn("def solve(buffers, params):", source)
                    self.assertIn("tl.max", source)
                    self.assertIn("tl.sum", source)
                else:
                    self.assertIn("KF_SCALAR_MODEL", source)
            with self.subTest(runtime="mojo", task=task_id):
                source = model_solution_for(task_id, "mojo")
                if task_id == "row_softmax":
                    self.assertIn("block.max", source)
                    self.assertIn("block.sum", source)
                    self.assertIn("block_dim=(BLOCK_SIZE, 1, 1)", source)
                else:
                    self.assertIn("block_idx.x * block_dim.x + thread_idx.x", source)
                    self.assertNotIn("grid_dim=(1, 1, 1)", source)
            with self.subTest(runtime="cute", task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertIn("cute.arch.thread_idx()", source)
                self.assertNotIn("grid=(1, 1, 1)", source)

    def test_triton_reductions_use_cooperative_vector_programs(self) -> None:
        for task_id in (
            "reduce_sum", "reduce_max", "dot_product", "count_matches",
            "mean_squared_error", "sampled_integral", "fp16_dot",
        ):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "triton")
                self.assertIn("KF_REDUCTION_BLOCK", source)
                self.assertIn("tl.arange", source)
                self.assertTrue("tl.sum" in source or "tl.max" in source)
                self.assertNotIn("KF_SINGLE_PROGRAM", source)

        for task_id in ("inclusive_scan", "exclusive_scan"):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "triton")
                self.assertIn("tl.cumsum", source)
                self.assertIn("KF_REDUCTION_BLOCK", source)

    def test_every_tensor_operation_has_an_explicit_device_implementation(self) -> None:
        # model_solution_for now raises instead of silently generating a host
        # fallback. Iterating the full curriculum makes that contract visible.
        for runtime_id in ("pytorch", "jax"):
            for task_id in _SPECS_BY_ID:
                with self.subTest(runtime=runtime_id, task=task_id):
                    self.assertTrue(model_solution_for(task_id, runtime_id))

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
