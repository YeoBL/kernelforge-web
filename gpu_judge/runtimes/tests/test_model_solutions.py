from __future__ import annotations

import ast
import unittest

import numpy as np

from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.engine import _SPECS_BY_ID, _case
from gpu_judge.runtimes.model_solutions import model_solution_for
from gpu_judge.runtimes.registry import execute_runtime, variant_for
from gpu_judge.runtimes.tensor_jax import execute_jax_compat_code


class DialectModelSolutionTests(unittest.TestCase):
    def test_triton_keep_tunable_sources_expose_live_launch_choices(self) -> None:
        task_ids = {
            "vector_copy", "vector_add", "vector_subtract", "vector_multiply",
            "saxpy", "relu_kernel", "leaky_relu_kernel", "sigmoid_kernel",
            "silu_kernel", "tanh_kernel", "gelu_kernel", "value_clamp",
            "binary_threshold", "color_inversion", "rgb_grayscale",
            "reverse_buffer", "interleave_vectors", "matrix_add",
            "matrix_transpose", "matrix_vector", "jacobi2d",
            "embedding_lookup", "kmeans_assignment", "iterated_hash",
            "swiglu_gate", "geglu_gate", "conv2d", "conv3d",
            "sparse_matvec", "logistic_predictions", "nearest_point",
            "rotary_pairs", "groupwise_dequant", "expert_router",
            "draft_token_verification", "causal_depthwise_filter",
        }
        self.assertEqual(len(task_ids), 36)
        for task_id in task_ids:
            source = model_solution_for(task_id, "triton")
            with self.subTest(task=task_id):
                self.assertIn("NUM_WARPS = 4", source)
                self.assertIn("num_warps=NUM_WARPS", source)
                self.assertIn("def solve(buffers, params):", source)

        self.assertNotIn(
            "NUM_WARPS = 4",
            model_solution_for("gaussian_blur2d", "triton"),
        )

    def test_cute_must_rewrite_set_is_performance_candidate_and_correct(self) -> None:
        task_ids = (
            "sigmoid_kernel", "inclusive_scan", "exclusive_scan",
            "stream_compaction", "parallel_sort", "top_k", "row_softmax",
            "layer_norm", "rms_norm", "dense_attention", "causal_attention",
            "sliding_attention", "bfs_edge_relaxation", "least_squares_fit",
            "range_sum_1d", "range_sum_2d", "range_sum_3d",
            "fixed_window_max_sum", "alibi_attention", "nucleus_filter",
            "merge_sorted_buffers", "dft2d", "grouped_query_attention",
            "residual_rms_fusion", "swiglu_mlp", "low_rank_adapter",
            "decayed_causal_attention", "quantized_cache_attention",
            "sink_augmented_attention", "multihead_attention",
            "multihead_cross_attention", "unsigned_radix_sort", "fft1d",
            "grid_shortest_path", "kernelized_attention", "all_pairs_paths",
            "transformer_residual_block", "gated_transformer_block",
        )
        self.assertEqual(len(task_ids), 38)
        for task_id in task_ids:
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertNotIn("KF_TEACHING_REFERENCE", source)
                self.assertNotIn("TODO", source)
                result = execute_runtime(task_id, source, "cute")
                self.assertTrue(result["success"], result)

    def test_cute_sigmoid_uses_stable_sign_branches(self) -> None:
        source = model_solution_for("sigmoid_kernel", "cute")
        self.assertIn("if x[global_x] >= 0.0", source)
        self.assertIn("cute.exp(x[global_x]) /", source)
        result = execute_runtime("sigmoid_kernel", source, "cute")
        self.assertTrue(result["success"], result)

    def test_cute_matrix_power_uses_exponentiation_by_squaring(self) -> None:
        source = model_solution_for("integer_matrix_power", "cute")

        # Matrix powers need host-side orchestration: one cooperative matrix
        # product per set bit/square, never one serial path per output value.
        self.assertIn("exponent: cutlass.Constexpr[int]", source)
        self.assertIn("scratch_one: cute.Tensor", source)
        self.assertIn("scratch_two: cute.Tensor", source)
        self.assertIn("def tiled_square_product(", source)
        self.assertIn("while cutlass.const_expr(power > 0):", source)
        self.assertIn("if cutlass.const_expr(power % 2 == 1):", source)
        self.assertIn("power = power // 2", source)
        self.assertIn("block=(8, 8, 1)", source)
        self.assertIn("cutlass.utils.SmemAllocator()", source)
        self.assertNotIn("path_count", source)

        result = execute_runtime("integer_matrix_power", source, "cute")
        self.assertTrue(result["success"], result)
        self.assertEqual((result["passed"], result["total"]), (30, 30))

    def test_cute_flat_kernels_use_native_safe_coordinates(self) -> None:
        for task_id in ("vector_copy", "vector_add", "matrix_add"):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                # Runtime tensors already carry their dynamic one-dimensional
                # layout. Re-wrapping them with a dynamic authored layout made
                # local_tile produce an invalid coordinate profile natively.
                self.assertNotIn("cute.make_tensor", source)
                self.assertNotIn("cute.local_tile", source)
                self.assertIn("cute.arch.thread_idx()", source)

        matrix_source = model_solution_for("matrix_multiply", "cute")
        self.assertIn("block=(8, 8, 1)", matrix_source)
        self.assertIn("cutlass.utils.SmemAllocator()", matrix_source)
        self.assertIn("a[row * k + global_inner_a]", matrix_source)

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
            "int8_matmul": "cutlass.Float32(total)",
            "fixed_window_max_sum": "cutlass.Float32(total)",
            "groupwise_dequant": "cutlass.Float32(values[global_x] - zeros[",
            "int4_weight_matmul": "cutlass.Float32(signed_weight)",
            "quantized_cache_attention": "cutlass.Float32(keys[",
        }
        for task_id, fragment in expected_casts.items():
            with self.subTest(task=task_id):
                self.assertIn(fragment, model_solution_for(task_id, "cute"))

        digit_source = model_solution_for("decimal_digit_adder", "cute")
        self.assertIn("carry_in = cutlass.Int64(0)", digit_source)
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

    def test_cute_attention_scores_are_built_once_and_reused(self) -> None:
        for task_id in (
            "dense_attention", "causal_attention", "sliding_attention",
            "decayed_causal_attention", "sink_augmented_attention",
        ):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertIn("def build_attention_scores(", source)
                self.assertIn("scratch_scores", source)
                self.assertIn("def reduce_attention_max(", source)
                self.assertIn("def apply_attention_values(", source)
                self.assertGreaterEqual(source.count(".launch("), 5)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)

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

    def test_cute_rowwise_reductions_are_cooperative_candidates(self) -> None:
        for task_id in ("row_softmax", "layer_norm", "rms_norm", "residual_rms_fusion"):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertNotIn("cute.local_tile", source)
                self.assertIn("out[index] =", source)
                self.assertIn("block=(128, 1, 1)", source)
                self.assertIn("scratch_", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)

        scan_source = model_solution_for("inclusive_scan", "cute")
        self.assertIn("scratch_scan", scan_source)
        self.assertGreaterEqual(scan_source.count(".launch("), 4)
        self.assertNotIn("KF_TEACHING_REFERENCE", scan_source)

        # Sparse matvec remains a deliberately readable thread-per-row plan.
        self.assertIn("KF_TEACHING_REFERENCE", model_solution_for("sparse_matvec", "cute"))

    def test_cute_native_audit_regressions_use_stable_types_and_head_mapping(self) -> None:
        # CuTe requires conditional branches to join at exactly the same MLIR
        # type; tensor-loaded Int64 values cannot be paired with Python zero.
        for task_id in (
            "stream_compaction", "parallel_sort", "top_k",
            "unsigned_radix_sort",
        ):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertNotIn("flags[index - 1] if index > 0 else 0", source)
                self.assertIn(
                    "flags[index - 1] if index > 0 else cutlass.Int64(0)",
                    source,
                )

        # Staged if-regions may only assign an already-defined result.
        for task_id in ("swiglu_mlp", "gated_transformer_block"):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                initialization = source.index("sigmoid = cutlass.Float32(0.0)")
                branch = source.index("if ", initialization)
                self.assertLess(initialization, branch)

        # Flattening head/query ownership avoids the native dynamic grid.z
        # misindexing observed by the authoritative correctness audit.
        for task_id in (
            "grouped_query_attention", "multihead_attention",
            "multihead_cross_attention",
        ):
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "cute")
                self.assertIn("head = row //", source)
                self.assertNotIn("head = block_z", source)
                self.assertIn("score_grid = (", source)
                self.assertIn(", 1)\n    output_grid", source)
                result = execute_runtime(task_id, source, "cute")
                self.assertTrue(result["success"], result)

    def test_high_impact_jax_references_use_compiled_primitives(self) -> None:
        expected_primitives = {
            "parallel_sort": "jax.lax.fori_loop",
            "histogram": "jax.ops.segment_sum",
            "conv1d": "jax.lax.conv_general_dilated",
            "conv2d": "jax.lax.conv_general_dilated",
            "conv3d": "jax.lax.conv_general_dilated",
            "sliding_attention": "local_key = key[neighbor]",
            "sparse_matvec": "jax.ops.segment_sum",
            "gaussian_blur2d": "jax.lax.conv_general_dilated",
            "int8_matmul": "astype(xp.int8)",
            "layer_norm": "constant_row = xp.all(offset == 0",
            "top_k": "jax.lax.top_k",
            "nucleus_filter": "jax.ops.segment_sum",
            "expert_router": "jax.lax.top_k",
            "segmented_exclusive_scan": "jax.lax.scan",
            "sparse_dense_product": "jax.ops.segment_sum",
            "merge_sorted_buffers": "xp.searchsorted",
            "decimal_digit_adder": "jax.lax.scan",
            "linear_recurrence": "jax.lax.scan",
            "causal_depthwise_filter": "jax.lax.conv_general_dilated",
            "selective_state_scan": "jax.lax.scan",
            "gae_reverse_scan": "jax.lax.scan",
            "grid_shortest_path": "jax.lax.while_loop",
            "sink_augmented_attention": "selected_key = key[candidate]",
            "unsigned_radix_sort": "jax.lax.fori_loop",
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
            "parallel_sort", "histogram", "conv1d", "blur1d", "conv2d", "conv3d",
            "sliding_attention", "sparse_matvec", "gaussian_blur2d",
            "int8_matmul", "top_k", "nucleus_filter", "expert_router",
            "unsigned_radix_sort",
            "merge_sorted_buffers", "sparse_dense_product", "sink_augmented_attention",
            "grid_shortest_path", "layer_norm", "transformer_residual_block",
        )
        for task_id in task_ids:
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "jax")
                result = execute_runtime(task_id, source, "jax")
                self.assertTrue(result["success"], result)

    def test_jax_nucleus_filter_scatter_preserves_stable_ties(self) -> None:
        source = model_solution_for("nucleus_filter", "jax")
        self.assertEqual(source.count("xp.argsort"), 1)
        self.assertIn("stable=True", source)
        self.assertIn(
            "jax.ops.segment_sum(selected, order, num_segments=n)", source,
        )

        probabilities = [0.25, 0.25, 0.25, 0.25]
        case = _case(
            "Stable duplicate cutoff",
            {"probabilities": probabilities, "out": [0.0] * 4},
            {"n": 4, "threshold": 0.5},
            {"out": [0.25, 0.25, 0.0, 0.0]},
            (4,),
        )
        result = execute_jax_compat_code(source, [case])
        self.assertTrue(result["success"], result)

    def test_jax_must_rewrites_preserve_structural_complexity(self) -> None:
        sources = {
            task_id: model_solution_for(task_id, "jax")
            for task_id in (
                "parallel_sort", "sliding_attention", "sparse_matvec",
                "merge_sorted_buffers", "sparse_dense_product",
                "sink_augmented_attention", "unsigned_radix_sort",
                "grid_shortest_path",
            )
        }

        self.assertNotIn("xp.sort", sources["parallel_sort"])
        self.assertIn("xp.uint32(0x80000000)", sources["parallel_sort"])
        self.assertNotIn("query @ key.T", sources["sliding_attention"])
        self.assertIn("xp.arange(-window, window + 1)", sources["sliding_attention"])
        for task_id in ("sparse_matvec", "sparse_dense_product"):
            self.assertNotIn("xp.searchsorted", sources[task_id])
            self.assertIn("boundary_count", sources[task_id])
        self.assertNotIn("xp.sort", sources["merge_sorted_buffers"])
        self.assertIn("side='left'", sources["merge_sorted_buffers"])
        self.assertIn("side='right'", sources["merge_sorted_buffers"])
        self.assertNotIn("query @ key.T", sources["sink_augmented_attention"])
        self.assertIn("recent_index >= sink_count", sources["sink_augmented_attention"])
        self.assertNotIn("xp.sort", sources["unsigned_radix_sort"])
        self.assertIn("jax.lax.fori_loop(0, 32", sources["unsigned_radix_sort"])
        self.assertNotIn("xp.pad", sources["grid_shortest_path"])
        self.assertIn("dynamic_update_index_in_dim", sources["grid_shortest_path"])

    def test_jax_must_rewrites_cover_radix_sparse_and_graph_edges(self) -> None:
        signed = [-2147483648, 2147483647, -1, 0, -2147483648, 1]
        unsigned = [4294967295, 0, 2147483648, 1, 4294967294]
        cases = {
            "parallel_sort": _case(
                "Signed radix boundaries",
                {"x": signed, "out": [0] * len(signed)},
                {"n": len(signed)}, {"out": sorted(signed)}, (len(signed),),
            ),
            "unsigned_radix_sort": _case(
                "Unsigned radix boundaries",
                {"x": unsigned, "out": [0] * len(unsigned)},
                {"n": len(unsigned)}, {"out": sorted(unsigned)}, (len(unsigned),),
            ),
            "sparse_matvec": _case(
                "CSR with leading interior and trailing empty rows",
                {
                    "row_ptr": [0, 0, 2, 2, 3, 3],
                    "col_idx": [0, 1, 0],
                    "values": [2.0, 3.0, -1.0],
                    "vector": [4.0, 5.0],
                    "out": [0.0] * 5,
                },
                {"rows": 5}, {"out": [0.0, 23.0, 0.0, -4.0, 0.0]}, (5,),
            ),
            "merge_sorted_buffers": _case(
                "Duplicate values span both inputs",
                {"a": [1, 1, 3], "b": [1, 1, 2], "out": [0] * 6},
                {"m": 3, "n": 3}, {"out": [1, 1, 1, 1, 2, 3]}, (6,),
            ),
            "grid_shortest_path": _case(
                "Blocked one-row grid",
                {"grid": [0, 0, 1, 0, 0], "distances": [99] * 5},
                {"rows": 1, "cols": 5, "source": 0, "infinity": 99},
                {"distances": [0, 1, 99, 99, 99]}, (5,),
            ),
        }
        for task_id, case in cases.items():
            with self.subTest(task=task_id):
                result = execute_jax_compat_code(
                    model_solution_for(task_id, "jax"), [case]
                )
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
