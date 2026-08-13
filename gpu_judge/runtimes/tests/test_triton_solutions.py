from __future__ import annotations

import ast
import unittest

from gpu_judge.engine import _SPECS
from gpu_judge.runtimes.registry import execute_runtime
from gpu_judge.runtimes.model_solutions import model_solution_for
from gpu_judge.runtimes.triton_compat import compile_triton_source
from gpu_judge.runtimes.triton_solutions import triton_solution_for


MUST_REWRITE_TASKS = {
    "reduce_sum", "reduce_max", "dot_product", "histogram", "count_matches",
    "inclusive_scan", "exclusive_scan", "stream_compaction", "parallel_sort",
    "top_k", "sliding_attention", "monte_carlo_circle", "mean_squared_error",
    "sampled_integral", "count_grid_value", "count_volume_value", "range_sum_1d",
    "range_sum_2d", "range_sum_3d", "fixed_window_max_sum", "fp16_dot",
    "nucleus_filter", "segmented_exclusive_scan", "merge_sorted_buffers",
    "decimal_digit_adder", "dft2d", "swiglu_mlp", "low_rank_adapter",
    "ppo_clipped_objective", "unsigned_radix_sort", "fft1d",
    "grid_shortest_path", "kernelized_attention", "transformer_residual_block",
    "gated_transformer_block",
}

LOCALLY_EXECUTABLE_SHOULD_REWRITES = {
    "dense_attention", "causal_attention", "alibi_attention",
    "decayed_causal_attention", "grouped_query_attention",
    "quantized_cache_attention", "sink_augmented_attention",
    "multihead_attention", "multihead_cross_attention",
    "least_squares_fit", "feature_batch_norm", "sparse_dense_product",
    "linear_recurrence", "selective_state_scan", "gae_reverse_scan",
    "all_pairs_paths",
}

NATIVE_DENSE_SHOULD_REWRITES = {
    "matrix_multiply", "affine_projection", "batched_matmul", "integer_matrix_power",
    "fp16_batched_matmul", "int4_weight_matmul", "attention_value_backward",
}


class AuthoredTritonSolutionTests(unittest.TestCase):
    def test_native_dense_should_rewrites_use_two_dimensional_dot_tiles(self) -> None:
        self.assertEqual(len(NATIVE_DENSE_SHOULD_REWRITES), 7)
        for task_id in NATIVE_DENSE_SHOULD_REWRITES:
            source = triton_solution_for(task_id)
            assert source is not None
            with self.subTest(task=task_id):
                compiled = compile_triton_source(source)
                self.assertTrue(compiled.has_orchestrator)
                self.assertIn("tl.dot", source)
                self.assertIn("[:, None]", source)
                self.assertIn("[None, :]", source)
                self.assertNotIn("KF_SCALAR_MODEL", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)

    def test_int8_matmul_uses_native_valid_generic_fallback(self) -> None:
        self.assertIsNone(triton_solution_for("int8_matmul"))
        source = model_solution_for("int8_matmul", "triton")
        compile_triton_source(source)
        self.assertIn("KF_SCALAR_MODEL", source)
        self.assertNotIn("tl.dot", source)

    def test_locally_executable_should_rewrites_are_structural_and_correct(self) -> None:
        self.assertEqual(len(LOCALLY_EXECUTABLE_SHOULD_REWRITES), 16)
        for task_id in LOCALLY_EXECUTABLE_SHOULD_REWRITES:
            source = triton_solution_for(task_id)
            assert source is not None
            with self.subTest(task=task_id):
                self.assertIn("def solve(buffers, params):", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)
                result = execute_runtime(task_id, source, "triton")
                self.assertTrue(result["success"], result)

    def test_attention_should_rewrites_use_native_static_loop_bounds(self) -> None:
        for task_id in {
            "dense_attention", "causal_attention", "alibi_attention",
            "decayed_causal_attention", "grouped_query_attention",
            "quantized_cache_attention", "sink_augmented_attention",
            "multihead_attention", "multihead_cross_attention",
        }:
            source = triton_solution_for(task_id)
            assert source is not None
            with self.subTest(task=task_id):
                self.assertIn("tl.static_range", source)
                self.assertNotIn("for key in range", source)

    def test_must_rewrite_catalog_is_complete_and_performance_candidate(self) -> None:
        self.assertEqual(len(MUST_REWRITE_TASKS), 35)
        for task_id in MUST_REWRITE_TASKS:
            source = triton_solution_for(task_id)
            assert source is not None
            with self.subTest(task=task_id):
                compiled = compile_triton_source(source)
                self.assertTrue(compiled.has_orchestrator)
                self.assertTrue(compiled.kernels)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)
                self.assertNotIn("KF_SINGLE_PROGRAM", source)

    def test_native_merge_regression_uses_asymmetric_duplicate_ranks(self) -> None:
        source = triton_solution_for("merge_sorted_buffers")
        assert source is not None
        self.assertIn("A precedes B for equal keys", source)
        self.assertIn("UPPER_BOUND=False", source)
        self.assertIn("UPPER_BOUND=True", source)
        result = execute_runtime("merge_sorted_buffers", source, "triton")
        self.assertTrue(result["success"], result)

    def test_native_grid_frontier_store_uses_block_shaped_counter_pointers(self) -> None:
        source = triton_solution_for("grid_shortest_path")
        assert source is not None
        self.assertIn("counter_pointers = counts + 1 + tl.zeros((BLOCK,), tl.int32)", source)
        self.assertIn("tl.store(next_frontier + positions, neighbors", source)
        result = execute_runtime("grid_shortest_path", source, "triton")
        self.assertTrue(result["success"], result)

    def test_every_authored_override_passes_local_compatibility_cases(self) -> None:
        authored = 0
        for spec in _SPECS:
            source = triton_solution_for(spec.id)
            if source is None or spec.id in NATIVE_DENSE_SHOULD_REWRITES:
                continue
            authored += 1
            with self.subTest(task=spec.id):
                result = execute_runtime(spec.id, source, "triton")
                self.assertTrue(result["success"], result)
        self.assertGreaterEqual(authored, 30)

    def test_authored_modules_use_explicit_orchestration_and_jit_helpers(self) -> None:
        for spec in _SPECS:
            source = triton_solution_for(spec.id)
            if source is None:
                continue
            with self.subTest(task=spec.id):
                compiled = compile_triton_source(source)
                self.assertTrue(compiled.has_orchestrator)
                self.assertTrue(compiled.kernels)
                self.assertIn("def solve(buffers, params):", source)

    def test_jit_helpers_do_not_retain_python_container_algorithms(self) -> None:
        forbidden_nodes = (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp, ast.Lambda)
        forbidden_calls = {"sorted", "set", "reversed", "enumerate"}
        forbidden_methods = {"append", "add"}
        for spec in _SPECS:
            source = triton_solution_for(spec.id)
            if source is None:
                continue
            tree = ast.parse(source)
            for function in (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.decorator_list):
                with self.subTest(task=spec.id, helper=function.name):
                    self.assertFalse(any(isinstance(node, forbidden_nodes) for node in ast.walk(function)))
                    self.assertFalse(
                        any(
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Name)
                            and node.func.id in forbidden_calls
                            for node in ast.walk(function)
                        )
                    )
                    self.assertFalse(
                        any(
                            isinstance(node, ast.Call)
                            and isinstance(node.func, ast.Attribute)
                            and node.func.attr in forbidden_methods
                            for node in ast.walk(function)
                        )
                    )

    def test_high_impact_families_use_native_triton_primitives(self) -> None:
        expected = {
            "row_softmax": ("tl.max", "tl.sum", "tl.arange"),
            "layer_norm": ("tl.sum", "tl.arange"),
            "stream_compaction": ("tl.cumsum", "tl.sum"),
            "segmented_exclusive_scan": ("tl.associative_scan",),
            "dense_attention": ("tl.sum", "tl.static_range"),
            "parallel_sort": ("bitonic_stage_kernel", "buffers.scratch"),
            "expert_router": ("tl.argmax", "router_normalize_kernel"),
            "bfs_edge_relaxation": ("tl.atomic_min",),
        }
        for task_id, fragments in expected.items():
            source = triton_solution_for(task_id)
            assert source is not None
            with self.subTest(task=task_id):
                for fragment in fragments:
                    self.assertIn(fragment, source)

    def test_static_ranges_never_depend_on_runtime_loads_or_program_ids(self) -> None:
        for spec in _SPECS:
            source = triton_solution_for(spec.id)
            if source is None:
                continue
            tree = ast.parse(source)
            for call in (
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "tl"
                and node.func.attr == "static_range"
            ):
                rendered = ast.unparse(call)
                with self.subTest(task=spec.id, call=rendered):
                    self.assertNotIn("tl.load", rendered)
                    self.assertNotIn("tl.program_id", rendered)

    def test_non_baseline_families_are_explicitly_marked(self) -> None:
        teaching_tasks = {
            "sparse_matvec",
        }
        for task_id in teaching_tasks:
            source = triton_solution_for(task_id)
            assert source is not None
            with self.subTest(task=task_id):
                self.assertIn("KF_TEACHING_REFERENCE", source)

    def test_emitted_models_avoid_version_specific_math_namespaces(self) -> None:
        from gpu_judge.runtimes.model_solutions import model_solution_for

        forbidden = ("tl.tanh", "tl.pi", "tl.libdevice", "tl.math")
        for spec in _SPECS:
            source = model_solution_for(spec.id, "triton")
            with self.subTest(task=spec.id):
                for fragment in forbidden:
                    self.assertNotIn(fragment, source)
                self.assertNotIn("**", source)

    def test_layer_norm_references_use_anchor_relative_centering(self) -> None:
        expected_anchor_names = {
            "layer_norm": "offset_values",
            "transformer_residual_block": "offsets_from_anchor",
        }
        for task_id, anchor_name in expected_anchor_names.items():
            source = triton_solution_for(task_id)
            assert source is not None
            with self.subTest(task=task_id):
                self.assertIn(anchor_name, source)
                self.assertIn("constant_row", source)

    def test_authoritative_native_failures_have_authored_container_free_sources(self) -> None:
        failed_tasks = {
            "conv1d", "blur1d", "max_pool2d", "nbody_acceleration", "conv2d",
            "conv3d", "gaussian_blur2d", "integer_matrix_power",
            "feature_batch_norm", "range_sum_1d", "fixed_window_max_sum",
            "rotary_pairs", "expert_router", "swiglu_mlp", "low_rank_adapter",
            "channel_group_norm", "preference_pair_loss",
            "group_relative_objective", "gae_reverse_scan", "flocking_step",
        }
        for task_id in failed_tasks:
            source = triton_solution_for(task_id)
            assert source is not None
            tree = ast.parse(source)
            with self.subTest(task=task_id):
                self.assertNotIn("tl.topk", source)
                self.assertNotIn("tl.log1p", source)
                self.assertNotIn("**", source)
                self.assertFalse(any(isinstance(node, ast.Continue) for node in ast.walk(tree)))
                self.assertFalse(
                    any(isinstance(node, ast.Compare) and len(node.ops) > 1 for node in ast.walk(tree))
                )
                for function in (
                    node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.decorator_list
                ):
                    self.assertFalse(
                        any(isinstance(node, (ast.List, ast.ListComp, ast.GeneratorExp)) for node in ast.walk(function))
                    )

    def test_matrix_power_uses_binary_exponentiation_and_runner_scratch(self) -> None:
        source = triton_solution_for("integer_matrix_power")
        assert source is not None
        self.assertIn('buffers.scratch(count, like="matrix")', source)
        self.assertIn("while exponent > 0:", source)
        self.assertIn("exponent //= 2", source)
        self.assertIn("matmul_kernel", source)
        self.assertNotIn('range(params["exponent"])', source)
        self.assertNotIn("KF_TEACHING_REFERENCE", source)


if __name__ == "__main__":
    unittest.main()
