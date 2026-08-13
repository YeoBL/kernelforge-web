from __future__ import annotations

import unittest
import re
from types import SimpleNamespace
from unittest import mock

from gpu_judge.engine import _SPECS_BY_ID, _make_cases
from gpu_judge.runtimes.mojo_optimized_solutions import (
    BLOCK_SIZE,
    MOJO_OPTIMIZED_SOLUTIONS,
    MOJO_TEACHING_REFERENCE_TASKS,
    optimized_mojo_solution,
)
from gpu_judge.runtimes.model_solutions import model_solution_for
from gpu_judge.runtimes.registry import execute_runtime
from gpu_judge.runtimes.mojo_native import (
    _compiler_output,
    _failure_phase,
    _harness,
    _process_text,
    execute_native_mojo,
    validate_mojo_source,
)


REDUCTIONS = {
    "reduce_sum",
    "reduce_max",
    "dot_product",
    "count_matches",
    "count_grid_value",
    "count_volume_value",
    "mean_squared_error",
    "sampled_integral",
    "fp16_dot",
    "monte_carlo_circle",
    "ppo_clipped_objective",
}

ROW_REDUCTIONS = {
    "row_softmax",
    "layer_norm",
    "rms_norm",
    "residual_rms_fusion",
    "categorical_nll",
    "channel_group_norm",
}

ATTENTIONS = {
    "dense_attention",
    "causal_attention",
    "sliding_attention",
    "alibi_attention",
    "decayed_causal_attention",
    "sink_augmented_attention",
    "grouped_query_attention",
    "multihead_attention",
    "multihead_cross_attention",
    "quantized_cache_attention",
    "kernelized_attention",
}

STAGED_AND_CONTAINER_FREE = {
    "stream_compaction",
    "max_pool2d",
    "least_squares_fit",
    "integer_matrix_power",
    "feature_batch_norm",
    "range_sum_1d",
    "fixed_window_max_sum",
    "nucleus_filter",
    "expert_router",
    "segmented_exclusive_scan",
    "swiglu_mlp",
    "low_rank_adapter",
    "group_relative_objective",
    "flocking_step",
    "all_pairs_paths",
    "transformer_residual_block",
    "gated_transformer_block",
    "gae_reverse_scan",
    "fft1d",
}

NATIVE_FAILURE_REPLACEMENTS = {
    "tanh_kernel",
    "gelu_kernel",
    "rgb_grayscale",
    "kmeans_assignment",
    "iterated_hash",
    "affine_projection",
    "geglu_gate",
    "int8_matmul",
    "nearest_point",
    "range_sum_2d",
    "range_sum_3d",
    "rotary_pairs",
    "groupwise_dequant",
    "decimal_digit_adder",
    "dft2d",
    "int4_weight_matmul",
}

MUST_REWRITE_REPLACEMENTS = {
    "parallel_sort",
    "top_k",
    "sliding_attention",
    "merge_sorted_buffers",
    "dft2d",
    "unsigned_radix_sort",
    "fft1d",
    "grid_shortest_path",
    "kernelized_attention",
}

SECOND_REVIEW_REWRITES = {
    "reduce_sum", "reduce_max", "dot_product", "histogram", "count_matches",
    "stream_compaction", "dense_attention", "causal_attention",
    "monte_carlo_circle", "bfs_edge_relaxation", "mean_squared_error",
    "least_squares_fit", "sampled_integral", "count_grid_value",
    "count_volume_value", "range_sum_1d", "range_sum_2d", "range_sum_3d",
    "fixed_window_max_sum", "alibi_attention", "fp16_dot", "nucleus_filter",
    "segmented_exclusive_scan", "linear_recurrence",
    "decayed_causal_attention", "selective_state_scan",
    "quantized_cache_attention", "ppo_clipped_objective",
    "gae_reverse_scan", "sink_augmented_attention", "multihead_attention",
    "multihead_cross_attention",
}

SECOND_REVIEW_TUNABLES = {
    "inclusive_scan", "exclusive_scan", "row_softmax", "layer_norm",
    "rms_norm", "kmeans_assignment", "nbody_acceleration", "conv2d", "conv3d",
    "gaussian_blur2d", "nearest_point", "grouped_query_attention",
    "residual_rms_fusion", "channel_group_norm", "attention_value_backward",
    "flocking_step", "matrix_transpose", "matrix_vector", "matrix_multiply",
    "affine_projection", "batched_matmul", "int8_matmul",
    "logistic_predictions", "integer_matrix_power", "feature_batch_norm",
    "fp16_batched_matmul", "expert_router", "int4_weight_matmul",
    "swiglu_mlp", "low_rank_adapter",
}

STREAMING_ATTENTIONS = {
    "dense_attention", "causal_attention", "alibi_attention",
    "decayed_causal_attention", "sink_augmented_attention",
    "multihead_attention", "multihead_cross_attention",
    "quantized_cache_attention", "grouped_query_attention",
}


class MojoOptimizedSolutionTests(unittest.TestCase):
    def test_native_contract_allows_multiple_arbitrarily_named_gpu_helpers(self) -> None:
        source = """
def stage_one(output):
    pass

def finish(output):
    pass

def solve(ctx, output) raises:
    ctx.enqueue_function[stage_one](output, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    ctx.enqueue_function[finish](output, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
"""
        validate_mojo_source(source)

    def test_catalog_covers_cooperative_families(self) -> None:
        expected = REDUCTIONS | ROW_REDUCTIONS | {
            "histogram",
            "inclusive_scan",
            "exclusive_scan",
        } | ATTENTIONS | STAGED_AND_CONTAINER_FREE | NATIVE_FAILURE_REPLACEMENTS | MUST_REWRITE_REPLACEMENTS | {
            "bfs_edge_relaxation", "linear_recurrence", "selective_state_scan"
        }
        self.assertEqual(set(MOJO_OPTIMIZED_SOLUTIONS), expected)
        self.assertEqual(BLOCK_SIZE, 256)
        self.assertIsNone(optimized_mojo_solution("vector_add"))

    def test_each_override_is_a_native_mojo_submission(self) -> None:
        forbidden_compatibility_patterns = (
            "class WorkItem",
            "def atomic_add",
            "sorted(",
            "set(",
            "exec(",
        )
        for task_id, source in MOJO_OPTIMIZED_SOLUTIONS.items():
            with self.subTest(task=task_id):
                self.assertIn("def kernel(", source)
                self.assertIn("def solve(", source)
                self.assertIn("block_dim=(BLOCK_SIZE, 1, 1)", source)
                for pattern in forbidden_compatibility_patterns:
                    self.assertNotIn(pattern, source)

    def test_public_model_solution_uses_the_authored_override(self) -> None:
        for task_id, source in MOJO_OPTIMIZED_SOLUTIONS.items():
            with self.subTest(task=task_id):
                self.assertEqual(model_solution_for(task_id, "mojo"), source)

    def test_reductions_use_a_real_block_collective(self) -> None:
        for task_id in REDUCTIONS:
            with self.subTest(task=task_id):
                source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
                self.assertIn("from std.gpu.primitives import block", source)
                collective = "block.max" if task_id == "reduce_max" else "block.sum"
                self.assertIn(collective, source)
                self.assertIn("ITEMS_PER_THREAD", source)
                self.assertIn("partials", source)
                self.assertEqual(source.count("ctx.enqueue_function["), 2)
                self.assertIn("grid_dim=(1, 1, 1)", source)

    def test_histogram_uses_block_partials_without_global_atomics(self) -> None:
        source = MOJO_OPTIMIZED_SOLUTIONS["histogram"]
        self.assertIn("block.sum", source)
        self.assertIn("partials", source)
        self.assertEqual(source.count("ctx.enqueue_function["), 2)
        self.assertNotIn("Atomic", source)

    def test_scans_use_three_ordered_launches_and_scratch_storage(self) -> None:
        for task_id in ("inclusive_scan", "exclusive_scan"):
            with self.subTest(task=task_id):
                source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
                self.assertIn("block.prefix_sum", source)
                self.assertIn("enqueue_create_buffer[DType.int32]", source)
                self.assertEqual(source.count("ctx.enqueue_function["), 3)
                self.assertIn("ctx.synchronize()", source)
                self.assertIn("def scan_block_totals(", source)
                self.assertIn("def add_block_offsets(", source)

    def test_row_statistics_assign_one_block_per_domain(self) -> None:
        for task_id in ROW_REDUCTIONS:
            with self.subTest(task=task_id):
                source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
                self.assertIn("from std.gpu.primitives import block", source)
                self.assertIn("block.sum", source)
                if task_id == "channel_group_norm":
                    self.assertIn("grid_dim=(batch * groups, 1, 1)", source)
                else:
                    self.assertIn("grid_dim=(rows, 1, 1)", source)

    def test_normalization_uses_floating_point_divisors(self) -> None:
        for task_id in (
            "layer_norm",
            "rms_norm",
            "residual_rms_fusion",
            "channel_group_norm",
        ):
            with self.subTest(task=task_id):
                source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
                self.assertIn("Float32(", source)
                self.assertNotIn("sqrt(cols)", source)
                self.assertNotIn("sqrt(value_count)", source)

    def test_all_model_sources_avoid_python_device_containers(self) -> None:
        forbidden = {
            "empty list": r"= \[\]",
            "list comprehension": r"\[[^\n]*\bfor\b[^\n]*\]",
            "generator reduction": r"\b(?:sum|max|min)\([^\n]*\bfor\b",
            "Python sort": r"\bsorted\(",
            "Python set": r"\bset\(",
            "list append": r"\.append\(",
            "Python reverse iterator": r"\breversed\(",
            "Python lambda": r"\blambda\b",
        }
        for task_id in _SPECS_BY_ID:
            source = model_solution_for(task_id, "mojo")
            for label, pattern in forbidden.items():
                with self.subTest(task=task_id, construct=label):
                    self.assertIsNone(re.search(pattern, source), source)

    def test_attention_is_staged_and_scales_in_float(self) -> None:
        for task_id in ATTENTIONS:
            with self.subTest(task=task_id):
                source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
                if task_id in STREAMING_ATTENTIONS:
                    self.assertIn("from std.gpu.primitives import block", source)
                    self.assertIn("block.sum", source)
                    self.assertIn("feature_tiles", source)
                    self.assertNotIn("enqueue_create_buffer", source)
                    self.assertEqual(source.count("ctx.enqueue_function["), 1)
                elif task_id == "sliding_attention":
                    self.assertIn("query_index - window", source)
                    self.assertIn("query_index + window", source)
                    self.assertIn("enqueue_create_buffer[DType.float32]", source)
                    self.assertEqual(source.count("ctx.enqueue_function["), 2)
                else:
                    self.assertIn("enqueue_create_buffer[DType.float32]", source)
                    self.assertGreaterEqual(source.count("ctx.enqueue_function["), 2)
                if task_id != "kernelized_attention":
                    self.assertIn("sqrt(Float32(dim))", source)
                    self.assertNotRegex(source, r"sqrt\((?:parameter_)?dim\)")

    def test_second_review_rewrites_expose_expected_gpu_structure(self) -> None:
        for task_id in SECOND_REVIEW_REWRITES:
            with self.subTest(task=task_id):
                source = model_solution_for(task_id, "mojo")
                self.assertIn("comptime BLOCK_SIZE =", source)
                self.assertNotIn("KF_TEACHING_REFERENCE", source)
        for task_id in ("linear_recurrence", "selective_state_scan", "gae_reverse_scan"):
            source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
            self.assertIn("def combine(", source)
            self.assertIn("while offset < length:", source)
        self.assertIn("compare_exchange", MOJO_OPTIMIZED_SOLUTIONS["bfs_edge_relaxation"])
        self.assertIn("while width < n:", MOJO_OPTIMIZED_SOLUTIONS["nucleus_filter"])
        self.assertIn("def scan_tiles(", MOJO_OPTIMIZED_SOLUTIONS["segmented_exclusive_scan"])
        self.assertIn("prefix[start + width] - prefix[start]", MOJO_OPTIMIZED_SOLUTIONS["fixed_window_max_sum"])

    def test_second_review_tunables_are_visible_in_displayed_source(self) -> None:
        named = re.compile(r"(?m)^comptime (?:BLOCK_SIZE|TILE_[MNK]|NUM_WARPS) =")
        for task_id in SECOND_REVIEW_TUNABLES:
            with self.subTest(task=task_id):
                self.assertRegex(model_solution_for(task_id, "mojo"), named)

    def test_staged_algorithms_have_explicit_scratch_or_native_loops(self) -> None:
        multiple_launch = {
            "stream_compaction",
            "integer_matrix_power",
            "swiglu_mlp",
            "low_rank_adapter",
            "transformer_residual_block",
            "gated_transformer_block",
        }
        for task_id in multiple_launch:
            with self.subTest(task=task_id):
                source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
                self.assertIn("enqueue_create_buffer", source)
                self.assertGreaterEqual(source.count("ctx.enqueue_function["), 2)
                self.assertIn("ctx.synchronize()", source)

    def test_all_pairs_paths_uses_one_in_place_launch_per_phase(self) -> None:
        source = MOJO_OPTIMIZED_SOLUTIONS["all_pairs_paths"]
        self.assertIn("for middle in range(n):", source)
        self.assertIn("ctx.enqueue_function[relax](output, n, middle", source)
        self.assertNotIn("enqueue_create_buffer", source)
        self.assertNotIn("ctx.synchronize()", source)

    def test_matrix_power_uses_binary_exponentiation_on_gpu_buffers(self) -> None:
        source = MOJO_OPTIMIZED_SOLUTIONS["integer_matrix_power"]
        self.assertIn("while remaining > 0:", source)
        self.assertIn("if remaining % 2 == 1:", source)
        self.assertIn("remaining = remaining // 2", source)
        self.assertIn("enqueue_create_buffer[DType.float32](count)", source)
        self.assertEqual(
            source.count("enqueue_create_buffer[DType.float32](count)"), 3
        )
        self.assertIn("ctx.enqueue_function[multiply](base_a, base_a, base_b", source)
        self.assertIn("ctx.enqueue_function[multiply](base_b, base_b, base_a", source)
        self.assertNotIn("for _ in range(exponent):", source)
        self.assertIn("at most two matrix products per exponent bit", source)

    def test_fft_uses_supported_phase_math_and_precise_accumulation(self) -> None:
        source = MOJO_OPTIMIZED_SOLUTIONS["fft1d"]
        self.assertIn("var angle = -Float32", source)
        self.assertNotIn("cos(Float64", source)
        self.assertNotIn("sin(Float64", source)
        self.assertIn("abs(cosine) < Float32(0.000001)", source)
        self.assertIn("abs(sine) < Float32(0.000001)", source)
        self.assertIn("var real_total = Float64", source)
        self.assertIn("out_real[frequency] = Float32(real_total)", source)
        self.assertIn("def bit_reverse(", source)
        self.assertIn("while width <= n:", source)
        self.assertIn("def direct_spectrum(", source)

    def test_contract_rewrites_have_the_advertised_algorithm_class(self) -> None:
        for task_id in ("parallel_sort", "top_k", "unsigned_radix_sort"):
            source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
            self.assertIn("block.prefix_sum", source)
            self.assertIn("for bit_index in range(1, 32):", source)
            self.assertNotIn("for candidate in range", source)
            self.assertNotIn("for other in range", source)
        self.assertIn(
            "emit_topk", MOJO_OPTIMIZED_SOLUTIONS["top_k"]
        )

        merge = MOJO_OPTIMIZED_SOLUTIONS["merge_sorted_buffers"]
        self.assertIn("while low < high:", merge)
        self.assertIn("var b_count = global_index - a_count", merge)
        self.assertNotIn("for candidate in range", merge)

        sliding = MOJO_OPTIMIZED_SOLUTIONS["sliding_attention"]
        self.assertIn("var first_key = max(0, query_index - window)", sliding)
        self.assertIn("var last_key = min(seq - 1, query_index + window)", sliding)
        self.assertNotIn("seq * seq", sliding)
        self.assertIn("var score_count = seq * score_width", sliding)
        self.assertIn("def compute_window_scores(", sliding)
        self.assertEqual(sliding.count("ctx.enqueue_function["), 2)

        linear = MOJO_OPTIMIZED_SOLUTIONS["kernelized_attention"]
        self.assertIn("def build_statistics(", linear)
        self.assertIn("dim * (value_dim + 1)", linear)
        self.assertNotIn("seq * seq", linear)

        dft = MOJO_OPTIMIZED_SOLUTIONS["dft2d"]
        self.assertIn("def transform_rows(", dft)
        self.assertEqual(dft.count("ctx.enqueue_function["), 2)
        self.assertIn("O(rows*cols*(rows+cols))", dft)

        grid = MOJO_OPTIMIZED_SOLUTIONS["grid_shortest_path"]
        self.assertIn("from std.atomic import Atomic", grid)
        self.assertIn("compare_exchange", grid)
        self.assertIn("fetch_add", grid)
        self.assertIn("while frontier_count > 0:", grid)
        self.assertIn("O(vertices + edges)", grid)
        self.assertNotIn("for _ in range(count):", grid)
        self.assertIn("block_dim=(BLOCK_SIZE, 1, 1)", grid)

        for task_id in MUST_REWRITE_REPLACEMENTS:
            self.assertNotIn(task_id, MOJO_TEACHING_REFERENCE_TASKS)
            self.assertNotIn(
                "KF_TEACHING_REFERENCE", MOJO_OPTIMIZED_SOLUTIONS[task_id]
            )

    def test_contract_rewrites_pass_all_local_reference_cases(self) -> None:
        # The compatibility runner checks integration and the shared 30-case
        # contracts; native GPU compilation remains a separate cloud canary.
        for task_id in MUST_REWRITE_REPLACEMENTS:
            with self.subTest(task=task_id):
                result = execute_runtime(
                    task_id, MOJO_OPTIMIZED_SOLUTIONS[task_id], "mojo"
                )
                self.assertTrue(result["success"], result)
                self.assertEqual((result["passed"], result["total"]), (30, 30))

    def test_transformer_gelu_avoids_unsupported_ptx_tanh(self) -> None:
        source = MOJO_OPTIMIZED_SOLUTIONS["transformer_residual_block"]
        self.assertNotIn("tanh(", source)
        self.assertNotIn("import sqrt, tanh", source)
        self.assertIn("exp(-Float32(2.0) * abs(gelu_argument))", source)

    def test_native_failure_replacements_use_explicit_gpu_safe_types(self) -> None:
        for task_id in ("tanh_kernel", "gelu_kernel", "geglu_gate"):
            source = MOJO_OPTIMIZED_SOLUTIONS[task_id]
            self.assertNotIn("tanh(", source)
            self.assertIn("exp(-Float32(2.0) * abs(", source)
        self.assertIn("Float32(rgb[base])", MOJO_OPTIMIZED_SOLUTIONS["rgb_grayscale"])
        self.assertIn("var accumulator = Int32(0)", MOJO_OPTIMIZED_SOLUTIONS["int8_matmul"])
        self.assertIn("Float32(signed_weight)", MOJO_OPTIMIZED_SOLUTIONS["int4_weight_matmul"])
        self.assertIn("Float32.MAX_FINITE", MOJO_OPTIMIZED_SOLUTIONS["nearest_point"])
        self.assertIn("block.sum", MOJO_OPTIMIZED_SOLUTIONS["range_sum_3d"])
        self.assertIn("var angle = -Float32", MOJO_OPTIMIZED_SOLUTIONS["dft2d"])
        reduce_harness = _harness(
            "reduce_max", _make_cases(_SPECS_BY_ID["reduce_max"])[:1]
        )
        self.assertIn("Float32.MIN_FINITE", reduce_harness)
        self.assertNotIn("Float32.inf", reduce_harness)

    def test_native_harness_batches_buffer_allocation_synchronization(self) -> None:
        cases = _make_cases(_SPECS_BY_ID["grouped_query_attention"])[:2]
        harness = _harness("grouped_query_attention", cases)
        # One shared sync makes reusable allocations host-visible, followed by
        # one output sync per case. Previously every pointer had two fresh
        # declarations and its own device sync in every case.
        self.assertEqual(harness.count("ctx.synchronize()"), 1 + len(cases))
        self.assertEqual(harness.count("enqueue_create_buffer"), 4)
        self.assertNotIn("h_0_q", harness)
        self.assertIn("h_q", harness)
        self.assertIn("for output_0_out in range(", harness)
        self.assertIn('print("KFOUT", 0, "out", output_0_out', harness)

    def test_native_failure_diagnostics_preserve_phase_and_output(self) -> None:
        stderr = "submission.mojo:12: error: failed to run the pass manager"
        self.assertEqual(_failure_phase(stderr), "compilation")
        self.assertEqual(_failure_phase("device trap"), "execution")
        self.assertEqual(
            _failure_phase("", timed_out=True), "compile_or_execute_timeout"
        )
        self.assertEqual(_process_text(b"compiler bytes"), "compiler bytes")
        self.assertEqual(
            _compiler_output("host output", stderr),
            "host output\n" + stderr,
        )

        case = _make_cases(_SPECS_BY_ID["fft1d"])[:1]
        failed = SimpleNamespace(
            returncode=1,
            stdout="compiler stdout",
            stderr=stderr,
        )
        with mock.patch("subprocess.run", return_value=failed):
            result = execute_native_mojo(
                "fft1d", MOJO_OPTIMIZED_SOLUTIONS["fft1d"], case
            )
        self.assertEqual(result["failure_phase"], "compilation")
        self.assertIn(stderr, result["compiler_output"])
        self.assertEqual(result["stderr"], stderr)

    def test_non_performance_references_are_explicitly_marked(self) -> None:
        for task_id in MOJO_TEACHING_REFERENCE_TASKS:
            with self.subTest(task=task_id):
                self.assertIn(
                    "KF_TEACHING_REFERENCE",
                    model_solution_for(task_id, "mojo"),
                )


if __name__ == "__main__":
    unittest.main()
