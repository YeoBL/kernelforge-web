from __future__ import annotations

import unittest

from gpu_judge import list_gpu_tasks
from gpu_judge.runtimes.cuda_emulator import execute_cuda_code
from gpu_judge.runtimes.cuda_native import _validate_native_source, build_native_translation_unit
from gpu_judge.runtimes.cuda_solutions import NATIVE_ORCHESTRATED_OPERATIONS, model_cuda_code
from gpu_judge.engine import _SPECS_BY_ID, _make_cases


class CudaModelSolutionTests(unittest.TestCase):
    MUST_REWRITE_TASKS = (
        "feature_batch_norm", "count_grid_value", "count_volume_value",
        "range_sum_1d", "range_sum_2d", "range_sum_3d", "fixed_window_max_sum",
        "alibi_attention", "nucleus_filter", "expert_router",
        "segmented_exclusive_scan", "merge_sorted_buffers", "decimal_digit_adder",
        "grouped_query_attention", "linear_recurrence", "residual_rms_fusion",
        "swiglu_mlp", "low_rank_adapter", "decayed_causal_attention",
        "selective_state_scan", "quantized_cache_attention", "channel_group_norm",
        "ppo_clipped_objective", "group_relative_objective", "gae_reverse_scan",
        "sink_augmented_attention", "multihead_attention", "multihead_cross_attention",
    )

    def test_must_rewrite_cuda_sources_build_native_harnesses(self):
        self.assertEqual(len(self.MUST_REWRITE_TASKS), 28)
        for task_id in self.MUST_REWRITE_TASKS:
            with self.subTest(task=task_id):
                source = model_cuda_code(task_id)
                self.assertIn(_SPECS_BY_ID[task_id].operation, NATIVE_ORCHESTRATED_OPERATIONS)
                _validate_native_source(source)
                unit = build_native_translation_unit(source, _make_cases(_SPECS_BY_ID[task_id]), task_id)
                self.assertIn("extern \"C\" void solve", unit)

    def test_rewritten_cuda_sources_expose_parallel_structure(self):
        markers = {
            "fixed_window_max_sum": "thrust::inclusive_scan",
            "nucleus_filter": "thrust::stable_sort_by_key",
            "expert_router": "for(int rank=0;rank<topk",
            "segmented_exclusive_scan": "exclusive_scan_by_key",
            "merge_sorted_buffers": "thrust::merge",
            "decimal_digit_adder": "propagate[1024]",
            "multihead_attention": "make_scores",
            "swiglu_mlp": "__global__ void activate",
            "low_rank_adapter": "__global__ void project",
        }
        for task_id, marker in markers.items():
            with self.subTest(task=task_id):
                self.assertIn(marker, model_cuda_code(task_id))

    def test_exclusive_scan_uses_declared_scratch_intermediate(self):
        source = model_cuda_code("exclusive_scan")

        self.assertIn("int* output = scratch;", source)
        self.assertIn(">(scratch, out, n);", source)
        self.assertNotIn("inclusive_values", source)
        _validate_native_source(source)

    def test_every_cuda_solution_passes(self):
        supported = list_gpu_tasks()
        self.assertEqual(len(supported), 110)

        for task in supported:
            with self.subTest(task=task["id"], difficulty=task["difficulty"]):
                source = model_cuda_code(task["id"])
                self.assertTrue(source)
                if _SPECS_BY_ID[task["id"]].operation in NATIVE_ORCHESTRATED_OPERATIONS:
                    self.assertGreaterEqual(source.count("__global__ void"), 1)
                    self.assertGreaterEqual(source.count("<<<"), 1)
                    _validate_native_source(source)
                    continue
                result = execute_cuda_code(task["id"], source)
                self.assertTrue(result["success"], result)

    def test_hard_cuda_solutions_are_available(self):
        for task in list_gpu_tasks():
            if task["difficulty"] == "Hard":
                with self.subTest(task=task["id"]):
                    self.assertTrue(model_cuda_code(task["id"]))


if __name__ == "__main__":
    unittest.main()
