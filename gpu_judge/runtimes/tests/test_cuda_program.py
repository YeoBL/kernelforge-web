from __future__ import annotations

import unittest

from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.engine import _SPECS_BY_ID, _make_cases
from gpu_judge.runtimes.cuda_emulator import (
    cuda_solve_code,
    execute_cuda_code,
    parse_cuda_program,
    runtime_status,
    starter_cuda_code,
)
from gpu_judge.runtimes.cuda_solutions import (
    cuda_reference_complexity,
    model_cuda_code,
)
from gpu_judge.performance import covered_operations, performance_spec
from gpu_judge.task_contracts import COMPUTATION_RULES, _mathify_inline_code


class CudaProgramTests(unittest.TestCase):
    def test_double_reviewed_difficulty_labels(self):
        counts = {difficulty: 0 for difficulty in ("Easy", "Medium", "Hard")}
        for spec in _SPECS_BY_ID.values():
            counts[spec.difficulty] += 1
        self.assertEqual(counts, {"Easy": 48, "Medium": 44, "Hard": 18})
        self.assertEqual(_SPECS_BY_ID["dot_product"].difficulty, "Easy")
        self.assertEqual(_SPECS_BY_ID["matrix_multiply"].difficulty, "Medium")
        self.assertEqual(_SPECS_BY_ID["integer_matrix_power"].difficulty, "Hard")

    def test_region_reductions_use_scalar_launches_even_when_ranges_start_at_zero(self):
        for task_id in ("range_sum_2d", "range_sum_3d"):
            with self.subTest(task_id=task_id):
                solve = cuda_solve_code(task_id)
                self.assertIn("(1 + threads_per_block.x - 1)", solve)
                self.assertIn("(1 + threads_per_block.y - 1)", solve)
                self.assertIn("(1 + threads_per_block.z - 1)", solve)

    def test_every_problem_exposes_thirty_cases_and_explicit_constraints(self):
        for task in list_gpu_tasks():
            with self.subTest(task=task["id"]):
                self.assertEqual(task["test_count"], 30)
                details = get_gpu_task(task["id"])
                assert details is not None
                self.assertIn("## Implementation Requirements", details["description"])
                self.assertIn("## Required Computation", details["description"])
                self.assertIn("## Constraints", details["description"])
                self.assertIn("1{,}024", details["description"])
                self.assertIn("## Performance Contract", details["description"])
                self.assertIn("Expected total work", details["description"])
                self.assertIn("$\\mathcal{O}", details["description"])

                cases = _make_cases(_SPECS_BY_ID[task["id"]])
                self.assertEqual(len({case["name"] for case in cases}), 30)
                self.assertEqual(len({case["purpose"] for case in cases}), 15)

    def test_matrix_examples_use_one_consistent_logical_format(self):
        for task_id in ("matrix_multiply", "batched_matmul", "integer_matrix_power"):
            with self.subTest(task_id=task_id):
                details = get_gpu_task(task_id)
                assert details is not None
                self.assertTrue(details["examples"])
                self.assertIn("logical shape", details["examples"][0]["input"])
                self.assertIn("logical shape", details["examples"][0]["output"])
                self.assertIn("row-major device buffer", details["examples"][0]["explanation"])
                self.assertIn("\\begin{bmatrix}", details["examples"][0]["input_markdown"])

        matrix_power = get_gpu_task("integer_matrix_power")
        assert matrix_power is not None
        self.assertNotIn("matrix = [", matrix_power["examples"][0]["input"])
        self.assertNotIn("for the reference implementation for the reference solution", matrix_power["description"])

    def test_every_problem_has_an_audited_computation_contract(self):
        operations = {spec.operation for spec in _SPECS_BY_ID.values()}
        self.assertEqual(set(COMPUTATION_RULES), operations)

        subtract = get_gpu_task("vector_subtract")
        assert subtract is not None
        self.assertIn("$\\mathrm{out}[i] = a[i] - b[i]$", subtract["description"])

        for task_id, spec in _SPECS_BY_ID.items():
            with self.subTest(task_id=task_id):
                rules = COMPUTATION_RULES[spec.operation]
                self.assertGreaterEqual(len(rules), 1)
                self.assertTrue(all(len(rule) >= 30 for rule in rules))
                details = get_gpu_task(task_id)
                assert details is not None
                for rule in rules:
                    self.assertIn(_mathify_inline_code(rule), details["description"])

    def test_vector_tasks_do_not_claim_a_row_major_layout(self):
        details = get_gpu_task("vector_add")
        assert details is not None
        self.assertNotIn("row-major", details["description"])
        self.assertNotIn("row-major", details["examples"][0]["explanation"])

    def test_every_operation_has_complexity_and_model_solution_annotation(self):
        operations = {spec.operation for spec in _SPECS_BY_ID.values()}
        self.assertEqual(covered_operations(), operations)
        for task_id, spec in _SPECS_BY_ID.items():
            with self.subTest(task_id=task_id):
                performance = performance_spec(spec.operation)
                self.assertGreater(performance.time_limit_ms, 0)
                self.assertIn(performance.preferred_unit, {"µs", "ms"})
                self.assertIn(
                    f"// Expected total work: {cuda_reference_complexity(spec.operation)}",
                    model_cuda_code(task_id),
                )

    def test_cuda_limits_are_per_operation_and_keep_model_clearance(self):
        limits = {
            task_id: performance_spec(spec.operation).time_limit_ms
            for task_id, spec in _SPECS_BY_ID.items()
        }
        self.assertGreater(len(set(limits.values())), 20)
        self.assertEqual(limits["vector_add"], 0.25)
        self.assertEqual(limits["dot_product"], 1.8)
        self.assertEqual(limits["parallel_sort"], 555.0)
        self.assertEqual(limits["grid_shortest_path"], 1_700.0)

    def test_cuda_starter_exposes_kernel_and_solve(self):
        source = starter_cuda_code("matrix_multiply")
        self.assertIn("__global__ void kernel", source)
        self.assertIn('extern "C" void solve', source)
        self.assertIn("dim3 threads_per_block(16, 16, 1)", source)
        self.assertIn("kernel<<<blocks_per_grid, threads_per_block>>>", source)

    def test_solve_controls_launch_and_timing_excludes_process_overhead(self):
        source = model_cuda_code("vector_copy").replace(
            "dim3 threads_per_block(128, 1, 1);",
            "dim3 threads_per_block(2, 1, 1);",
        )
        result = execute_cuda_code("vector_copy", source)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["passed"], 30)
        self.assertEqual(result["schedule_probe_count"], 2)
        simulation = result["simulation"]
        self.assertIsNotNone(simulation)
        self.assertEqual(simulation["block"], [2, 1, 1])
        self.assertEqual(simulation["grid"], [3, 1, 1])
        self.assertEqual(simulation["logical"], [6, 1, 1])
        self.assertEqual(simulation["threads_launched"], 6)
        self.assertEqual(simulation["launch_count"], 1)
        self.assertFalse(simulation["memory_trace_available"])
        cases = _make_cases(_SPECS_BY_ID["vector_copy"])
        inspector_case = max(cases, key=lambda case: len(case["expected"]["out"]))
        self.assertEqual(simulation["outputs"]["out"], inspector_case["expected"]["out"])
        self.assertGreaterEqual(result["schedule_probe_time_ms"], 0)
        self.assertGreater(result["compile_time_ms"], 0)
        self.assertGreaterEqual(result["process_time_ms"], result["total_time_ms"])
        self.assertAlmostEqual(
            result["wrapper_overhead_ms"],
            result["process_time_ms"] - result["total_time_ms"],
            places=6,
        )

    def test_fixed_shared_memory_and_reusable_barriers(self):
        source = r'''
__global__ void kernel(const float* x, float* out, int n) {
    int local = int(threadIdx.x);
    int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    __shared__ float tile[128];
    __shared__ int initialized;
    tile[local] = index < n ? x[index] : 0.0f;
    if (local == 0) initialized = 1;
    __syncthreads();
    if (index < n && initialized == 1) out[index] = tile[local];
    __syncthreads();
}

extern "C" void solve(const float* x, float* out, int n) {
    dim3 threads_per_block(128, 1, 1);
    dim3 blocks_per_grid((n + 127) / 128, 1, 1);
    kernel<<<blocks_per_grid, threads_per_block>>>(x, out, n);
    cudaDeviceSynchronize();
}
'''
        result = execute_cuda_code("vector_copy", source)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["passed"], 30)

        transformed = parse_cuda_program(source).source
        self.assertIn("kf_cuda::shared_array<float, 128>", transformed)
        self.assertIn("kf_cuda::shared_scalar<int>", transformed)
        self.assertNotIn("__shared__", transformed)

    def test_divergent_block_barrier_times_out(self):
        source = r'''
__global__ void kernel(const float* x, float* out, int n) {
    int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) {
        __syncthreads();
        out[index] = x[index];
    }
}

extern "C" void solve(const float* x, float* out, int n) {
    dim3 threads_per_block(128, 1, 1);
    dim3 blocks_per_grid((n + 127) / 128, 1, 1);
    kernel<<<blocks_per_grid, threads_per_block>>>(x, out, n);
    cudaDeviceSynchronize();
}
'''
        result = execute_cuda_code("vector_copy", source, run_timeout=0.5)
        self.assertFalse(result["success"])
        self.assertIn("timed out", result["error"])

    def test_dynamic_shared_memory_uses_third_launch_argument(self):
        source = r'''
__global__ void kernel(const float* x, float* out, int n) {
    int local = int(threadIdx.x);
    int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    extern __shared__ float tile[];
    tile[local] = index < n ? x[index] : 0.0f;
    __syncthreads();
    if (index < n) out[index] = tile[local];
}

extern "C" void solve(const float* x, float* out, int n) {
    dim3 threads_per_block(128, 1, 1);
    dim3 blocks_per_grid((n + 127) / 128, 1, 1);
    kernel<<<blocks_per_grid, threads_per_block, 128 * sizeof(float)>>>(x, out, n);
    cudaDeviceSynchronize();
}
'''
        result = execute_cuda_code("vector_copy", source)
        self.assertTrue(result["success"], result)
        transformed = parse_cuda_program(source).source
        self.assertIn("kf_cuda::dynamic_shared_array<float>", transformed)
        self.assertIn("128 * sizeof(float)", transformed)

    def test_shared_memory_is_poisoned_instead_of_zero_initialized(self):
        source = r'''
__global__ void kernel(const float* x, float* out, int n) {
    int local = int(threadIdx.x);
    int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    __shared__ float tile[128];
    if (index < n) {
        out[index] = tile[local] == 0.0f ? x[index] : 0.0f;
    }
}

extern "C" void solve(const float* x, float* out, int n) {
    dim3 threads_per_block(128, 1, 1);
    dim3 blocks_per_grid((n + 127) / 128, 1, 1);
    kernel<<<blocks_per_grid, threads_per_block>>>(x, out, n);
    cudaDeviceSynchronize();
}
'''
        result = execute_cuda_code("vector_copy", source)
        self.assertFalse(result["success"], result)

    def test_masked_warp_barrier_and_memory_fences(self):
        source = r'''
__global__ void kernel(const float* x, float* out, int n) {
    int local = int(threadIdx.x);
    int lane = local % 32;
    int warp_start = (local / 32) * 32;
    int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    __shared__ float tile[128];
    if (lane == 0) {
        for (int offset = 0; offset < 32; ++offset) {
            int source = int(blockIdx.x * blockDim.x) + warp_start + offset;
            tile[warp_start + offset] = source < n ? x[source] : 0.0f;
        }
    }
    __threadfence_block();
    __syncwarp();
    if (index < n) out[index] = tile[local];
}

extern "C" void solve(const float* x, float* out, int n) {
    dim3 threads_per_block(128, 1, 1);
    dim3 blocks_per_grid((n + 127) / 128, 1, 1);
    kernel<<<blocks_per_grid, threads_per_block>>>(x, out, n);
    cudaDeviceSynchronize();
}
'''
        result = execute_cuda_code("vector_copy", source)
        self.assertTrue(result["success"], result)

    def test_extended_integer_atomics_compile_and_basic_atomic_add_remains_correct(self):
        source = r'''
__global__ void kernel(const int* x, int* out, int n, int target) {
    int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n && x[index] == target) atomicAdd(out, 1);
    if (false) {
        atomicSub(out, 1);
        atomicAnd(out, 0xff);
        atomicOr(out, 0x10);
        atomicXor(out, 0x01);
        atomicExch(out, 0);
        atomicCAS(out, 0, 1);
    }
}

extern "C" void solve(const int* x, int* out, int n, int target) {
    dim3 threads_per_block(128, 1, 1);
    dim3 blocks_per_grid((n + 127) / 128, 1, 1);
    kernel<<<blocks_per_grid, threads_per_block>>>(x, out, n, target);
    cudaDeviceSynchronize();
}
'''
        result = execute_cuda_code("count_matches", source)
        self.assertTrue(result["success"], result)

    def test_capabilities_disclose_concurrency_and_shared_memory(self):
        supported = runtime_status()["supported"]
        self.assertTrue(any("__shared__" in feature for feature in supported))
        self.assertTrue(any("concurrent" in feature for feature in supported))
        self.assertTrue(any("__syncwarp" in feature for feature in supported))
        self.assertTrue(any("replay" in feature for feature in supported))


if __name__ == "__main__":
    unittest.main()
