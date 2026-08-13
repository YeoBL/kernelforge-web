from __future__ import annotations

import os
import unittest
from unittest import mock

from gpu_judge.engine import _SPECS_BY_ID, _make_cases
from gpu_judge.runtimes.cuda_emulator import CudaSubsetError, starter_cuda_code
from gpu_judge.runtimes.cuda_solutions import model_cuda_code
from gpu_judge.runtimes.cuda_native import (
    BENCHMARK_ATTEMPTS,
    BENCHMARK_BUFFER_ELEMENTS,
    ELEMENTWISE_BENCHMARK_N,
    MAX_SOURCE_BYTES,
    VECTOR_COPY_BENCHMARK_N,
    _BENCHMARK_PARAMETER_OVERRIDES,
    _benchmark_workload,
    _benchmark_timings,
    _native_execution_environment,
    _validate_native_source,
    build_native_translation_unit,
)


class NativeCudaHarnessTests(unittest.TestCase):
    def test_translation_unit_exposes_cuda_math_constants(self) -> None:
        source = model_cuda_code("row_softmax")
        cases = _make_cases(_SPECS_BY_ID["row_softmax"])
        unit = build_native_translation_unit(source, cases, "row_softmax")
        self.assertIn("#include <math_constants.h>", unit)
        self.assertIn("CUDART_INF_F", unit)
        self.assertNotIn("#include <thrust/scan.h>", unit)

    def test_translation_unit_adds_thrust_only_when_the_source_uses_it(self) -> None:
        source = model_cuda_code("merge_sorted_buffers")
        cases = _make_cases(_SPECS_BY_ID["merge_sorted_buffers"])
        unit = build_native_translation_unit(source, cases, "merge_sorted_buffers")

        self.assertIn("#include <thrust/merge.h>", unit)
        self.assertIn("thrust::merge", unit)

    def test_builds_real_cuda_harness_for_curriculum_starter(self):
        cases = _make_cases(_SPECS_BY_ID["vector_add"])
        unit = build_native_translation_unit(
            starter_cuda_code("vector_add"), cases, task_id="vector_add"
        )

        self.assertIn("#include <cuda_runtime.h>", unit)
        self.assertIn("cudaMalloc", unit)
        self.assertIn("cudaMemcpyHostToDevice", unit)
        self.assertIn("cudaEventElapsedTime", unit)
        self.assertIn("KFMETA\\tdevice", unit)
        self.assertEqual(unit.count("void run_case_"), len(cases))

    def test_requires_user_owned_solve_launcher(self):
        source = "__global__ void kernel(const float* x, float* out, int n) {}"
        with self.assertRaisesRegex(CudaSubsetError, "requires the editable"):
            build_native_translation_unit(source, _make_cases(_SPECS_BY_ID["vector_copy"]))

    def test_native_runner_accepts_multiple_kernels_and_scratch_allocation(self):
        source = r'''
__global__ void copy_kernel(const float* x, float* scratch, int n) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) scratch[i] = x[i];
}

__global__ void finish_kernel(const float* scratch, float* out, int n) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) out[i] = scratch[i];
}

extern "C" void solve(const float* x, float* out, int n) {
    float* scratch = nullptr;
    cudaMalloc(&scratch, n * sizeof(float));
    copy_kernel<<<(n + 127) / 128, 128>>>(x, scratch, n);
    finish_kernel<<<(n + 127) / 128, 128>>>(scratch, out, n);
    cudaFree(scratch);
}
'''
        parameters = _validate_native_source(source)
        self.assertEqual([parameter.name for parameter in parameters], ["x", "out", "n"])

    def test_benchmark_warms_submitted_solve_before_measured_attempts(self):
        cases = _make_cases(_SPECS_BY_ID["vector_copy"])
        unit = build_native_translation_unit(
            starter_cuda_code("vector_copy"), cases, task_id="vector_copy"
        )
        benchmark = unit[unit.index("void run_kernelforge_benchmark()") :]
        self.assertLess(benchmark.index("::solve("), benchmark.index("cudaEventCreate(&started)"))

    def test_benchmark_validates_every_timed_output_fingerprint(self):
        cases = _make_cases(_SPECS_BY_ID["vector_add"])
        unit = build_native_translation_unit(
            starter_cuda_code("vector_add"), cases, task_id="vector_add"
        )

        self.assertIn("kernelforge_fingerprint_buffer", unit)
        self.assertIn("kf_expected_out", unit)
        self.assertIn("kf_actual_out", unit)
        self.assertIn("benchmark output fingerprint changed for out", unit)
        attempt = unit[unit.index("for (int attempt = 0;") :]
        self.assertLess(
            attempt.index("cudaEventElapsedTime"),
            attempt.index("kernelforge_fingerprint(d_out"),
        )

    def test_timed_execution_does_not_inherit_cuda_launch_blocking(self):
        with mock.patch.dict(os.environ, {"CUDA_LAUNCH_BLOCKING": "1", "KF_TEST": "yes"}):
            environment = _native_execution_environment()

        self.assertNotIn("CUDA_LAUNCH_BLOCKING", environment)
        self.assertEqual(environment["KF_TEST"], "yes")

    def test_rejects_oversized_source_before_cloud_compile(self):
        source = starter_cuda_code("vector_copy") + (" " * MAX_SOURCE_BYTES)
        with self.assertRaisesRegex(CudaSubsetError, "limited"):
            build_native_translation_unit(source, _make_cases(_SPECS_BY_ID["vector_copy"]))

    def test_vector_copy_has_repeated_large_native_benchmark(self):
        cases = _make_cases(_SPECS_BY_ID["vector_copy"])
        unit = build_native_translation_unit(
            starter_cuda_code("vector_copy"),
            cases,
            task_id="vector_copy",
        )

        self.assertIn(f"static_cast<int>({VECTOR_COPY_BENCHMARK_N})", unit)
        self.assertIn(f"attempt < {BENCHMARK_ATTEMPTS}", unit)
        self.assertIn('std::cout << "KFBENCH', unit)
        self.assertIn('std::getenv("KF_SKIP_BENCHMARK")', unit)
        self.assertLess(unit.index("kernelforge_internal_warmup_kernel<<<1, 1>>>()"), unit.index("run_case_0();"))

    def test_vector_subtract_has_large_scaled_native_benchmark(self):
        cases = _make_cases(_SPECS_BY_ID["vector_subtract"])
        unit = build_native_translation_unit(
            starter_cuda_code("vector_subtract"),
            cases,
            task_id="vector_subtract",
        )

        self.assertIn(f"static_cast<int>({ELEMENTWISE_BENCHMARK_N})", unit)
        self.assertIn(
            f"kf_benchmark_buffer_elements = {BENCHMARK_BUFFER_ELEMENTS}", unit
        )
        self.assertIn(f"attempt < {BENCHMARK_ATTEMPTS}", unit)

    def test_benchmark_parser_preserves_all_attempts_for_maximum(self):
        stdout = "\n".join(f"KFBENCH\t{index}\t{value}" for index, value in enumerate((0.2, 0.3, 0.1)))
        self.assertEqual(_benchmark_timings(stdout, 3), [0.2, 0.3, 0.1])

    def test_every_native_task_gets_a_repeated_benchmark(self):
        operations = {spec.operation for spec in _SPECS_BY_ID.values()}
        self.assertEqual(operations, set(_BENCHMARK_PARAMETER_OVERRIDES))
        for task_id in _SPECS_BY_ID:
            with self.subTest(task_id=task_id):
                cases = _make_cases(_SPECS_BY_ID[task_id])
                unit = build_native_translation_unit(
                    starter_cuda_code(task_id),
                    cases,
                    task_id=task_id,
                )
                self.assertIn("void run_kernelforge_benchmark()", unit)
                self.assertIn(f"attempt < {BENCHMARK_ATTEMPTS}", unit)
                self.assertIn('std::cout << "KFBENCH', unit)
                self.assertIn(
                    f"kf_benchmark_buffer_elements = {BENCHMARK_BUFFER_ELEMENTS}", unit
                )
                workload = _benchmark_workload(task_id, cases)
                self.assertNotIn("largest deterministic fixture", workload)
                baseline = cases[0]["params"]
                overrides = _BENCHMARK_PARAMETER_OVERRIDES[_SPECS_BY_ID[task_id].operation]
                self.assertTrue(
                    any(baseline[name] != value for name, value in overrides.items()),
                    f"{task_id} benchmark does not differ from its correctness fixture",
                )


if __name__ == "__main__":
    unittest.main()
