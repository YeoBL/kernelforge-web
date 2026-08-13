"""Native CUDA verifier used by the optional Modal GPU worker.

This module is deliberately independent from the Modal SDK.  It receives a
task id and learner source, compiles a short-lived CUDA executable with NVCC,
runs KernelForge's deterministic cases, and returns the regular submission
result schema.  The caller is responsible for providing an isolated machine
with an NVIDIA GPU (the bundled Modal worker does that).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from gpu_judge.runtimes.cuda_emulator import (
    CudaParameter,
    CudaSubsetError,
    _SOLVE_START,
    _cpp_number,
    _extract_solve,
    _parse_outputs,
)
from gpu_judge.runtimes.failure_summary import _smallest_failure_case
from gpu_judge.cloud_limits import (
    CUDA_COMPILE_TIMEOUT_SECONDS,
    CUDA_RUN_TIMEOUT_SECONDS,
    CUDA_SANITIZER_TIMEOUT_SECONDS,
)
from gpu_judge.performance import performance_spec


MAX_SOURCE_BYTES = 100_000
BENCHMARK_ATTEMPTS = 5
VECTOR_COPY_BENCHMARK_N = 1 << 20
# A 131,072-element fixture is large enough to separate the intended O(n)
# kernels from accidental O(n^2) implementations without letting one bad
# submission occupy a cloud worker for minutes.  Vector Copy retains its
# historical 2^20 benchmark above.
ELEMENTWISE_BENCHMARK_N = 1 << 17
_SCALED_ELEMENTWISE_BENCHMARK_TASKS = {
    "vector_add",
    "vector_subtract",
    "vector_multiply",
    "saxpy",
    "relu_kernel",
    "leaky_relu_kernel",
    "sigmoid_kernel",
    "silu_kernel",
    "tanh_kernel",
    "gelu_kernel",
    "value_clamp",
    "binary_threshold",
    "color_inversion",
    "reverse_buffer",
    "interleave_vectors",
    "swiglu_gate",
    "geglu_gate",
}
BENCHMARK_BUFFER_ELEMENTS = 1 << 20

# Every operation must opt into a workload that is independent of its tiny
# correctness fixtures.  The dimensions target enough work to expose an extra
# algorithmic factor while keeping the readable teaching solutions practical
# on the shared T4 worker.
_LINEAR_N_OPERATIONS = {
    "add", "blur1d", "clamp", "conv1d", "copy", "count", "dequant",
    "dot", "dpo", "fp16_dot", "gelu", "histogram", "invert",
    "leaky_relu", "monte_carlo", "monte_carlo_integral", "mse", "mul",
    "ols", "ppo", "reduce_max", "reduce_sum", "relu", "reverse", "saxpy",
    "sigmoid", "silu", "speculative_verify", "sub", "swiglu_gate",
    "geglu_gate", "tanh", "threshold",
}
_QUADRATIC_N_OPERATIONS = {
    "digit_adder", "segmented_scan", "top_p",
}

_BENCHMARK_PARAMETER_OVERRIDES: dict[str, dict[str, int]] = {
    **{operation: {"n": ELEMENTWISE_BENCHMARK_N} for operation in _LINEAR_N_OPERATIONS},
    **{operation: {"n": 2_048} for operation in _QUADRATIC_N_OPERATIONS},
    "inclusive_scan": {"n": ELEMENTWISE_BENCHMARK_N},
    "exclusive_scan": {"n": ELEMENTWISE_BENCHMARK_N},
    "compact": {"n": ELEMENTWISE_BENCHMARK_N},
    "fft1d": {"n": 65_536},
    "sort": {"n": 32_768},
    "copy": {"n": VECTOR_COPY_BENCHMARK_N},
    "interleave": {"n": ELEMENTWISE_BENCHMARK_N},
    "grayscale": {"pixels": ELEMENTWISE_BENCHMARK_N},
    "matrix_add": {"rows": 512, "cols": 512},
    "transpose": {"rows": 512, "cols": 512},
    "matvec": {"rows": 2_048, "cols": 512},
    "matmul": {"m": 128, "k": 128, "n": 128},
    "jacobi2d": {"rows": 512, "cols": 512},
    "maxpool2d": {"rows": 512, "cols": 512, "out_rows": 256, "out_cols": 256},
    "softmax": {"rows": 1_024, "cols": 256},
    "layernorm": {"rows": 1_024, "cols": 256},
    "rmsnorm": {"rows": 1_024, "cols": 256},
    "embedding": {"tokens_count": 4_096, "dim": 64, "vocab": 4_096},
    "attention": {"seq": 128, "dim": 32, "value_dim": 32},
    "causal_attention": {"seq": 128, "dim": 32, "value_dim": 32},
    "sliding_attention": {"seq": 512, "dim": 32, "value_dim": 32, "window": 16},
    "kmeans": {"points_count": 8_192, "centers_count": 32, "dim": 8},
    "nbody": {"bodies": 2_048},
    "bfs": {"edges_count": ELEMENTWISE_BENCHMARK_N},
    "iterated_hash": {"n": 32_768, "rounds": 32},
    "affine_projection": {"batch": 256, "inputs": 128, "outputs": 64},
    "conv2d": {"rows": 256, "cols": 256, "filter_size": 3},
    "conv3d": {"depth": 32, "rows": 64, "cols": 64},
    "spmv": {"rows": 32_768},
    "cross_entropy": {"rows": 2_048, "cols": 256},
    "gaussian_blur2d": {"rows": 512, "cols": 512},
    "batched_matmul": {"batch": 4, "m": 128, "k": 128, "n": 128},
    "int8_matmul": {"m": 128, "k": 128, "n": 128},
    "logistic": {"rows": 4_096, "cols": 256},
    "matrix_power": {"n": 256, "exponent": 16},
    "max_window_sum": {"n": 2_048, "width": 512},
    "topk": {"n": 32_768, "k": 256},
    "nearest_neighbor": {"references_count": 512, "queries_count": 4_096, "dim": 3},
    "batchnorm": {"rows": 4_096, "cols": 256},
    "count2d": {"depth": 1, "rows": 512, "cols": 512},
    "count3d": {"depth": 64, "rows": 64, "cols": 64},
    "subarray1d": {"n": ELEMENTWISE_BENCHMARK_N, "start": 0, "end": ELEMENTWISE_BENCHMARK_N},
    "subarray2d": {"rows": 512, "cols": 512, "row0": 0, "row1": 512, "col0": 0, "col1": 512},
    "subarray3d": {"depth": 64, "rows": 64, "cols": 64, "z0": 0, "z1": 64, "row0": 0, "row1": 64, "col0": 0, "col1": 64},
    "alibi_attention": {"seq": 128, "dim": 32},
    "fp16_batched_matmul": {"batch": 4, "m": 128, "k": 128, "n": 128},
    "rope": {"seq": 4_096, "dim": 64},
    "moe_topk": {"tokens": 256, "experts": 64, "topk": 4},
    "parallel_merge": {"m": 2_048, "n": 2_048},
    "spmm": {"rows": 8_192, "cols": 64},
    "dft2d": {"rows": 32, "cols": 32},
    "gqa": {"heads": 4, "kv_heads": 2, "seq": 64, "dim": 32, "group": 2},
    "int4_matmul": {"m": 128, "k": 128, "n": 128},
    "linear_recurrence": {"batch": 512, "length": 256},
    "fused_residual_rms": {"rows": 1_024, "cols": 256},
    "swiglu_mlp": {"batch": 16, "model": 64, "hidden": 128},
    "lora": {"batch": 512, "inputs": 128, "outputs": 128, "rank": 8},
    "depthwise_causal": {"batch": 16, "length": 256, "channels": 32, "width": 5},
    "decaying_attention": {"seq": 128, "dim": 32, "sink_count": 4, "window": 32},
    "ssm_scan": {"batch": 512, "length": 256},
    "int8_kv_attention": {"seq": 512, "dim": 64},
    "group_norm": {"batch": 16, "channels": 32, "spatial": 64, "groups": 8},
    "grpo": {"groups": 1_024, "width": 128},
    "gae": {"batch": 512, "length": 256},
    "attention_backward": {"queries": 128, "keys": 128, "dim": 32},
    "attention_sinks": {"seq": 128, "dim": 32, "sink_count": 4, "window": 32},
    "mha": {"heads": 4, "queries": 64, "keys": 64, "dim": 32},
    "boids": {"n": 2_048},
    "mhca": {"heads": 4, "queries": 64, "keys": 128, "dim": 32},
    "radix_sort": {"n": ELEMENTWISE_BENCHMARK_N},
    "bfs_grid": {"rows": 128, "cols": 128, "source": 0},
    "linear_attention": {"seq": 128, "dim": 32, "value_dim": 32},
    "apsp": {"n": 128},
    "gpt2_block": {"rows": 32, "dim": 32},
    "llama_block": {"rows": 32, "dim": 32},
}
_SANITIZER_TOOLS = {
    "basic": ("memcheck",),
    "full": ("memcheck", "racecheck", "initcheck", "synccheck"),
}


def _native_execution_environment() -> dict[str, str]:
    """Return an asynchronous CUDA environment for timed execution.

    CUDA events already order and synchronize every measured solve. Inheriting
    ``CUDA_LAUNCH_BLOCKING=1`` would additionally serialize host launches and
    invalidate measurements of submissions that overlap independent streams.
    """

    environment = dict(os.environ)
    environment.pop("CUDA_LAUNCH_BLOCKING", None)
    return environment


def _validate_native_source(source: str) -> list[CudaParameter]:
    """Validate the public entry point while allowing native orchestration.

    The CPU compatibility emulator intentionally accepts one kernel launch,
    but the real NVIDIA runner must not impose that artificial restriction.
    Native submissions may define helper kernels, launch them repeatedly from
    ``solve``, and manage private device scratch storage.  The short-lived
    Modal container, compiler/run timeouts, and sanitizer remain the security
    boundary for this path.
    """
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise CudaSubsetError(f"CUDA source is limited to {MAX_SOURCE_BYTES // 1000} KB")
    if _SOLVE_START.search(source) is None:
        raise CudaSubsetError(
            "NVIDIA verification requires the editable `extern \"C\" void solve(...)` launcher"
        )
    if re.search(r"^\s*#", source, re.MULTILINE):
        raise CudaSubsetError("preprocessor directives are not accepted; CUDA helpers are built in")
    for token in ("system", "popen", "fopen", "fork", "execve"):
        if re.search(rf"\b{token}\b", source):
            raise CudaSubsetError(f"'{token}' is unavailable in NVIDIA submissions")
    if not re.search(r"\b__global__\s+void\s+[A-Za-z_]\w*\s*\(", source):
        raise CudaSubsetError("define at least one `__global__ void` kernel")

    parameters, solve_source, _ = _extract_solve(source)
    if "<<<" not in solve_source or ">>>" not in solve_source:
        raise CudaSubsetError("solve must launch at least one CUDA kernel")
    return parameters


def _native_case_function(index: int, case: dict[str, Any], parameters: list[CudaParameter]) -> str:
    host_declarations: list[str] = []
    device_declarations: list[str] = []
    uploads: list[str] = []
    arguments: list[str] = []
    downloads: list[str] = []
    cleanup: list[str] = []
    outputs: list[str] = []
    buffer_names = set(case["buffers"])
    scalar_names = set(case["params"])

    for parameter in parameters:
        name = parameter.name
        if parameter.pointer:
            if name not in buffer_names:
                raise CudaSubsetError(f"pointer parameter '{name}' does not match a task buffer")
            values = case["buffers"][name]
            literals = ", ".join(
                f"static_cast<{parameter.value_type}>({_cpp_number(value)})" for value in values
            )
            host_declarations.append(
                f"std::vector<{parameter.value_type}> h_{name}{{{literals}}};"
            )
            device_declarations.append(f"{parameter.value_type}* d_{name} = nullptr;")
            uploads.extend(
                (
                    f"KF_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_{name}), "
                    f"h_{name}.size() * sizeof({parameter.value_type})));",
                    f"KF_CUDA(cudaMemcpy(d_{name}, h_{name}.data(), "
                    f"h_{name}.size() * sizeof({parameter.value_type}), cudaMemcpyHostToDevice));",
                )
            )
            arguments.append(f"d_{name}")
            cleanup.append(f"KF_CUDA(cudaFree(d_{name}));")
        else:
            if name not in scalar_names:
                raise CudaSubsetError(f"scalar parameter '{name}' does not match a runtime parameter")
            host_declarations.append(
                f"const {parameter.value_type} {name} = "
                f"static_cast<{parameter.value_type}>({_cpp_number(case['params'][name])});"
            )
            arguments.append(name)

    for name in case["expected"]:
        parameter = next((item for item in parameters if item.pointer and item.name == name), None)
        if parameter is None:
            raise CudaSubsetError(f"output buffer '{name}' is missing from the solve signature")
        downloads.append(
            f"KF_CUDA(cudaMemcpy(h_{name}.data(), d_{name}, "
            f"h_{name}.size() * sizeof({parameter.value_type}), cudaMemcpyDeviceToHost));"
        )
        outputs.append(
            f'''std::cout << "KFOUT\\t{index}\\t{name}\\t" << h_{name}.size();
    for (const auto value : h_{name}) {{ std::cout << '\\t' << value; }}
    std::cout << '\\n';'''
        )

    return f'''void run_case_{index}() {{
    {' '.join(host_declarations)}
    {' '.join(device_declarations)}
    {' '.join(uploads)}
    cudaEvent_t started = nullptr;
    cudaEvent_t finished = nullptr;
    KF_CUDA(cudaEventCreate(&started));
    KF_CUDA(cudaEventCreate(&finished));
    KF_CUDA(cudaEventRecord(started));
    ::solve({', '.join(arguments)});
    KF_CUDA(cudaGetLastError());
    KF_CUDA(cudaEventRecord(finished));
    KF_CUDA(cudaEventSynchronize(finished));
    float elapsed_ms = 0.0f;
    KF_CUDA(cudaEventElapsedTime(&elapsed_ms, started, finished));
    {' '.join(downloads)}
    std::cout << "KFTIME\\t{index}\\t" << elapsed_ms << '\\n';
    {' '.join(outputs)}
    KF_CUDA(cudaEventDestroy(started));
    KF_CUDA(cudaEventDestroy(finished));
    {' '.join(cleanup)}
}}
'''


def _representative_benchmark_case(cases: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        cases,
        key=lambda case: (
            sum(len(values) for values in case["buffers"].values()),
            tuple(case["logical"]),
        ),
    )


def _benchmark_workload(task_id: str | None, cases: list[dict[str, Any]]) -> str:
    if task_id is None:
        raise CudaSubsetError("native performance benchmarking requires a task id")
    from gpu_judge.engine import _SPECS_BY_ID

    spec = _SPECS_BY_ID[task_id]
    overrides = _BENCHMARK_PARAMETER_OVERRIDES.get(spec.operation)
    if overrides is None:
        raise CudaSubsetError(
            f"No dedicated native benchmark is configured for operation '{spec.operation}'."
        )
    return " · ".join(
        f"{name} = {value:,}" for name, value in overrides.items()
    )


def _dedicated_benchmark_parameters(
    task_id: str,
    case: dict[str, Any],
) -> dict[str, Any]:
    from gpu_judge.engine import _SPECS_BY_ID

    spec = _SPECS_BY_ID[task_id]
    overrides = _BENCHMARK_PARAMETER_OVERRIDES.get(spec.operation)
    if overrides is None:
        raise CudaSubsetError(
            f"No dedicated native benchmark is configured for operation '{spec.operation}'."
        )
    unknown = set(overrides) - set(case["params"])
    if unknown:
        names = ", ".join(sorted(unknown))
        raise CudaSubsetError(
            f"Native benchmark for '{spec.operation}' references unknown parameter(s): {names}"
        )
    return {**case["params"], **overrides}


def _dedicated_benchmark_function(
    task_id: str,
    case: dict[str, Any],
    parameters: list[CudaParameter],
) -> str:
    """Build the separately-sized performance harness used by every CUDA task."""
    benchmark_params = _dedicated_benchmark_parameters(task_id, case)
    buffer_names = set(case["buffers"])
    scalar_names = set(case["params"])
    output_names = set(case["expected"])
    structural_inputs = {
        "col_idx", "edges", "grid", "packed", "row_ptr", "starts", "targets", "tokens",
    }
    declarations: list[str] = [
        f"constexpr std::size_t kf_benchmark_buffer_elements = {BENCHMARK_BUFFER_ELEMENTS};"
    ]
    allocations: list[str] = []
    initializations: list[str] = []
    resets: list[str] = []
    arguments: list[str] = []
    cleanup: list[str] = []
    fingerprint_declarations: list[str] = []
    warm_fingerprints: list[str] = []
    attempt_fingerprints: list[str] = []

    for parameter in parameters:
        name = parameter.name
        if parameter.pointer:
            if name not in buffer_names:
                raise CudaSubsetError(f"pointer parameter '{name}' does not match a task buffer")
            declarations.append(f"{parameter.value_type}* d_{name} = nullptr;")
            allocations.append(
                f"KF_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_{name}), "
                f"kf_benchmark_buffer_elements * sizeof({parameter.value_type})));"
            )
            if name in output_names:
                resets.append(
                    f"KF_CUDA(cudaMemset(d_{name}, 0, "
                    f"kf_benchmark_buffer_elements * sizeof({parameter.value_type})));"
                )
                fingerprint_declarations.append(
                    f"unsigned long long kf_expected_{name}[2]{{0, 0}};"
                )
                warm_fingerprints.append(
                    f"kernelforge_fingerprint(d_{name}, kf_benchmark_buffer_elements, "
                    f"kf_expected_{name});"
                )
                attempt_fingerprints.append(
                    f'''unsigned long long kf_actual_{name}[2]{{0, 0}};
        kernelforge_fingerprint(d_{name}, kf_benchmark_buffer_elements, kf_actual_{name});
        if (kf_actual_{name}[0] != kf_expected_{name}[0] ||
            kf_actual_{name}[1] != kf_expected_{name}[1]) {{
            throw std::runtime_error("benchmark output fingerprint changed for {name}");
        }}'''
                )
            elif name == "row_ptr":
                rows = int(benchmark_params.get("rows", 0))
                if rows <= 0:
                    raise CudaSubsetError("row_ptr benchmark initialization requires positive rows")
                initializations.append(
                    f"kernelforge_fill_row_ptr<<<({rows + 1} + 255) / 256, 256>>>(d_{name}, {rows});"
                )
            elif name in structural_inputs:
                initializations.append(
                    f"KF_CUDA(cudaMemset(d_{name}, 0, "
                    f"kf_benchmark_buffer_elements * sizeof({parameter.value_type})));"
                )
            else:
                initializations.append(
                    f"kernelforge_fill_buffer<<<(kf_benchmark_buffer_elements + 255) / 256, 256>>>("
                    f"d_{name}, kf_benchmark_buffer_elements, static_cast<{parameter.value_type}>(1));"
                )
            arguments.append(f"d_{name}")
            cleanup.append(f"KF_CUDA(cudaFree(d_{name}));")
        else:
            if name not in scalar_names:
                raise CudaSubsetError(f"scalar parameter '{name}' does not match a runtime parameter")
            declarations.append(
                f"const {parameter.value_type} {name} = "
                f"static_cast<{parameter.value_type}>({_cpp_number(benchmark_params[name])});"
            )
            arguments.append(name)

    return f'''template <typename T>
__global__ void kernelforge_fill_buffer(T* data, std::size_t count, T value) {{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) data[index] = value;
}}

__global__ void kernelforge_fill_row_ptr(int* data, int rows) {{
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (row <= rows) data[row] = row * 4;
}}

template <typename T>
__global__ void kernelforge_fingerprint_buffer(
    const T* data, std::size_t count, unsigned long long* signature
) {{
    const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    unsigned long long bits = 0;
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&data[index]);
    for (std::size_t byte = 0; byte < sizeof(T); ++byte) {{
        bits |= static_cast<unsigned long long>(bytes[byte]) << (byte * 8);
    }}
    // These reductions are order-independent. Two differently mixed values
    // make accidental collisions vanishingly unlikely, and all checksum work
    // remains outside the timed event interval.
    unsigned long long mixed = bits + 0x9e3779b97f4a7c15ULL * (index + 1);
    mixed ^= mixed >> 30;
    mixed *= 0xbf58476d1ce4e5b9ULL;
    mixed ^= mixed >> 27;
    mixed *= 0x94d049bb133111ebULL;
    mixed ^= mixed >> 31;
    atomicAdd(signature, mixed);
    atomicXor(signature + 1, mixed ^ (index * 0xd6e8feb86659fd93ULL));
}}

template <typename T>
void kernelforge_fingerprint(
    const T* data, std::size_t count, unsigned long long signature[2]
) {{
    unsigned long long* device_signature = nullptr;
    KF_CUDA(cudaMalloc(reinterpret_cast<void**>(&device_signature),
        2 * sizeof(unsigned long long)));
    KF_CUDA(cudaMemset(device_signature, 0, 2 * sizeof(unsigned long long)));
    kernelforge_fingerprint_buffer<<<(count + 255) / 256, 256>>>(
        data, count, device_signature
    );
    KF_CUDA(cudaGetLastError());
    KF_CUDA(cudaMemcpy(signature, device_signature,
        2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    KF_CUDA(cudaFree(device_signature));
}}

void run_kernelforge_benchmark() {{
    {' '.join(declarations)}
    {' '.join(fingerprint_declarations)}
    {' '.join(allocations)}
    {' '.join(initializations)}
    KF_CUDA(cudaGetLastError());
    KF_CUDA(cudaDeviceSynchronize());
    // Warm the submitted solve path itself. This keeps lazy scratch-buffer
    // allocation and first-launch setup out of all five reported attempts.
    {' '.join(resets)}
    ::solve({', '.join(arguments)});
    KF_CUDA(cudaGetLastError());
    KF_CUDA(cudaDeviceSynchronize());
    {' '.join(warm_fingerprints)}
    cudaEvent_t started = nullptr;
    cudaEvent_t finished = nullptr;
    KF_CUDA(cudaEventCreate(&started));
    KF_CUDA(cudaEventCreate(&finished));
    for (int attempt = 0; attempt < {BENCHMARK_ATTEMPTS}; ++attempt) {{
        {' '.join(resets)}
        KF_CUDA(cudaEventRecord(started));
        ::solve({', '.join(arguments)});
        KF_CUDA(cudaGetLastError());
        KF_CUDA(cudaEventRecord(finished));
        KF_CUDA(cudaEventSynchronize(finished));
        float elapsed_ms = 0.0f;
        KF_CUDA(cudaEventElapsedTime(&elapsed_ms, started, finished));
        {' '.join(attempt_fingerprints)}
        std::cout << "KFBENCH\\t" << attempt << "\\t" << elapsed_ms << '\\n';
    }}
    KF_CUDA(cudaEventDestroy(started));
    KF_CUDA(cudaEventDestroy(finished));
    {' '.join(cleanup)}
}}
'''


def _generic_benchmark_function(
    case: dict[str, Any],
    parameters: list[CudaParameter],
) -> str:
    host_declarations: list[str] = []
    device_declarations: list[str] = []
    allocations: list[str] = []
    resets: list[str] = []
    arguments: list[str] = []
    cleanup: list[str] = []
    buffer_names = set(case["buffers"])
    scalar_names = set(case["params"])

    for parameter in parameters:
        name = parameter.name
        if parameter.pointer:
            if name not in buffer_names:
                raise CudaSubsetError(f"pointer parameter '{name}' does not match a task buffer")
            values = case["buffers"][name]
            literals = ", ".join(
                f"static_cast<{parameter.value_type}>({_cpp_number(value)})" for value in values
            )
            host_declarations.append(
                f"std::vector<{parameter.value_type}> h_{name}{{{literals}}};"
            )
            device_declarations.append(f"{parameter.value_type}* d_{name} = nullptr;")
            allocations.append(
                f"KF_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_{name}), "
                f"h_{name}.size() * sizeof({parameter.value_type})));"
            )
            resets.append(
                f"KF_CUDA(cudaMemcpy(d_{name}, h_{name}.data(), "
                f"h_{name}.size() * sizeof({parameter.value_type}), cudaMemcpyHostToDevice));"
            )
            arguments.append(f"d_{name}")
            cleanup.append(f"KF_CUDA(cudaFree(d_{name}));")
        else:
            if name not in scalar_names:
                raise CudaSubsetError(f"scalar parameter '{name}' does not match a runtime parameter")
            host_declarations.append(
                f"const {parameter.value_type} {name} = "
                f"static_cast<{parameter.value_type}>({_cpp_number(case['params'][name])});"
            )
            arguments.append(name)

    return f'''void run_kernelforge_benchmark() {{
    {' '.join(host_declarations)}
    {' '.join(device_declarations)}
    {' '.join(allocations)}
    cudaEvent_t started = nullptr;
    cudaEvent_t finished = nullptr;
    KF_CUDA(cudaEventCreate(&started));
    KF_CUDA(cudaEventCreate(&finished));
    for (int attempt = 0; attempt < {BENCHMARK_ATTEMPTS}; ++attempt) {{
        {' '.join(resets)}
        KF_CUDA(cudaEventRecord(started));
        ::solve({', '.join(arguments)});
        KF_CUDA(cudaGetLastError());
        KF_CUDA(cudaEventRecord(finished));
        KF_CUDA(cudaEventSynchronize(finished));
        float elapsed_ms = 0.0f;
        KF_CUDA(cudaEventElapsedTime(&elapsed_ms, started, finished));
        std::cout << "KFBENCH\\t" << attempt << "\\t" << elapsed_ms << '\\n';
    }}
    KF_CUDA(cudaEventDestroy(started));
    KF_CUDA(cudaEventDestroy(finished));
    {' '.join(cleanup)}
}}
'''


def _scaled_n_benchmark_function(
    case: dict[str, Any],
    parameters: list[CudaParameter],
    benchmark_n: int,
) -> str:
    """Build a large, allocation-light benchmark for n-indexed elementwise tasks."""
    original_n = case["params"].get("n")
    if not isinstance(original_n, int) or original_n <= 0:
        raise CudaSubsetError("scaled elementwise benchmark requires a positive integer n")

    host_declarations: list[str] = []
    device_declarations: list[str] = []
    allocations: list[str] = []
    resets: list[str] = []
    arguments: list[str] = []
    cleanup: list[str] = []
    buffer_names = set(case["buffers"])
    scalar_names = set(case["params"])

    for parameter in parameters:
        name = parameter.name
        if parameter.pointer:
            if name not in buffer_names:
                raise CudaSubsetError(f"pointer parameter '{name}' does not match a task buffer")
            original_length = len(case["buffers"][name])
            if original_length % original_n != 0:
                raise CudaSubsetError(
                    f"buffer '{name}' cannot be scaled proportionally with n for benchmarking"
                )
            elements_per_item = original_length // original_n
            if elements_per_item <= 0:
                raise CudaSubsetError(f"buffer '{name}' is empty in the benchmark fixture")
            count_name = f"kf_count_{name}"
            host_declarations.append(
                f"constexpr std::size_t {count_name} = "
                f"static_cast<std::size_t>({benchmark_n}) * {elements_per_item};"
            )
            device_declarations.append(f"{parameter.value_type}* d_{name} = nullptr;")
            allocations.append(
                f"KF_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_{name}), "
                f"{count_name} * sizeof({parameter.value_type})));"
            )
            resets.append(
                f"KF_CUDA(cudaMemset(d_{name}, 0, {count_name} * sizeof({parameter.value_type})));"
            )
            arguments.append(f"d_{name}")
            cleanup.append(f"KF_CUDA(cudaFree(d_{name}));")
        else:
            if name not in scalar_names:
                raise CudaSubsetError(f"scalar parameter '{name}' does not match a runtime parameter")
            if name == "n":
                host_declarations.append(f"constexpr int n = {benchmark_n};")
            else:
                host_declarations.append(
                    f"const {parameter.value_type} {name} = "
                    f"static_cast<{parameter.value_type}>({_cpp_number(case['params'][name])});"
                )
            arguments.append(name)

    return f'''void run_kernelforge_benchmark() {{
    {' '.join(host_declarations)}
    {' '.join(device_declarations)}
    {' '.join(allocations)}
    cudaEvent_t started = nullptr;
    cudaEvent_t finished = nullptr;
    KF_CUDA(cudaEventCreate(&started));
    KF_CUDA(cudaEventCreate(&finished));
    for (int attempt = 0; attempt < {BENCHMARK_ATTEMPTS}; ++attempt) {{
        {' '.join(resets)}
        KF_CUDA(cudaEventRecord(started));
        ::solve({', '.join(arguments)});
        KF_CUDA(cudaGetLastError());
        KF_CUDA(cudaEventRecord(finished));
        KF_CUDA(cudaEventSynchronize(finished));
        float elapsed_ms = 0.0f;
        KF_CUDA(cudaEventElapsedTime(&elapsed_ms, started, finished));
        std::cout << "KFBENCH\\t" << attempt << "\\t" << elapsed_ms << '\\n';
    }}
    KF_CUDA(cudaEventDestroy(started));
    KF_CUDA(cudaEventDestroy(finished));
    {' '.join(cleanup)}
}}
'''


def _native_benchmark_function(
    task_id: str | None,
    cases: list[dict[str, Any]],
    parameters: list[CudaParameter],
) -> tuple[str, str]:
    """Return an allocation-light, repeated native benchmark for supported tasks."""
    if task_id is None:
        raise CudaSubsetError("native performance benchmarking requires a task id")
    function = _dedicated_benchmark_function(
        task_id,
        _representative_benchmark_case(cases),
        parameters,
    )
    call = '''if (std::getenv("KF_SKIP_BENCHMARK") == nullptr) {
            run_kernelforge_benchmark();
        }'''
    return function, call


def build_native_translation_unit(
    source: str,
    cases: list[dict[str, Any]],
    task_id: str | None = None,
) -> str:
    """Build an NVCC translation unit that owns only buffers and diagnostics."""
    parameters = _validate_native_source(source)
    case_functions = "\n".join(
        _native_case_function(index, case, parameters) for index, case in enumerate(cases)
    )
    calls = "\n        ".join(f"run_case_{index}();" for index in range(len(cases)))
    benchmark_function, benchmark_call = _native_benchmark_function(task_id, cases, parameters)
    thrust_headers = '''#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/merge.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
''' if "thrust::" in source else ""
    return f'''#include <cuda_runtime.h>
#include <math_constants.h>
{thrust_headers}
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

inline void kf_cuda_check(cudaError_t status, const char* expression, int line) {{
    if (status != cudaSuccess) {{
        throw std::runtime_error(std::string("CUDA error at line ") + std::to_string(line) +
            " for " + expression + ": " + cudaGetErrorString(status));
    }}
}}
#define KF_CUDA(expression) kf_cuda_check((expression), #expression, __LINE__)

__device__ inline float atomicMax(float* address, float value) {{
    int* bits = reinterpret_cast<int*>(address);
    int observed = *bits;
    while (__int_as_float(observed) < value) {{
        const int assumed = observed;
        observed = atomicCAS(bits, assumed, __float_as_int(value));
        if (observed == assumed) break;
    }}
    return __int_as_float(observed);
}}

{source}

{case_functions}
{benchmark_function}

__global__ void kernelforge_internal_warmup_kernel() {{}}

int main() {{
    try {{
        int device = 0;
        KF_CUDA(cudaGetDevice(&device));
        cudaDeviceProp properties{{}};
        KF_CUDA(cudaGetDeviceProperties(&properties, device));
        std::cout << "KFMETA\\tdevice\\t" << properties.name << '\\n';
        std::cout << "KFMETA\\tcompute_capability\\t" << properties.major << '.' << properties.minor << '\\n';
        std::cout << std::setprecision(17);
        kernelforge_internal_warmup_kernel<<<1, 1>>>();
        KF_CUDA(cudaGetLastError());
        KF_CUDA(cudaDeviceSynchronize());
        {calls}
        {benchmark_call}
        return 0;
    }} catch (const std::exception& error) {{
        std::cerr << error.what() << '\\n';
        return 70;
    }}
}}
'''


def _bounded(text: str, limit: int = 12_000) -> str:
    return text if len(text) <= limit else text[:limit] + "\n… output truncated …"


def _metadata(stdout: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in stdout.splitlines():
        fields = line.split("\t", 2)
        if len(fields) == 3 and fields[0] == "KFMETA":
            result[fields[1]] = fields[2]
    return result


def _benchmark_timings(stdout: str, expected: int) -> list[float]:
    timings: list[float | None] = [None] * expected
    for line in stdout.splitlines():
        fields = line.split("\t")
        if len(fields) == 3 and fields[0] == "KFBENCH":
            index = int(fields[1])
            if not 0 <= index < expected:
                raise ValueError(f"benchmark attempt index {index} is out of range")
            timings[index] = float(fields[2])
    if any(value is None for value in timings):
        raise RuntimeError("native verifier did not report every benchmark attempt")
    return [float(value) for value in timings if value is not None]


def _run_sanitizers(
    executable: Path,
    mode: str,
    timeout: float,
) -> tuple[list[dict[str, Any]], str | None]:
    sanitizer = shutil.which("compute-sanitizer")
    if sanitizer is None:
        return [], "compute-sanitizer is not installed in the verifier image"

    reports: list[dict[str, Any]] = []
    for tool in _SANITIZER_TOOLS[mode]:
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [sanitizer, "--tool", tool, "--error-exitcode", "86", str(executable)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1", "KF_SKIP_BENCHMARK": "1"},
            )
            reports.append(
                {
                    "tool": tool,
                    "passed": completed.returncode == 0,
                    "time_ms": (time.perf_counter() - started) * 1000,
                    "output": _bounded(completed.stderr, 4_000) if completed.returncode else "",
                }
            )
        except subprocess.TimeoutExpired:
            reports.append(
                {"tool": tool, "passed": False, "time_ms": timeout * 1000, "output": "sanitizer timed out"}
            )
    return reports, None


def execute_native_cuda(
    task_id: str,
    source: str,
    *,
    sanitizer_mode: str = "basic",
    compile_timeout: float = CUDA_COMPILE_TIMEOUT_SECONDS,
    run_timeout: float = CUDA_RUN_TIMEOUT_SECONDS,
    sanitizer_timeout: float = CUDA_SANITIZER_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Compile and grade one submission on the current NVIDIA device."""
    from gpu_judge.engine import _SPECS_BY_ID, _make_cases, _values_close

    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        return {"success": False, "error": f"Unknown GPU task '{task_id}'.", "passed": 0, "total": 0, "tests": []}
    performance = performance_spec(spec.operation)
    cases = _make_cases(spec)
    if sanitizer_mode not in _SANITIZER_TOOLS:
        return {"success": False, "error": "sanitizer_mode must be 'basic' or 'full'", "passed": 0, "total": len(cases), "tests": []}
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return {"success": False, "error": "NVCC is not installed in the CUDA verifier image.", "passed": 0, "total": len(cases), "tests": []}

    try:
        unit = build_native_translation_unit(source, cases, task_id=task_id)
    except (CudaSubsetError, KeyError) as error:
        return {"success": False, "error": str(error), "passed": 0, "total": len(cases), "tests": []}

    with tempfile.TemporaryDirectory(prefix="kernelforge_native_cuda_") as directory:
        source_path = Path(directory) / "submission.cu"
        executable_path = Path(directory) / "submission"
        source_path.write_text(unit, encoding="utf-8")
        compile_started = time.perf_counter()
        try:
            compilation = subprocess.run(
                [nvcc, "-std=c++17", "-O2", "-lineinfo", str(source_path), "-o", str(executable_path)],
                capture_output=True,
                text=True,
                timeout=compile_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "NVCC compilation timed out.", "passed": 0, "total": len(cases), "tests": []}
        compile_ms = (time.perf_counter() - compile_started) * 1000
        if compilation.returncode != 0:
            return {
                "success": False,
                "error": "NVCC compilation failed.",
                "compiler_output": _bounded(compilation.stderr),
                "passed": 0,
                "total": len(cases),
                "tests": [],
                "compile_time_ms": compile_ms,
            }

        run_started = time.perf_counter()
        try:
            execution = subprocess.run(
                [str(executable_path)],
                capture_output=True,
                text=True,
                timeout=run_timeout,
                check=False,
                env=_native_execution_environment(),
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "NVIDIA execution timed out.", "passed": 0, "total": len(cases), "tests": []}
        process_ms = (time.perf_counter() - run_started) * 1000
        if execution.returncode != 0:
            return {
                "success": False,
                "error": f"CUDA execution exited with status {execution.returncode}.",
                "stderr": _bounded(execution.stderr),
                "passed": 0,
                "total": len(cases),
                "tests": [],
                "compile_time_ms": compile_ms,
                "process_time_ms": process_ms,
            }

        try:
            actual_outputs, timings = _parse_outputs(execution.stdout, len(cases))
            benchmark_timings = _benchmark_timings(execution.stdout, BENCHMARK_ATTEMPTS)
        except (ValueError, RuntimeError, IndexError) as error:
            return {"success": False, "error": f"Could not parse NVIDIA output: {error}", "passed": 0, "total": len(cases), "tests": []}

        tests: list[dict[str, Any]] = []
        for case, actual, elapsed in zip(cases, actual_outputs, timings):
            failures: list[str] = []
            for name, expected in case["expected"].items():
                if name not in actual:
                    failures.append(f"{name}: verifier produced no output")
                    continue
                matches, detail = _values_close(actual[name], expected)
                if not matches and detail:
                    failures.append(f"{name}: {detail}")
            tests.append(
                {
                    "name": case["name"],
                    "category": "NVIDIA correctness",
                    "passed": not failures,
                    "time_ms": elapsed,
                    "error_msg": "; ".join(failures) if failures else None,
                }
            )

        passed = sum(bool(test["passed"]) for test in tests)
        reported_gpu_ms = max(benchmark_timings or timings, default=0.0)
        benchmark = None
        performance_passed = True
        if benchmark_timings:
            performance_passed = reported_gpu_ms <= performance.time_limit_ms
            benchmark = {
                "authority": "modal_native",
                "timing_source": "cuda_event",
                "workload": _benchmark_workload(task_id, cases),
                "attempts": BENCHMARK_ATTEMPTS,
                "timings_ms": benchmark_timings,
                "worst_time_ms": reported_gpu_ms,
                "aggregation": "maximum",
                "time_limit_ms": performance.time_limit_ms,
                "within_limit": performance_passed,
                "expected_complexity": performance.complexity,
                "preferred_unit": performance.preferred_unit,
                "basis": (
                    f"Slowest of {BENCHMARK_ATTEMPTS} warmed-up attempts on "
                    f"{_benchmark_workload(task_id, cases)}"
                ),
                "output_validation": (
                    "Every measured attempt matched the warmed-up output fingerprint."
                ),
            }
        sanitizer_reports: list[dict[str, Any]] = []
        sanitizer_warning: str | None = None
        if passed == len(tests) and performance_passed:
            sanitizer_reports, sanitizer_warning = _run_sanitizers(
                executable_path, sanitizer_mode, sanitizer_timeout
            )
        sanitizer_passed = not sanitizer_reports or all(report["passed"] for report in sanitizer_reports)
        metadata = _metadata(execution.stdout)
        result: dict[str, Any] = {
            "success": passed == len(tests) and sanitizer_passed and performance_passed,
            "verdict": "time_limit_exceeded" if not performance_passed else None,
            "error": (
                f"Time limit exceeded: the slowest benchmark attempt took "
                f"{reported_gpu_ms:.3f} ms (limit {performance.time_limit_ms:g} ms)."
                if not performance_passed
                else None
            ),
            "passed": passed,
            "total": len(tests),
            "total_time_ms": reported_gpu_ms,
            "correctness_time_ms": sum(timings),
            "compile_time_ms": compile_ms,
            "process_time_ms": process_ms,
            "wrapper_overhead_ms": max(
                0.0,
                process_ms - sum(timings) - sum(benchmark_timings),
            ),
            "benchmark": benchmark,
            "tests": tests,
            "stdout": "\n".join(
                line for line in execution.stdout.splitlines()
                if not line.startswith(("KFOUT", "KFTIME", "KFMETA", "KFBENCH"))
            ),
            "stderr": _bounded(execution.stderr),
            "runtime_id": "cuda",
            "execution": {
                "mode": "nvidia_cloud",
                "authority": "modal_native",
                "authoritative": True,
                "checker": f"Modal NVIDIA · {metadata.get('device', 'CUDA GPU')}",
                "performance_valid": True,
                "disclosure": (
                    "Compiled by NVCC and executed on an NVIDIA GPU. The reported GPU time is the "
                    "slowest warmed-up benchmark attempt; provisioning, compilation, copies, and "
                    "result transport are excluded."
                ),
            },
            "cloud": {
                "provider": "modal",
                "runtime_id": "cuda",
                "device": metadata.get("device", "NVIDIA GPU"),
                "compute_capability": metadata.get("compute_capability", "unknown"),
                "sanitizer_mode": sanitizer_mode,
                "sanitizers": sanitizer_reports,
                "sanitizer_warning": sanitizer_warning,
            },
        }
        if sanitizer_reports and not sanitizer_passed:
            failed_tools = ", ".join(report["tool"] for report in sanitizer_reports if not report["passed"])
            result["error"] = f"Compute Sanitizer reported an error ({failed_tools})."
            result["stderr"] = "\n\n".join(
                f"[{report['tool']}]\n{report['output']}" for report in sanitizer_reports if not report["passed"]
            )
        if not result["success"]:
            failure_case = _smallest_failure_case(result, cases)
            if failure_case is not None:
                result["failure_case"] = failure_case
        return result


__all__ = ["MAX_SOURCE_BYTES", "build_native_translation_unit", "execute_native_cuda"]
