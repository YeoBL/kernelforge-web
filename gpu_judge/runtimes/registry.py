"""GPU runtime contracts and developer-only compatibility runners.

``runtime_capabilities`` is the public contract and describes the native Modal
grading path.  ``execute_runtime`` remains useful for quick unit tests of task
fixtures, but its results are explicitly non-authoritative and must never be
used for learner acceptance, model readiness, calibration, or leaderboards.
"""

from __future__ import annotations

import copy
import io
import math
import re
import time
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

from gpu_judge.engine import (
    SimBuffer,
    TraceState,
    _SPECS_BY_ID,
    _base_cases,
    _make_cases,
    _values_close,
    execute_gpu_code,
)

from .cuda_emulator import _logical_expressions, execute_cuda_code, starter_cuda_code
from .cuda_solutions import model_cuda_code
from .model_solutions import model_solution_for
from .cute_emulator import CUTE_RUNTIME, CuteProfileError, translate_cute_profile
from .cute_compat import execute_cute_compat
from .failure_summary import _smallest_failure_case
from .mojo_emulator import MOJO_RUNTIME, MojoSubsetError, translate_mojo_subset
from .mojo_compat import execute_mojo_compat
from .triton_compat import TritonBufferMap, TritonCompatibilityError, compile_triton_source


RUNTIME_IDS = (
    "cuda",
    "triton",
    "pytorch",
    "jax",
    "mojo",
    "cute",
)

def runtime_capabilities() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "checker": "KernelForge native Modal correctness checker",
        "verification_authority": {
            "mode": "nvidia_cloud",
            "provider": "modal",
            "authority": "modal_native",
            "acceptance_requires_attestation": True,
        },
        "runtimes": [
            {
                "id": "cuda", "display_name": "CUDA C++", "editor_language": "cpp",
                "availability": "available",
                "execution_mode": "nvidia_cloud", "status_label": "Native NVCC + NVIDIA T4 on Modal",
                "performance_valid": True,
                "cloud_available": True,
                "cloud_status_label": "Native NVCC + NVIDIA T4 on Modal",
                "features": [
                    "Native CUDA C++ compilation with NVCC",
                    "Any number of __global__ helpers and launches from solve",
                    "Private scratch allocations and CUDA streams",
                    "Compute Sanitizer checks",
                    "CUDA-event benchmark timings",
                ],
                "limitations": [
                    "No preprocessor directives or host filesystem/process APIs",
                    "The generated solve signature and supplied buffers must remain unchanged",
                ],
                "disclosure": "Submitted source is compiled by NVCC and executed in an isolated NVIDIA T4 Modal container. Only this attested native result can produce acceptance or performance data.",
            },
            {
                "id": "triton", "display_name": "Triton", "editor_language": "python",
                "availability": "available", "execution_mode": "nvidia_cloud",
                "status_label": "Native Triton + NVIDIA T4 on Modal", "performance_valid": False,
                "cloud_available": True,
                "cloud_status_label": "Native Triton + NVIDIA T4 on Modal",
                "features": ["Real Triton compiler", "Multiple @triton.jit helpers", "solve(buffers, params) multi-kernel orchestration", "Native CUDA tensor buffers", "Runner-owned scratch_like temporary buffers"],
                "limitations": ["Host solve may orchestrate JIT helpers and request runner-owned same-shape scratch buffers", "Correctness-only; no leaderboard-valid timing yet"],
                "disclosure": "Submitted source is compiled by Triton and executed on an NVIDIA T4 through Modal. A solve wrapper may launch any number of JIT helpers and request temporary device storage with buffers.scratch_like(name); a legacy single-kernel entry point remains supported.",
            },
            {
                "id": "pytorch", "display_name": "PyTorch", "editor_language": "python",
                "availability": "available", "execution_mode": "nvidia_cloud",
                "status_label": "Native PyTorch CUDA on Modal", "performance_valid": False,
                "cloud_available": True,
                "cloud_status_label": "Native PyTorch CUDA on Modal",
                "features": ["Real PyTorch CUDA tensors", "Helper functions and modules", "One public solve orchestration entry point"],
                "limitations": [
                    "Whole-operation PyTorch code rather than a custom GPU kernel",
                    "Correctness-only; no leaderboard-valid timing yet",
                ],
                "disclosure": "Submitted source runs with real PyTorch tensors on an NVIDIA T4 Modal worker. Only that attested native result can be accepted.",
            },
            {
                "id": "jax", "display_name": "JAX", "editor_language": "python",
                "availability": "available", "execution_mode": "nvidia_cloud",
                "status_label": "Native JAX/XLA CUDA on Modal", "performance_valid": False,
                "cloud_available": True,
                "cloud_status_label": "Native JAX/XLA CUDA on Modal",
                "features": ["Real JAX arrays", "XLA GPU execution", "Helper functions and jax.jit", "One public solve orchestration entry point"],
                "limitations": [
                    "Correctness-only; no leaderboard-valid timing yet",
                ],
                "disclosure": "Submitted source runs with the real JAX/XLA GPU stack on an NVIDIA T4 Modal worker. Only that attested native result can be accepted.",
            },
            {
                "id": "mojo", "display_name": "Mojo", "editor_language": "python",
                "availability": "available", "execution_mode": "nvidia_cloud",
                "status_label": "Native Mojo compiler + NVIDIA T4 on Modal", "performance_valid": False,
                "cloud_available": True,
                "cloud_status_label": "Native Mojo compiler + NVIDIA T4 on Modal",
                "features": ["Official Mojo compiler", "DeviceContext launchers", "Any number of helper GPU functions and launches from solve", "GPU pointers and editable launch dimensions"],
                "limitations": ["A public solve(ctx, ...) launcher is required", "Correctness-only; no leaderboard-valid timing yet"],
                "disclosure": "Submitted source is compiled by the official Mojo toolchain and executed on an NVIDIA T4 Modal worker. Helper functions need not be named kernel.",
            },
            {
                "id": "cute", "display_name": "CuTe DSL", "editor_language": "python",
                "availability": "available", "execution_mode": "nvidia_cloud",
                "status_label": "Native NVIDIA CuTe DSL + L4 on Modal", "performance_valid": False,
                "cloud_available": True,
                "cloud_status_label": "Native NVIDIA CuTe DSL + L4 on Modal",
                "features": ["Real NVIDIA CuTe DSL compiler", "Multiple @cute.kernel helpers", "@cute.jit solve orchestration", "Native layout/copy/MMA APIs"],
                "limitations": ["A public @cute.jit solve entry point is required", "Correctness-only; no leaderboard-valid timing yet"],
                "disclosure": "Submitted source is compiled by NVIDIA CuTe DSL and executed on an NVIDIA L4 Modal worker. The solve entry point may orchestrate multiple kernels.",
            },
        ],
    }


def _first_case(task_id: str) -> tuple[Any, dict[str, Any]]:
    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        raise KeyError(f"Unknown GPU task '{task_id}'.")
    return spec, _make_cases(spec)[0]


def _tensor_starter(task_id: str, runtime_id: str) -> str:
    spec, first = _first_case(task_id)
    inputs = [name for name in first["buffers"] if name not in first["expected"]]
    import_lines = "import torch" if runtime_id == "pytorch" else "import jax\nimport jax.numpy as jnp"
    framework = "PyTorch" if runtime_id == "pytorch" else "JAX"
    return f'''{import_lines}

# Whole-operation {framework} contract. Input buffers are flat arrays; use
# params for shapes. Return the output tensor, or a mapping for multiple outputs.
def solve(buffers, params):
    {', '.join(inputs) if inputs else 'inputs'} = {', '.join(f'buffers[{name!r}]' for name in inputs) if inputs else 'buffers'}
    # TODO: implement {spec.title}
    raise NotImplementedError
'''


def _triton_starter(task_id: str) -> str:
    spec, _ = _first_case(task_id)
    first = _base_cases(spec)[0]
    buffer_names = list(first["buffers"])
    parameter_names = list(first["params"])
    names = [*buffer_names, *parameter_names]
    block_x, block_y, block_z = (int(value) for value in first["block"])

    def host_expression(expression: str) -> str:
        expression = expression.replace(" / ", " // ")
        return re.sub(
            r"\b[A-Za-z_]\w*\b",
            lambda match: f"params[{match.group(0)!r}]",
            expression,
        )

    logical = tuple(host_expression(expression) for expression in _logical_expressions(task_id))
    arguments = ",\n        ".join(
        [*(f"buffers[{name!r}]" for name in buffer_names), *(f"params[{name!r}]" for name in parameter_names)]
    )
    return f'''import triton
import triton.language as tl

@triton.jit
def kernel({', '.join(names)}, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr, BLOCK_Z: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_z = tl.program_id(2)
    offsets = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    # TODO: implement {spec.title} with masked tl.load/tl.store operations.
    pass

def solve(buffers, params):
    # Host orchestration contract: launch one or more @triton.jit helpers using
    # the supplied preallocated buffers and scalar params, then return None.
    BLOCK_X, BLOCK_Y, BLOCK_Z = {block_x}, {block_y}, {block_z}
    grid = (
        triton.cdiv({logical[0]}, BLOCK_X),
        triton.cdiv({logical[1]}, BLOCK_Y),
        triton.cdiv({logical[2]}, BLOCK_Z),
    )
    kernel[grid](
        {arguments},
        BLOCK_X=BLOCK_X,
        BLOCK_Y=BLOCK_Y,
        BLOCK_Z=BLOCK_Z,
    )
'''


def _mojo_starter(task_id: str) -> str:
    from .cuda_emulator import cuda_kernel_contract

    spec, parameters, _ = cuda_kernel_contract(task_id)
    kernel_parameters: list[str] = []
    solve_parameters: list[str] = ["ctx: DeviceContext"]
    names: list[str] = []
    for declaration in parameters:
        original_name = declaration.rstrip().split()[-1].lstrip("*")
        name = "output" if original_name == "out" else original_name
        names.append(name)
        pointer = "*" in declaration
        if "float" in declaration or "double" in declaration:
            scalar, dtype = "Float32", "float32"
        elif "uint32" in declaration or "unsigned int" in declaration:
            scalar, dtype = "UInt32", "uint32"
        elif "64" in declaration or "long" in declaration:
            scalar, dtype = "Int64", "int64"
        else:
            scalar, dtype = "Int", "int32"
        if pointer:
            kernel_parameters.append(
                f"{name}: UnsafePointer[mut=True, {scalar}, MutAnyOrigin]"
            )
            solve_parameters.append(f"{name}: DeviceBuffer[DType.{dtype}]")
        else:
            kernel_parameters.append(f"{name}: {scalar}")
            solve_parameters.append(f"{name}: {scalar}")
    kernel_signature = ", ".join(kernel_parameters)
    solve_signature = ", ".join(solve_parameters)
    arguments = ", ".join(names)
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

def kernel({kernel_signature}):
    var global_x = block_idx.x * block_dim.x + thread_idx.x
    var global_y = block_idx.y * block_dim.y + thread_idx.y
    var global_z = block_idx.z * block_dim.z + thread_idx.z
    # TODO: implement {spec.title} and guard every logical dimension.
    pass

def solve({solve_signature}) raises:
    # You own the launch configuration. Keep each block at or below 1,024 threads.
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(1, 1, 1), block_dim=(128, 1, 1))
'''


def _cute_starter(task_id: str) -> str:
    from .cuda_emulator import cuda_kernel_contract

    spec, parameters, _ = cuda_kernel_contract(task_id)
    converted: list[str] = []
    names: list[str] = []
    for declaration in parameters:
        name = declaration.rstrip().split()[-1].lstrip("*")
        names.append(name)
        if "*" in declaration:
            annotation = "cute.Tensor"
        elif "float" in declaration or "double" in declaration:
            annotation = "cutlass.Float32"
        elif "64" in declaration or "long" in declaration:
            annotation = "cutlass.Int64"
        else:
            annotation = "cutlass.Int32"
        converted.append(f"{name}: {annotation}")
    signature = ", ".join(converted)
    arguments = ", ".join(names)
    return f'''import cutlass
import cutlass.cute as cute

@cute.kernel
def kernel({signature}):
    thread_x, thread_y, thread_z = cute.arch.thread_idx()
    block_x, block_y, block_z = cute.arch.block_idx()
    block_dim_x, block_dim_y, block_dim_z = cute.arch.block_dim()
    global_x = block_x * block_dim_x + thread_x
    global_y = block_y * block_dim_y + thread_y
    global_z = block_z * block_dim_z + thread_z
    # TODO: implement {spec.title} and guard every logical dimension.
    pass

@cute.jit
def solve({signature}):
    # You own the launch configuration. Keep each block at or below 1,024 threads.
    kernel({arguments}).launch(grid=(1, 1, 1), block=(128, 1, 1))
'''


def starter_for(task_id: str, runtime_id: str, legacy_starter: str) -> str:
    if runtime_id == "cuda": return starter_cuda_code(task_id)
    if runtime_id == "triton": return _triton_starter(task_id)
    if runtime_id in {"pytorch", "jax"}: return _tensor_starter(task_id, runtime_id)
    if runtime_id == "mojo": return _mojo_starter(task_id)
    if runtime_id == "cute": return _cute_starter(task_id)
    return legacy_starter


def variant_for(task_id: str, runtime_id: str, legacy_starter: str, legacy_solution: str) -> dict[str, Any]:
    capabilities = {runtime["id"]: runtime for runtime in runtime_capabilities()["runtimes"]}
    if runtime_id not in capabilities:
        raise KeyError(f"Unknown runtime '{runtime_id}'.")
    runtime = capabilities[runtime_id]
    if runtime_id == "cuda":
        solution = model_cuda_code(task_id)
    else:
        solution = model_solution_for(task_id, runtime_id)
    return {
        "runtime_id": runtime_id,
        "status": runtime["availability"],
        "editor_language": runtime["editor_language"],
        "initial_code": starter_for(task_id, runtime_id, legacy_starter),
        "solution": solution,
        "solution_status": "available" if solution else "planned",
        "disclosure": runtime["disclosure"],
        "limitations": runtime["limitations"],
    }


def _execute_translated(task_id: str, source: str, runtime_id: str) -> dict[str, Any]:
    try:
        translated = translate_mojo_subset(source) if runtime_id == "mojo" else translate_cute_profile(source)
    except (MojoSubsetError, CuteProfileError) as error:
        spec = _SPECS_BY_ID.get(task_id)
        total = len(_make_cases(spec)) if spec else 0
        return {"success": False, "error": str(error), "passed": 0, "total": total, "tests": []}
    return execute_gpu_code(task_id, translated)


def _execute_triton(task_id: str, source: str) -> dict[str, Any]:
    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        return {"success": False, "error": f"Unknown GPU task '{task_id}'.", "passed": 0, "total": 0, "tests": []}
    cases = _make_cases(spec)
    stdout_capture, stderr_capture = io.StringIO(), io.StringIO()
    try:
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            compiled = compile_triton_source(source)
            kernel = None if compiled.has_orchestrator else compiled.kernel()
    except Exception as error:
        return {"success": False, "error": "Triton compatibility compilation failed.", "traceback": str(error), "passed": 0, "total": len(cases), "tests": []}

    parameter_names = list(kernel.signature.parameters) if kernel is not None else []
    tests: list[dict[str, Any]] = []
    simulations: list[dict[str, Any]] = []
    for case in cases:
        trace = TraceState()
        raw_buffers = {name: SimBuffer(name, copy.deepcopy(values), trace) for name, values in case["buffers"].items()}
        buffers = TritonBufferMap(
            raw_buffers,
            lambda reference, scratch_name: SimBuffer(
                scratch_name, [0.0] * len(reference), trace,
            ),
        )
        arguments: list[Any] = []
        meta: dict[str, Any] = {}
        unknown: list[str] = []
        for name in parameter_names:
            if name in buffers: arguments.append(buffers[name])
            elif name in case["params"]: arguments.append(case["params"][name])
            elif name in {"BLOCK", "BLOCK_SIZE", "BLOCK_X"}: meta[name] = case["block"][0]
            elif name == "BLOCK_Y": meta[name] = case["block"][1]
            elif name == "BLOCK_Z": meta[name] = case["block"][2]
            elif name == "KF_SINGLE_PROGRAM": meta[name] = 1
            elif name == "KF_SCALAR_MODEL": meta[name] = 1
            elif name == "KF_REDUCTION_BLOCK":
                params = case["params"]
                item_count = int(params.get("n") or (
                    int(params.get("depth", 1))
                    * int(params.get("rows", 1))
                    * int(params.get("cols", 1))
                ))
                meta[name] = 1 << (max(1, item_count) - 1).bit_length()
            else: unknown.append(name)
        started = time.perf_counter()
        failures: list[str] = []
        try:
            if compiled.has_orchestrator:
                compiled.run(buffers, dict(case["params"]))
            else:
                if unknown:
                    raise TritonCompatibilityError(f"Kernel parameters do not match this task: {', '.join(unknown)}")
                if "KF_SINGLE_PROGRAM" in parameter_names:
                    launch_grid = (1,)
                elif "KF_REDUCTION_BLOCK" in parameter_names:
                    launch_grid = (1,)
                elif "KF_SCALAR_MODEL" in parameter_names:
                    launch_grid = tuple(case["logical"])
                else:
                    launch_grid = case["grid"]
                assert kernel is not None
                kernel.launch(launch_grid, *arguments, **meta)
            for name, expected in case["expected"].items():
                matches, error = _values_close(buffers[name].values(), expected)
                if not matches and error: failures.append(f"{name}: {error}")
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
        elapsed = (time.perf_counter() - started) * 1000
        tests.append({"name": case["name"], "category": "Correctness", "passed": not failures, "time_ms": elapsed, "error_msg": "; ".join(failures) if failures else None})
        simulations.append({
            "grid": case["grid"], "block": case["block"], "logical": case["logical"],
            "threads_launched": math.prod(case["grid"]) * math.prod(case["block"]), "memory_events": trace.events,
            "memory_event_count": len(trace.events), "race_warnings": trace.race_warnings(),
            "outputs": {name: buffers[name].values() for name in case["expected"]},
        })
    passed = sum(test["passed"] for test in tests)
    return {"success": passed == len(tests), "passed": passed, "total": len(tests), "total_time_ms": sum(test["time_ms"] for test in tests), "tests": tests, "simulation": simulations[0] if simulations else None, "stdout": stdout_capture.getvalue(), "stderr": stderr_capture.getvalue()}


def execute_runtime(task_id: str, source: str, runtime_id: str) -> dict[str, Any]:
    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        return {"success": False, "error": f"Unknown GPU task '{task_id}'.", "passed": 0, "total": 0, "tests": []}
    cases = _make_cases(spec)
    if runtime_id == "cuda": result = execute_cuda_code(task_id, source)
    elif runtime_id == "triton": result = _execute_triton(task_id, source)
    elif runtime_id == "pytorch":
        from .tensor_pytorch import execute_pytorch_code

        result = execute_pytorch_code(source, cases)
    elif runtime_id == "jax":
        from .tensor_jax import execute_jax_compat_code

        result = execute_jax_compat_code(source, cases)
    elif runtime_id == "mojo": result = execute_mojo_compat(task_id, source, cases)
    elif runtime_id == "cute":
        result = execute_cute_compat(source, cases, task_id=task_id)
    else: return {"success": False, "error": f"Unknown runtime '{runtime_id}'.", "passed": 0, "total": len(cases), "tests": []}
    result["runtime_id"] = runtime_id
    result["execution"] = {
        "mode": "developer_compatibility",
        "authority": "none",
        "authoritative": False,
        "checker": "Developer-only compatibility scaffold",
        "performance_valid": False,
        "acceptance_eligible": False,
        "model_readiness_eligible": False,
        "baseline_eligible": False,
        "disclosure": (
            "Local compatibility execution is unit-test scaffolding only. It cannot "
            "accept a learner submission, certify a model solution, or seed any baseline."
        ),
    }
    if not result.get("success", False):
        failure_case = _smallest_failure_case(result, cases)
        if failure_case is not None:
            result["failure_case"] = failure_case
    return result
