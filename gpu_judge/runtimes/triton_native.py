"""Native Triton correctness runner for isolated NVIDIA Modal containers."""

from __future__ import annotations

import ast
import importlib.util
import inspect
from pathlib import Path
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from typing import Any, Mapping, Sequence

import torch
import triton
import triton.language as tl

from gpu_judge.engine import _values_close


class TritonSourceError(ValueError):
    """Raised when a source file does not expose the required Triton kernel."""


def _load_kernel(source: str) -> Any:
    tree = ast.parse(source, filename="<triton_solution>", mode="exec")
    allowed = {"triton", "triton.language", "math"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed:
                    raise TritonSourceError(f"Import '{alias.name}' is not available in the Triton worker.")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in allowed:
                raise TritonSourceError(f"Import from '{node.module or '.'}' is not available in the Triton worker.")

    temporary = tempfile.TemporaryDirectory(prefix="kernelforge_triton_")
    path = Path(temporary.name) / "submission.py"
    path.write_text(source, encoding="utf-8")
    module_name = f"kernelforge_triton_submission_{id(temporary)}"
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        temporary.cleanup()
        raise TritonSourceError("KernelForge could not create the Triton source module.")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    try:
        specification.loader.exec_module(module)
    except Exception:
        temporary.cleanup()
        sys.modules.pop(module_name, None)
        raise
    kernel = getattr(module, "kernel", None)
    if kernel is None or not hasattr(kernel, "__getitem__"):
        temporary.cleanup()
        raise TritonSourceError("Define a `@triton.jit` function named `kernel`.")
    # Triton and inspect may revisit the defining file during lazy compilation.
    # Keep it alive for the lifetime of the returned JITFunction.
    kernel._kernelforge_temporary_directory = temporary
    return kernel


def _parameter_names(kernel: Any) -> list[str]:
    function = getattr(kernel, "fn", None)
    if function is None:
        raise TritonSourceError("KernelForge could not inspect the Triton kernel signature.")
    return list(inspect.signature(function).parameters)


def _tensor(values: Sequence[Any]) -> torch.Tensor:
    return torch.tensor(list(values), device="cuda")


def _power_of_two_block(case: Mapping[str, Any]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    block = tuple(1 << (max(1, int(value)) - 1).bit_length() for value in case["block"])
    logical = tuple(int(value) for value in case["logical"])
    grid = tuple((logical[axis] + block[axis] - 1) // block[axis] for axis in range(3))
    return block, grid


def execute_native_triton(source: str, cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compile and execute a learner Triton kernel against shared fixtures."""

    stdout_capture, stderr_capture = StringIO(), StringIO()
    setup_started = time.perf_counter()
    try:
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            kernel = _load_kernel(source)
        names = _parameter_names(kernel)
    except Exception as error:
        return {
            "success": False,
            "error": "Triton source setup failed.",
            "traceback": "".join(traceback.format_exception_only(type(error), error)).strip(),
            "passed": 0,
            "total": len(cases),
            "tests": [],
            "compile_time_ms": (time.perf_counter() - setup_started) * 1000,
            "stdout": stdout_capture.getvalue(),
            "stderr": stderr_capture.getvalue(),
        }

    tests: list[dict[str, Any]] = []
    compile_time_ms = 0.0
    for case_index, case in enumerate(cases):
        block, grid = _power_of_two_block(case)
        buffers = {name: _tensor(values) for name, values in case["buffers"].items()}
        arguments: list[Any] = []
        meta: dict[str, Any] = {}
        unknown: list[str] = []
        for name in names:
            if name in buffers:
                arguments.append(buffers[name])
            elif name in case["params"]:
                arguments.append(case["params"][name])
            elif name in {"BLOCK", "BLOCK_SIZE", "BLOCK_X"}:
                meta[name] = block[0]
            elif name == "BLOCK_Y":
                meta[name] = block[1]
            elif name == "BLOCK_Z":
                meta[name] = block[2]
            elif name == "KF_SINGLE_PROGRAM":
                meta[name] = 1
            else:
                unknown.append(name)

        failures: list[str] = []
        started = time.perf_counter()
        try:
            if unknown:
                raise TritonSourceError(f"Kernel parameters do not match this task: {', '.join(unknown)}")
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                launch_grid = (1,) if "KF_SINGLE_PROGRAM" in names else grid
                kernel[launch_grid](*arguments, **meta)
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000
            if case_index == 0:
                # The first launch includes Triton JIT compilation and is kept
                # separate from the correctness execution total.
                compile_time_ms = elapsed_ms
            for name, expected in case["expected"].items():
                actual = buffers[name].detach().reshape(-1).cpu().tolist()
                matches, detail = _values_close(actual, list(expected))
                if not matches and detail:
                    failures.append(f"{name}: {detail}")
        except Exception as error:
            elapsed_ms = (time.perf_counter() - started) * 1000
            failures.append(f"{type(error).__name__}: {error}")
        tests.append(
            {
                "name": str(case["name"]),
                "category": "Correctness",
                "passed": not failures,
                "time_ms": elapsed_ms,
                "error_msg": "; ".join(failures) if failures else None,
            }
        )

    passed = sum(bool(test["passed"]) for test in tests)
    return {
        "success": passed == len(tests),
        "passed": passed,
        "total": len(tests),
        "tests": tests,
        "total_time_ms": sum(float(test["time_ms"]) for test in tests[1:]),
        "compile_time_ms": compile_time_ms,
        "stdout": stdout_capture.getvalue(),
        "stderr": stderr_capture.getvalue(),
    }


__all__ = ["TritonSourceError", "execute_native_triton"]
