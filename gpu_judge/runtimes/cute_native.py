"""Native NVIDIA CuTe DSL correctness runner for Modal GPU containers."""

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

from gpu_judge.engine import _values_close
from gpu_judge.runtimes.cute_workspaces import (
    constexpr_parameter_names,
    workspace_elements,
    workspace_is_integer,
    workspace_names,
)


class CuteSourceError(ValueError):
    """Raised when submitted source does not expose the CuTe DSL contract."""


def _specialization_key(
    names: Sequence[str],
    tensors: Mapping[str, Any],
    params: Mapping[str, Any],
    constexpr_names: frozenset[str],
) -> tuple[tuple[Any, ...], ...]:
    """Describe the CuTe compile-time ABI for one correctness case.

    Every tensor is passed through ``mark_layout_dynamic()``, so its element
    count is deliberately absent. Dtype remains part of the specialization;
    annotated runtime scalars specialize by Python kind, while Constexpr
    parameters additionally specialize by value.
    """
    key: list[tuple[Any, ...]] = []
    for name in names:
        if name in tensors:
            key.append((name, "tensor", str(tensors[name].dtype)))
            continue
        value = params[name]
        value_type = type(value).__qualname__
        if name in constexpr_names:
            key.append((name, "constexpr", value_type, value))
        else:
            key.append((name, "scalar", value_type))
    return tuple(key)


def _load_solve(source: str) -> tuple[Any, tempfile.TemporaryDirectory[str]]:
    tree = ast.parse(source, filename="<cute_solution>", mode="exec")
    allowed = {"cutlass", "cutlass.cute", "cutlass.cute.runtime", "math"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed:
                    raise CuteSourceError(
                        f"Import '{alias.name}' is not available in the CuTe worker."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in allowed:
                raise CuteSourceError(
                    f"Import from '{node.module or '.'}' is not available in the CuTe worker."
                )

    temporary = tempfile.TemporaryDirectory(prefix="kernelforge_cute_")
    path = Path(temporary.name) / "submission.py"
    path.write_text(source, encoding="utf-8")
    module_name = f"kernelforge_cute_submission_{id(temporary)}"
    specification = importlib.util.spec_from_file_location(module_name, path)
    if specification is None or specification.loader is None:
        temporary.cleanup()
        raise CuteSourceError("KernelForge could not create the CuTe source module.")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    try:
        specification.loader.exec_module(module)
    except Exception:
        temporary.cleanup()
        sys.modules.pop(module_name, None)
        raise
    solve = getattr(module, "solve", None)
    if solve is None or not callable(solve):
        temporary.cleanup()
        raise CuteSourceError("Define a `@cute.jit` function named `solve`.")
    return solve, temporary


def execute_native_cute(
    source: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    task_id: str | None = None,
) -> dict[str, Any]:
    """Compile a genuine CuTe DSL submission and run every fixture on CUDA."""

    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    stdout_capture, stderr_capture = StringIO(), StringIO()
    setup_started = time.perf_counter()
    temporary: tempfile.TemporaryDirectory[str] | None = None
    try:
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            solve, temporary = _load_solve(source)
        names = list(inspect.signature(solve).parameters)
        constexpr_names = constexpr_parameter_names(source)
    except Exception as error:
        return {
            "success": False,
            "error": "CuTe DSL source setup failed.",
            "traceback": "".join(
                traceback.format_exception_only(type(error), error)
            ).strip(),
            "passed": 0,
            "total": len(cases),
            "tests": [],
            "compile_time_ms": (time.perf_counter() - setup_started) * 1000,
            "stdout": stdout_capture.getvalue(),
            "stderr": stderr_capture.getvalue(),
        }

    tests: list[dict[str, Any]] = []
    compile_time_ms = 0.0
    compiled_specializations: dict[tuple[tuple[Any, ...], ...], Any] = {}
    failed_specializations: dict[tuple[tuple[Any, ...], ...], str] = {}
    try:
        for case_index, case in enumerate(cases):
            tensors = {
                name: torch.tensor(list(values), device="cuda")
                for name, values in case["buffers"].items()
            }
            reference_tensor = tensors.get("out", next(iter(tensors.values())))
            for scratch_name in workspace_names(names):
                dtype = (
                    torch.int64
                    if workspace_is_integer(scratch_name, case)
                    else reference_tensor.dtype
                )
                tensors[scratch_name] = torch.empty(
                    workspace_elements(task_id, scratch_name, case),
                    dtype=dtype,
                    device="cuda",
                )
            arguments: list[Any] = []
            unknown: list[str] = []
            for name in names:
                if name in tensors:
                    arguments.append(from_dlpack(tensors[name]).mark_layout_dynamic())
                elif name in case["params"]:
                    arguments.append(case["params"][name])
                else:
                    unknown.append(name)

            failures: list[str] = []
            started = time.perf_counter()
            try:
                if unknown:
                    raise CuteSourceError(
                        "solve parameters do not match this task: " + ", ".join(unknown)
                    )
                with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                    specialization = _specialization_key(
                        names, tensors, case["params"], constexpr_names
                    )
                    prior_failure = failed_specializations.get(specialization)
                    if prior_failure is not None:
                        raise CuteSourceError(
                            "CuTe compilation already failed for this shared "
                            f"specialization: {prior_failure}"
                        )
                    compiled = compiled_specializations.get(specialization)
                    if compiled is None:
                        try:
                            compiled = cute.compile(solve, *arguments)
                        except Exception as error:
                            failed_specializations[specialization] = (
                                f"{type(error).__name__}: {error}"
                            )
                            raise
                        compiled_specializations[specialization] = compiled
                    # Constexpr arguments specialize the host program at
                    # compile time and are intentionally absent from the JIT
                    # executor's runtime ABI.
                    runtime_arguments = [
                        argument
                        for name, argument in zip(names, arguments)
                        if name not in constexpr_names
                    ]
                    compiled(*runtime_arguments)
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - started) * 1000
                compile_time_ms += elapsed_ms
                for name, expected in case["expected"].items():
                    actual = tensors[name].detach().reshape(-1).cpu().tolist()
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
    finally:
        if temporary is not None:
            temporary.cleanup()

    passed = sum(bool(test["passed"]) for test in tests)
    return {
        "success": passed == len(tests),
        "passed": passed,
        "total": len(tests),
        "tests": tests,
        "total_time_ms": sum(float(test["time_ms"]) for test in tests),
        "compile_time_ms": compile_time_ms,
        "stdout": stdout_capture.getvalue(),
        "stderr": stderr_capture.getvalue(),
    }


__all__ = ["CuteSourceError", "execute_native_cute"]
