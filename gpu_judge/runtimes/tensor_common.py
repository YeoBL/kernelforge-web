"""Shared machinery for tensor-oriented correctness runners.

The existing GPU simulator invokes one ``kernel`` call per work item. Tensor
frameworks instead express the whole operation at once, so these modes use:

    def solve(buffers, params):
        return {"out": ...}

``buffers`` contains input tensors only. ``params`` contains the task's scalar
shape/configuration values. A task with one output may return that tensor
directly; multiple-output tasks must return a mapping keyed by output name.

This module limits imports and obvious Python escape hatches, but an in-process
Python evaluator is not a security boundary. Production integration must run
each submission in a resource-limited child process with a wall-clock timeout.
"""

from __future__ import annotations

import ast
import io
import math
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class RuntimeDescriptor:
    id: str
    label: str
    implementation: str
    available: bool
    accelerated: bool
    device: str
    limitations: tuple[str, ...] = ()


class TensorAdapter(Protocol):
    descriptor: RuntimeDescriptor
    allowed_imports: frozenset[str]

    def namespace(self) -> dict[str, Any]: ...

    def import_module(
        self,
        name: str,
        globals_: Mapping[str, Any] | None,
        locals_: Mapping[str, Any] | None,
        fromlist: Sequence[str],
        level: int,
    ) -> Any: ...

    def tensor(self, values: list[Any]) -> Any: ...

    def values(self, value: Any) -> list[Any]: ...

    def synchronize(self) -> None: ...


_SAFE_BUILTINS: dict[str, Any] = {
    "__build_class__": __build_class__,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
}


class SubmissionRejected(ValueError):
    """Raised when source uses syntax outside the local correctness sandbox."""


def _validate_source(code: str, allowed_imports: frozenset[str]) -> ast.Module:
    tree = ast.parse(code, filename="<tensor_solution>", mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise SubmissionRejected("Global and nonlocal declarations are not supported.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SubmissionRejected("Dunder attribute access is not supported.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise SubmissionRejected("Dunder names are not supported.")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_imports:
                    raise SubmissionRejected(f"Import '{alias.name}' is not available in this runtime.")
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level or module not in allowed_imports:
                raise SubmissionRejected(f"Import from '{module or '.'}' is not available in this runtime.")
    return tree


def _normalise_outputs(result: Any, expected_names: list[str]) -> dict[str, Any]:
    if isinstance(result, Mapping):
        missing = [name for name in expected_names if name not in result]
        if missing:
            raise ValueError(f"solve() did not return output(s): {', '.join(missing)}")
        return {name: result[name] for name in expected_names}
    if len(expected_names) == 1:
        return {expected_names[0]: result}
    raise ValueError("solve() must return a mapping for a task with multiple outputs.")


def _values_close(actual: list[Any], expected: list[Any]) -> tuple[bool, str | None]:
    if len(actual) != len(expected):
        return False, f"Expected {len(expected)} values, got {len(actual)}"
    for index, (left, right) in enumerate(zip(actual, expected)):
        if isinstance(right, float):
            try:
                matches = math.isclose(float(left), right, rel_tol=1e-5, abs_tol=1e-5)
            except (TypeError, ValueError):
                matches = False
            if not matches:
                return False, f"Index {index}: expected {right:.6g}, got {left!r}"
        elif left != right:
            return False, f"Index {index}: expected {right!r}, got {left!r}"
    return True, None


def execute_tensor_code(
    code: str,
    cases: Sequence[Mapping[str, Any]],
    adapter: TensorAdapter,
) -> dict[str, Any]:
    """Compile one submission and check it against existing GPU task cases."""

    stdout_capture, stderr_capture = io.StringIO(), io.StringIO()
    try:
        tree = _validate_source(code, adapter.allowed_imports)
        builtins = dict(_SAFE_BUILTINS)
        builtins["__import__"] = adapter.import_module
        namespace = {"__builtins__": builtins, "__name__": "submission", **adapter.namespace()}
        with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
            exec(compile(tree, "<tensor_solution>", "exec"), namespace)
    except Exception as error:
        return {
            "success": False,
            "error": "Syntax or setup error in your tensor solution.",
            "traceback": "".join(traceback.format_exception_only(type(error), error)).strip(),
            "passed": 0,
            "total": len(cases),
            "tests": [],
            "runtime": asdict(adapter.descriptor),
            "stdout": stdout_capture.getvalue(),
            "stderr": stderr_capture.getvalue(),
        }

    solve = namespace.get("solve")
    if not callable(solve):
        return {
            "success": False,
            "error": "Define a callable `solve(buffers, params)`.",
            "passed": 0,
            "total": len(cases),
            "tests": [],
            "runtime": asdict(adapter.descriptor),
            "stdout": stdout_capture.getvalue(),
            "stderr": stderr_capture.getvalue(),
        }

    tests: list[dict[str, Any]] = []
    for case in cases:
        expected = dict(case["expected"])
        input_buffers = {
            name: adapter.tensor(list(values))
            for name, values in case["buffers"].items()
        }
        started = time.perf_counter()
        failures: list[str] = []
        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                parameters = dict(case["params"])
                invoke = getattr(adapter, "invoke", None)
                returned = (
                    invoke(solve, input_buffers, parameters)
                    if callable(invoke)
                    else solve(input_buffers, parameters)
                )
                adapter.synchronize()
            outputs = _normalise_outputs(returned, list(expected))
            for name, wanted in expected.items():
                got = adapter.values(outputs[name])
                matches, detail = _values_close(got, list(wanted))
                if not matches and detail:
                    failures.append(f"{name}: {detail}")
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
        elapsed_ms = (time.perf_counter() - started) * 1000
        tests.append(
            {
                "name": str(case["name"]),
                "category": "Correctness",
                "passed": not failures,
                "time_ms": elapsed_ms,
                "error_msg": "; ".join(failures) if failures else None,
                "stdout": "",
                "stderr": "",
            }
        )

    passed = sum(bool(test["passed"]) for test in tests)
    return {
        "success": passed == len(tests),
        "passed": passed,
        "total": len(tests),
        "total_time_ms": sum(float(test["time_ms"]) for test in tests),
        "tests": tests,
        "runtime": asdict(adapter.descriptor),
        "stdout": stdout_capture.getvalue(),
        "stderr": stderr_capture.getvalue(),
    }
