"""Fast local compatibility interpreter for genuine CuTe DSL Python source."""

from __future__ import annotations

import ast
import copy
import math
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from gpu_judge.engine import SimBuffer, TraceState, _values_close


class CuteCompatibilityError(ValueError):
    pass


def _dim(value: Any) -> tuple[int, int, int]:
    if isinstance(value, int):
        return (value, 1, 1)
    values = tuple(int(item) for item in value)
    if not 1 <= len(values) <= 3:
        raise CuteCompatibilityError("CuTe launch dimensions must have one to three axes.")
    return values + (1,) * (3 - len(values))


class _Arch:
    def __init__(self) -> None:
        self.thread = (0, 0, 0)
        self.block = (0, 0, 0)
        self.block_shape = (1, 1, 1)
        self.grid_shape = (1, 1, 1)

    def thread_idx(self): return self.thread
    def block_idx(self): return self.block
    def block_dim(self): return self.block_shape
    def grid_dim(self): return self.grid_shape


class _KernelLaunch:
    def __init__(self, function: Any, arguments: tuple[Any, ...], arch: _Arch) -> None:
        self.function = function
        self.arguments = arguments
        self.arch = arch

    def launch(self, *, grid: Any, block: Any, **_: Any) -> None:
        self.arch.grid_shape = _dim(grid)
        self.arch.block_shape = _dim(block)
        for bz in range(self.arch.grid_shape[2]):
            for by in range(self.arch.grid_shape[1]):
                for bx in range(self.arch.grid_shape[0]):
                    self.arch.block = (bx, by, bz)
                    for tz in range(self.arch.block_shape[2]):
                        for ty in range(self.arch.block_shape[1]):
                            for tx in range(self.arch.block_shape[0]):
                                self.arch.thread = (tx, ty, tz)
                                self.function(*self.arguments)


class _FakeCute:
    Tensor = object
    Shape = object
    Layout = object

    def __init__(self) -> None:
        self.arch = _Arch()

    def kernel(self, function: Any) -> Any:
        def wrapper(*arguments: Any) -> _KernelLaunch:
            return _KernelLaunch(function, arguments, self.arch)
        wrapper.__name__ = function.__name__
        return wrapper

    def jit(self, function: Any) -> Any:
        return function

    @staticmethod
    def size(value: Any, **_: Any) -> int:
        try: return len(value)
        except TypeError: return int(value)

    @staticmethod
    def elem_less(left: Any, right: Any) -> bool:
        return left < right

    exp = staticmethod(math.exp)
    log = staticmethod(math.log)
    log1p = staticmethod(math.log1p)
    sqrt = staticmethod(math.sqrt)
    sin = staticmethod(math.sin)
    cos = staticmethod(math.cos)
    tanh = staticmethod(math.tanh)


class _FakeCutlass(SimpleNamespace):
    Int32 = int
    Int64 = int
    Float32 = float
    Float64 = float
    Boolean = bool

    @staticmethod
    def max(left: Any, right: Any) -> Any: return max(left, right)
    @staticmethod
    def min(left: Any, right: Any) -> Any: return min(left, right)


_SAFE_BUILTINS = {
    "abs": abs, "bool": bool, "divmod": divmod, "enumerate": enumerate, "float": float,
    "int": int, "len": len, "max": max, "min": min, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted, "sum": sum, "zip": zip, "list": list,
}


def _compile(source: str) -> tuple[Any, _FakeCute]:
    tree = ast.parse(source, filename="<cute_compat>", mode="exec")
    allowed = {"cutlass", "cutlass.cute", "math"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise CuteCompatibilityError("Global and nonlocal declarations are not supported.")
        if isinstance(node, ast.Import):
            if any(alias.name not in allowed for alias in node.names):
                raise CuteCompatibilityError("Only cutlass, cutlass.cute, and math imports are supported locally.")
        if isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in allowed:
                raise CuteCompatibilityError("That import is not supported by the local CuTe checker.")

    # The real modules are represented by the small objects injected below.
    # Removing their import statements avoids depending on Python's package
    # import bookkeeping while preserving the submitted kernel unchanged for
    # cloud compilation.
    tree.body = [
        node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    ast.fix_missing_locations(tree)

    cute = _FakeCute()
    cutlass = _FakeCutlass(cute=cute)

    def import_module(name: str, *_: Any, **__: Any) -> Any:
        if name == "math": return math
        if name == "cutlass.cute": return cute
        if name == "cutlass": return cutlass
        raise ImportError(name)

    builtins = dict(_SAFE_BUILTINS, __import__=import_module)
    namespace = {"__builtins__": builtins, "cutlass": cutlass, "cute": cute, "math": math}
    exec(compile(tree, "<cute_compat>", "exec"), namespace)
    solve = namespace.get("solve")
    if not callable(solve):
        raise CuteCompatibilityError("Define a `@cute.jit` function named `solve`.")
    return solve, cute


def execute_cute_compat(source: str, cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    try:
        solve, _ = _compile(source)
    except Exception as error:
        return {"success": False, "error": "CuTe local compatibility setup failed.", "traceback": f"{type(error).__name__}: {error}", "passed": 0, "total": len(cases), "tests": []}

    tests: list[dict[str, Any]] = []
    first_simulation: dict[str, Any] | None = None
    import inspect
    names = list(inspect.signature(solve).parameters)
    for case in cases:
        trace = TraceState()
        buffers = {name: SimBuffer(name, copy.deepcopy(values), trace) for name, values in case["buffers"].items()}
        arguments, unknown = [], []
        for name in names:
            if name in buffers: arguments.append(buffers[name])
            elif name in case["params"]: arguments.append(case["params"][name])
            else: unknown.append(name)
        failures: list[str] = []
        started = time.perf_counter()
        try:
            if unknown: raise CuteCompatibilityError("solve parameters do not match this task: " + ", ".join(unknown))
            solve(*arguments)
            for name, expected in case["expected"].items():
                matches, detail = _values_close(buffers[name].values(), list(expected))
                if not matches and detail: failures.append(f"{name}: {detail}")
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
        elapsed = (time.perf_counter() - started) * 1000
        tests.append({"name": str(case["name"]), "category": "Correctness", "passed": not failures, "time_ms": elapsed, "error_msg": "; ".join(failures) if failures else None})
        if first_simulation is None:
            first_simulation = {"grid": case["grid"], "block": case["block"], "logical": case["logical"], "memory_events": trace.events, "memory_event_count": len(trace.events), "race_warnings": trace.race_warnings(), "outputs": {name: buffers[name].values() for name in case["expected"]}}
    passed = sum(bool(test["passed"]) for test in tests)
    return {"success": passed == len(tests), "passed": passed, "total": len(tests), "tests": tests, "total_time_ms": sum(float(test["time_ms"]) for test in tests), "simulation": first_simulation}


__all__ = ["CuteCompatibilityError", "execute_cute_compat"]
