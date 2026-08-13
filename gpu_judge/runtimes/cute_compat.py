"""Fast local compatibility interpreter for genuine CuTe DSL Python source."""

from __future__ import annotations

import ast
import copy
import math
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from gpu_judge.engine import SimBuffer, TraceState, _values_close
from gpu_judge.runtimes.cute_workspaces import (
    workspace_elements,
    workspace_is_integer,
    workspace_names,
)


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
        self.shared: dict[tuple[tuple[int, int, int], int], list[Any]] = {}

    def thread_idx(self): return self.thread
    def block_idx(self): return self.block
    def block_dim(self): return self.block_shape
    def grid_dim(self): return self.grid_shape

    @staticmethod
    def sync_threads() -> None:
        # Compatibility execution rewrites this call to a generator yield so
        # every simulated CTA thread reaches each barrier before any resumes.
        return None

    @staticmethod
    def atomic_add(pointer: Any, value: Any, **_: Any) -> Any:
        previous = pointer[0]
        pointer[0] = previous + value
        return previous

    @staticmethod
    def atomic_fmax(pointer: Any, value: Any, **_: Any) -> Any:
        previous = pointer[0]
        pointer[0] = max(previous, value)
        return previous

    @staticmethod
    def atomic_min(pointer: Any, value: Any, **_: Any) -> Any:
        previous = pointer[0]
        pointer[0] = min(previous, value)
        return previous


class _KernelLaunch:
    def __init__(self, function: Any, arguments: tuple[Any, ...], arch: _Arch) -> None:
        self.function = function
        self.arguments = arguments
        self.arch = arch

    def launch(self, *, grid: Any, block: Any, **_: Any) -> None:
        self.arch.shared.clear()
        self.arch.grid_shape = _dim(grid)
        self.arch.block_shape = _dim(block)
        for bz in range(self.arch.grid_shape[2]):
            for by in range(self.arch.grid_shape[1]):
                for bx in range(self.arch.grid_shape[0]):
                    self.arch.block = (bx, by, bz)
                    suspended: list[tuple[tuple[int, int, int], Any]] = []
                    for tz in range(self.arch.block_shape[2]):
                        for ty in range(self.arch.block_shape[1]):
                            for tx in range(self.arch.block_shape[0]):
                                self.arch.thread = (tx, ty, tz)
                                invocation = self.function(*self.arguments)
                                if hasattr(invocation, "__next__"):
                                    suspended.append(((tx, ty, tz), invocation))
                    # Barrier-bearing kernels are generators after the AST
                    # rewrite below. Advance the entire CTA one phase at a
                    # time, restoring each generator's thread coordinates.
                    while suspended:
                        next_phase: list[tuple[tuple[int, int, int], Any]] = []
                        for coordinates, invocation in suspended:
                            self.arch.thread = coordinates
                            try:
                                next(invocation)
                                next_phase.append((coordinates, invocation))
                            except StopIteration:
                                pass
                        suspended = next_phase


class _TensorArgument:
    """Expose the pointer-like surface of a native CuTe runtime tensor."""

    def __init__(self, buffer: Any) -> None:
        self._buffer = buffer
        self.iterator = self

    def __len__(self) -> int:
        return len(self._buffer)

    def __getitem__(self, index: int) -> Any:
        return self._buffer[index]

    def __setitem__(self, index: int, value: Any) -> None:
        self._buffer[index] = value

    def __add__(self, offset: int) -> "_TensorPointer":
        return _TensorPointer(self, int(offset))


class _TensorPointer:
    def __init__(self, tensor: _TensorArgument, offset: int) -> None:
        self._tensor = tensor
        self._offset = offset

    def __getitem__(self, index: int) -> Any:
        return self._tensor[self._offset + int(index)]

    def __setitem__(self, index: int, value: Any) -> None:
        self._tensor[self._offset + int(index)] = value

    def __add__(self, offset: int) -> "_TensorPointer":
        return _TensorPointer(self._tensor, self._offset + int(offset))


class _Layout:
    def __init__(self, shape: Any, stride: Any | None = None) -> None:
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if stride is None:
            running = 1
            strides: list[int] = []
            for size in reversed(self.shape):
                strides.append(running)
                running *= int(size)
            self.stride = tuple(reversed(strides))
        else:
            self.stride = (stride,) if isinstance(stride, int) else tuple(stride)


class _TensorView:
    """Small strided tensor view used by authored model-solution tiles."""

    def __init__(self, iterator: Any, layout: _Layout, offset: int = 0) -> None:
        self.iterator = iterator
        self.layout = layout
        self.shape = layout.shape
        self._offset = offset

    def _linear(self, coordinate: Any) -> int:
        values = (coordinate,) if isinstance(coordinate, int) else tuple(coordinate)
        return self._offset + sum(
            int(index) * int(stride)
            for index, stride in zip(values, self.layout.stride)
        )

    def __getitem__(self, coordinate: Any) -> Any:
        return self.iterator[self._linear(coordinate)]

    def __setitem__(self, coordinate: Any, value: Any) -> None:
        self.iterator[self._linear(coordinate)] = value


class _SmemAllocator:
    """CTA-shared backing for the small static tensors used by authored kernels."""

    def __init__(self, arch: _Arch) -> None:
        self.arch = arch
        self.allocation = 0

    def allocate_tensor(self, element_type: Any, layout: Any, **_: Any) -> _TensorView:
        if not isinstance(layout, _Layout):
            layout = _Layout(layout)
        key = (self.arch.block, self.allocation)
        self.allocation += 1
        size = math.prod(int(value) for value in layout.shape)
        if key not in self.arch.shared:
            self.arch.shared[key] = [element_type(0)] * size
        return _TensorView(self.arch.shared[key], layout)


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
    def make_layout(shape: Any, stride: Any | None = None, **_: Any) -> _Layout:
        return _Layout(shape, stride)

    @staticmethod
    def make_tensor(iterator: Any, layout: Any, **_: Any) -> _TensorView:
        if not isinstance(layout, _Layout):
            layout = _Layout(layout)
        return _TensorView(iterator, layout)

    @staticmethod
    def local_tile(tensor: _TensorView, tiler: Any, coord: Any, **_: Any) -> _TensorView:
        tile_layout = tiler if isinstance(tiler, _Layout) else _Layout(tiler)
        coordinates = (coord,) if isinstance(coord, int) else tuple(coord)
        offset = tensor._offset + sum(
            int(block) * int(tile) * int(stride)
            for block, tile, stride in zip(
                coordinates, tile_layout.shape, tensor.layout.stride
            )
        )
        # A local tile inherits the parent tensor's physical strides.
        return _TensorView(
            tensor.iterator,
            _Layout(tile_layout.shape, tensor.layout.stride[: len(tile_layout.shape)]),
            offset,
        )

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
    Uint32 = int
    Float32 = float
    Float64 = float
    Boolean = bool

    class Constexpr:
        def __class_getitem__(cls, item: Any) -> Any:
            return item

    @staticmethod
    def max(left: Any, right: Any) -> Any: return max(left, right)
    @staticmethod
    def min(left: Any, right: Any) -> Any: return min(left, right)
    @staticmethod
    def const_expr(value: Any) -> Any: return value
    @staticmethod
    def range_constexpr(*args: int) -> range: return range(*args)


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

    class _BarrierYield(ast.NodeTransformer):
        def visit_Expr(self, node: ast.Expr) -> ast.AST:
            self.generic_visit(node)
            call = node.value
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "sync_threads"
                and isinstance(call.func.value, ast.Attribute)
                and call.func.value.attr == "arch"
                and isinstance(call.func.value.value, ast.Name)
                and call.func.value.value.id == "cute"
            ):
                return ast.copy_location(ast.Expr(ast.Yield()), node)
            return node

    # Let barrier-bearing kernels suspend at each CTA barrier. This preserves
    # native cooperative semantics while keeping ordinary kernels unchanged.
    tree = _BarrierYield().visit(tree)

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
    cutlass.utils = SimpleNamespace(SmemAllocator=lambda: _SmemAllocator(cute.arch))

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


def execute_cute_compat(
    source: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    task_id: str | None = None,
) -> dict[str, Any]:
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
        for scratch_name in workspace_names(names):
            fill = 0 if workspace_is_integer(scratch_name, case) else 0.0
            buffers[scratch_name] = SimBuffer(
                scratch_name,
                [fill] * workspace_elements(task_id, scratch_name, case),
                trace,
            )
        tensor_arguments = {
            name: _TensorArgument(buffer) for name, buffer in buffers.items()
        }
        arguments, unknown = [], []
        for name in names:
            if name in tensor_arguments: arguments.append(tensor_arguments[name])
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
