"""A deliberately small, correctness-first Triton teaching runtime.

This is *not* Triton and it does not claim to model GPU performance.  It lets
KernelForge execute a useful subset of ordinary ``@triton.jit`` kernels on the
CPU, block by block, so learners can validate indexing and numerical results
without an NVIDIA GPU or a Triton installation.

The compiler accepts a module containing imports, host orchestration functions,
and ``@triton.jit`` kernel definitions.  It rejects top-level execution and
unsafe operations before evaluating the source in a restricted namespace.  A
compiled kernel uses familiar launch syntax::

    kernel[(triton.cdiv(n, BLOCK),)](x, y, out, n, BLOCK=BLOCK)

For operations that need multiple launches, define the host entry point
``solve(buffers, params)``.  It receives the task's mutable buffers and scalar
parameters, launches one or more JIT helpers, and returns ``None``. Temporary
device storage is available through ``buffers.scratch_like("buffer_name")`` or
``buffers.scratch(element_count, like="buffer_name")``.
Modules without ``solve`` retain the legacy single-kernel auto-launch contract.

Supported ``tl`` operations are intentionally focused on beginner and
intermediate elementwise/reduction kernels: program IDs, ``arange``, pointer
arithmetic, masked loads/stores, arithmetic/comparisons, ``where``,
``exp/log/sqrt``, ``sum/max/min``, and ``dot`` for vector operands.
"""

from __future__ import annotations

import ast
import inspect
import math
import sys
import threading
import types
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence


class TritonCompatibilityError(RuntimeError):
    """Raised when source uses syntax outside this educational runtime."""


class TritonBufferMap(dict[str, Any]):
    """Task buffers with backend-owned temporary allocation for ``solve``."""

    def __init__(
        self,
        buffers: Mapping[str, Any],
        scratch_factory: Callable[[Any, str, int], Any],
    ) -> None:
        super().__init__(buffers)
        self._scratch_factory = scratch_factory
        self._scratch_count = 0

    def scratch_like(self, name: str) -> Any:
        """Allocate a temporary matching a named task buffer."""
        if name not in self:
            raise TritonCompatibilityError(f"Unknown buffer {name!r} for scratch allocation")
        scratch_name = f"_scratch_{self._scratch_count}_{name}"
        self._scratch_count += 1
        return self._scratch_factory(self[name], scratch_name, len(self[name]))

    def scratch(self, count: int, like: str) -> Any:
        """Allocate a flat temporary using a named buffer's dtype and device."""
        if like not in self:
            raise TritonCompatibilityError(f"Unknown buffer {like!r} for scratch allocation")
        count = int(count)
        if count < 0:
            raise TritonCompatibilityError("Scratch element count must be non-negative")
        scratch_name = f"_scratch_{self._scratch_count}_{like}"
        self._scratch_count += 1
        return self._scratch_factory(self[like], scratch_name, count)


class Vector:
    """A compact SIMD-value used while one simulated Triton program runs."""

    __slots__ = ("values",)

    def __init__(self, values: Iterable[Any]):
        self.values = tuple(values)

    def __len__(self) -> int:
        return len(self.values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, index: int) -> Any:
        return self.values[index]

    def __bool__(self) -> bool:
        raise TritonCompatibilityError(
            "A Triton vector cannot be used as a Python boolean. Use tl.where "
            "or reduce it with tl.any/tl.all instead."
        )

    def __repr__(self) -> str:
        return f"Vector({list(self.values)!r})"

    def to(self, dtype: Callable[[Any], Any], **_: Any) -> "Vector":
        return Vector(dtype(value) for value in self.values)

    def _binary(self, other: Any, operation: Callable[[Any, Any], Any]) -> "Vector":
        right = _lanes(other, len(self))
        return Vector(operation(left, value) for left, value in zip(self.values, right))

    def _rbinary(self, other: Any, operation: Callable[[Any, Any], Any]) -> "Vector":
        left = _lanes(other, len(self))
        return Vector(operation(value, right) for value, right in zip(left, self.values))

    def __add__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a + b)
    def __radd__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a + b)
    def __sub__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a - b)
    def __rsub__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a - b)
    def __mul__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a * b)
    def __rmul__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a * b)
    def __truediv__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a / b)
    def __rtruediv__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a / b)
    def __floordiv__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a // b)
    def __rfloordiv__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a // b)
    def __mod__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a % b)
    def __rmod__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a % b)
    def __pow__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a ** b)
    def __neg__(self) -> "Vector": return Vector(-value for value in self.values)
    def __pos__(self) -> "Vector": return self
    def __abs__(self) -> "Vector": return Vector(abs(value) for value in self.values)
    def __lt__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a < b)
    def __le__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a <= b)
    def __gt__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a > b)
    def __ge__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a >= b)
    def __eq__(self, other: object) -> "Vector":  # type: ignore[override]
        return self._binary(other, lambda a, b: a == b)
    def __ne__(self, other: object) -> "Vector":  # type: ignore[override]
        return self._binary(other, lambda a, b: a != b)
    def __and__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a & b)
    def __rand__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a & b)
    def __or__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a | b)
    def __ror__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a | b)
    def __xor__(self, other: Any) -> "Vector": return self._binary(other, lambda a, b: a ^ b)
    def __rxor__(self, other: Any) -> "Vector": return self._rbinary(other, lambda a, b: a ^ b)
    def __invert__(self) -> "Vector": return Vector(not value if isinstance(value, bool) else ~value for value in self.values)


def _lanes(value: Any, length: int) -> tuple[Any, ...]:
    if isinstance(value, Vector):
        if len(value) != length:
            raise TritonCompatibilityError(f"Vector lane mismatch: {length} and {len(value)}")
        return value.values
    return (value,) * length


class Pointer:
    """Buffer pointer with scalar or vector offsets."""

    __slots__ = ("buffer", "offset")

    def __init__(self, buffer: Any, offset: int | Vector = 0):
        self.buffer = buffer
        self.offset = offset

    def __add__(self, offset: int | Vector) -> "Pointer":
        if isinstance(self.offset, Vector):
            return Pointer(self.buffer, self.offset + offset)
        return Pointer(self.buffer, offset if self.offset == 0 else self.offset + offset)

    def __radd__(self, offset: int | Vector) -> "Pointer":
        return self + offset


def _read(pointer: Pointer, index: int) -> Any:
    try:
        return pointer.buffer[index]
    except IndexError as error:
        raise TritonCompatibilityError(f"Out-of-bounds load at index {index}") from error


def _write(pointer: Pointer, index: int, value: Any) -> None:
    try:
        pointer.buffer[index] = value
    except IndexError as error:
        raise TritonCompatibilityError(f"Out-of-bounds store at index {index}") from error


def _load(pointer: Pointer, mask: Any = None, other: Any = 0.0, **_: Any) -> Any:
    if not isinstance(pointer, Pointer):
        raise TritonCompatibilityError("tl.load expects a pointer argument")
    if isinstance(pointer.offset, Vector):
        masks = _lanes(True if mask is None else mask, len(pointer.offset))
        fallback = _lanes(other, len(pointer.offset))
        return Vector(
            _read(pointer, int(index)) if valid else default
            for index, valid, default in zip(pointer.offset, masks, fallback)
        )
    if mask is not None and not bool(mask):
        return other
    return _read(pointer, int(pointer.offset))


def _store(pointer: Pointer, value: Any, mask: Any = None, **_: Any) -> None:
    if not isinstance(pointer, Pointer):
        raise TritonCompatibilityError("tl.store expects a pointer argument")
    if isinstance(pointer.offset, Vector):
        values = _lanes(value, len(pointer.offset))
        masks = _lanes(True if mask is None else mask, len(pointer.offset))
        for index, item, valid in zip(pointer.offset, values, masks):
            if valid:
                _write(pointer, int(index), item)
        return
    if mask is None or bool(mask):
        _write(pointer, int(pointer.offset), value)


def _elementwise(function: Callable[[Any], Any]) -> Callable[[Any], Any]:
    def apply(value: Any) -> Any:
        return Vector(function(item) for item in value) if isinstance(value, Vector) else function(value)
    return apply


def _where(condition: Any, left: Any, right: Any) -> Any:
    if isinstance(condition, Vector):
        left_lanes, right_lanes = _lanes(left, len(condition)), _lanes(right, len(condition))
        return Vector(a if flag else b for flag, a, b in zip(condition, left_lanes, right_lanes))
    return left if condition else right


def _reduce(function: Callable[[Sequence[Any]], Any]) -> Callable[..., Any]:
    def apply(value: Any, axis: int | None = None, **_: Any) -> Any:
        if axis not in (None, 0):
            raise TritonCompatibilityError("This CPU compatibility mode currently supports only axis=0")
        return function(value.values) if isinstance(value, Vector) else value
    return apply


def _cumsum(value: Any, axis: int = 0, **_: Any) -> Any:
    if axis != 0 or not isinstance(value, Vector):
        raise TritonCompatibilityError("This CPU compatibility mode supports vector cumsum on axis=0")
    running: Any = 0
    output: list[Any] = []
    for item in value.values:
        running += item
        output.append(running)
    return Vector(output)


def _sort(value: Any, dim: int | None = None, descending: bool = False, **_: Any) -> Any:
    if dim not in (None, 0) or not isinstance(value, Vector):
        raise TritonCompatibilityError("This CPU compatibility mode supports vector sort on dim=0")
    return Vector(sorted(value.values, reverse=descending))


def _topk(value: Any, k: int, dim: int | None = None, **_: Any) -> tuple[Any, Any]:
    if dim not in (None, 0) or not isinstance(value, Vector):
        raise TritonCompatibilityError("This CPU compatibility mode supports vector topk on dim=0")
    ranked = sorted(enumerate(value.values), key=lambda item: (-item[1], item[0]))[:int(k)]
    return Vector(item[1] for item in ranked), Vector(item[0] for item in ranked)


def _argmax(value: Any, axis: int | None = None, **_: Any) -> int:
    if axis not in (None, 0) or not isinstance(value, Vector):
        raise TritonCompatibilityError("This CPU compatibility mode supports vector argmax on axis=0")
    return max(range(len(value)), key=lambda index: value[index])


def _associative_scan(value: Any, axis: int, combine_fn: Any, **_: Any) -> Any:
    if axis != 0 or not isinstance(value, tuple) or not value or not all(isinstance(item, Vector) for item in value):
        raise TritonCompatibilityError("This CPU compatibility mode supports tuple-vector associative_scan on axis=0")
    length = len(value[0])
    if any(len(item) != length for item in value):
        raise TritonCompatibilityError("associative_scan inputs must have the same lane count")
    function = combine_fn.function if isinstance(combine_fn, TritonKernel) else combine_fn
    accumulators = tuple(item[0] for item in value)
    outputs = [[item] for item in accumulators]
    for lane in range(1, length):
        right = tuple(item[lane] for item in value)
        combined = function(*accumulators, *right)
        accumulators = combined if isinstance(combined, tuple) else (combined,)
        for output, item in zip(outputs, accumulators):
            output.append(item)
    return tuple(Vector(items) for items in outputs)


def _atomic_min(pointer: Pointer, value: Any, mask: Any = None, **_: Any) -> Any:
    if not isinstance(pointer, Pointer):
        raise TritonCompatibilityError("tl.atomic_min expects a pointer argument")
    if isinstance(pointer.offset, Vector):
        values = _lanes(value, len(pointer.offset))
        masks = _lanes(True if mask is None else mask, len(pointer.offset))
        previous = []
        for index, item, valid in zip(pointer.offset, values, masks):
            old = _read(pointer, int(index))
            previous.append(old)
            if valid:
                _write(pointer, int(index), min(old, item))
        return Vector(previous)
    old = _read(pointer, int(pointer.offset))
    if mask is None or bool(mask):
        _write(pointer, int(pointer.offset), min(old, value))
    return old


def _atomic_add(pointer: Pointer, value: Any, mask: Any = None, **_: Any) -> Any:
    if not isinstance(pointer, Pointer):
        raise TritonCompatibilityError("tl.atomic_add expects a pointer argument")
    vector_argument = next(
        (item for item in (pointer.offset, value, mask) if isinstance(item, Vector)),
        None,
    )
    if vector_argument is not None:
        lane_count = len(vector_argument)
        offsets = _lanes(pointer.offset, lane_count)
        values = _lanes(value, lane_count)
        masks = _lanes(True if mask is None else mask, lane_count)
        previous = []
        for index, item, valid in zip(offsets, values, masks):
            old = _read(pointer, int(index))
            previous.append(old)
            if valid:
                _write(pointer, int(index), old + item)
        return Vector(previous)
    old = _read(pointer, int(pointer.offset))
    if mask is None or bool(mask):
        _write(pointer, int(pointer.offset), old + value)
    return old


def _dot(left: Any, right: Any, **_: Any) -> Any:
    if isinstance(left, Vector) and isinstance(right, Vector):
        return sum(a * b for a, b in zip(left, right))
    return left * right


@dataclass
class _ProgramState:
    grid: tuple[int, ...]
    program: tuple[int, ...]


_ACTIVE_PROGRAM = threading.local()
_COMPILATION_LOCK = threading.RLock()


def _program_id(axis: int = 0) -> int:
    active = getattr(_ACTIVE_PROGRAM, "value", None)
    if active is None:
        raise TritonCompatibilityError("tl.program_id may only be used inside a launched @triton.jit kernel")
    try:
        return active.program[axis]
    except IndexError as error:
        raise TritonCompatibilityError(f"Launch grid has no axis {axis}") from error


def _num_programs(axis: int = 0) -> int:
    active = getattr(_ACTIVE_PROGRAM, "value", None)
    if active is None:
        raise TritonCompatibilityError("tl.num_programs may only be used inside a launched @triton.jit kernel")
    return active.grid[axis]


class _Constexpr:
    pass


def _make_tl_module() -> types.ModuleType:
    tl = types.ModuleType("triton.language")
    tl.constexpr = _Constexpr
    tl.arange = lambda start, end: Vector(range(int(start), int(end)))
    tl.program_id = _program_id
    tl.num_programs = _num_programs
    tl.load = _load
    tl.store = _store
    tl.where = _where
    tl.exp = _elementwise(math.exp)
    tl.log = _elementwise(math.log)
    tl.sqrt = _elementwise(math.sqrt)
    tl.tanh = _elementwise(math.tanh)
    tl.cos = _elementwise(math.cos)
    tl.sin = _elementwise(math.sin)
    tl.log1p = _elementwise(math.log1p)
    tl.pi = math.pi
    tl.pow = lambda left, right: left ** right
    tl.abs = _elementwise(abs)
    tl.sigmoid = _elementwise(lambda value: 1 / (1 + math.exp(-value)))
    tl.minimum = lambda left, right: left._binary(right, min) if isinstance(left, Vector) else (right._rbinary(left, min) if isinstance(right, Vector) else min(left, right))
    tl.maximum = lambda left, right: left._binary(right, max) if isinstance(left, Vector) else (right._rbinary(left, max) if isinstance(right, Vector) else max(left, right))
    tl.sum = _reduce(sum)
    tl.max = _reduce(max)
    tl.min = _reduce(min)
    tl.cumsum = _cumsum
    tl.sort = _sort
    tl.topk = _topk
    tl.argmax = _argmax
    tl.associative_scan = _associative_scan
    tl.atomic_min = _atomic_min
    tl.atomic_add = _atomic_add
    tl.dot = _dot
    tl.full = lambda shape, value, **_: Vector(value for _ in range(_shape_size(shape)))
    tl.zeros = lambda shape, dtype=None, **_: Vector(0.0 for _ in range(_shape_size(shape)))
    tl.static_range = range
    tl.multiple_of = lambda value, _: value
    tl.max_contiguous = lambda value, _: value
    tl.any = lambda value, axis=None: any(value.values) if isinstance(value, Vector) else bool(value)
    tl.all = lambda value, axis=None: all(value.values) if isinstance(value, Vector) else bool(value)
    tl.int32 = int
    tl.float32 = float
    return tl


def _shape_size(shape: int | Sequence[int]) -> int:
    if isinstance(shape, int):
        return shape
    result = 1
    for dimension in shape:
        result *= int(dimension)
    return result


class TritonKernel:
    """Wrapper created by ``@triton.jit`` with familiar square-bracket launch syntax."""

    def __init__(self, function: Callable[..., Any]):
        self.function = function
        self.name = function.__name__
        self.signature = inspect.signature(function)

    def __getitem__(self, grid: Any) -> Callable[..., None]:
        def launch(*args: Any, **meta: Any) -> None:
            self.launch(grid, *args, **meta)
        return launch

    def launch(self, grid: Any, *args: Any, **meta: Any) -> None:
        resolved_grid = _resolve_grid(grid, meta)
        arguments = [Pointer(argument) if _is_buffer(argument) else argument for argument in args]
        # Kernel parameters supplied positionally (for example ``n``) may also
        # appear in META because a grid lambda needs them.  They must not be
        # supplied a second time to the Python function.
        positional_names = tuple(self.signature.parameters)[:len(arguments)]
        accepted_meta = {
            name: value
            for name, value in meta.items()
            if name in self.signature.parameters and name not in positional_names
        }
        previous = getattr(_ACTIVE_PROGRAM, "value", None)
        traces = _trace_states(arguments)
        prior_threads = [(trace, trace.thread) for trace in traces]
        try:
            for program in _program_indices(resolved_grid):
                _ACTIVE_PROGRAM.value = _ProgramState(resolved_grid, program)
                for trace in traces:
                    trace.thread = f"p{program}"
                self.function(*arguments, **accepted_meta)
        finally:
            _ACTIVE_PROGRAM.value = previous
            for trace, thread in prior_threads:
                trace.thread = thread


def _is_buffer(value: Any) -> bool:
    return hasattr(value, "__getitem__") and hasattr(value, "__setitem__") and not isinstance(value, (str, bytes, Vector, Pointer))


def _trace_states(arguments: Sequence[Any]) -> list[Any]:
    """Keep KernelForge's existing memory trace useful when buffers provide it."""
    seen: set[int] = set()
    traces = []
    for argument in arguments:
        if not isinstance(argument, Pointer):
            continue
        trace = getattr(argument.buffer, "_trace", None)
        if trace is not None and id(trace) not in seen:
            seen.add(id(trace))
            traces.append(trace)
    return traces


def _resolve_grid(grid: Any, meta: Mapping[str, Any]) -> tuple[int, ...]:
    candidate = grid(dict(meta)) if callable(grid) else grid
    if isinstance(candidate, int):
        candidate = (candidate,)
    if not isinstance(candidate, (tuple, list)) or not candidate:
        raise TritonCompatibilityError("A Triton launch grid must be an integer or non-empty tuple of integers")
    result = tuple(int(size) for size in candidate)
    if len(result) > 3 or any(size < 0 for size in result):
        raise TritonCompatibilityError("The compatibility launcher supports up to three non-negative grid axes")
    return result


def _program_indices(grid: tuple[int, ...]):
    if len(grid) == 1:
        for x in range(grid[0]):
            yield (x,)
    elif len(grid) == 2:
        for x in range(grid[0]):
            for y in range(grid[1]):
                yield (x, y)
    else:
        for x in range(grid[0]):
            for y in range(grid[1]):
                for z in range(grid[2]):
                    yield (x, y, z)


def _cdiv(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def _jit(function: Callable[..., Any] | None = None, **_: Any):
    def decorate(candidate: Callable[..., Any]) -> TritonKernel:
        return TritonKernel(candidate)
    return decorate if function is None else decorate(function)


def _make_triton_module(tl: types.ModuleType) -> types.ModuleType:
    triton = types.ModuleType("triton")
    triton.jit = _jit
    triton.cdiv = _cdiv
    triton.next_power_of_2 = lambda value: 1 << (int(value) - 1).bit_length()
    triton.language = tl
    return triton


_ALLOWED_IMPORTS = {"triton", "triton.language", "math"}


def _safe_import(name: str, _globals: Any = None, _locals: Any = None, fromlist: Sequence[str] = (), level: int = 0) -> types.ModuleType:
    if level != 0 or name not in _ALLOWED_IMPORTS:
        raise TritonCompatibilityError(f"Only {', '.join(sorted(_ALLOWED_IMPORTS))} imports are available")
    # Match Python's normal ``import package.submodule`` behaviour: without a
    # from-list it binds the package, while ``from … import`` gets the module.
    if not fromlist and "." in name:
        return sys.modules[name.split(".")[0]]
    return sys.modules[name]


_ALLOWED_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs,
    "bool": bool,
    "float": float,
    "divmod": divmod,
    "int": int,
    "len": len,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "sorted": sorted,
    "list": list,
    "set": set,
    "enumerate": enumerate,
    "sum": sum,
}


class _SourceValidator(ast.NodeVisitor):
    """Reject host-side execution and obvious sandbox escapes before ``exec``."""

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in _ALLOWED_IMPORTS:
                raise TritonCompatibilityError(f"Only {', '.join(sorted(_ALLOWED_IMPORTS))} imports are available")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if module not in _ALLOWED_IMPORTS:
            raise TritonCompatibilityError(f"Only {', '.join(sorted(_ALLOWED_IMPORTS))} imports are available")

    def visit_Module(self, node: ast.Module) -> None:
        for statement in node.body:
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
                continue
            if not isinstance(statement, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef)):
                raise TritonCompatibilityError(
                    "Source may define functions and imports only; place kernel launches inside solve(buffers, params)"
                )
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        raise TritonCompatibilityError("Async kernels are not supported")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("__"):
            raise TritonCompatibilityError("Dunder attribute access is not allowed in compatibility kernels")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("__"):
            raise TritonCompatibilityError("Dunder names are not allowed in compatibility kernels")


@dataclass(frozen=True)
class CompiledTritonModule:
    """A validated source module, its JIT kernels, and optional orchestrator."""

    kernels: Mapping[str, TritonKernel]
    orchestrator: Callable[[Mapping[str, Any], Mapping[str, Any]], Any] | None = None

    def kernel(self, name: str | None = None) -> TritonKernel:
        if name is not None:
            try:
                return self.kernels[name]
            except KeyError as error:
                raise TritonCompatibilityError(f"No @triton.jit kernel named {name!r}") from error
        if len(self.kernels) != 1:
            choices = ", ".join(self.kernels) or "none"
            raise TritonCompatibilityError(f"Choose a kernel explicitly; module defines: {choices}")
        return next(iter(self.kernels.values()))

    @property
    def has_orchestrator(self) -> bool:
        return self.orchestrator is not None

    def run(self, buffers: Mapping[str, Any], params: Mapping[str, Any]) -> None:
        """Run the user-owned host orchestration entry point once."""
        if self.orchestrator is None:
            raise TritonCompatibilityError("This Triton module does not define solve(buffers, params)")
        result = self.orchestrator(buffers, params)
        if result is not None:
            raise TritonCompatibilityError(
                "Triton solve(buffers, params) must launch JIT kernels and return None"
            )


def validate_triton_solve(candidate: Any) -> Callable[[Mapping[str, Any], Mapping[str, Any]], Any] | None:
    """Validate the shared native/compatibility host orchestration contract."""
    if candidate is None:
        return None
    if isinstance(candidate, TritonKernel) or not callable(candidate):
        raise TritonCompatibilityError(
            "Triton solve must be a host function with signature solve(buffers, params), not a JIT kernel"
        )
    signature = inspect.signature(candidate)
    parameters = list(signature.parameters.values())
    if (
        [parameter.name for parameter in parameters] != ["buffers", "params"]
        or any(
            parameter.kind
            not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for parameter in parameters
        )
        or any(parameter.default is not inspect.Parameter.empty for parameter in parameters)
    ):
        raise TritonCompatibilityError(
            "Triton host orchestration must use exactly: def solve(buffers, params)"
        )
    return candidate


def compile_triton_source(source: str) -> CompiledTritonModule:
    """Validate and compile a source module without requiring the real Triton package."""
    try:
        tree = ast.parse(source, filename="<triton_kernel>", mode="exec")
    except SyntaxError as error:
        raise TritonCompatibilityError(f"Triton syntax error: {error.msg} (line {error.lineno})") from error
    _SourceValidator().visit(tree)

    tl = _make_tl_module()
    triton = _make_triton_module(tl)
    namespace: dict[str, Any] = {
        "__builtins__": _ALLOWED_BUILTINS,
        "math": math,
        "triton": triton,
        "tl": tl,
    }
    # Python's import statement consults sys.modules, so make the tiny fake
    # package visible only during compilation.  The lock avoids exposing one
    # request's temporary module to another browser submission.
    with _COMPILATION_LOCK:
        original_modules = {name: sys.modules.get(name) for name in ("triton", "triton.language")}
        sys.modules["triton"] = triton
        sys.modules["triton.language"] = tl
        try:
            exec(compile(tree, "<triton_kernel>", "exec"), namespace, namespace)
        except Exception as error:
            raise TritonCompatibilityError(f"Unable to compile Triton compatibility source: {error}") from error
        finally:
            for name, original in original_modules.items():
                if original is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = original
    kernels = {name: value for name, value in namespace.items() if isinstance(value, TritonKernel)}
    if not kernels:
        raise TritonCompatibilityError("Define at least one function decorated with @triton.jit")
    orchestrator = validate_triton_solve(namespace.get("solve"))
    return CompiledTritonModule(kernels, orchestrator)


def execute_triton_kernel(
    source: str,
    grid: Any,
    *args: Any,
    kernel_name: str | None = None,
    **meta: Any,
) -> None:
    """Compile ``source`` then launch one selected kernel against mutable CPU buffers.

    ``args`` may be normal Python lists or KernelForge ``SimBuffer`` instances.
    They are mutated in place, so callers can reuse their existing deterministic
    expected-output comparison and memory-trace machinery.
    """
    compile_triton_source(source).kernel(kernel_name).launch(grid, *args, **meta)
