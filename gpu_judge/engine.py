"""A small CPU-backed simulator for learning GPU grid and memory concepts.

The simulator deliberately uses an original Python kernel contract instead of
copying any third-party challenge implementation. One kernel invocation models
one GPU work item; grids, blocks, global IDs, atomics, memory accesses, and
write races are recorded for learner-facing diagnostics.
"""

from __future__ import annotations

import copy
import io
import math
import re
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any, Callable

from .extended import EXTENDED_SPECS, extended_cases, extended_solution_body
from .performance import performance_spec
from .task_contracts import computation_contract_markdown


@dataclass(frozen=True)
class TaskSpec:
    id: str
    title: str
    difficulty: str
    category: str
    operation: str
    summary: str


_SPECS = [
    # Elementwise and image kernels
    TaskSpec("vector_copy", "Coalesced Vector Copy", "Easy", "Elementwise", "copy", "Copy a flat input buffer using one work item per element."),
    TaskSpec("vector_add", "Vector Addition Kernel", "Easy", "Elementwise", "add", "Add two vectors with a bounds-checked one-dimensional launch."),
    TaskSpec("vector_subtract", "Vector Difference Kernel", "Easy", "Elementwise", "sub", "Subtract one input vector from another in parallel."),
    TaskSpec("vector_multiply", "Elementwise Product", "Easy", "Elementwise", "mul", "Multiply corresponding elements without serial loops over the whole vector."),
    TaskSpec("saxpy", "SAXPY Kernel", "Easy", "Elementwise", "saxpy", "Compute alpha × x + y, a classic bandwidth-bound GPU operation."),
    TaskSpec("relu_kernel", "ReLU Kernel", "Easy", "Elementwise", "relu", "Apply a branch-safe rectified linear activation per element."),
    TaskSpec("leaky_relu_kernel", "Leaky ReLU Kernel", "Easy", "Elementwise", "leaky_relu", "Preserve a scaled negative branch while mapping elements independently."),
    TaskSpec("sigmoid_kernel", "Stable Sigmoid Kernel", "Easy", "Elementwise", "sigmoid", "Evaluate a numerically stable sigmoid for positive and negative inputs."),
    TaskSpec("silu_kernel", "SiLU Activation Kernel", "Easy", "Elementwise", "silu", "Fuse an input value with its sigmoid gate."),
    TaskSpec("tanh_kernel", "Hyperbolic Tangent Kernel", "Easy", "Elementwise", "tanh", "Map each element through tanh while preserving launch coverage."),
    TaskSpec("gelu_kernel", "Approximate GELU Kernel", "Easy", "Elementwise", "gelu", "Implement the common tanh approximation of GELU per work item."),
    TaskSpec("value_clamp", "Range Clamp Kernel", "Easy", "Elementwise", "clamp", "Clamp every value between runtime lower and upper bounds."),
    TaskSpec("binary_threshold", "Binary Threshold Kernel", "Easy", "Image", "threshold", "Turn scalar intensities into a binary mask using a threshold."),
    TaskSpec("color_inversion", "RGB Color Inversion", "Easy", "Image", "invert", "Invert packed 8-bit color channels independently."),
    TaskSpec("rgb_grayscale", "RGB Luminance Projection", "Easy", "Image", "grayscale", "Convert packed red, green, and blue channels into one perceptual brightness value per pixel."),
    # Indexing and dense linear algebra
    TaskSpec("reverse_buffer", "Reverse a Buffer", "Easy", "Indexing", "reverse", "Use mirrored global indices to reverse a buffer."),
    TaskSpec("interleave_vectors", "Alternating Buffer Weave", "Easy", "Indexing", "interleave", "Write corresponding elements from two buffers into alternating even and odd output slots."),
    TaskSpec("matrix_add", "Matrix Addition", "Easy", "Matrices", "matrix_add", "Map a two-dimensional launch onto a row-major matrix."),
    TaskSpec("matrix_transpose", "Row-Major Coordinate Swap", "Easy", "Matrices", "transpose", "Exchange row and column coordinates while preserving every value in rectangular layouts."),
    TaskSpec("matrix_vector", "Matrix–Vector Product", "Medium", "Matrices", "matvec", "Assign one work item to each output row and reduce across columns."),
    TaskSpec("matrix_multiply", "Thread-per-Cell Matrix Product", "Medium", "Matrices", "matmul", "Assign one two-dimensional work item to each output entry and reduce across the shared dimension."),
    # Reductions, atomics, and data movement
    TaskSpec("reduce_sum", "Atomic Sum Reduction", "Easy", "Reductions", "reduce_sum", "Combine contributions safely into one scalar with an atomic update."),
    TaskSpec("reduce_max", "Atomic Maximum Reduction", "Easy", "Reductions", "reduce_max", "Find the maximum using competing work items and an atomic maximum."),
    TaskSpec("dot_product", "Parallel Dot Product", "Easy", "Reductions", "dot", "Multiply corresponding values and atomically accumulate the products."),
    TaskSpec("histogram", "Parallel Histogram", "Easy", "Reductions", "histogram", "Count integer bins while avoiding lost updates."),
    TaskSpec("count_matches", "Count Matching Values", "Easy", "Reductions", "count", "Atomically count elements equal to a runtime target."),
    TaskSpec("inclusive_scan", "Inclusive Prefix Scan", "Medium", "Scans", "inclusive_scan", "Produce the prefix total including the current element."),
    TaskSpec("exclusive_scan", "Exclusive Prefix Scan", "Medium", "Scans", "exclusive_scan", "Produce the prefix total preceding the current element."),
    TaskSpec("stream_compaction", "Positive-Value Buffer Packing", "Medium", "Scans", "compact", "Compute a stable destination rank for each qualifying value while counting accepted elements safely."),
    TaskSpec("parallel_sort", "Rank-Based Parallel Sort", "Hard", "Selection", "sort", "Write the element occupying each rank in ascending order."),
    TaskSpec("top_k", "Top-k Selection", "Medium", "Selection", "topk", "Return the largest k values in descending order."),
    # Convolution and neighborhood work
    TaskSpec("conv1d", "Centered 1D Filter", "Easy", "Stencils", "conv1d", "Slide a three-tap filter across a signal while treating out-of-range samples as zero."),
    TaskSpec("blur1d", "Three-Tap Signal Blur", "Easy", "Stencils", "blur1d", "Average each value with its valid immediate neighbors."),
    TaskSpec("jacobi2d", "Jacobi Grid Update", "Medium", "Stencils", "jacobi2d", "Update an interior grid cell from its four neighbors."),
    TaskSpec("max_pool2d", "2D Max Pooling", "Easy", "Stencils", "maxpool2d", "Map output coordinates to non-overlapping 2×2 input windows."),
    # ML kernels
    TaskSpec("row_softmax", "Row-Wise Softmax", "Medium", "ML Kernels", "softmax", "Compute a stable normalized exponential distribution per row."),
    TaskSpec("layer_norm", "Row Layer Normalization", "Medium", "ML Kernels", "layernorm", "Normalize every row by its mean and variance."),
    TaskSpec("rms_norm", "Row RMS Normalization", "Medium", "ML Kernels", "rmsnorm", "Normalize rows by their root-mean-square magnitude."),
    TaskSpec("embedding_lookup", "Token Embedding Lookup", "Easy", "ML Kernels", "embedding", "Copy table rows selected by integer token IDs."),
    TaskSpec("dense_attention", "Single-Head Softmax Attention", "Medium", "Attention", "attention", "Build normalized query-key scores and use them to blend value vectors without framework primitives."),
    TaskSpec("causal_attention", "Causal Attention Forward", "Hard", "Attention", "causal_attention", "Restrict each query to keys at its own or earlier positions."),
    TaskSpec("sliding_attention", "Sliding-Window Attention", "Hard", "Attention", "sliding_attention", "Attend only within a fixed local radius around each query."),
    # Simulation and graph kernels
    TaskSpec("monte_carlo_circle", "Monte Carlo Circle Count", "Easy", "Simulation", "monte_carlo", "Count sampled points inside the unit circle using atomics."),
    TaskSpec("kmeans_assignment", "K-Means Assignment Step", "Medium", "Simulation", "kmeans", "Assign each point to its nearest cluster center."),
    TaskSpec("nbody_acceleration", "N-Body Acceleration Step", "Hard", "Simulation", "nbody", "Accumulate softened pairwise acceleration for each body."),
    TaskSpec("bfs_edge_relaxation", "BFS Edge Relaxation", "Medium", "Graphs", "bfs", "Relax graph edges in parallel with an atomic minimum."),
]

_SPECS.extend(TaskSpec(*spec) for spec in EXTENDED_SPECS)

_SPECS_BY_ID = {spec.id: spec for spec in _SPECS}


class TraceState:
    def __init__(self) -> None:
        self.thread = "host"
        self.events: list[dict[str, Any]] = []
        self.writers: dict[tuple[str, int], set[str]] = {}
        self.atomic_writes: set[tuple[str, int]] = set()
        self.max_events = 240

    def record(self, kind: str, buffer: str, index: int, value: Any, atomic: bool = False) -> None:
        if len(self.events) < self.max_events:
            self.events.append({
                "thread": self.thread,
                "kind": kind,
                "buffer": buffer,
                "index": index,
                "value": _round_value(value),
                "atomic": atomic,
            })
        if kind == "write":
            key = (buffer, index)
            self.writers.setdefault(key, set()).add(self.thread)
            if atomic:
                self.atomic_writes.add(key)

    def race_warnings(self) -> list[str]:
        warnings = []
        for (buffer, index), writers in self.writers.items():
            if len(writers) > 1 and (buffer, index) not in self.atomic_writes:
                warnings.append(f"Possible write race on {buffer}[{index}] from {len(writers)} work items")
        return warnings


class SimBuffer:
    def __init__(self, name: str, values: list[Any], trace: TraceState):
        self.name = name
        self._values = list(values)
        self._trace = trace

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self):
        for index in range(len(self._values)):
            yield self[index]

    def __getitem__(self, index: int) -> Any:
        value = self._values[index]
        self._trace.record("read", self.name, int(index), value)
        return value

    def __setitem__(self, index: int, value: Any) -> None:
        self._values[index] = value
        self._trace.record("write", self.name, int(index), value)

    def atomic_add(self, index: int, value: Any) -> Any:
        old = self._values[index]
        self._values[index] = old + value
        self._trace.record("write", self.name, int(index), self._values[index], atomic=True)
        return old

    def atomic_max(self, index: int, value: Any) -> Any:
        old = self._values[index]
        self._values[index] = max(old, value)
        self._trace.record("write", self.name, int(index), self._values[index], atomic=True)
        return old

    def atomic_min(self, index: int, value: Any) -> Any:
        old = self._values[index]
        self._values[index] = min(old, value)
        self._trace.record("write", self.name, int(index), self._values[index], atomic=True)
        return old

    def values(self) -> list[Any]:
        return list(self._values)


class KernelContext:
    def __init__(
        self,
        block_idx: tuple[int, int, int],
        thread_idx: tuple[int, int, int],
        block_dim: tuple[int, int, int],
        grid_dim: tuple[int, int, int],
        trace: TraceState,
    ) -> None:
        self.block_idx = block_idx
        self.thread_idx = thread_idx
        self.block_dim = block_dim
        self.grid_dim = grid_dim
        self._trace = trace

    def global_id(self, dimension: int = 0) -> int:
        return self.block_idx[dimension] * self.block_dim[dimension] + self.thread_idx[dimension]

    def global_size(self, dimension: int = 0) -> int:
        return self.grid_dim[dimension] * self.block_dim[dimension]

    def atomic_add(self, buffer: SimBuffer, index: int, value: Any) -> Any:
        return buffer.atomic_add(index, value)

    def atomic_max(self, buffer: SimBuffer, index: int, value: Any) -> Any:
        return buffer.atomic_max(index, value)

    def atomic_min(self, buffer: SimBuffer, index: int, value: Any) -> Any:
        return buffer.atomic_min(index, value)


def _round_value(value: Any) -> Any:
    return round(value, 6) if isinstance(value, float) else value


def _dims(value: tuple[int, ...]) -> tuple[int, int, int]:
    return tuple(value) + (1,) * (3 - len(value))  # type: ignore[return-value]


def _ceil_grid(logical: tuple[int, ...], block: tuple[int, ...]) -> tuple[int, int, int]:
    logical3, block3 = _dims(logical), _dims(block)
    return tuple(math.ceil(logical3[i] / block3[i]) for i in range(3))  # type: ignore[return-value]


def _case(
    name: str,
    buffers: dict[str, list[Any]],
    params: dict[str, Any],
    expected: dict[str, list[Any]],
    logical: tuple[int, ...],
    block: tuple[int, ...] = (8,),
) -> dict[str, Any]:
    return {
        "name": name,
        "buffers": buffers,
        "params": params,
        "expected": expected,
        "block": _dims(block),
        "grid": _ceil_grid(logical, block),
        "logical": _dims(logical),
    }


def _unary_expected(operation: str, x: list[float], params: dict[str, Any]) -> list[float]:
    result = []
    for value in x:
        if operation == "copy": out = value
        elif operation == "relu": out = max(value, 0.0)
        elif operation == "leaky_relu": out = value if value >= 0 else params["slope"] * value
        elif operation == "sigmoid": out = 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))
        elif operation == "silu": out = value / (1 + math.exp(-value))
        elif operation == "tanh": out = math.tanh(value)
        elif operation == "gelu": out = 0.5 * value * (1 + math.tanh(math.sqrt(2 / math.pi) * (value + 0.044715 * value ** 3)))
        elif operation == "clamp": out = min(max(value, params["low"]), params["high"])
        elif operation == "threshold": out = 1.0 if value >= params["threshold"] else 0.0
        elif operation == "invert": out = 255 - value
        else: raise KeyError(operation)
        result.append(out)
    return result


def _base_cases(spec: TaskSpec) -> list[dict[str, Any]]:
    op = spec.operation
    cases: list[dict[str, Any]] = []

    if op in {"copy", "relu", "leaky_relu", "sigmoid", "silu", "tanh", "gelu", "clamp", "threshold", "invert"}:
        for index, x in enumerate(([-3.0, -0.5, 0.0, 1.5, 4.0], [2.0, -2.0, 0.25, -0.25, 9.0, -9.0])):
            params: dict[str, Any] = {"n": len(x)}
            if op == "leaky_relu": params["slope"] = 0.1
            if op == "clamp": params.update({"low": -1.0, "high": 2.0})
            if op == "threshold": params["threshold"] = 0.5
            out = [0.0] * len(x)
            cases.append(_case(f"Values set {index + 1}", {"x": x, "out": out}, params, {"out": _unary_expected(op, x, params)}, (len(x),)))
        return cases

    if op in {"add", "sub", "mul", "saxpy"}:
        for index, (a, b) in enumerate((([1.0, -2.0, 3.5, 0.0], [4.0, 2.0, -1.5, 7.0]), ([0.25, 8.0, -4.0], [2.0, -3.0, 5.0]))):
            alpha = 2.5
            if op == "add": expected = [x + y for x, y in zip(a, b)]
            elif op == "sub": expected = [x - y for x, y in zip(a, b)]
            elif op == "mul": expected = [x * y for x, y in zip(a, b)]
            else: expected = [alpha * x + y for x, y in zip(a, b)]
            params = {"n": len(a)}
            if op == "saxpy": params["alpha"] = alpha
            cases.append(_case(f"Vector set {index + 1}", {"a": a, "b": b, "out": [0.0] * len(a)}, params, {"out": expected}, (len(a),)))
        return cases

    if op == "grayscale":
        for pixels in ((255, 0, 0, 0, 255, 0), (12, 34, 56, 200, 150, 100, 0, 0, 0)):
            rgb = list(pixels)
            expected = [0.299 * rgb[i] + 0.587 * rgb[i + 1] + 0.114 * rgb[i + 2] for i in range(0, len(rgb), 3)]
            count = len(expected)
            cases.append(_case("Packed RGB pixels", {"rgb": rgb, "out": [0.0] * count}, {"pixels": count}, {"out": expected}, (count,)))
        return cases

    if op == "reverse":
        for x in ([1, 2, 3, 4, 5], [9, -1, 7, 0, 2, 8]):
            cases.append(_case("Mirrored indices", {"x": list(x), "out": [0] * len(x)}, {"n": len(x)}, {"out": list(reversed(x))}, (len(x),)))
        return cases

    if op == "interleave":
        for a, b in (([1, 2, 3], [10, 20, 30]), ([4, 5], [-1, -2])):
            expected = [value for pair in zip(a, b) for value in pair]
            cases.append(_case("Alternating placement", {"a": a, "b": b, "out": [0] * (2 * len(a))}, {"n": len(a)}, {"out": expected}, (len(a),)))
        return cases

    if op == "matrix_add":
        for rows, cols in ((2, 3), (3, 2)):
            count = rows * cols
            a = [float(i) for i in range(count)]
            b = [float(count - i) for i in range(count)]
            expected = [x + y for x, y in zip(a, b)]
            cases.append(_case("Rectangular matrix", {"a": a, "b": b, "out": [0.0] * count}, {"rows": rows, "cols": cols}, {"out": expected}, (cols, rows), (4, 4)))
        return cases

    if op == "transpose":
        for rows, cols in ((2, 3), (3, 4)):
            x = list(range(rows * cols))
            expected = [x[row * cols + col] for col in range(cols) for row in range(rows)]
            cases.append(_case("Rectangular transpose", {"x": x, "out": [0] * len(x)}, {"rows": rows, "cols": cols}, {"out": expected}, (cols, rows), (4, 4)))
        return cases

    if op == "matvec":
        for rows, cols in ((2, 3), (4, 2)):
            matrix = [float((i % 5) - 2) for i in range(rows * cols)]
            vector = [float(i + 1) for i in range(cols)]
            expected = [sum(matrix[r * cols + c] * vector[c] for c in range(cols)) for r in range(rows)]
            cases.append(_case("Dense rows", {"matrix": matrix, "vector": vector, "out": [0.0] * rows}, {"rows": rows, "cols": cols}, {"out": expected}, (rows,)))
        return cases

    if op == "matmul":
        for m, k, n in ((2, 3, 2), (3, 2, 4)):
            a = [float((i % 7) - 3) for i in range(m * k)]
            b = [float((i % 5) - 1) for i in range(k * n)]
            expected = [sum(a[row * k + inner] * b[inner * n + col] for inner in range(k)) for row in range(m) for col in range(n)]
            cases.append(_case("Dense product", {"a": a, "b": b, "out": [0.0] * (m * n)}, {"m": m, "k": k, "n": n}, {"out": expected}, (n, m), (4, 4)))
        return cases

    if op in {"reduce_sum", "reduce_max", "dot", "histogram", "count", "monte_carlo"}:
        if op == "histogram":
            for x, bins in (([0, 2, 1, 2, 3, 2], 4), ([1, 1, 0, 4, 4, 4, 2], 5)):
                expected = [x.count(i) for i in range(bins)]
                cases.append(_case("Integer bins", {"x": x, "out": [0] * bins}, {"n": len(x), "bins": bins}, {"out": expected}, (len(x),)))
        elif op == "count":
            for x, target in (([2, 1, 2, 5, 2], 2), ([0, -1, -1, 3], -1)):
                cases.append(_case("Target count", {"x": x, "out": [0]}, {"n": len(x), "target": target}, {"out": [x.count(target)]}, (len(x),)))
        elif op == "dot":
            for a, b in (([1.0, 2.0, 3.0], [4.0, -1.0, 2.0]), ([0.5, -2.0, 4.0, 1.0], [2.0, 3.0, -1.0, 5.0])):
                cases.append(_case("Dot inputs", {"a": a, "b": b, "out": [0.0]}, {"n": len(a)}, {"out": [sum(x * y for x, y in zip(a, b))]}, (len(a),)))
        elif op == "reduce_max":
            for x in ([1.0, -7.0, 9.0, 3.0], [-10.0, -2.0, -8.0]):
                cases.append(_case("Maximum inputs", {"x": list(x), "out": [-float("inf")]}, {"n": len(x)}, {"out": [max(x)]}, (len(x),)))
        elif op == "monte_carlo":
            points = [(-0.5, 0.5), (1.0, 1.0), (0.0, 0.0), (0.8, 0.1), (-0.9, -0.9)]
            flat = [value for point in points for value in point]
            expected = sum(x * x + y * y <= 1.0 for x, y in points)
            cases.append(_case("Deterministic samples", {"points": flat, "out": [0]}, {"n": len(points)}, {"out": [expected]}, (len(points),)))
            shifted = [(0.2, 0.2), (0.7, 0.7), (-0.6, 0.5), (1.1, 0.0)]
            flat2 = [value for point in shifted for value in point]
            cases.append(_case("Boundary samples", {"points": flat2, "out": [0]}, {"n": len(shifted)}, {"out": [sum(x * x + y * y <= 1.0 for x, y in shifted)]}, (len(shifted),)))
        else:
            for x in ([1.0, -2.0, 3.5, 4.0], [0.25, 0.75, -1.0, 2.0, 8.0]):
                cases.append(_case("Sum inputs", {"x": list(x), "out": [0.0]}, {"n": len(x)}, {"out": [sum(x)]}, (len(x),)))
        return cases

    if op in {"inclusive_scan", "exclusive_scan"}:
        for x in ([1, 2, 3, 4], [3, -1, 2, 5, -2]):
            expected = []
            for i in range(len(x)):
                end = i + 1 if op == "inclusive_scan" else i
                expected.append(sum(x[:end]))
            cases.append(_case("Prefix values", {"x": list(x), "out": [0] * len(x)}, {"n": len(x)}, {"out": expected}, (len(x),)))
        return cases

    if op == "compact":
        for x in ([3, -1, 0, 5, -4, 2], [-2, 7, 8, -1]):
            positives = [value for value in x if value > 0]
            expected = positives + [0] * (len(x) - len(positives))
            cases.append(_case("Positive values", {"x": list(x), "out": [0] * len(x), "count": [0]}, {"n": len(x)}, {"out": expected, "count": [len(positives)]}, (len(x),)))
        return cases

    if op in {"sort", "topk"}:
        for x in ([4, 1, 7, -2, 3], [9, 9, 0, -5, 2, 8]):
            if op == "sort":
                expected, size, params = sorted(x), len(x), {"n": len(x)}
            else:
                k = min(3, len(x)); expected, size, params = sorted(x, reverse=True)[:k], k, {"n": len(x), "k": k}
            cases.append(_case("Selection values", {"x": list(x), "out": [0] * size}, params, {"out": expected}, (size,)))
        return cases

    if op in {"conv1d", "blur1d"}:
        for x in ([1.0, 2.0, 3.0, 4.0], [0.0, 5.0, -1.0, 2.0, 3.0]):
            kernel = [0.25, 0.5, 0.25] if op == "conv1d" else [1 / 3, 1 / 3, 1 / 3]
            expected = []
            for i in range(len(x)):
                expected.append(sum((x[j] if 0 <= j < len(x) else 0.0) * kernel[offset] for offset, j in enumerate((i - 1, i, i + 1))))
            cases.append(_case("Padded signal", {"x": list(x), "filter": kernel, "out": [0.0] * len(x)}, {"n": len(x)}, {"out": expected}, (len(x),)))
        return cases

    if op == "jacobi2d":
        for rows, cols in ((3, 4), (4, 5)):
            x = [float(i) for i in range(rows * cols)]
            expected = list(x)
            for row in range(1, rows - 1):
                for col in range(1, cols - 1):
                    expected[row * cols + col] = 0.25 * (x[(row - 1) * cols + col] + x[(row + 1) * cols + col] + x[row * cols + col - 1] + x[row * cols + col + 1])
            cases.append(_case("Grid interior", {"x": x, "out": [0.0] * len(x)}, {"rows": rows, "cols": cols}, {"out": expected}, (cols, rows), (4, 4)))
        return cases

    if op == "maxpool2d":
        for rows, cols in ((4, 4), (4, 6)):
            x = [float((i * 7) % 13 - 4) for i in range(rows * cols)]
            out_rows, out_cols = rows // 2, cols // 2
            expected = [max(x[(2 * r + dr) * cols + 2 * c + dc] for dr in range(2) for dc in range(2)) for r in range(out_rows) for c in range(out_cols)]
            cases.append(_case("2x2 windows", {"x": x, "out": [0.0] * len(expected)}, {"rows": rows, "cols": cols, "out_rows": out_rows, "out_cols": out_cols}, {"out": expected}, (out_cols, out_rows), (4, 4)))
        return cases

    if op in {"softmax", "layernorm", "rmsnorm"}:
        for rows, cols in ((2, 3), (3, 4)):
            x = [float((i % 7) - 3) for i in range(rows * cols)]
            expected: list[float] = []
            for row in range(rows):
                values = x[row * cols:(row + 1) * cols]
                if op == "softmax":
                    high = max(values); exps = [math.exp(v - high) for v in values]; total = sum(exps); normalized = [v / total for v in exps]
                elif op == "layernorm":
                    mean = sum(values) / cols; variance = sum((v - mean) ** 2 for v in values) / cols; normalized = [(v - mean) / math.sqrt(variance + 1e-5) for v in values]
                else:
                    rms = math.sqrt(sum(v * v for v in values) / cols + 1e-5); normalized = [v / rms for v in values]
                expected.extend(normalized)
            cases.append(_case("Row normalization", {"x": x, "out": [0.0] * len(x)}, {"rows": rows, "cols": cols, "eps": 1e-5}, {"out": expected}, (rows,)))
        return cases

    if op == "embedding":
        for vocab, dim, tokens in ((4, 3, [2, 0, 3]), (5, 2, [1, 1, 4, 0])):
            table = [float(i) for i in range(vocab * dim)]
            expected = [table[token * dim + feature] for token in tokens for feature in range(dim)]
            cases.append(_case("Token rows", {"table": table, "tokens": tokens, "out": [0.0] * len(expected)}, {"tokens_count": len(tokens), "dim": dim, "vocab": vocab}, {"out": expected}, (dim, len(tokens)), (4, 4)))
        return cases

    if op in {"attention", "causal_attention", "sliding_attention"}:
        for seq, dim, value_dim in ((3, 2, 2), (4, 3, 2)):
            q = [float((i % 5) - 2) / 2 for i in range(seq * dim)]
            k = [float((i * 3 % 7) - 3) / 3 for i in range(seq * dim)]
            v = [float((i * 5 % 11) - 4) / 2 for i in range(seq * value_dim)]
            window = 1
            expected = []
            for query in range(seq):
                allowed = list(range(seq))
                if op == "causal_attention": allowed = list(range(query + 1))
                if op == "sliding_attention": allowed = list(range(max(0, query - window), min(seq, query + window + 1)))
                scores = [sum(q[query * dim + d] * k[key * dim + d] for d in range(dim)) / math.sqrt(dim) for key in allowed]
                high = max(scores); weights = [math.exp(s - high) for s in scores]; total = sum(weights); weights = [w / total for w in weights]
                for feature in range(value_dim):
                    expected.append(sum(weights[pos] * v[key * value_dim + feature] for pos, key in enumerate(allowed)))
            cases.append(_case("Attention values", {"q": q, "k": k, "v": v, "out": [0.0] * len(expected)}, {"seq": seq, "dim": dim, "value_dim": value_dim, "window": window}, {"out": expected}, (value_dim, seq), (4, 4)))
        return cases

    if op == "kmeans":
        for points, centers in (([(0.0, 0.0), (4.0, 4.0), (1.0, 0.5)], [(0.0, 0.0), (5.0, 5.0)]), ([(2.0, 2.0), (-2.0, -1.0)], [(3.0, 3.0), (-3.0, -2.0), (0.0, 0.0)])):
            point_flat = [v for p in points for v in p]; center_flat = [v for c in centers for v in c]
            expected = [min(range(len(centers)), key=lambda index: sum((point[d] - centers[index][d]) ** 2 for d in range(2))) for point in points]
            cases.append(_case("Point assignment", {"points": point_flat, "centers": center_flat, "out": [-1] * len(points)}, {"points_count": len(points), "centers_count": len(centers), "dim": 2}, {"out": expected}, (len(points),)))
        return cases

    if op == "nbody":
        for positions in ((-1.0, 0.0, 1.0, 0.0), (0.0, 0.0, 1.0, 0.0, 0.0, 2.0)):
            pos = list(positions); bodies = len(pos) // 2; softening = 0.1; expected = []
            for body in range(bodies):
                ax = ay = 0.0; x, y = pos[2 * body], pos[2 * body + 1]
                for other in range(bodies):
                    if other == body: continue
                    dx, dy = pos[2 * other] - x, pos[2 * other + 1] - y
                    inv = (dx * dx + dy * dy + softening * softening) ** -1.5
                    ax += dx * inv; ay += dy * inv
                expected.extend([ax, ay])
            cases.append(_case("Body interactions", {"positions": pos, "out": [0.0] * len(pos)}, {"bodies": bodies, "softening": softening}, {"out": expected}, (bodies,)))
        return cases

    if op == "bfs":
        for edges, distances in (([(0, 1), (0, 2), (2, 3)], [0, 99, 99, 99]), ([(1, 2), (1, 3), (3, 4)], [99, 2, 99, 99, 99])):
            flat = [v for edge in edges for v in edge]; expected = list(distances)
            for source, target in edges:
                if distances[source] < 99: expected[target] = min(expected[target], distances[source] + 1)
            cases.append(_case("Frontier relaxation", {"edges": flat, "previous": list(distances), "distances": list(distances)}, {"edges_count": len(edges), "infinity": 99}, {"distances": expected}, (len(edges),)))
        return cases

    cases = extended_cases(op, _case)
    if cases is not None:
        return cases
    raise KeyError(f"No cases for {op}")


def _default_block(logical: tuple[int, int, int]) -> tuple[int, int, int]:
    if logical[2] > 1:
        return (8, 8, 4)
    if logical[1] > 1:
        return (16, 16, 1)
    return (128, 1, 1)


def _validate_block(block: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(block) != 3 or any(not isinstance(value, int) or value < 1 for value in block):
        raise ValueError("Block dimensions must be three positive integers.")
    if math.prod(block) > 1024:
        raise ValueError("A block may contain at most 1,024 threads.")
    return block


_STRUCTURAL_BUFFERS = {
    "col_idx", "edges", "grid", "indices", "packed", "row_ptr",
    "scales", "starts", "targets", "tokens", "zeros",
}

_POSITIVE_DOMAIN_BUFFERS = {
    "delta", "draft", "probabilities", "target", "uniform",
}

_CASE_PROFILES = (
    "baseline values",
    "single-thread blocks",
    "prime block padding",
    "reversed ordering",
    "cyclic index shift",
    "negative-value handling",
    "small-magnitude values",
    "large-magnitude values",
    "positive offset",
    "negative offset",
    "alternating signs",
    "explicit zeros",
    "repeated and tied values",
    "near-zero precision",
    "endpoint swap and maximum block",
)

_BLOCK_VARIANTS_1D = (
    (1, 1, 1), (3, 1, 1), (5, 1, 1), (7, 1, 1), (16, 1, 1),
    (31, 1, 1), (32, 1, 1), (63, 1, 1), (64, 1, 1), (96, 1, 1),
    (127, 1, 1), (128, 1, 1), (256, 1, 1), (512, 1, 1), (1024, 1, 1),
)

_BLOCK_VARIANTS_2D = (
    (1, 1, 1), (3, 2, 1), (5, 3, 1), (7, 7, 1), (8, 8, 1),
    (16, 8, 1), (8, 16, 1), (16, 16, 1), (32, 8, 1), (8, 32, 1),
    (32, 16, 1), (16, 32, 1), (10, 10, 1), (32, 32, 1), (1, 256, 1),
)

_BLOCK_VARIANTS_3D = (
    (1, 1, 1), (2, 2, 2), (3, 2, 2), (4, 4, 2), (4, 4, 4),
    (8, 4, 2), (4, 8, 2), (8, 8, 2), (8, 8, 4), (16, 4, 4),
    (4, 16, 4), (16, 8, 4), (8, 16, 4), (8, 8, 8), (16, 16, 4),
)


def _variant_block(logical: tuple[int, int, int], index: int) -> tuple[int, int, int]:
    if logical[2] > 1:
        variants = _BLOCK_VARIANTS_3D
    elif logical[1] > 1:
        variants = _BLOCK_VARIANTS_2D
    else:
        variants = _BLOCK_VARIANTS_1D
    return variants[index % len(variants)]


def _variant_values(spec: TaskSpec, name: str, values: list[Any], index: int) -> list[Any]:
    """Create an authored, domain-safe adversarial profile for an input buffer."""
    if index == 0 or len(values) < 2 or name in _STRUCTURAL_BUFFERS:
        return list(values)

    # Floyd-Warshall fixtures represent complete weighted graphs. Arbitrary
    # rotations/sign flips can move diagonal zeros or introduce negative
    # cycles, for which in-place update order—not shortest paths—determines the
    # result. Keep the two authored graphs stable while launch shapes vary.
    if spec.operation == "apsp" and name == "weights":
        return list(values)

    # A merge challenge requires each source to remain sorted. Shifting all
    # values preserves order while still changing the fixture.
    if spec.operation == "parallel_merge" and name in {"a", "b"}:
        return [value + index for value in values]

    shift = (index + sum(ord(character) for character in name)) % len(values)
    rotated = [*values[shift:], *values[:shift]]

    if index in {3, 14}:
        arranged = list(reversed(values)) if index == 3 else list(values)
        if index == 14:
            arranged[0], arranged[-1] = arranged[-1], arranged[0]
    elif index in {1, 2, 4, 13}:
        arranged = rotated
    else:
        arranged = list(values)

    # Integer inputs often encode bounded categories, digits, colours, or graph
    # state. Ordering, zeros, and ties vary the fixture without leaving those
    # domains. Structural indices are excluded above.
    if not arranged or isinstance(arranged[0], (bool, int)):
        if index == 11:
            return [0 if position % 2 == 0 else value for position, value in enumerate(arranged)]
        if index == 12:
            return [arranged[0] for _ in arranged]
        return arranged

    # Probability-like inputs must remain positive/in-range. Their ordering is
    # still varied without changing normalization or sampling domains.
    if name in _POSITIVE_DOMAIN_BUFFERS:
        return arranged

    if index == 5:
        return [-value for value in arranged]
    if index == 6:
        return [0.5 * value for value in arranged]
    if index == 7:
        return [8.0 * value for value in arranged]
    if index == 8:
        return [value + 0.25 for value in arranged]
    if index == 9:
        return [value - 0.5 for value in arranged]
    if index == 10:
        return [abs(value) if position % 2 == 0 else -abs(value) for position, value in enumerate(arranged)]
    if index == 11:
        return [0.0 if position % 2 == 0 else value for position, value in enumerate(arranged)]
    if index == 12:
        if spec.operation == "ols" and name == "x":
            return arranged
        return [arranged[0] for _ in arranged]
    if index == 13:
        return [1e-3 * value for value in arranged]
    return arranged


@lru_cache(maxsize=None)
def _cached_cases(
    task_id: str,
    primary_block: tuple[int, int, int] | None,
) -> tuple[dict[str, Any], ...]:
    spec = _SPECS_BY_ID[task_id]
    base_cases = _base_cases(spec)
    cases: list[dict[str, Any]] = []

    for base_index, original in enumerate(base_cases):
        for variant_index in range(15):
            case = copy.deepcopy(original)
            logical = tuple(case["logical"])
            block = primary_block or _variant_block(logical, variant_index)
            case["block"] = block
            case["grid"] = _ceil_grid(logical, block)
            case["name"] = (
                f"Case {base_index * 15 + variant_index + 1:02d} · "
                f"{_CASE_PROFILES[variant_index]}"
            )
            case["purpose"] = _CASE_PROFILES[variant_index]

            output_names = set(case["expected"])
            for name, values in case["buffers"].items():
                if name not in output_names:
                    case["buffers"][name] = _variant_values(
                        spec, name, values, variant_index,
                    )
            if variant_index:
                case["expected"] = _reference_outputs(spec, case)
            cases.append(case)

    return tuple(cases)


def _make_cases(
    spec: TaskSpec,
    primary_block: tuple[int, int, int] | None = None,
) -> list[dict[str, Any]]:
    """Return 30 deterministic data scenarios with varied values and launches."""
    requested_block = _validate_block(primary_block) if primary_block is not None else None
    return copy.deepcopy(list(_cached_cases(spec.id, requested_block)))


def _solution_body(operation: str) -> str:
    unary = {
        "copy": "buffers['out'][i] = buffers['x'][i]",
        "relu": "value = buffers['x'][i]\n        buffers['out'][i] = max(value, 0.0)",
        "leaky_relu": "value = buffers['x'][i]\n        buffers['out'][i] = value if value >= 0 else params['slope'] * value",
        "sigmoid": "value = buffers['x'][i]\n        buffers['out'][i] = 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))",
        "silu": "value = buffers['x'][i]\n        buffers['out'][i] = value / (1 + math.exp(-value))",
        "tanh": "buffers['out'][i] = math.tanh(buffers['x'][i])",
        "gelu": "value = buffers['x'][i]\n        buffers['out'][i] = 0.5 * value * (1 + math.tanh(math.sqrt(2 / math.pi) * (value + 0.044715 * value ** 3)))",
        "clamp": "buffers['out'][i] = min(max(buffers['x'][i], params['low']), params['high'])",
        "threshold": "buffers['out'][i] = 1.0 if buffers['x'][i] >= params['threshold'] else 0.0",
        "invert": "buffers['out'][i] = 255 - buffers['x'][i]",
    }
    if operation in unary:
        return f"i = ctx.global_id(0)\n    if i < params['n']:\n        {unary[operation]}"
    binary_expr = {"add": "a + b", "sub": "a - b", "mul": "a * b", "saxpy": "params['alpha'] * a + b"}
    if operation in binary_expr:
        return f"i = ctx.global_id(0)\n    if i < params['n']:\n        a, b = buffers['a'][i], buffers['b'][i]\n        buffers['out'][i] = {binary_expr[operation]}"
    bodies = {
        "grayscale": "pixel = ctx.global_id(0)\n    if pixel < params['pixels']:\n        base = 3 * pixel\n        r, g, b = buffers['rgb'][base], buffers['rgb'][base + 1], buffers['rgb'][base + 2]\n        buffers['out'][pixel] = 0.299 * r + 0.587 * g + 0.114 * b",
        "reverse": "i = ctx.global_id(0)\n    if i < params['n']:\n        buffers['out'][i] = buffers['x'][params['n'] - 1 - i]",
        "interleave": "i = ctx.global_id(0)\n    if i < params['n']:\n        buffers['out'][2 * i] = buffers['a'][i]\n        buffers['out'][2 * i + 1] = buffers['b'][i]",
        "matrix_add": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['rows'] and col < params['cols']:\n        i = row * params['cols'] + col\n        buffers['out'][i] = buffers['a'][i] + buffers['b'][i]",
        "transpose": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['rows'] and col < params['cols']:\n        buffers['out'][col * params['rows'] + row] = buffers['x'][row * params['cols'] + col]",
        "matvec": "row = ctx.global_id(0)\n    if row < params['rows']:\n        total = 0.0\n        for col in range(params['cols']):\n            total += buffers['matrix'][row * params['cols'] + col] * buffers['vector'][col]\n        buffers['out'][row] = total",
        "matmul": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['m'] and col < params['n']:\n        total = 0.0\n        for inner in range(params['k']):\n            total += buffers['a'][row * params['k'] + inner] * buffers['b'][inner * params['n'] + col]\n        buffers['out'][row * params['n'] + col] = total",
        "reduce_sum": "i = ctx.global_id(0)\n    if i < params['n']:\n        ctx.atomic_add(buffers['out'], 0, buffers['x'][i])",
        "reduce_max": "i = ctx.global_id(0)\n    if i < params['n']:\n        ctx.atomic_max(buffers['out'], 0, buffers['x'][i])",
        "dot": "i = ctx.global_id(0)\n    if i < params['n']:\n        ctx.atomic_add(buffers['out'], 0, buffers['a'][i] * buffers['b'][i])",
        "histogram": "i = ctx.global_id(0)\n    if i < params['n']:\n        ctx.atomic_add(buffers['out'], buffers['x'][i], 1)",
        "count": "i = ctx.global_id(0)\n    if i < params['n'] and buffers['x'][i] == params['target']:\n        ctx.atomic_add(buffers['out'], 0, 1)",
        "inclusive_scan": "i = ctx.global_id(0)\n    if i < params['n']:\n        buffers['out'][i] = sum(buffers['x'][j] for j in range(i + 1))",
        "exclusive_scan": "i = ctx.global_id(0)\n    if i < params['n']:\n        buffers['out'][i] = sum(buffers['x'][j] for j in range(i))",
        "compact": "i = ctx.global_id(0)\n    if i < params['n'] and buffers['x'][i] > 0:\n        destination = sum(1 for j in range(i) if buffers['x'][j] > 0)\n        buffers['out'][destination] = buffers['x'][i]\n        ctx.atomic_add(buffers['count'], 0, 1)",
        "sort": "i = ctx.global_id(0)\n    if i < params['n']:\n        buffers['out'][i] = sorted(buffers['x'])[i]",
        "topk": "i = ctx.global_id(0)\n    if i < params['k']:\n        buffers['out'][i] = sorted(buffers['x'], reverse=True)[i]",
        "conv1d": "i = ctx.global_id(0)\n    if i < params['n']:\n        total = 0.0\n        for offset in range(3):\n            source = i + offset - 1\n            if 0 <= source < params['n']:\n                total += buffers['x'][source] * buffers['filter'][offset]\n        buffers['out'][i] = total",
        "blur1d": "i = ctx.global_id(0)\n    if i < params['n']:\n        total = 0.0\n        for offset in range(3):\n            source = i + offset - 1\n            if 0 <= source < params['n']:\n                total += buffers['x'][source] * buffers['filter'][offset]\n        buffers['out'][i] = total",
        "jacobi2d": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['rows'] and col < params['cols']:\n        index = row * params['cols'] + col\n        if row == 0 or col == 0 or row == params['rows'] - 1 or col == params['cols'] - 1:\n            buffers['out'][index] = buffers['x'][index]\n        else:\n            buffers['out'][index] = 0.25 * (buffers['x'][index - params['cols']] + buffers['x'][index + params['cols']] + buffers['x'][index - 1] + buffers['x'][index + 1])",
        "maxpool2d": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['out_rows'] and col < params['out_cols']:\n        values = []\n        for dr in range(2):\n            for dc in range(2):\n                values.append(buffers['x'][(2 * row + dr) * params['cols'] + 2 * col + dc])\n        buffers['out'][row * params['out_cols'] + col] = max(values)",
        "softmax": "row = ctx.global_id(0)\n    if row < params['rows']:\n        start, cols = row * params['cols'], params['cols']\n        high = max(buffers['x'][start + col] for col in range(cols))\n        exps = [math.exp(buffers['x'][start + col] - high) for col in range(cols)]\n        total = sum(exps)\n        for col in range(cols):\n            buffers['out'][start + col] = exps[col] / total",
        "layernorm": "row = ctx.global_id(0)\n    if row < params['rows']:\n        start, cols = row * params['cols'], params['cols']\n        mean = sum(buffers['x'][start + col] for col in range(cols)) / cols\n        variance = sum((buffers['x'][start + col] - mean) ** 2 for col in range(cols)) / cols\n        scale = math.sqrt(variance + params['eps'])\n        for col in range(cols):\n            buffers['out'][start + col] = (buffers['x'][start + col] - mean) / scale",
        "rmsnorm": "row = ctx.global_id(0)\n    if row < params['rows']:\n        start, cols = row * params['cols'], params['cols']\n        rms = math.sqrt(sum(buffers['x'][start + col] ** 2 for col in range(cols)) / cols + params['eps'])\n        for col in range(cols):\n            buffers['out'][start + col] = buffers['x'][start + col] / rms",
        "embedding": "feature, token_index = ctx.global_id(0), ctx.global_id(1)\n    if token_index < params['tokens_count'] and feature < params['dim']:\n        token = buffers['tokens'][token_index]\n        buffers['out'][token_index * params['dim'] + feature] = buffers['table'][token * params['dim'] + feature]",
        "attention": _attention_solution("all"),
        "causal_attention": _attention_solution("causal"),
        "sliding_attention": _attention_solution("sliding"),
        "monte_carlo": "i = ctx.global_id(0)\n    if i < params['n']:\n        x, y = buffers['points'][2 * i], buffers['points'][2 * i + 1]\n        if x * x + y * y <= 1.0:\n            ctx.atomic_add(buffers['out'], 0, 1)",
        "kmeans": "point = ctx.global_id(0)\n    if point < params['points_count']:\n        best, best_distance = 0, float('inf')\n        for center in range(params['centers_count']):\n            distance = 0.0\n            for feature in range(params['dim']):\n                delta = buffers['points'][point * params['dim'] + feature] - buffers['centers'][center * params['dim'] + feature]\n                distance += delta * delta\n            if distance < best_distance:\n                best, best_distance = center, distance\n        buffers['out'][point] = best",
        "nbody": "body = ctx.global_id(0)\n    if body < params['bodies']:\n        x, y = buffers['positions'][2 * body], buffers['positions'][2 * body + 1]\n        ax = ay = 0.0\n        for other in range(params['bodies']):\n            if other == body:\n                continue\n            dx = buffers['positions'][2 * other] - x\n            dy = buffers['positions'][2 * other + 1] - y\n            inv = (dx * dx + dy * dy + params['softening'] ** 2) ** -1.5\n            ax += dx * inv\n            ay += dy * inv\n        buffers['out'][2 * body] = ax\n        buffers['out'][2 * body + 1] = ay",
        "bfs": "edge = ctx.global_id(0)\n    if edge < params['edges_count']:\n        source, target = buffers['edges'][2 * edge], buffers['edges'][2 * edge + 1]\n        source_distance = buffers['previous'][source]\n        if source_distance < params['infinity']:\n            ctx.atomic_min(buffers['distances'], target, source_distance + 1)",
    }
    if operation in bodies:
        return bodies[operation]
    body = extended_solution_body(operation)
    if body is not None:
        return body
    raise KeyError(f"No model kernel for {operation}")


def _attention_solution(mode: str) -> str:
    bounds = "range(params['seq'])"
    if mode == "causal": bounds = "range(query + 1)"
    if mode == "sliding": bounds = "range(max(0, query - params['window']), min(params['seq'], query + params['window'] + 1))"
    return f"""feature, query = ctx.global_id(0), ctx.global_id(1)
    if query < params['seq'] and feature < params['value_dim']:
        keys = list({bounds})
        scores = []
        for key in keys:
            score = 0.0
            for d in range(params['dim']):
                score += buffers['q'][query * params['dim'] + d] * buffers['k'][key * params['dim'] + d]
            scores.append(score / math.sqrt(params['dim']))
        high = max(scores)
        weights = [math.exp(score - high) for score in scores]
        total = sum(weights)
        value = 0.0
        for position, key in enumerate(keys):
            value += weights[position] / total * buffers['v'][key * params['value_dim'] + feature]
        buffers['out'][query * params['value_dim'] + feature] = value"""


def _starter_code(spec: TaskSpec) -> str:
    solution = _solution_body(spec.operation)
    first_line = solution.splitlines()[0]
    return f"""import math

# One call models one GPU work item. Use ctx.global_id(dimension)
# to map the launch grid onto output elements.
def kernel(ctx, buffers, params):
    {first_line}
    # TODO: implement {spec.title}
    pass
"""


def _solution_code(spec: TaskSpec) -> str:
    return f"""import math

def kernel(ctx, buffers, params):
    {_solution_body(spec.operation)}
"""


_PARAMETER_MEANINGS = {
    "n": "primary element count",
    "rows": "number of rows",
    "cols": "number of columns",
    "out_rows": "number of output rows",
    "out_cols": "number of output columns",
    "m": "left/output row count",
    "k": "shared matrix dimension",
    "batch": "number of independent batches",
    "seq": "sequence length",
    "length": "sequence length",
    "dim": "feature dimension",
    "value_dim": "value/output feature dimension",
    "depth": "volume depth",
    "channels": "channel count",
    "spatial": "spatial positions per channel",
    "heads": "query-head count",
    "kv_heads": "key/value-head count",
    "groups": "number of independent groups",
    "group": "query heads sharing one key/value head",
    "group_size": "values sharing one quantization scale",
    "tokens": "token count",
    "tokens_count": "number of token IDs",
    "experts": "available expert count",
    "topk": "experts retained per token",
    "inputs": "input feature count",
    "outputs": "output feature count",
    "hidden": "hidden feature count",
    "model": "model feature width",
    "rank": "low-rank adapter dimension",
    "pixels": "RGB pixel count",
    "bins": "histogram bin count",
    "bodies": "body count",
    "points_count": "point count",
    "centers_count": "cluster-center count",
    "edges_count": "edge count",
    "queries": "query count",
    "queries_count": "query count",
    "keys": "key count",
    "references_count": "reference-point count",
    "vocab": "embedding vocabulary size",
    "width": "window/filter width",
    "window": "attention/window radius or width",
    "filter_size": "filter width",
    "rounds": "mixing iteration count",
    "exponent": "non-negative matrix exponent",
    "start": "inclusive range start",
    "end": "exclusive range end",
    "row0": "inclusive first row",
    "row1": "exclusive last row",
    "col0": "inclusive first column",
    "col1": "exclusive last column",
    "z0": "inclusive first depth index",
    "z1": "exclusive last depth index",
    "source": "source vertex or source position",
    "target": "comparison value or target identifier",
    "infinity": "unreached-distance sentinel",
    "alpha": "finite scaling coefficient",
    "beta": "finite scaling/temperature coefficient",
    "bias": "finite scalar bias",
    "slope": "finite negative-branch or distance slope",
    "low": "finite lower bound",
    "high": "finite upper bound",
    "threshold": "finite decision or probability threshold",
    "eps": "positive numerical-stability constant",
    "scale": "finite quantization scale",
    "scale_a": "finite scale for the first quantized input",
    "scale_b": "finite scale for the second quantized input",
    "key_scale": "finite key dequantization scale",
    "value_scale": "finite value dequantization scale",
    "softening": "positive distance softening constant",
    "radius": "non-negative neighborhood radius",
    "decay": "non-negative recency penalty",
    "clip": "policy-ratio clipping radius",
    "gamma": "discount factor",
    "lam": "advantage-decay factor",
}

_SMALL_N_OPERATIONS = {
    "matmul", "matrix_power", "dft2d", "fft1d", "floyd_warshall",
}


def _parameter_constraint(spec: TaskSpec, name: str, value: Any) -> str:
    meaning = _PARAMETER_MEANINGS.get(name, "runtime scalar used by this operation")
    if name == "n" and spec.operation in {"matmul", "batched_matmul", "int8_matmul", "fp16_batched_matmul", "int4_matmul"}:
        meaning = "right/output column count"
    elif name == "n" and spec.operation == "matrix_power":
        meaning = "square-matrix side length"
    elif name == "n" and spec.operation == "parallel_merge":
        meaning = "length of the second sorted input"
    symbol = rf"\mathrm{{{name.replace('_', r'\_')}}}"
    if isinstance(value, float):
        if name == "eps": domain = rf"$0 < {symbol} \le 10^{{-2}}$"
        elif name in {"gamma", "lam", "clip"}: domain = rf"$0 \le {symbol} \le 1$"
        elif name in {"radius", "decay", "softening"}: domain = rf"$0 \le {symbol} \le 10^4$"
        else: domain = rf"${symbol} \in \mathbb{{R}}$ (finite IEEE-754 value)"
        return f"- {domain} — {meaning}."

    if name == "n":
        if spec.operation == "matrix_power":
            upper = 1_024
        else:
            upper = 8192 if spec.operation in _SMALL_N_OPERATIONS else 1_048_576
        domain = rf"$1 \le n \le {upper:,}$"
    elif name in {"rows", "cols", "out_rows", "out_cols", "m", "k", "depth"}:
        domain = rf"$1 \le {symbol} \le 8{{,}}192$"
    elif name in {"seq", "length"}:
        domain = rf"$1 \le {symbol} \le 4{{,}}096$"
    elif name in {"dim", "value_dim", "channels", "spatial", "inputs", "outputs", "hidden", "model"}:
        domain = rf"$1 \le {symbol} \le 8{{,}}192$"
    elif name in {"batch", "heads", "kv_heads", "groups", "group", "rank"}:
        domain = rf"$1 \le {symbol} \le 1{{,}}024$"
    elif name in {"pixels", "bins", "bodies", "points_count", "centers_count", "edges_count", "queries", "queries_count", "keys", "references_count", "tokens", "tokens_count", "experts", "vocab"}:
        domain = rf"$1 \le {symbol} \le 1{{,}}048{{,}}576$"
    elif name in {"topk", "group_size", "width", "window", "filter_size"}:
        domain = rf"$1 \le {symbol} \le 4{{,}}096$"
    elif name == "exponent":
        domain = r"$0 \le \mathrm{exponent} \le 16$"
    elif name == "rounds":
        domain = r"$0 \le \mathrm{rounds} \le 1{,}024$"
    elif name in {"start", "end", "row0", "row1", "col0", "col1", "z0", "z1", "source"}:
        domain = rf"${symbol} \in \mathbb{{Z}}_{{\ge 0}}$ within the corresponding buffer dimension"
    else:
        domain = rf"$-2^{{31}} \le {symbol} < 2^{{31}}$ unless the buffer contract states otherwise"
    return f"- {domain} — {meaning}."


def _relationship_constraints(spec: TaskSpec, params: dict[str, Any]) -> list[str]:
    names = set(params)
    constraints: list[str] = []
    if {"low", "high"} <= names:
        constraints.append(r"- Bounds satisfy $\mathrm{low} \le \mathrm{high}$.")
    if {"start", "end", "n"} <= names:
        constraints.append(r"- Ranges are half-open: $0 \le \mathrm{start} \le \mathrm{end} \le n$.")
    if {"row0", "row1", "rows"} <= names:
        constraints.append(r"- Row ranges are half-open: $0 \le \mathrm{row0} \le \mathrm{row1} \le \mathrm{rows}$.")
    if {"col0", "col1", "cols"} <= names:
        constraints.append(r"- Column ranges are half-open: $0 \le \mathrm{col0} \le \mathrm{col1} \le \mathrm{cols}$.")
    if {"z0", "z1", "depth"} <= names:
        constraints.append(r"- Depth ranges are half-open: $0 \le z_0 \le z_1 \le \mathrm{depth}$.")
    if "topk" in names and "experts" in names:
        constraints.append(r"- $1 \le \mathrm{topk} \le \mathrm{experts}$; ties use the lower expert index first.")
    if spec.operation == "topk":
        constraints.append(r"- $1 \le k \le n$; duplicate values are retained independently.")
    if {"heads", "kv_heads", "group"} <= names:
        constraints.append(r"- $\mathrm{heads}$ is divisible by $\mathrm{kv\_heads}$, and $\mathrm{group}=\mathrm{heads}/\mathrm{kv\_heads}$.")
    if {"channels", "groups"} <= names:
        constraints.append(r"- $\mathrm{channels}$ is divisible by $\mathrm{groups}$.")
    if {"n", "group_size"} <= names:
        constraints.append(r"- Quantization groups cover all $n$ values; the final group may be partial.")
    if spec.operation == "histogram":
        constraints.append(r"- Every input bin index satisfies $0 \le x_i < \mathrm{bins}$.")
    if spec.operation == "embedding":
        constraints.append(r"- Every token ID satisfies $0 \le \mathrm{tokens}_i < \mathrm{vocab}$.")
    if spec.operation == "cross_entropy":
        constraints.append(r"- Every target class satisfies $0 \le \mathrm{targets}_{r} < \mathrm{cols}$.")
    if spec.operation == "ols":
        constraints.append(r"- $n \ge 2$, and `x` contains at least two distinct finite values so its variance is nonzero.")
    if spec.operation == "rope":
        constraints.append(r"- $\mathrm{dim}$ is even, so every feature belongs to exactly one adjacent pair.")
    if spec.operation == "speculative_verify":
        constraints.append(r"- Every draft probability is strictly positive; target probabilities and uniforms lie in $[0,1]$.")
    return constraints


def _constraints_markdown(spec: TaskSpec, first: dict[str, Any]) -> str:
    parameter_lines = [
        _parameter_constraint(spec, name, value)
        for name, value in first["params"].items()
    ]
    relationship_lines = _relationship_constraints(spec, first["params"])
    has_matrix_layout = _has_example_matrix_layout(spec, first)
    buffer_rule = (
        "- Buffer lengths must match the logical shapes above. Multi-dimensional buffers use row-major storage unless another layout is stated."
        if has_matrix_layout
        else "- Buffer lengths must match the one-dimensional sizes above."
    )
    return "\n".join([
        "## Constraints",
        "",
        "These are the problem's input limits. The local correctness suite deliberately uses smaller fixtures and does not allocate the maximum sizes.",
        "",
        *parameter_lines,
        *relationship_lines,
        buffer_rule,
        r"- Floating-point outputs use $10^{-5}$ relative and absolute tolerance.",
        "- Choose positive grid and block dimensions in `solve`; a block may contain at most $1{,}024$ threads and remains subject to the selected GPU's per-axis and resource limits.",
        "- The checker uses 30 deterministic data scenarios with varied values, launch shapes, and padding-thread coverage.",
    ])


def _description(spec: TaskSpec) -> str:
    cases = _make_cases(spec)
    first = cases[0]
    performance = performance_spec(spec.operation)
    input_names = [name for name in first["buffers"] if name not in first["expected"]]
    output_names = list(first["expected"])
    contract = computation_contract_markdown(
        spec.operation,
        input_names,
        output_names,
        first["params"],
    )
    has_matrix_layout = _has_example_matrix_layout(spec, first)
    runtime_representation = (
        "device buffers are flat arrays. Multi-dimensional buffers use row-major storage unless the task explicitly states another layout."
        if has_matrix_layout
        else "device buffers are one-dimensional arrays; their order is the logical element order shown in the examples."
    )
    example_representation = (
        "worked examples display multi-dimensional buffers in their logical rows, slices, or batches rather than as one long memory dump."
        if has_matrix_layout
        else "worked examples display vectors in their natural one-dimensional order."
    )
    math_names = lambda names: ", ".join(
        rf"$\mathrm{{{name.replace('_', r'\_')}}}$" for name in names
    ) or "none"
    return f"""{contract}

## Implementation Requirements

- Use only the native features available in the selected dialect; external libraries are not permitted.
- Keep the generated entry-point signatures and parameter order unchanged.
- In CUDA C++ mode, you may edit both `kernel` and `solve`. The `solve` function chooses the block/grid dimensions and launches `kernel`.
- Store the final result in {math_names(output_names)}; do not return or print it.
- Guard every logical dimension because a complete block may launch threads beyond the valid output region.

## Inputs and Outputs

- **Input buffers:** {math_names(input_names)}
- **Output buffers:** {math_names(output_names)}
- **Runtime parameters:** {math_names(first['params'])}
- **Runtime representation:** {runtime_representation}
- **Example representation:** {example_representation}

{_constraints_markdown(spec, first)}

## Performance Contract

- **Expected total work:** {_complexity_markdown(performance.complexity)}.
- Native CUDA verification runs 5 warmed-up attempts and reports the slowest attempt.
- The task limit is ${performance.time_limit_ms:g}\\,\\mathrm{{ms}}$; results below one millisecond are displayed in $\\mu\\mathrm{{s}}$.
- The benchmark workload is deterministic and stays within the input limits above. Correctness cases and benchmark attempts are measured separately.

## Native Checker

Thirty deterministic correctness cases are used. They expand two base inputs into value, sign, scale, and launch-shape variants, including padding-thread coverage. Every check is queued to the selected language's native compiler or framework in an isolated NVIDIA GPU container on Modal. Local compatibility runners are developer-only test scaffolding and cannot accept a submission. CUDA C++ additionally reports device-event benchmark timing; the other dialects currently provide correctness results only.
"""


def _complexity_markdown(complexity: str) -> str:
    """Turn the compact internal complexity label into learner-facing LaTeX."""

    match = re.fullmatch(r"O\((.+)\)(.*)", complexity)
    if not match:
        return complexity
    body, note = match.groups()
    body = body.replace("²", "^2").replace("³", "^3").replace("−", "-")
    body = re.sub(r"([A-Za-z_][A-Za-z0-9_]*)\^\(([^)]+)\)", r"\1^{\2}", body)
    body = re.sub(
        r"[A-Za-z_][A-Za-z0-9_]*",
        lambda token: token.group(0) if len(token.group(0)) == 1 else rf"\mathrm{{{token.group(0).replace('_', r'\_')}}}",
        body,
    )
    body = body.replace("×", r"\cdot").replace(" ", r"\,")
    return rf"$\mathcal{{O}}\!\left({body}\right)${note}"


def _example_matrix_shape(spec: TaskSpec, name: str, params: dict[str, Any]) -> tuple[int, ...] | None:
    operation = spec.operation
    if operation == "matmul":
        return {"a": (params["m"], params["k"]), "b": (params["k"], params["n"]), "out": (params["m"], params["n"])}.get(name)
    if operation in {"matrix_add", "jacobi2d", "conv2d", "gaussian_blur2d", "count2d"}:
        return (params["rows"], params["cols"]) if name not in {"filter"} else None
    if operation == "transpose":
        return (params["cols"], params["rows"]) if name == "out" else (params["rows"], params["cols"])
    if operation == "matvec" and name == "matrix":
        return (params["rows"], params["cols"])
    if operation == "int8_matmul":
        return {"a": (params["m"], params["k"]), "b": (params["k"], params["n"]), "out": (params["m"], params["n"])}.get(name)
    if operation in {"batched_matmul", "fp16_batched_matmul"}:
        return {
            "a": (params["batch"], params["m"], params["k"]),
            "b": (params["batch"], params["k"], params["n"]),
            "out": (params["batch"], params["m"], params["n"]),
        }.get(name)
    if operation == "matrix_power" and name in {"matrix", "out"}:
        return (params["n"], params["n"])
    if operation in {"softmax", "layernorm", "rmsnorm", "batchnorm"} and name in {"x", "out"}:
        return (params["rows"], params["cols"])
    if operation == "embedding":
        if name == "table": return (params["vocab"], params["dim"])
        if name == "out": return (params["tokens_count"], params["dim"])
    return None


def _has_example_matrix_layout(spec: TaskSpec, case: dict[str, Any]) -> bool:
    names = set(case["buffers"]) | set(case["expected"])
    return any(_example_matrix_shape(spec, name, case["params"]) is not None for name in names)


def _format_example_buffer(spec: TaskSpec, name: str, values: list[Any], params: dict[str, Any]) -> str:
    shape = _example_matrix_shape(spec, name, params)
    if shape is None or math.prod(shape) != len(values):
        return f"{name} (flat, length {len(values)}) = {[_round_value(value) for value in values]}"
    if len(shape) == 3:
        batches, rows, cols = shape
        sections = []
        for batch in range(batches):
            offset = batch * rows * cols
            matrix_rows = [
                "[" + ", ".join(
                    str(_round_value(value))
                    for value in values[offset + row * cols : offset + (row + 1) * cols]
                ) + "]"
                for row in range(rows)
            ]
            sections.append(f"batch {batch}:\n" + "\n".join(matrix_rows))
        return f"{name} (logical shape {batches} × {rows} × {cols}):\n" + "\n\n".join(sections)
    rows, cols = shape
    lines = [
        "[" + ", ".join(str(_round_value(value)) for value in values[row * cols : (row + 1) * cols]) + "]"
        for row in range(rows)
    ]
    return f"{name} (logical shape {rows} × {cols}):\n" + "\n".join(lines)


def _latex_number(value: Any) -> str:
    rounded = _round_value(value)
    if isinstance(rounded, bool):
        return r"\mathrm{true}" if rounded else r"\mathrm{false}"
    return str(rounded).replace("-", "-")


def _latex_matrix(values: list[Any], rows: int, cols: int) -> str:
    body = r" \\ ".join(
        " & ".join(_latex_number(value) for value in values[row * cols : (row + 1) * cols])
        for row in range(rows)
    )
    return rf"\begin{{bmatrix}}{body}\end{{bmatrix}}"


def _format_example_buffer_markdown(spec: TaskSpec, name: str, values: list[Any], params: dict[str, Any]) -> str:
    shape = _example_matrix_shape(spec, name, params)
    symbol = rf"\mathrm{{{name.replace('_', r'\_')}}}"
    if shape is None or math.prod(shape) != len(values):
        body = " & ".join(_latex_number(value) for value in values)
        return rf"$${symbol}=\begin{{bmatrix}}{body}\end{{bmatrix}}$$"
    if len(shape) == 3:
        batches, rows, cols = shape
        return "\n\n".join(
            rf"**Batch {batch}:**\n\n$${symbol}_{{{batch}}}={_latex_matrix(values[batch * rows * cols:(batch + 1) * rows * cols], rows, cols)}$$"
            for batch in range(batches)
        )
    rows, cols = shape
    return rf"$${symbol}\in\mathbb{{R}}^{{{rows}\times {cols}}},\qquad {symbol}={_latex_matrix(values, rows, cols)}$$"


def _examples(spec: TaskSpec) -> list[dict[str, str]]:
    examples = []
    for case in _make_cases(spec)[:2]:
        inputs = {name: values for name, values in case["buffers"].items() if name not in case["expected"]}
        params = case["params"]
        input_text = "\n\n".join(
            _format_example_buffer(spec, name, values, params)
            for name, values in inputs.items()
        )
        parameter_text = "\n".join(f"{name} = {value}" for name, value in params.items())
        output_text = "\n\n".join(
            _format_example_buffer(spec, name, values, params)
            for name, values in case["expected"].items()
        )
        input_markdown = "\n\n".join(
            _format_example_buffer_markdown(spec, name, values, params)
            for name, values in inputs.items()
        )
        parameter_markdown = "\n".join(
            rf"- $\mathrm{{{name.replace('_', r'\_')}}}={_latex_number(value)}$"
            for name, value in params.items()
        )
        output_markdown = "\n\n".join(
            _format_example_buffer_markdown(spec, name, values, params)
            for name, values in case["expected"].items()
        )
        has_matrix_layout = _has_example_matrix_layout(spec, case)
        examples.append({
            "title": case["name"],
            "input": f"{input_text}\n\nParameters:\n{parameter_text}",
            "output": output_text,
            "input_markdown": f"{input_markdown}\n\n**Parameters**\n\n{parameter_markdown}",
            "output_markdown": output_markdown,
            "explanation": (
                "Matrices are shown in their logical shape for readability; their rows are contiguous in the flat row-major device buffer. CUDA launch dimensions are chosen in `solve`, and padding threads must be guarded in `kernel`."
                if has_matrix_layout
                else "The arrays are shown in logical element order. CUDA launch dimensions are chosen in `solve`, and padding threads must be guarded in `kernel`."
            ),
        })
    return examples


def _hints(spec: TaskSpec) -> list[str]:
    category_hint = {
        "Attention": "Write down the valid key set for one query first, then compute stable scores, normalization, and the weighted value sum in that order.",
        "Matrices": "Flatten every coordinate explicitly. For a row-major matrix, `(row, col)` maps to `row * columns + col`.",
        "Sparse Linear Algebra": "Use the row-pointer interval to visit only stored entries; column indices tell you which dense values participate.",
        "Reductions": "Decide whether each work item owns a separate output or contributes to shared state. Shared destinations require an atomic operation here.",
        "Scans": "For each output position, identify the exact prefix—and where that prefix must restart—before translating it into indices.",
        "Stencils": "Center the neighborhood on the output coordinate and check every source coordinate before reading boundary values.",
        "Quantization": "Separate integer decoding/accumulation from scale application. Apply each scale at the level specified by the buffers and parameters.",
        "ML Kernels": "Derive the result for one row, token, or feature first; that unit usually becomes the ownership boundary for a work item.",
        "RL Losses": "Compute the per-sample ratio or margin first, apply clipping/normalization next, and reduce only at the end when required.",
        "Graphs": "Keep the graph representation and the traversal state conceptually separate. Check unreachable or blocked states before relaxing a neighbor.",
        "Fourier": "Treat real and imaginary components separately and verify the sign and normalization of the complex exponential.",
        "Transformer Blocks": "Preserve the order of normalization, mixing, nonlinearity, and residual addition; changing that order changes the block.",
    }.get(spec.category, "Map one global work-item ID to the smallest independent output unit before writing the arithmetic.")
    shared = spec.category in {"Reductions", "Scans", "Simulation", "Graphs", "RL Losses"}
    final_hint = (
        "Inspect every shared output address. If multiple work items can update it, use the matching `ctx.atomic_add`, `ctx.atomic_min`, or `ctx.atomic_max`."
        if shared
        else "Trace one boundary work item and one interior work item against the first worked example before running all cases."
    )
    return [
        f"Restate the task for one output owner: {spec.summary}",
        category_hint,
        "Guard every logical dimension because complete blocks may launch work items beyond the buffer's valid shape.",
        final_hint,
    ]


def list_gpu_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": spec.id,
            "title": spec.title,
            "difficulty": spec.difficulty,
            "category": spec.category,
            "test_count": len(_make_cases(spec)),
            "hint_count": 4,
        }
        for spec in _SPECS
    ]


def get_gpu_task(task_id: str) -> dict[str, Any] | None:
    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        return None
    return {
        "id": spec.id,
        "title": spec.title,
        "difficulty": spec.difficulty,
        "category": spec.category,
        "description": _description(spec),
        "initial_code": _starter_code(spec),
        "solution": _solution_code(spec),
        "examples": _examples(spec),
        "hints": _hints(spec),
    }


def _values_close(actual: list[Any], expected: list[Any]) -> tuple[bool, str | None]:
    if len(actual) != len(expected):
        return False, f"Expected {len(expected)} values, got {len(actual)}"
    for index, (left, right) in enumerate(zip(actual, expected)):
        if isinstance(right, float):
            if not math.isclose(float(left), right, rel_tol=1e-5, abs_tol=1e-5):
                return False, f"Index {index}: expected {_round_value(right)}, got {_round_value(left)}"
        elif left != right:
            return False, f"Index {index}: expected {right}, got {left}"
    return True, None


def _run_case(kernel: Callable[..., Any], case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    trace = TraceState()
    buffers = {name: SimBuffer(name, copy.deepcopy(values), trace) for name, values in case["buffers"].items()}
    grid, block = case["grid"], case["block"]
    launched = 0
    started = time.perf_counter()

    for block_idx in product(*(range(size) for size in grid)):
        for thread_idx in product(*(range(size) for size in block)):
            ctx = KernelContext(block_idx, thread_idx, block, grid, trace)
            trace.thread = f"b{block_idx}:t{thread_idx}"
            kernel(ctx, buffers, dict(case["params"]))
            launched += 1

    elapsed_ms = (time.perf_counter() - started) * 1000
    failures = []
    outputs = {}
    for name, expected in case["expected"].items():
        actual = buffers[name].values()
        outputs[name] = [_round_value(value) for value in actual]
        matches, error = _values_close(actual, expected)
        if not matches and error:
            failures.append(f"{name}: {error}")
    races = trace.race_warnings()
    if races:
        failures.extend(races)

    result = {
        "name": case["name"],
        "category": "Race safety" if races else "Correctness",
        "passed": not failures,
        "time_ms": elapsed_ms,
        "error_msg": "; ".join(failures) if failures else None,
        "stdout": "",
        "stderr": "",
    }
    simulation = {
        "grid": grid,
        "block": block,
        "logical": case["logical"],
        "threads_launched": launched,
        "memory_events": trace.events,
        "memory_event_count": len(trace.events),
        "race_warnings": races,
        "outputs": outputs,
    }
    return result, simulation


def _reference_outputs(spec: TaskSpec, case: dict[str, Any]) -> dict[str, list[Any]]:
    """Evaluate the trusted model kernel for a generated value permutation."""
    namespace: dict[str, Any] = {"math": math}
    exec(compile(_solution_code(spec), f"<{spec.id}-reference>", "exec"), namespace)
    _, simulation = _run_case(namespace["kernel"], case)
    return simulation["outputs"]


def execute_gpu_code(
    task_id: str,
    code: str,
    primary_block: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        return {"success": False, "error": f"Unknown GPU task '{task_id}'.", "passed": 0, "total": 0, "tests": []}

    namespace: dict[str, Any] = {"math": math}
    stdout_capture, stderr_capture = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
        try:
            exec(compile(code, "<gpu_kernel>", "exec"), namespace)
        except Exception as error:
            return {
                "success": False,
                "error": "Syntax or execution error in your kernel.",
                "traceback": "".join(traceback.format_exception(type(error), error, error.__traceback__)).strip(),
                "passed": 0,
                "total": len(_make_cases(spec, primary_block)),
                "tests": [],
                "stdout": stdout_capture.getvalue(),
                "stderr": stderr_capture.getvalue(),
            }

    kernel = namespace.get("kernel")
    if not callable(kernel):
        return {"success": False, "error": "Define a callable `kernel(ctx, buffers, params)`.", "passed": 0, "total": len(_make_cases(spec, primary_block)), "tests": []}

    tests = []
    simulations = []
    for case in _make_cases(spec, primary_block):
        try:
            result, simulation = _run_case(kernel, case)
        except Exception as error:
            result = {
                "name": case["name"],
                "category": "Execution",
                "passed": False,
                "time_ms": 0.0,
                "error_msg": f"{type(error).__name__}: {error}",
                "stdout": "",
                "stderr": "",
            }
            simulation = {"grid": case["grid"], "block": case["block"], "logical": case["logical"], "threads_launched": 0, "memory_events": [], "memory_event_count": 0, "race_warnings": [], "outputs": {}}
        tests.append(result)
        simulations.append(simulation)

    passed = sum(test["passed"] for test in tests)
    return {
        "success": passed == len(tests),
        "passed": passed,
        "total": len(tests),
        "total_time_ms": sum(test["time_ms"] for test in tests),
        "tests": tests,
        "simulation": simulations[0] if simulations else None,
        "stdout": stdout_capture.getvalue(),
        "stderr": stderr_capture.getvalue(),
    }
