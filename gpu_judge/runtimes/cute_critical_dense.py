"""Cooperative CuTe programs for graph, regression, and dense pipelines.

These operations cannot be represented well by the generic one-kernel emitter:
they either need a true atomic operation or need an intermediate tensor so a
projection is computed once and reused by the following projection.  Keeping
the complete programs here also makes their private runner ABI explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ScratchBuffer:
    """One device-global Float32 workspace required by an authored program."""

    name: str
    factors: tuple[int | str, ...]

    def elements(self, params: Mapping[str, int | float]) -> int:
        count = 1
        for factor in self.factors:
            count *= factor if isinstance(factor, int) else int(params[factor])
        return count

    @property
    def formula(self) -> str:
        return " * ".join(str(factor) for factor in self.factors)


@dataclass(frozen=True)
class ProgramRequirements:
    scratch: tuple[ScratchBuffer, ...] = ()
    constexpr: tuple[str, ...] = ()


# All public problem parameters remain dynamic.  The workspaces are ordinary
# device-global Float32 tensors supplied by the native and compatibility runners.
PROGRAM_REQUIREMENTS: dict[str, ProgramRequirements] = {
    "bfs": ProgramRequirements(),
    "ols": ProgramRequirements((ScratchBuffer("scratch_stats", (4,)),)),
    "swiglu_mlp": ProgramRequirements(
        (ScratchBuffer("scratch_hidden", ("batch", "hidden")),)
    ),
    "lora": ProgramRequirements(
        (ScratchBuffer("scratch_adapter", ("batch", "rank")),)
    ),
    "gpt2_block": ProgramRequirements(
        (
            ScratchBuffer("scratch_stats", (2, "rows")),
            ScratchBuffer("scratch_normalized", ("rows", "dim")),
            ScratchBuffer("scratch_mixed", ("rows", "dim")),
            ScratchBuffer("scratch_activated", ("rows", "dim")),
        )
    ),
    "llama_block": ProgramRequirements(
        (
            ScratchBuffer("scratch_stats", ("rows",)),
            ScratchBuffer("scratch_normalized", ("rows", "dim")),
            ScratchBuffer("scratch_mixed", ("rows", "dim")),
            ScratchBuffer("scratch_activated", ("rows", "dim")),
        )
    ),
}


def requirements(operation: str) -> ProgramRequirements | None:
    """Return the private ABI for an operation owned by this module."""

    return PROGRAM_REQUIREMENTS.get(operation)


def scratch_sizes(
    operation: str, params: Mapping[str, int | float]
) -> dict[str, int]:
    """Resolve workspace formulas for one concrete correctness case."""

    selected = requirements(operation)
    if selected is None:
        return {}
    return {item.name: item.elements(params) for item in selected.scratch}


_BFS = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def relax_edges(
    edges: cute.Tensor,
    previous: cute.Tensor,
    distances: cute.Tensor,
    edges_count: cutlass.Int32,
    infinity: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    edge = block_x * block_dim_x + thread_x
    if edge < edges_count:
        source = edges[2 * edge]
        target = edges[2 * edge + 1]
        source_distance = previous[source]
        if source_distance < infinity:
            # Several frontier edges may discover the same vertex.  Atomic
            # minimum keeps the best distance without serializing the edge list.
            candidate = source_distance + cutlass.Int64(1)
            cute.arch.atomic_min(distances.iterator + target, candidate)


@cute.jit
def solve(
    edges: cute.Tensor,
    previous: cute.Tensor,
    distances: cute.Tensor,
    edges_count: cutlass.Int32,
    infinity: cutlass.Int32,
):
    relax_edges(edges, previous, distances, edges_count, infinity).launch(
        grid=((edges_count + 127) // 128, 1, 1), block=(128, 1, 1)
    )
'''


_OLS = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def clear_stats(scratch_stats: cute.Tensor):
    thread_x, _, _ = cute.arch.thread_idx()
    if thread_x < 4:
        scratch_stats[thread_x] = cutlass.Float32(0.0)


@cute.kernel
def accumulate_stats(
    x: cute.Tensor,
    y: cute.Tensor,
    scratch_stats: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < n:
        x_value = cutlass.Float32(x[index])
        y_value = cutlass.Float32(y[index])
        # Four parallel sufficient-statistic reductions replace two complete
        # scalar passes over the samples.
        cute.arch.atomic_add(scratch_stats.iterator, x_value)
        cute.arch.atomic_add(scratch_stats.iterator + 1, y_value)
        cute.arch.atomic_add(scratch_stats.iterator + 2, x_value * x_value)
        cute.arch.atomic_add(scratch_stats.iterator + 3, x_value * y_value)


@cute.kernel
def finish_fit(
    scratch_stats: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    if thread_x == 0:
        count = cutlass.Float32(n)
        sum_x = scratch_stats[0]
        sum_y = scratch_stats[1]
        covariance = scratch_stats[3] - sum_x * sum_y / count
        variance = scratch_stats[2] - sum_x * sum_x / count
        slope = covariance / variance
        out[0] = slope
        out[1] = sum_y / count - slope * sum_x / count


@cute.jit
def solve(
    x: cute.Tensor,
    y: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
    scratch_stats: cute.Tensor,
):
    clear_stats(scratch_stats).launch(grid=(1, 1, 1), block=(32, 1, 1))
    accumulate_stats(x, y, scratch_stats, n).launch(
        grid=((n + 127) // 128, 1, 1), block=(128, 1, 1)
    )
    finish_fit(scratch_stats, out, n).launch(grid=(1, 1, 1), block=(32, 1, 1))
'''


_SWIGLU = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def project_gate_and_up(
    x: cute.Tensor,
    gate: cute.Tensor,
    up: cute.Tensor,
    scratch_hidden: cute.Tensor,
    batch: cutlass.Int32,
    model: cutlass.Int32,
    hidden: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    hidden_index = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < batch and hidden_index < hidden:
        gate_value = cutlass.Float32(0.0)
        up_value = cutlass.Float32(0.0)
        for feature in range(model):
            value = x[row * model + feature]
            gate_value += value * gate[hidden_index * model + feature]
            up_value += value * up[hidden_index * model + feature]
        sigmoid = cutlass.Float32(0.0)
        if gate_value >= 0.0:
            sigmoid = 1.0 / (1.0 + cute.exp(-gate_value))
        else:
            positive_exp = cute.exp(gate_value)
            sigmoid = positive_exp / (1.0 + positive_exp)
        scratch_hidden[row * hidden + hidden_index] = gate_value * sigmoid * up_value


@cute.kernel
def project_down(
    scratch_hidden: cute.Tensor,
    down: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    model: cutlass.Int32,
    hidden: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    output = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < batch and output < model:
        total = cutlass.Float32(0.0)
        for hidden_index in range(hidden):
            total += scratch_hidden[row * hidden + hidden_index] * down[output * hidden + hidden_index]
        out[row * model + output] = total


@cute.jit
def solve(
    x: cute.Tensor,
    gate: cute.Tensor,
    up: cute.Tensor,
    down: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    model: cutlass.Int32,
    hidden: cutlass.Int32,
    scratch_hidden: cute.Tensor,
):
    # Materializing the hidden row makes each gate/up dot product reusable by
    # every output, matching O(batch * model * hidden) work.
    project_gate_and_up(x, gate, up, scratch_hidden, batch, model, hidden).launch(
        grid=((hidden + 15) // 16, (batch + 15) // 16, 1), block=(16, 16, 1)
    )
    project_down(scratch_hidden, down, out, batch, model, hidden).launch(
        grid=((model + 15) // 16, (batch + 15) // 16, 1), block=(16, 16, 1)
    )
'''


_LORA = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def project_adapter(
    x: cute.Tensor,
    a: cute.Tensor,
    scratch_adapter: cute.Tensor,
    batch: cutlass.Int32,
    inputs: cutlass.Int32,
    rank: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    rank_index = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < batch and rank_index < rank:
        total = cutlass.Float32(0.0)
        for feature in range(inputs):
            total += x[row * inputs + feature] * a[rank_index * inputs + feature]
        scratch_adapter[row * rank + rank_index] = total


@cute.kernel
def combine_projections(
    x: cute.Tensor,
    base: cute.Tensor,
    b: cute.Tensor,
    scratch_adapter: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    inputs: cutlass.Int32,
    outputs: cutlass.Int32,
    rank: cutlass.Int32,
    alpha: cutlass.Float32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    output = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < batch and output < outputs:
        base_value = cutlass.Float32(0.0)
        for feature in range(inputs):
            base_value += x[row * inputs + feature] * base[output * inputs + feature]
        adapter_value = cutlass.Float32(0.0)
        for rank_index in range(rank):
            adapter_value += scratch_adapter[row * rank + rank_index] * b[output * rank + rank_index]
        out[row * outputs + output] = base_value + alpha / rank * adapter_value


@cute.jit
def solve(
    x: cute.Tensor,
    base: cute.Tensor,
    a: cute.Tensor,
    b: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    inputs: cutlass.Int32,
    outputs: cutlass.Int32,
    rank: cutlass.Int32,
    alpha: cutlass.Float32,
    scratch_adapter: cute.Tensor,
):
    # Compute A*x once per row/rank, rather than once again for every output.
    project_adapter(x, a, scratch_adapter, batch, inputs, rank).launch(
        grid=((rank + 15) // 16, (batch + 15) // 16, 1), block=(16, 16, 1)
    )
    combine_projections(
        x, base, b, scratch_adapter, out,
        batch, inputs, outputs, rank, alpha,
    ).launch(
        grid=((outputs + 15) // 16, (batch + 15) // 16, 1), block=(16, 16, 1)
    )
'''


_DENSE_BLOCK_COMMON = '''
@cute.kernel
def clear_stats(scratch_stats: cute.Tensor, count: cutlass.Int32):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < count:
        scratch_stats[index] = cutlass.Float32(0.0)


@cute.kernel
def mix_projection(
    x: cute.Tensor,
    mix: cute.Tensor,
    scratch_normalized: cute.Tensor,
    scratch_mixed: cute.Tensor,
    rows: cutlass.Int32,
    dim: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    output = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < rows and output < dim:
        total = cutlass.Float32(x[row * dim + output])
        for feature in range(dim):
            total += scratch_normalized[row * dim + feature] * mix[output * dim + feature]
        scratch_mixed[row * dim + output] = total


@cute.kernel
def feed_forward(
    ff: cute.Tensor,
    scratch_mixed: cute.Tensor,
    scratch_activated: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    dim: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    output = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < rows and output < dim:
        total = cutlass.Float32(scratch_mixed[row * dim + output])
        for hidden in range(dim):
            total += scratch_activated[row * dim + hidden] * ff[output * dim + hidden]
        out[row * dim + output] = total
'''


_GPT2 = '''import cutlass
import cutlass.cute as cute
''' + _DENSE_BLOCK_COMMON + '''


@cute.kernel
def accumulate_row_sum(
    x: cute.Tensor,
    scratch_stats: cute.Tensor,
    total: cutlass.Int32,
    dim: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < total:
        row = index // dim
        cute.arch.atomic_add(scratch_stats.iterator + 2 * row, cutlass.Float32(x[index]))


@cute.kernel
def accumulate_row_variance(
    x: cute.Tensor,
    scratch_stats: cute.Tensor,
    total: cutlass.Int32,
    dim: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < total:
        row = index // dim
        centered = cutlass.Float32(x[index]) - scratch_stats[2 * row] / dim
        cute.arch.atomic_add(scratch_stats.iterator + 2 * row + 1, centered * centered)


@cute.kernel
def normalize_and_activate(
    x: cute.Tensor,
    scratch_stats: cute.Tensor,
    scratch_normalized: cute.Tensor,
    scratch_mixed: cute.Tensor,
    scratch_activated: cute.Tensor,
    total: cutlass.Int32,
    dim: cutlass.Int32,
    eps: cutlass.Float32,
    stage: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < total:
        row = index // dim
        if stage == 0:
            mean = scratch_stats[2 * row] / dim
            scale = cute.sqrt(scratch_stats[2 * row + 1] / dim + eps)
            scratch_normalized[index] = (x[index] - mean) / scale
        else:
            value = scratch_mixed[index]
            cubic = value * value * value
            scratch_activated[index] = 0.5 * value * (
                1.0 + cute.tanh(0.7978845608028654 * (value + 0.044715 * cubic))
            )


@cute.jit
def solve(
    x: cute.Tensor,
    mix: cute.Tensor,
    ff: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    dim: cutlass.Int32,
    eps: cutlass.Float32,
    scratch_stats: cute.Tensor,
    scratch_normalized: cute.Tensor,
    scratch_mixed: cute.Tensor,
    scratch_activated: cute.Tensor,
):
    total = rows * dim
    linear_grid = ((total + 127) // 128, 1, 1)
    matrix_grid = ((dim + 15) // 16, (rows + 15) // 16, 1)
    # The two reductions cooperate over row elements; each dense projection is
    # then evaluated once instead of nesting a second projection inside it.
    clear_stats(scratch_stats, 2 * rows).launch(
        grid=((2 * rows + 127) // 128, 1, 1), block=(128, 1, 1)
    )
    accumulate_row_sum(x, scratch_stats, total, dim).launch(
        grid=linear_grid, block=(128, 1, 1)
    )
    accumulate_row_variance(x, scratch_stats, total, dim).launch(
        grid=linear_grid, block=(128, 1, 1)
    )
    normalize_and_activate(
        x, scratch_stats, scratch_normalized, scratch_mixed,
        scratch_activated, total, dim, eps, 0,
    ).launch(grid=linear_grid, block=(128, 1, 1))
    mix_projection(
        x, mix, scratch_normalized, scratch_mixed, rows, dim,
    ).launch(grid=matrix_grid, block=(16, 16, 1))
    normalize_and_activate(
        x, scratch_stats, scratch_normalized, scratch_mixed,
        scratch_activated, total, dim, eps, 1,
    ).launch(grid=linear_grid, block=(128, 1, 1))
    feed_forward(
        ff, scratch_mixed, scratch_activated, out, rows, dim,
    ).launch(grid=matrix_grid, block=(16, 16, 1))
'''


_LLAMA = '''import cutlass
import cutlass.cute as cute
''' + _DENSE_BLOCK_COMMON + '''


@cute.kernel
def accumulate_row_squares(
    x: cute.Tensor,
    scratch_stats: cute.Tensor,
    total: cutlass.Int32,
    dim: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < total:
        row = index // dim
        value = cutlass.Float32(x[index])
        cute.arch.atomic_add(scratch_stats.iterator + row, value * value)


@cute.kernel
def normalize_or_activate(
    x: cute.Tensor,
    scratch_stats: cute.Tensor,
    scratch_normalized: cute.Tensor,
    scratch_mixed: cute.Tensor,
    scratch_activated: cute.Tensor,
    total: cutlass.Int32,
    dim: cutlass.Int32,
    eps: cutlass.Float32,
    stage: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < total:
        row = index // dim
        if stage == 0:
            scale = cute.sqrt(scratch_stats[row] / dim + eps)
            scratch_normalized[index] = x[index] / scale
        else:
            value = scratch_mixed[index]
            sigmoid = cutlass.Float32(0.0)
            if value >= 0.0:
                sigmoid = 1.0 / (1.0 + cute.exp(-value))
            else:
                positive_exp = cute.exp(value)
                sigmoid = positive_exp / (1.0 + positive_exp)
            scratch_activated[index] = value * sigmoid * value


@cute.jit
def solve(
    x: cute.Tensor,
    mix: cute.Tensor,
    ff: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    dim: cutlass.Int32,
    eps: cutlass.Float32,
    scratch_stats: cute.Tensor,
    scratch_normalized: cute.Tensor,
    scratch_mixed: cute.Tensor,
    scratch_activated: cute.Tensor,
):
    total = rows * dim
    linear_grid = ((total + 127) // 128, 1, 1)
    matrix_grid = ((dim + 15) // 16, (rows + 15) // 16, 1)
    clear_stats(scratch_stats, rows).launch(
        grid=((rows + 127) // 128, 1, 1), block=(128, 1, 1)
    )
    accumulate_row_squares(x, scratch_stats, total, dim).launch(
        grid=linear_grid, block=(128, 1, 1)
    )
    normalize_or_activate(
        x, scratch_stats, scratch_normalized, scratch_mixed,
        scratch_activated, total, dim, eps, 0,
    ).launch(grid=linear_grid, block=(128, 1, 1))
    mix_projection(
        x, mix, scratch_normalized, scratch_mixed, rows, dim,
    ).launch(grid=matrix_grid, block=(16, 16, 1))
    normalize_or_activate(
        x, scratch_stats, scratch_normalized, scratch_mixed,
        scratch_activated, total, dim, eps, 1,
    ).launch(grid=linear_grid, block=(128, 1, 1))
    feed_forward(
        ff, scratch_mixed, scratch_activated, out, rows, dim,
    ).launch(grid=matrix_grid, block=(16, 16, 1))
'''


_PROGRAMS = {
    "bfs": _BFS,
    "ols": _OLS,
    "swiglu_mlp": _SWIGLU,
    "lora": _LORA,
    "gpt2_block": _GPT2,
    "llama_block": _LLAMA,
}


def authored_program(operation: str) -> str | None:
    """Return a complete CuTe program for one critical operation."""

    return _PROGRAMS.get(operation)


__all__ = [
    "PROGRAM_REQUIREMENTS",
    "ProgramRequirements",
    "ScratchBuffer",
    "authored_program",
    "requirements",
    "scratch_sizes",
]
