"""Authored CuTe programs for scalable scalar reductions and histograms."""

from __future__ import annotations


def _reduction_program(
    *,
    kernel_parameters: str,
    solve_parameters: str,
    kernel_arguments: str,
    count: str,
    initial: str,
    contribution: str,
    combine: str,
    atomic: str,
) -> str:
    """Build a three-stage reduction with one device partial per CTA."""

    return f'''import cutlass
import cutlass.cute as cute


@cute.kernel
def clear_reduction(
    scratch_partials: cute.Tensor,
    out: cute.Tensor,
    partials: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < partials:
        scratch_partials[index] = {initial}
    if index == 0:
        out[0] = {initial}


@cute.kernel
def partial_reduce(
    {kernel_parameters},
    scratch_partials: cute.Tensor,
    count: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    partial = {initial}
    base = block_x * block_dim_x * 4 + thread_x
    # Each lane combines four coalesced items before the CTA-private atomic.
    for item in cutlass.range_constexpr(4):
        index = base + item * block_dim_x
        if index < count:
            {contribution}
    cute.arch.{atomic}(scratch_partials.iterator + block_x, partial)


@cute.kernel
def finish_reduction(
    scratch_partials: cute.Tensor,
    out: cute.Tensor,
    partials: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    partial = {initial}
    index = thread_x
    while index < partials:
        {combine}
        index += block_dim_x
    cute.arch.{atomic}(out.iterator, partial)


@cute.jit
def solve(
    {solve_parameters},
    scratch_partials: cute.Tensor,
):
    # Four items per lane keeps the first stage broad while reducing atomics.
    partials = ({count} + 511) // 512
    clear_reduction(scratch_partials, out, partials).launch(
        grid=((partials + 127) // 128, 1, 1), block=(128, 1, 1)
    )
    partial_reduce(
        {kernel_arguments}, scratch_partials, {count},
    ).launch(grid=(partials, 1, 1), block=(128, 1, 1))
    finish_reduction(scratch_partials, out, partials).launch(
        grid=(1, 1, 1), block=(128, 1, 1)
    )
'''


def _sum_program(
    *,
    kernel_parameters: str,
    solve_parameters: str,
    kernel_arguments: str,
    count: str,
    contribution: str,
    integer: bool = False,
) -> str:
    initial = "cutlass.Int64(0)" if integer else "cutlass.Float32(0.0)"
    return _reduction_program(
        kernel_parameters=kernel_parameters,
        solve_parameters=solve_parameters,
        kernel_arguments=kernel_arguments,
        count=count,
        initial=initial,
        contribution=contribution,
        combine="partial += scratch_partials[index]",
        atomic="atomic_add",
    )


_REDUCE_SUM = _sum_program(
    kernel_parameters="x: cute.Tensor",
    solve_parameters=(
        "x: cute.Tensor, out: cute.Tensor, n: cutlass.Int32"
    ),
    kernel_arguments="x",
    count="n",
    contribution="partial += cutlass.Float32(x[index])",
)

_REDUCE_MAX = _reduction_program(
    kernel_parameters="x: cute.Tensor",
    solve_parameters=(
        "x: cute.Tensor, out: cute.Tensor, n: cutlass.Int32"
    ),
    kernel_arguments="x",
    count="n",
    initial="cutlass.Float32(-3.4028235e38)",
    contribution="partial = max(partial, cutlass.Float32(x[index]))",
    combine="partial = max(partial, scratch_partials[index])",
    atomic="atomic_fmax",
)

_DOT = _sum_program(
    kernel_parameters="a: cute.Tensor, b: cute.Tensor",
    solve_parameters=(
        "a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, n: cutlass.Int32"
    ),
    kernel_arguments="a, b",
    count="n",
    contribution=(
        "partial += cutlass.Float32(a[index]) * cutlass.Float32(b[index])"
    ),
)

_COUNT = _sum_program(
    kernel_parameters="x: cute.Tensor, target: cutlass.Int32",
    solve_parameters=(
        "x: cute.Tensor, out: cute.Tensor, n: cutlass.Int32, "
        "target: cutlass.Int32"
    ),
    kernel_arguments="x, target",
    count="n",
    contribution=(
        "if x[index] == target:\n"
        "                partial += cutlass.Int64(1)"
    ),
    integer=True,
)

_MONTE_CARLO = _sum_program(
    kernel_parameters="points: cute.Tensor",
    solve_parameters=(
        "points: cute.Tensor, out: cute.Tensor, n: cutlass.Int32"
    ),
    kernel_arguments="points",
    count="n",
    contribution=(
        "point_x = cutlass.Float32(points[2 * index])\n"
        "            point_y = cutlass.Float32(points[2 * index + 1])\n"
        "            if point_x * point_x + point_y * point_y <= 1.0:\n"
        "                partial += cutlass.Int64(1)"
    ),
    integer=True,
)

_MSE = _sum_program(
    kernel_parameters="prediction: cute.Tensor, target: cute.Tensor, n: cutlass.Int32",
    solve_parameters=(
        "prediction: cute.Tensor, target: cute.Tensor, out: cute.Tensor, "
        "n: cutlass.Int32"
    ),
    kernel_arguments="prediction, target, n",
    count="n",
    contribution=(
        "delta = cutlass.Float32(prediction[index]) - "
        "cutlass.Float32(target[index])\n"
        "            partial += delta * delta / n"
    ),
)

_SAMPLED_INTEGRAL = _sum_program(
    kernel_parameters=(
        "values: cute.Tensor, n: cutlass.Int32, low: cutlass.Float32, "
        "high: cutlass.Float32"
    ),
    solve_parameters=(
        "values: cute.Tensor, out: cute.Tensor, n: cutlass.Int32, "
        "low: cutlass.Float32, high: cutlass.Float32"
    ),
    kernel_arguments="values, n, low, high",
    count="n",
    contribution=(
        "partial += cutlass.Float32(values[index]) * (high - low) / n"
    ),
)

_COUNT_2D = _sum_program(
    kernel_parameters="x: cute.Tensor, target: cutlass.Int32",
    solve_parameters=(
        "x: cute.Tensor, out: cute.Tensor, rows: cutlass.Int32, "
        "cols: cutlass.Int32, target: cutlass.Int32"
    ),
    kernel_arguments="x, target",
    count="rows * cols",
    contribution=(
        "if x[index] == target:\n"
        "                partial += cutlass.Int64(1)"
    ),
    integer=True,
)

_COUNT_3D = _sum_program(
    kernel_parameters="x: cute.Tensor, target: cutlass.Int32",
    solve_parameters=(
        "x: cute.Tensor, out: cute.Tensor, depth: cutlass.Int32, "
        "rows: cutlass.Int32, cols: cutlass.Int32, target: cutlass.Int32"
    ),
    kernel_arguments="x, target",
    count="depth * rows * cols",
    contribution=(
        "if x[index] == target:\n"
        "                partial += cutlass.Int64(1)"
    ),
    integer=True,
)

_FP16_DOT = _DOT

_PPO = _sum_program(
    kernel_parameters=(
        "new_logp: cute.Tensor, old_logp: cute.Tensor, "
        "advantages: cute.Tensor, n: cutlass.Int32, clip: cutlass.Float32"
    ),
    solve_parameters=(
        "new_logp: cute.Tensor, old_logp: cute.Tensor, "
        "advantages: cute.Tensor, out: cute.Tensor, n: cutlass.Int32, "
        "clip: cutlass.Float32"
    ),
    kernel_arguments="new_logp, old_logp, advantages, n, clip",
    count="n",
    contribution=(
        "ratio = cute.exp(cutlass.Float32(new_logp[index]) - "
        "cutlass.Float32(old_logp[index]))\n"
        "            clipped = min(1.0 + clip, max(1.0 - clip, ratio))\n"
        "            advantage = cutlass.Float32(advantages[index])\n"
        "            partial -= min(ratio * advantage, clipped * advantage) / n"
    ),
)


_HISTOGRAM = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def clear_histogram(out: cute.Tensor, bins: cutlass.Int32):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < bins:
        out[index] = cutlass.Int64(0)


@cute.kernel
def accumulate_histogram(
    x: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    base = block_x * block_dim_x * 4 + thread_x
    for item in cutlass.range_constexpr(4):
        index = base + item * block_dim_x
        if index < n:
            cute.arch.atomic_add(out.iterator + x[index], cutlass.Int64(1))


@cute.jit
def solve(
    x: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
    bins: cutlass.Int32,
):
    clear_histogram(out, bins).launch(
        grid=((bins + 127) // 128, 1, 1), block=(128, 1, 1)
    )
    accumulate_histogram(x, out, n).launch(
        grid=((n + 511) // 512, 1, 1), block=(128, 1, 1)
    )
'''


_PROGRAMS = {
    "reduce_sum": _REDUCE_SUM,
    "reduce_max": _REDUCE_MAX,
    "dot": _DOT,
    "histogram": _HISTOGRAM,
    "count": _COUNT,
    "monte_carlo": _MONTE_CARLO,
    "mse": _MSE,
    "monte_carlo_integral": _SAMPLED_INTEGRAL,
    "count2d": _COUNT_2D,
    "count3d": _COUNT_3D,
    "fp16_dot": _FP16_DOT,
    "ppo": _PPO,
}


def authored_program(operation: str) -> str | None:
    """Return the complete CuTe program for an owned reduction operation."""

    return _PROGRAMS.get(operation)


__all__ = ["authored_program"]
