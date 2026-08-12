"""Scalable authored Triton solutions for global-reduction exercises.

Each scalar reduction uses fixed-size CTA tiles followed by a logarithmic
number of runner-orchestrated reduction launches.  The two temporary arrays
are sized to the first-stage partial count and inherit the output dtype.
Histogram is the exception: independent
input tiles update bins directly with native atomics.
"""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

# KF_REDUCTION_BLOCK: fixed-size CTA tiles with hierarchical orchestration.

"""


def _hierarchical_sum(
    *,
    signature: str,
    contribution: str,
    launch_arguments: str,
    count: str,
    scratch: str,
) -> str:
    """Build a fixed-tile, multi-CTA sum reduction with two scratch arrays."""
    return _IMPORTS + f"""@triton.jit
def partial_kernel({signature}, partial, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
{contribution}
    tl.store(partial + tl.program_id(0), tl.sum(values, axis=0))

@triton.jit
def reduce_kernel(source, destination, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    values = tl.load(source + offsets, mask=mask, other=0)
    tl.store(destination + tl.program_id(0), tl.sum(values, axis=0))

@triton.jit
def copy_result_kernel(source, out):
    tl.store(out, tl.load(source))

@triton.jit
def zero_result_kernel(out):
    tl.store(out, 0)

def solve(buffers, params):
    block = 256
    count = {count}
    if count == 0:
        zero_result_kernel[(1,)](buffers["out"])
        return
    partials = triton.cdiv(count, block)
    first = buffers.scratch(partials, "{scratch}")
    second = buffers.scratch(partials, "{scratch}")
    partial_kernel[(partials,)]({launch_arguments}, first, count, BLOCK=block)
    source = first
    destination = second
    count = partials
    while count > 1:
        partials = triton.cdiv(count, block)
        reduce_kernel[(partials,)](source, destination, count, BLOCK=block)
        source, destination = destination, source
        count = partials
    copy_result_kernel[(1,)](source, buffers["out"])
"""


def _hierarchical_max() -> str:
    return _IMPORTS + """@triton.jit
def partial_kernel(x, partial, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    values = tl.load(x + offsets, mask=mask, other=-float("inf"))
    tl.store(partial + tl.program_id(0), tl.max(values, axis=0))

@triton.jit
def reduce_kernel(source, destination, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    values = tl.load(source + offsets, mask=mask, other=-float("inf"))
    tl.store(destination + tl.program_id(0), tl.max(values, axis=0))

@triton.jit
def copy_result_kernel(source, out):
    tl.store(out, tl.load(source))

def solve(buffers, params):
    block = 256
    count = params["n"]
    partials = triton.cdiv(count, block)
    first = buffers.scratch(partials, "out")
    second = buffers.scratch(partials, "out")
    partial_kernel[(partials,)](buffers["x"], first, count, BLOCK=block)
    source = first
    destination = second
    count = partials
    while count > 1:
        partials = triton.cdiv(count, block)
        reduce_kernel[(partials,)](source, destination, count, BLOCK=block)
        source, destination = destination, source
        count = partials
    copy_result_kernel[(1,)](source, buffers["out"])
"""


_SOLUTIONS: dict[str, str] = {
    "reduce_sum": _hierarchical_sum(
        signature="x",
        contribution="    values = tl.load(x + offsets, mask=mask, other=0.0)",
        launch_arguments='buffers["x"]', count='params["n"]', scratch="out",
    ),
    "reduce_max": _hierarchical_max(),
    "dot_product": _hierarchical_sum(
        signature="a, b",
        contribution="""    left = tl.load(a + offsets, mask=mask, other=0.0)
    right = tl.load(b + offsets, mask=mask, other=0.0)
    values = left * right""",
        launch_arguments='buffers["a"], buffers["b"]', count='params["n"]', scratch="out",
    ),
    "count_matches": _hierarchical_sum(
        signature="x, target",
        contribution="""    items = tl.load(x + offsets, mask=mask, other=0)
    values = (mask & (items == target)).to(tl.int32)""",
        launch_arguments='buffers["x"], params["target"]', count='params["n"]', scratch="out",
    ),
    "monte_carlo_circle": _hierarchical_sum(
        signature="points",
        contribution="""    point_x = tl.load(points + 2 * offsets, mask=mask, other=0.0)
    point_y = tl.load(points + 2 * offsets + 1, mask=mask, other=0.0)
    values = (mask & (point_x * point_x + point_y * point_y <= 1.0)).to(tl.int32)""",
        launch_arguments='buffers["points"]', count='params["n"]', scratch="out",
    ),
    "mean_squared_error": _hierarchical_sum(
        signature="prediction, target, n",
        contribution="""    predicted = tl.load(prediction + offsets, mask=mask, other=0.0)
    expected = tl.load(target + offsets, mask=mask, other=0.0)
    error = predicted - expected
    values = error * error / n""",
        launch_arguments='buffers["prediction"], buffers["target"], params["n"]',
        count='params["n"]', scratch="out",
    ),
    "sampled_integral": _hierarchical_sum(
        signature="samples, n, low, high",
        contribution="    values = tl.load(samples + offsets, mask=mask, other=0.0) * (high - low) / n",
        launch_arguments='buffers["values"], params["n"], params["low"], params["high"]',
        count='params["n"]', scratch="out",
    ),
    "count_grid_value": _hierarchical_sum(
        signature="x, target",
        contribution="""    items = tl.load(x + offsets, mask=mask, other=0)
    values = (mask & (items == target)).to(tl.int32)""",
        launch_arguments='buffers["x"], params["target"]',
        count='params["rows"] * params["cols"]', scratch="out",
    ),
    "count_volume_value": _hierarchical_sum(
        signature="x, target",
        contribution="""    items = tl.load(x + offsets, mask=mask, other=0)
    values = (mask & (items == target)).to(tl.int32)""",
        launch_arguments='buffers["x"], params["target"]',
        count='params["depth"] * params["rows"] * params["cols"]', scratch="out",
    ),
    "range_sum_1d": _hierarchical_sum(
        signature="x, start",
        contribution="    values = tl.load(x + start + offsets, mask=mask, other=0)",
        launch_arguments='buffers["x"], params["start"]',
        count='params["end"] - params["start"]', scratch="out",
    ),
    "range_sum_2d": _hierarchical_sum(
        signature="x, cols, row0, col0, width",
        contribution="""    local_row = offsets // width
    local_col = offsets - local_row * width
    indices = (row0 + local_row) * cols + col0 + local_col
    values = tl.load(x + indices, mask=mask, other=0)""",
        launch_arguments='buffers["x"], params["cols"], params["row0"], params["col0"], params["col1"] - params["col0"]',
        count='(params["row1"] - params["row0"]) * (params["col1"] - params["col0"])', scratch="out",
    ),
    "range_sum_3d": _hierarchical_sum(
        signature="x, rows, cols, z0, row0, col0, height, width",
        contribution="""    plane_size = height * width
    local_z = offsets // plane_size
    within_plane = offsets - local_z * plane_size
    local_row = within_plane // width
    local_col = within_plane - local_row * width
    indices = ((z0 + local_z) * rows + row0 + local_row) * cols + col0 + local_col
    values = tl.load(x + indices, mask=mask, other=0)""",
        launch_arguments='buffers["x"], params["rows"], params["cols"], params["z0"], params["row0"], params["col0"], params["row1"] - params["row0"], params["col1"] - params["col0"]',
        count='(params["z1"] - params["z0"]) * (params["row1"] - params["row0"]) * (params["col1"] - params["col0"])', scratch="out",
    ),
    "fp16_dot": _hierarchical_sum(
        signature="a, b",
        contribution="""    left = tl.load(a + offsets, mask=mask, other=0.0)
    right = tl.load(b + offsets, mask=mask, other=0.0)
    values = left * right""",
        launch_arguments='buffers["a"], buffers["b"]', count='params["n"]', scratch="out",
    ),
    "ppo_clipped_objective": _hierarchical_sum(
        signature="new_logp, old_logp, advantages, n, clip",
        contribution="""    new_value = tl.load(new_logp + offsets, mask=mask, other=0.0)
    old_value = tl.load(old_logp + offsets, mask=mask, other=0.0)
    advantage = tl.load(advantages + offsets, mask=mask, other=0.0)
    ratio = tl.exp(new_value - old_value)
    clipped = tl.maximum(1.0 - clip, tl.minimum(1.0 + clip, ratio))
    objective = tl.minimum(ratio * advantage, clipped * advantage)
    values = -objective / n""",
        launch_arguments='buffers["new_logp"], buffers["old_logp"], buffers["advantages"], params["n"], params["clip"]',
        count='params["n"]', scratch="out",
    ),
    "histogram": _IMPORTS + """@triton.jit
def histogram_kernel(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    bins = tl.load(x + offsets, mask=mask, other=0)
    tl.atomic_add(out + bins, 1, mask=mask)

def solve(buffers, params):
    block = 256
    histogram_kernel[(triton.cdiv(params["n"], block),)](buffers["x"], buffers["out"], params["n"], BLOCK=block)
""",
}


def triton_must_reduction_solution(task_id: str) -> str | None:
    """Return the authored scalable Triton source for ``task_id`` if covered."""
    return _SOLUTIONS.get(task_id)
