"""High-impact JAX/XLA model-solution overrides.

The shared tensor generator is intentionally conservative.  Operations in
this module benefit materially from a JAX primitive that avoids Python loop
unrolling, dense sparse intermediates, or accidental dtype promotion.  The
native JAX runner closes over scalar task parameters before applying
``jax.jit``, so shapes and primitive configuration remain compile-time static.
"""

from __future__ import annotations

from textwrap import indent

from gpu_judge.engine import _SPECS_BY_ID, _base_cases


_JAX_BODIES: dict[str, str] = {
    "sort": """# Stable signed LSD radix sort. Flipping the sign bit maps signed INT32
# ordering onto unsigned ordering without changing the stored values.
def radix_pass(bit, values):
    keys = values.astype(xp.uint32) ^ xp.uint32(0x80000000)
    ones = ((keys >> bit) & xp.uint32(1)).astype(xp.int32)
    zeros = 1 - ones
    one_rank = xp.cumsum(ones, axis=0) - ones
    zero_rank = xp.cumsum(zeros, axis=0) - zeros
    destinations = xp.where(ones == 0, zero_rank, zeros.sum() + one_rank)
    # Destinations are a permutation, so the segment reduction is an exact
    # compatibility-friendly scatter with one value per output slot.
    return jax.ops.segment_sum(values, destinations, num_segments=n)

out = jax.lax.fori_loop(0, 32, radix_pass, x)""",
    "histogram": """indices = x.astype(xp.int32)
# A static segment count gives XLA the output shape while preserving integer
# counts. jnp.bincount(minlength=...) still depends on traced input values.
out = jax.ops.segment_sum(
    xp.ones_like(indices, dtype=xp.int32),
    indices,
    num_segments=bins,
)""",
    "layernorm": """matrix = x.reshape(rows, cols)
# Shift before reducing so a constant FP32 row has an exactly zero residual.
anchor = matrix[:, :1]
offset = matrix - anchor
centered = offset - offset.mean(axis=1, keepdims=True)
constant_row = xp.all(offset == 0, axis=1, keepdims=True)
centered = xp.where(constant_row, xp.zeros_like(centered), centered)
variance = (centered * centered).mean(axis=1, keepdims=True)
out = (centered / xp.sqrt(variance + eps)).reshape(-1)""",
    "conv1d": """signal = x.reshape(1, n, 1)
weights = filter.reshape(3, 1, 1)
# XLA lowers the complete stencil to one convolution.
out = jax.lax.conv_general_dilated(
    signal, weights, (1,), ((1, 1),),
    dimension_numbers=('NWC', 'WIO', 'NWC'),
).reshape(-1)""",
    "blur1d": """signal = x.reshape(1, n, 1)
weights = filter.reshape(3, 1, 1)
out = jax.lax.conv_general_dilated(
    signal, weights, (1,), ((1, 1),),
    dimension_numbers=('NWC', 'WIO', 'NWC'),
).reshape(-1)""",
    "sliding_attention": """query = q.reshape(seq, dim)
key = k.reshape(seq, dim)
value = v.reshape(seq, value_dim)

# Materialize only the static local window, not a dense seq-by-seq score map.
position = xp.arange(seq)
neighbor = position[:, None] + xp.arange(-window, window + 1)[None, :]
valid = (neighbor >= 0) & (neighbor < seq)
neighbor = xp.clip(neighbor, 0, seq - 1)
local_key = key[neighbor]
local_value = value[neighbor]
scores = xp.einsum('sd,swd->sw', query, local_key) / xp.sqrt(dim)
scores = xp.where(valid, scores, -xp.inf)
weights = xp.exp(scores - scores.max(axis=1, keepdims=True))
weights = weights / weights.sum(axis=1, keepdims=True)
out = xp.einsum('sw,swv->sv', weights, local_value).reshape(-1)""",
    "spmv": """# Boundary multiplicities turn canonical CSR row pointers into row IDs in
# linear work, including leading, interior, and trailing empty rows.
nnz = values.shape[0]
boundary_count = jax.ops.segment_sum(
    xp.ones_like(row_ptr, dtype=xp.int32),
    row_ptr.astype(xp.int32),
    num_segments=nnz + 1,
)
row_ids = xp.cumsum(boundary_count[:-1], axis=0) - 1
contributions = values * vector[col_idx]
out = jax.ops.segment_sum(contributions, row_ids, num_segments=rows)""",
    "conv2d": """image = x.reshape(1, rows, cols, 1)
weights = filter.reshape(3, 3, 1, 1)
out = jax.lax.conv_general_dilated(
    image, weights, (1, 1), ((1, 1), (1, 1)),
    dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
).reshape(-1)""",
    "conv3d": """volume = x.reshape(1, depth, rows, cols, 1)
weights = filter.reshape(3, 3, 3, 1, 1)
out = jax.lax.conv_general_dilated(
    volume, weights, (1, 1, 1), ((1, 1), (1, 1), (1, 1)),
    dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
).reshape(-1)""",
    "gaussian_blur2d": """source = image.reshape(1, rows, cols, 1)
weights = xp.asarray(
    [[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=image.dtype,
).reshape(3, 3, 1, 1)
configuration = dict(
    window_strides=(1, 1),
    padding=((1, 1), (1, 1)),
    dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
)
weighted = jax.lax.conv_general_dilated(source, weights, **configuration)
normalizer = jax.lax.conv_general_dilated(
    xp.ones_like(source), weights, **configuration,
)
out = (weighted / normalizer).reshape(-1)""",
    "int8_matmul": """# Preserve signed INT8 operands and widen before accumulation.
left = a.reshape(m, k).astype(xp.int8).astype(xp.int32)
right = b.reshape(k, n).astype(xp.int8).astype(xp.int32)
out = ((left @ right) * scale_a * scale_b).reshape(-1)""",
    "topk": """# top_k avoids sorting values that cannot enter the result.
out, _ = jax.lax.top_k(x, k)""",
    "top_p": """order = xp.argsort(-probabilities, stable=True)
sorted_values = probabilities[order]
prefix_before = xp.cumsum(sorted_values, axis=0) - sorted_values
selected = xp.where(prefix_before < threshold, sorted_values, 0)
# order is a permutation, so each output segment receives exactly one value.
out = jax.ops.segment_sum(selected, order, num_segments=n)""",
    "moe_topk": """matrix = scores.reshape(tokens, experts)
selected, indices_matrix = jax.lax.top_k(matrix, topk)
shifted = selected - selected.max(axis=1, keepdims=True)
indices = indices_matrix.reshape(-1)
weights = jax.nn.softmax(shifted, axis=1).reshape(-1)""",
    "parallel_merge": """# Binary-search each value's rank in the other sorted input. Opposite side
# choices make the ranks disjoint even when duplicate values span both inputs.
left_rank = xp.arange(m, dtype=xp.int32) + xp.searchsorted(b, a, side='left')
right_rank = xp.arange(n, dtype=xp.int32) + xp.searchsorted(a, b, side='right')
positions = xp.concatenate((left_rank, right_rank))
values = xp.concatenate((a, b))
out = jax.ops.segment_sum(values, positions, num_segments=m + n)""",
    "spmm": """nnz = values.shape[0]
boundary_count = jax.ops.segment_sum(
    xp.ones_like(row_ptr, dtype=xp.int32),
    row_ptr.astype(xp.int32),
    num_segments=nnz + 1,
)
row_ids = xp.cumsum(boundary_count[:-1], axis=0) - 1
contributions = values[:, None] * dense.reshape(-1, cols)[col_idx]
out = jax.ops.segment_sum(
    contributions, row_ids, num_segments=rows,
).reshape(-1)""",
    "attention_sinks": """query = q.reshape(seq, dim)
key = k.reshape(seq, dim)
value = v.reshape(seq, dim)
position = xp.arange(seq)

# Candidate order is global key order: sinks first, then the causal window
# after the sink prefix. This implements the set union without duplicates.
sink_index = xp.broadcast_to(xp.arange(sink_count)[None, :], (seq, sink_count))
recent_index = position[:, None] - xp.arange(window - 1, -1, -1)[None, :]
recent_valid = (recent_index >= sink_count) & (recent_index >= 0)
recent_index = xp.clip(recent_index, 0, seq - 1)
candidate = xp.concatenate((sink_index, recent_index), axis=1)
valid = xp.concatenate((
    xp.ones_like(sink_index, dtype=bool), recent_valid,
), axis=1)

selected_key = key[candidate]
selected_value = value[candidate]
scores = xp.einsum('sd,swd->sw', query, selected_key) / xp.sqrt(dim)
scores = xp.where(valid, scores, -xp.inf)
weights = xp.exp(scores - scores.max(axis=1, keepdims=True))
weights = weights / weights.sum(axis=1, keepdims=True)
out = xp.einsum('sw,swd->sd', weights, selected_value).reshape(-1)""",
    "radix_sort": """# Unsigned 32-bit LSD radix sort; each pass is a stable partition.
def radix_pass(bit, values):
    keys = values.astype(xp.uint32)
    ones = ((keys >> bit) & xp.uint32(1)).astype(xp.int32)
    zeros = 1 - ones
    one_rank = xp.cumsum(ones, axis=0) - ones
    zero_rank = xp.cumsum(zeros, axis=0) - zeros
    destinations = xp.where(ones == 0, zero_rank, zeros.sum() + one_rank)
    return jax.ops.segment_sum(values, destinations, num_segments=n)

out = jax.lax.fori_loop(0, 32, radix_pass, x.astype(xp.uint32))""",
    "bfs_grid": """indices = xp.arange(rows * cols)
open_cells = grid.reshape(rows, cols) == 0
open_cells = open_cells.reshape(-1)
source_open = open_cells[source]
distance = xp.where((indices == source) & source_open, 0, infinity)
queue = xp.zeros(rows * cols, dtype=xp.int32)
queue = jax.lax.dynamic_update_index_in_dim(
    queue, xp.asarray(source, dtype=xp.int32), 0, axis=0,
)

def has_queued(state):
    _, _, head, tail = state
    return head < tail

def visit_neighbors(state):
    current, pending, head, tail = state
    node = jax.lax.dynamic_index_in_dim(pending, head, axis=0, keepdims=False)
    row = node // cols
    col = node - row * cols
    candidates = xp.stack((node - cols, node + cols, node - 1, node + 1))
    valid = xp.stack((row > 0, row + 1 < rows, col > 0, col + 1 < cols))
    next_distance = current[node] + 1

    def visit(direction, inner):
        known, work, end = inner
        candidate = candidates[direction]
        is_valid = valid[direction]
        safe = xp.clip(candidate, 0, rows * cols - 1)
        discovered = is_valid & open_cells[safe] & (known[safe] == infinity)
        known = jax.lax.dynamic_update_index_in_dim(
            known, xp.where(discovered, next_distance, known[safe]), safe, axis=0,
        )
        slot = xp.minimum(end, rows * cols - 1)
        work = jax.lax.dynamic_update_index_in_dim(
            work, xp.where(discovered, safe, work[slot]), slot, axis=0,
        )
        return known, work, end + discovered.astype(xp.int32)

    current, pending, tail = jax.lax.fori_loop(
        0, 4, visit, (current, pending, tail),
    )
    return current, pending, head + 1, tail

distances, _, _, _ = jax.lax.while_loop(
    has_queued,
    visit_neighbors,
    (
        distance,
        queue,
        xp.asarray(0, dtype=xp.int32),
        source_open.astype(xp.int32),
    ),
)""",
    "gpt2_block": """matrix = x.reshape(rows, dim)
# XLA may reduce three identical FP32 values through a rounded reciprocal,
# making matrix - mean spuriously nonzero. Shifted centering plus the explicit
# constant-row path preserves the mathematical LayerNorm result exactly.
anchor = matrix[:, :1]
offset = matrix - anchor
centered = offset - offset.mean(axis=1, keepdims=True)
constant_row = xp.all(offset == 0, axis=1, keepdims=True)
centered = xp.where(constant_row, xp.zeros_like(centered), centered)
variance = (centered * centered).mean(axis=1, keepdims=True)
normalized = centered / xp.sqrt(variance + eps)
mixed = matrix + normalized @ mix.reshape(dim, dim).T
coefficient = (2 / 3.141592653589793) ** 0.5
activated = 0.5 * mixed * (
    1 + xp.tanh(coefficient * (mixed + 0.044715 * mixed ** 3))
)
out = (mixed + activated @ ff.reshape(dim, dim).T).reshape(-1)""",
}


def jax_model_override(task_id: str) -> str | None:
    """Return a JAX-specific reference when the operation warrants one."""

    spec = _SPECS_BY_ID[task_id]
    body = _JAX_BODIES.get(spec.operation)
    if body is None:
        return None

    first = _base_cases(spec)[0]
    aliases = "\n".join(
        [f"    {name} = buffers[{name!r}]" for name in first["buffers"]]
        + [f"    {name} = params[{name!r}]" for name in first["params"]]
    )
    results = ", ".join(
        f"{name!r}: {name}.reshape(-1)" for name in first["expected"]
    )
    return f'''import jax
import jax.numpy as xp

def solve(buffers, params):
    # The native runner JIT-compiles this function with params closed over.
{aliases}
{indent(body, "    ")}
    return {{{results}}}
'''


__all__ = ["jax_model_override"]
