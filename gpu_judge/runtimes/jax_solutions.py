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
    "moe_topk": """matrix = scores.reshape(tokens, experts)
selected, indices_matrix = jax.lax.top_k(matrix, topk)
shifted = selected - selected.max(axis=1, keepdims=True)
indices = indices_matrix.reshape(-1)
weights = jax.nn.softmax(shifted, axis=1).reshape(-1)""",
    "radix_sort": """# Keep the full unsigned domain, including values above INT32_MAX.
out = xp.sort(x.astype(xp.uint32))""",
    "bfs_grid": """indices = xp.arange(rows * cols)
open_cells = grid.reshape(rows, cols) == 0
frontier = ((indices == source).reshape(rows, cols)) & open_cells
distance = xp.where(frontier, 0, infinity)

def has_frontier(state):
    _, active, _ = state
    return xp.any(active)

def expand_frontier(state):
    current, active, level = state
    padded = xp.pad(active, ((1, 1), (1, 1)), constant_values=False)
    adjacent = (
        padded[:-2, 1:-1] | padded[2:, 1:-1]
        | padded[1:-1, :-2] | padded[1:-1, 2:]
    )
    discovered = adjacent & open_cells & (current == infinity)
    return xp.where(discovered, level + 1, current), discovered, level + 1

distances, _, _ = jax.lax.while_loop(
    has_frontier, expand_frontier,
    (distance, frontier, xp.asarray(0, dtype=distance.dtype)),
)
distances = distances.reshape(-1)""",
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
