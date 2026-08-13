"""Authored Triton solutions for affine recurrences and dense APSP."""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

"""


_AFFINE_SCAN_KERNELS = r"""@triton.jit
def affine_compose(left_a, left_b, right_a, right_b):
    # Compose left, then right: right(left(state)).  This four-argument
    # signature is Triton's tuple associative-scan calling convention.
    return right_a * left_a, right_a * left_b + right_b

@triton.jit
def linear_recurrence_scan(a, x, out, length, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    mask = lanes < length
    offsets = batch * length + lanes

    # Padding is the identity affine map, so it cannot change valid prefixes.
    coefficients = tl.load(a + offsets, mask=mask, other=1.0)
    biases = tl.load(x + offsets, mask=mask, other=0.0)
    _, states = tl.associative_scan(
        (coefficients, biases), axis=0, combine_fn=affine_compose
    )
    tl.store(out + offsets, states, mask=mask)
"""


_LINEAR_RECURRENCE = _IMPORTS + _AFFINE_SCAN_KERNELS + r"""
def solve(buffers, params):
    # Stage 1: each batch row is an independent affine prefix scan.
    block = triton.next_power_of_2(params["length"])
    linear_recurrence_scan[(params["batch"],)](
        buffers["a"], buffers["x"], buffers["out"], params["length"],
        BLOCK=block,
    )
"""


_SELECTIVE_STATE_SCAN = _IMPORTS + r"""@triton.jit
def affine_compose(left_a, left_b, right_a, right_b):
    # Compose left, then right: right(left(state)).
    return right_a * left_a, right_a * left_b + right_b

@triton.jit
def selective_scan_kernel(x, delta, out, length, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    mask = lanes < length
    offsets = batch * length + lanes

    # Stage 1: turn every recurrent step into state -> A * state + B.
    values = tl.load(x + offsets, mask=mask, other=0.0)
    transition = tl.exp(-tl.load(delta + offsets, mask=mask, other=0.0))
    transition = tl.where(mask, transition, 1.0)
    injection = tl.where(mask, (1.0 - transition) * values, 0.0)

    # Stage 2: associative composition evaluates all prefixes in parallel.
    _, states = tl.associative_scan(
        (transition, injection), axis=0, combine_fn=affine_compose
    )
    tl.store(out + offsets, states, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["length"])
    selective_scan_kernel[(params["batch"],)](
        buffers["x"], buffers["delta"], buffers["out"], params["length"],
        BLOCK=block,
    )
"""


_GAE_REVERSE_SCAN = _IMPORTS + r"""@triton.jit
def affine_compose(left_a, left_b, right_a, right_b):
    # Compose left, then right: right(left(state)).
    return right_a * left_a, right_a * left_b + right_b

@triton.jit
def gae_reverse_scan_kernel(rewards, values, out, length, gamma, lam,
                            BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    mask = lanes < length
    step = length - 1 - lanes
    reward_offsets = batch * length + step
    value_offsets = batch * (length + 1) + step

    # Stage 1: reverse time and form the temporal-difference affine maps.
    reward = tl.load(rewards + reward_offsets, mask=mask, other=0.0)
    value = tl.load(values + value_offsets, mask=mask, other=0.0)
    next_value = tl.load(values + value_offsets + 1, mask=mask, other=0.0)
    delta = reward + gamma * next_value - value
    coefficient = tl.where(mask, gamma * lam, 1.0)
    bias = tl.where(mask, delta, 0.0)

    # Stage 2: prefix composition in reversed order is the backward recurrence.
    _, advantages = tl.associative_scan(
        (coefficient, bias), axis=0, combine_fn=affine_compose
    )
    tl.store(out + reward_offsets, advantages, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["length"])
    gae_reverse_scan_kernel[(params["batch"],)](
        buffers["rewards"], buffers["values"], buffers["out"],
        params["length"], params["gamma"], params["lam"], BLOCK=block,
    )
"""


_ALL_PAIRS_PATHS = _IMPORTS + r"""@triton.jit
def copy_distances_kernel(weights, out, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    tl.store(out + offsets, tl.load(weights + offsets, mask=mask), mask=mask)

@triton.jit
def floyd_pivot_step_kernel(distances, n, pivot, middle, TILE: tl.constexpr):
    # Phase 1 closes the diagonal tile.  It uses one launch per intermediate
    # vertex because those iterations have a true data dependency.
    lanes = tl.arange(0, TILE * TILE)
    local_row = lanes // TILE
    local_col = lanes % TILE
    row = pivot * TILE + local_row
    col = pivot * TILE + local_col
    valid = (row < n) & (col < n)
    current = tl.load(distances + row * n + col, mask=valid, other=float("inf"))
    through_left = tl.load(distances + row * n + middle, mask=valid, other=float("inf"))
    through_right = tl.load(distances + middle * n + col, mask=valid, other=float("inf"))
    tl.store(
        distances + row * n + col,
        tl.minimum(current, through_left + through_right),
        mask=valid,
    )

@triton.jit
def floyd_pivot_row_kernel(distances, n, pivot, TILE: tl.constexpr):
    # Phase 2a updates every tile in the pivot block-row from the now-closed
    # diagonal tile.  Each program owns one flattened TILE x TILE tile.
    target_block = tl.program_id(0)
    lanes = tl.arange(0, TILE * TILE)
    row = pivot * TILE + lanes // TILE
    col = target_block * TILE + lanes % TILE
    active = (target_block != pivot) & (row < n) & (col < n)
    result = tl.load(distances + row * n + col, mask=active, other=float("inf"))
    for local_middle in tl.static_range(0, TILE):
        middle = pivot * TILE + local_middle
        valid = active & (middle < n)
        left = tl.load(distances + row * n + middle, mask=valid, other=float("inf"))
        right = tl.load(distances + middle * n + col, mask=valid, other=float("inf"))
        result = tl.minimum(result, left + right)
    tl.store(distances + row * n + col, result, mask=active)

@triton.jit
def floyd_pivot_column_kernel(distances, n, pivot, TILE: tl.constexpr):
    # Phase 2b is the symmetric update for the pivot block-column.
    target_block = tl.program_id(0)
    lanes = tl.arange(0, TILE * TILE)
    row = target_block * TILE + lanes // TILE
    col = pivot * TILE + lanes % TILE
    active = (target_block != pivot) & (row < n) & (col < n)
    result = tl.load(distances + row * n + col, mask=active, other=float("inf"))
    for local_middle in tl.static_range(0, TILE):
        middle = pivot * TILE + local_middle
        valid = active & (middle < n)
        left = tl.load(distances + row * n + middle, mask=valid, other=float("inf"))
        right = tl.load(distances + middle * n + col, mask=valid, other=float("inf"))
        result = tl.minimum(result, left + right)
    tl.store(distances + row * n + col, result, mask=active)

@triton.jit
def floyd_remaining_tiles_kernel(distances, n, pivot, TILE: tl.constexpr):
    # Phase 3 updates all tiles outside the pivot row and column using their
    # completed phase-2 panels.
    block_row = tl.program_id(0)
    block_col = tl.program_id(1)
    lanes = tl.arange(0, TILE * TILE)
    row = block_row * TILE + lanes // TILE
    col = block_col * TILE + lanes % TILE
    active = (block_row != pivot) & (block_col != pivot) & (row < n) & (col < n)
    result = tl.load(distances + row * n + col, mask=active, other=float("inf"))
    for local_middle in tl.static_range(0, TILE):
        middle = pivot * TILE + local_middle
        valid = active & (middle < n)
        left = tl.load(distances + row * n + middle, mask=valid, other=float("inf"))
        right = tl.load(distances + middle * n + col, mask=valid, other=float("inf"))
        result = tl.minimum(result, left + right)
    tl.store(distances + row * n + col, result, mask=active)

def solve(buffers, params):
    n = params["n"]
    tile = 16
    blocks = triton.cdiv(n, tile)

    # Stage 1: initialize the public distance matrix.
    copy_block = 256
    copy_distances_kernel[(triton.cdiv(n * n, copy_block),)](
        buffers["weights"], buffers["out"], n * n, BLOCK=copy_block,
    )

    # Stage 2: canonical three-phase blocked Floyd-Warshall.  Flattened tile
    # lanes avoid relying on 2-D tensor syntax unavailable in the CPU checker.
    for pivot_block in range(blocks):
        first_middle = pivot_block * tile
        last_middle = min(first_middle + tile, n)
        for middle in range(first_middle, last_middle):
            floyd_pivot_step_kernel[(1,)](
                buffers["out"], n, pivot_block, middle, TILE=tile,
            )
        floyd_pivot_row_kernel[(blocks,)](
            buffers["out"], n, pivot_block, TILE=tile,
        )
        floyd_pivot_column_kernel[(blocks,)](
            buffers["out"], n, pivot_block, TILE=tile,
        )
        floyd_remaining_tiles_kernel[(blocks, blocks)](
            buffers["out"], n, pivot_block, TILE=tile,
        )
"""


_SOLUTIONS = {
    "linear_recurrence": _LINEAR_RECURRENCE,
    "selective_state_scan": _SELECTIVE_STATE_SCAN,
    "gae_reverse_scan": _GAE_REVERSE_SCAN,
    "all_pairs_paths": _ALL_PAIRS_PATHS,
}


def triton_should_scans_apsp_solution(task_id: str) -> str | None:
    """Return an authored source for this catalog's exact task set."""
    return _SOLUTIONS.get(task_id)


__all__ = ["triton_should_scans_apsp_solution"]
