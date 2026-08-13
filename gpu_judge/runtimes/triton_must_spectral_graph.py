"""Scalable authored Triton solutions for spectral and grid-graph tasks."""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

"""


_DFT2D = _IMPORTS + r"""@triton.jit
def dft_rows(real, imag, temp_real, temp_imag, rows, cols, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    frequency = tl.program_id(1)
    samples = tl.arange(0, BLOCK_COLS)
    mask = samples < cols
    angle = -6.283185307179586 * frequency * samples / cols
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    source_real = tl.load(real + row * cols + samples, mask=mask, other=0.0)
    source_imag = tl.load(imag + row * cols + samples, mask=mask, other=0.0)
    result_real = tl.sum(source_real * cosine - source_imag * sine, axis=0)
    result_imag = tl.sum(source_real * sine + source_imag * cosine, axis=0)
    output = row * cols + frequency
    tl.store(temp_real + output, result_real)
    tl.store(temp_imag + output, result_imag)

@triton.jit
def dft_columns(temp_real, temp_imag, out_real, out_imag, rows, cols, BLOCK_ROWS: tl.constexpr):
    row_frequency = tl.program_id(0)
    col_frequency = tl.program_id(1)
    samples = tl.arange(0, BLOCK_ROWS)
    mask = samples < rows
    angle = -6.283185307179586 * row_frequency * samples / rows
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    source = samples * cols + col_frequency
    source_real = tl.load(temp_real + source, mask=mask, other=0.0)
    source_imag = tl.load(temp_imag + source, mask=mask, other=0.0)
    result_real = tl.sum(source_real * cosine - source_imag * sine, axis=0)
    result_imag = tl.sum(source_real * sine + source_imag * cosine, axis=0)
    output = row_frequency * cols + col_frequency
    tl.store(out_real + output, result_real)
    tl.store(out_imag + output, result_imag)

def solve(buffers, params):
    temp_real = buffers.scratch_like("out_real")
    temp_imag = buffers.scratch_like("out_imag")
    block_cols = triton.next_power_of_2(params["cols"])
    block_rows = triton.next_power_of_2(params["rows"])
    dft_rows[(params["rows"], params["cols"])](
        buffers["real"], buffers["imag"], temp_real, temp_imag,
        params["rows"], params["cols"], BLOCK_COLS=block_cols,
    )
    dft_columns[(params["rows"], params["cols"])](
        temp_real, temp_imag, buffers["out_real"], buffers["out_imag"],
        params["rows"], params["cols"], BLOCK_ROWS=block_rows,
    )
"""


_FFT1D = _IMPORTS + r"""@triton.jit
def fft_bit_reverse(real, imag, stage_real, stage_imag, n, BITS: tl.constexpr, BLOCK: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = indices < n
    reversed_indices = tl.zeros((BLOCK,), tl.int32)
    for bit in tl.static_range(0, BITS):
        reversed_indices += ((indices // (1 << bit)) % 2) * (1 << (BITS - bit - 1))
    tl.store(stage_real + reversed_indices, tl.load(real + indices, mask=mask, other=0.0), mask=mask)
    tl.store(stage_imag + reversed_indices, tl.load(imag + indices, mask=mask, other=0.0), mask=mask)

@triton.jit
def fft_stage(stage_real, stage_imag, n, span, BLOCK: tl.constexpr):
    butterflies = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = butterflies < n // 2
    half = span // 2
    group = butterflies // half
    offset = butterflies % half
    left = group * span + offset
    right = left + half
    angle = -6.283185307179586 * offset / span
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    left_real = tl.load(stage_real + left, mask=mask, other=0.0)
    left_imag = tl.load(stage_imag + left, mask=mask, other=0.0)
    right_real = tl.load(stage_real + right, mask=mask, other=0.0)
    right_imag = tl.load(stage_imag + right, mask=mask, other=0.0)
    rotated_real = right_real * cosine - right_imag * sine
    rotated_imag = right_real * sine + right_imag * cosine
    tl.store(stage_real + left, left_real + rotated_real, mask=mask)
    tl.store(stage_imag + left, left_imag + rotated_imag, mask=mask)
    tl.store(stage_real + right, left_real - rotated_real, mask=mask)
    tl.store(stage_imag + right, left_imag - rotated_imag, mask=mask)

@triton.jit
def fft_copy(stage_real, stage_imag, out_real, out_imag, n, BLOCK: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = indices < n
    tl.store(out_real + indices, tl.load(stage_real + indices, mask=mask), mask=mask)
    tl.store(out_imag + indices, tl.load(stage_imag + indices, mask=mask), mask=mask)

@triton.jit
def fft_direct(real, imag, out_real, out_imag, n, BLOCK_N: tl.constexpr):
    frequency = tl.program_id(0)
    samples = tl.arange(0, BLOCK_N)
    mask = samples < n
    angle = -6.283185307179586 * frequency * samples / n
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    source_real = tl.load(real + samples, mask=mask, other=0.0)
    source_imag = tl.load(imag + samples, mask=mask, other=0.0)
    tl.store(out_real + frequency, tl.sum(source_real * cosine - source_imag * sine, axis=0))
    tl.store(out_imag + frequency, tl.sum(source_real * sine + source_imag * cosine, axis=0))

def solve(buffers, params):
    n = params["n"]
    if n <= 0:
        return
    if n & (n - 1):
        fft_direct[(n,)](
            buffers["real"], buffers["imag"], buffers["out_real"], buffers["out_imag"],
            n, BLOCK_N=triton.next_power_of_2(n),
        )
        return
    stage_real = buffers.scratch_like("out_real")
    stage_imag = buffers.scratch_like("out_imag")
    block = 256
    bits = n.bit_length() - 1
    grid = (triton.cdiv(n, block),)
    fft_bit_reverse[grid](
        buffers["real"], buffers["imag"], stage_real, stage_imag, n,
        BITS=bits, BLOCK=block,
    )
    span = 2
    while span <= n:
        fft_stage[(triton.cdiv(n // 2, block),)](
            stage_real, stage_imag, n, span, BLOCK=block,
        )
        span *= 2
    fft_copy[grid](stage_real, stage_imag, buffers["out_real"], buffers["out_imag"], n, BLOCK=block)
"""


_GRID_SHORTEST_PATH = _IMPORTS + r"""@triton.jit
def bfs_initialize(distances, frontier, counts, total, source, infinity, BLOCK: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = indices < total
    tl.store(distances + indices, tl.where(indices == source, 0, infinity), mask=mask)
    tl.store(frontier, source, mask=tl.program_id(0) == 0)
    tl.store(counts, 1, mask=tl.program_id(0) == 0)
    tl.store(counts + 1, 0, mask=tl.program_id(0) == 0)

@triton.jit
def bfs_clear_count(counts):
    tl.store(counts + 1, 0)

@triton.jit
def bfs_expand(grid, distances, current_frontier, next_frontier, counts,
               current_count, rows, cols, infinity, BLOCK: tl.constexpr):
    candidates = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    parents = candidates // 4
    direction = candidates % 4
    active = parents < current_count
    vertices = tl.load(current_frontier + parents, mask=active, other=0)
    row = vertices // cols
    col = vertices % cols
    next_distance = tl.load(distances + vertices, mask=active, other=0) + 1

    neighbors = tl.where(
        direction == 0, vertices - cols,
        tl.where(direction == 1, vertices + cols, tl.where(direction == 2, vertices - 1, vertices + 1)),
    )
    in_bounds = tl.where(
        direction == 0, row > 0,
        tl.where(direction == 1, row + 1 < rows, tl.where(direction == 2, col > 0, col + 1 < cols)),
    )
    valid = active & in_bounds
    safe_neighbors = tl.where(valid, neighbors, 0)
    open_cell = tl.load(grid + safe_neighbors, mask=valid, other=1) == 0
    previous = tl.atomic_min(distances + safe_neighbors, next_distance, mask=valid & open_cell)
    discovered = valid & open_cell & (previous == infinity)
    # Give every candidate lane a pointer, even though all lanes atomically
    # reserve from the same scalar counter. Triton requires block values to be
    # stored through a block-shaped pointer expression.
    counter_pointers = counts + 1 + tl.zeros((BLOCK,), tl.int32)
    positions = tl.atomic_add(counter_pointers, 1, mask=discovered)
    tl.store(next_frontier + positions, neighbors, mask=discovered)

def solve(buffers, params):
    total = params["rows"] * params["cols"]
    block = 256
    frontier_a = buffers.scratch_like("distances")
    frontier_b = buffers.scratch_like("distances")
    counts = buffers.scratch(2, like="distances")
    bfs_initialize[(triton.cdiv(total, block),)](
        buffers["distances"], frontier_a, counts, total, params["source"],
        params["infinity"], BLOCK=block,
    )
    current = frontier_a
    following = frontier_b
    current_count = 1
    while current_count > 0:
        bfs_clear_count[(1,)](counts)
        bfs_expand[(triton.cdiv(4 * current_count, block),)](
            buffers["grid"], buffers["distances"], current, following, counts,
            current_count, params["rows"], params["cols"], params["infinity"],
            BLOCK=block,
        )
        current_count = int(counts[1])
        current, following = following, current
"""


_SOLUTIONS = {
    "dft2d": _DFT2D,
    "fft1d": _FFT1D,
    "grid_shortest_path": _GRID_SHORTEST_PATH,
}


def triton_must_spectral_graph_solution(task_id: str) -> str | None:
    """Return the authored source for a covered spectral/graph task."""
    return _SOLUTIONS.get(task_id)
