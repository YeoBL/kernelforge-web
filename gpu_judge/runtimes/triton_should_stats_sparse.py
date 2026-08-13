"""Scalable authored Triton candidates for staged statistics and CSR SpMM."""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

"""


def _least_squares_fit() -> str:
    return _IMPORTS + """# Stage 1: reduce fixed input tiles into four anchor-relative statistics.
@triton.jit
def partial_statistics_kernel(x, y, partial, n, PARTIALS: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    anchor_x = tl.load(x)
    anchor_y = tl.load(y)
    dx = tl.load(x + offsets, mask=mask, other=anchor_x) - anchor_x
    dy = tl.load(y + offsets, mask=mask, other=anchor_y) - anchor_y
    tl.store(partial + tile, tl.sum(tl.where(mask, dx, 0.0), axis=0))
    tl.store(partial + PARTIALS + tile, tl.sum(tl.where(mask, dy, 0.0), axis=0))
    tl.store(partial + 2 * PARTIALS + tile, tl.sum(tl.where(mask, dx * dx, 0.0), axis=0))
    tl.store(partial + 3 * PARTIALS + tile, tl.sum(tl.where(mask, dx * dy, 0.0), axis=0))

# Stage 2: recursively combine each statistic without growing a single program.
@triton.jit
def combine_statistics_kernel(source, destination, count, next_count, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    statistic = tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    values = tl.load(source + statistic * count + offsets, mask=mask, other=0.0)
    tl.store(destination + statistic * next_count + tile, tl.sum(values, axis=0))

# Stage 3: turn the four sufficient statistics into slope and intercept.
@triton.jit
def finish_fit_kernel(x, y, statistics, out, n):
    anchor_x = tl.load(x)
    anchor_y = tl.load(y)
    sum_dx = tl.load(statistics)
    sum_dy = tl.load(statistics + 1)
    sum_dx2 = tl.load(statistics + 2)
    sum_dxdy = tl.load(statistics + 3)
    mean_dx = sum_dx / n
    mean_dy = sum_dy / n
    denominator = sum_dx2 - sum_dx * mean_dx
    numerator = sum_dxdy - sum_dx * mean_dy
    slope = numerator / denominator
    tl.store(out, slope)
    tl.store(out + 1, anchor_y + mean_dy - slope * (anchor_x + mean_dx))

def solve(buffers, params):
    block = 256
    partials = triton.cdiv(params["n"], block)
    first = buffers.scratch(4 * partials, like="out")
    second = buffers.scratch(4 * partials, like="out")
    partial_statistics_kernel[(partials,)](
        buffers["x"], buffers["y"], first, params["n"], PARTIALS=partials, BLOCK=block,
    )
    source = first
    destination = second
    count = partials
    while count > 1:
        next_count = triton.cdiv(count, block)
        combine_statistics_kernel[(next_count, 4)](
            source, destination, count, next_count, BLOCK=block,
        )
        source, destination = destination, source
        count = next_count
    finish_fit_kernel[(1,)](buffers["x"], buffers["y"], source, buffers["out"], params["n"])
"""


def _feature_batch_norm() -> str:
    return _IMPORTS + """# Stage 1: coalesced row/feature tiles emit anchor-relative feature statistics.
@triton.jit
def partial_feature_statistics_kernel(x, partial, rows, cols, row_tiles, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr, BLOCK: tl.constexpr):
    row_tile = tl.program_id(0)
    column_tile = tl.program_id(1)
    lanes = tl.arange(0, BLOCK)
    local_rows = lanes // BLOCK_COLS
    local_columns = lanes - local_rows * BLOCK_COLS
    rows_in_tile = row_tile * BLOCK_ROWS + local_rows
    columns_in_tile = column_tile * BLOCK_COLS + local_columns
    mask = (rows_in_tile < rows) & (columns_in_tile < cols)
    values = tl.load(x + rows_in_tile * cols + columns_in_tile, mask=mask, other=0.0)
    for local_column in tl.static_range(0, BLOCK_COLS):
        feature = column_tile * BLOCK_COLS + local_column
        feature_mask = mask & (local_columns == local_column)
        anchor = tl.load(x + feature, mask=feature < cols, other=0.0)
        offsets = tl.where(feature_mask, values - anchor, 0.0)
        destination = feature * row_tiles + row_tile
        tl.store(partial + destination, tl.sum(offsets, axis=0), mask=feature < cols)
        tl.store(partial + cols * row_tiles + destination, tl.sum(offsets * offsets, axis=0), mask=feature < cols)

# Stage 2: recursively combine the per-feature partial arrays.
@triton.jit
def combine_feature_statistics_kernel(source, destination, cols, count, next_count, BLOCK_COLS: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    column_tile = tl.program_id(1)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    for local_column in tl.static_range(0, BLOCK_COLS):
        feature = column_tile * BLOCK_COLS + local_column
        feature_mask = feature < cols
        values = tl.load(source + feature * count + offsets, mask=mask & feature_mask, other=0.0)
        squares = tl.load(source + cols * count + feature * count + offsets, mask=mask & feature_mask, other=0.0)
        destination_index = feature * next_count + tile
        tl.store(destination + destination_index, tl.sum(values, axis=0), mask=feature_mask)
        tl.store(destination + cols * next_count + destination_index, tl.sum(squares, axis=0), mask=feature_mask)

# Stage 3: normalize contiguous output tiles from the completed feature stats.
@triton.jit
def normalize_features_kernel(x, gamma, beta, statistics, out, rows, cols, eps, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = rows * cols
    mask = offsets < count
    features = offsets % cols
    values = tl.load(x + offsets, mask=mask, other=0.0)
    anchors = tl.load(x + features, mask=mask, other=0.0)
    sums = tl.load(statistics + features, mask=mask, other=0.0)
    square_sums = tl.load(statistics + cols + features, mask=mask, other=0.0)
    means = sums / rows
    variance = (square_sums - sums * means) / rows
    centered = values - anchors - means
    scales = tl.load(gamma + features, mask=mask, other=0.0)
    shifts = tl.load(beta + features, mask=mask, other=0.0)
    tl.store(out + offsets, centered / tl.sqrt(tl.maximum(variance, 0.0) + eps) * scales + shifts, mask=mask)

def solve(buffers, params):
    block_rows = 8
    block_cols = 32
    block = block_rows * block_cols
    row_tiles = triton.cdiv(params["rows"], block_rows)
    first = buffers.scratch(2 * params["cols"] * row_tiles, like="out")
    second = buffers.scratch(2 * params["cols"] * row_tiles, like="out")
    partial_feature_statistics_kernel[(row_tiles, triton.cdiv(params["cols"], block_cols))](
        buffers["x"], first, params["rows"], params["cols"], row_tiles,
        BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, BLOCK=block,
    )
    source = first
    destination = second
    count = row_tiles
    while count > 1:
        next_count = triton.cdiv(count, 256)
        combine_feature_statistics_kernel[(next_count, triton.cdiv(params["cols"], block_cols))](
            source, destination, params["cols"], count, next_count,
            BLOCK_COLS=block_cols, BLOCK=256,
        )
        source, destination = destination, source
        count = next_count
    normalize_features_kernel[(triton.cdiv(params["rows"] * params["cols"], 256),)](
        buffers["x"], buffers["gamma"], buffers["beta"], source, buffers["out"],
        params["rows"], params["cols"], params["eps"], BLOCK=256,
    )
"""


def _sparse_dense_product() -> str:
    return _IMPORTS + """# A program owns one CSR row and one dense-column tile.  Each sparse value
# and column index is loaded once, then reused across a coalesced dense vector.
@triton.jit
def spmm_row_tile_kernel(row_ptr, col_idx, values, dense, out, rows, cols, BLOCK_COLS: tl.constexpr):
    row = tl.program_id(0)
    column_offsets = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    column_mask = column_offsets < cols
    entry = tl.load(row_ptr + row)
    end = tl.load(row_ptr + row + 1)
    accumulator = tl.zeros((BLOCK_COLS,), tl.float32)
    while entry < end:
        source_row = tl.load(col_idx + entry)
        sparse_value = tl.load(values + entry)
        dense_values = tl.load(dense + source_row * cols + column_offsets, mask=column_mask, other=0.0)
        accumulator += sparse_value * dense_values
        entry += 1
    tl.store(out + row * cols + column_offsets, accumulator, mask=column_mask)

def solve(buffers, params):
    block_cols = 64
    spmm_row_tile_kernel[(params["rows"], triton.cdiv(params["cols"], block_cols))](
        buffers["row_ptr"], buffers["col_idx"], buffers["values"], buffers["dense"], buffers["out"],
        params["rows"], params["cols"], BLOCK_COLS=block_cols,
    )
"""


_SOLUTIONS = {
    "least_squares_fit": _least_squares_fit(),
    "feature_batch_norm": _feature_batch_norm(),
    "sparse_dense_product": _sparse_dense_product(),
}


def triton_should_stats_sparse_solution(task_id: str) -> str | None:
    """Return an authored source for this isolated three-task catalog."""
    return _SOLUTIONS.get(task_id)


__all__ = ["triton_should_stats_sparse_solution"]
