"""CuTe sources whose existing launch constants are intentionally tunable."""

from __future__ import annotations


_INTERLEAVE = '''import cutlass
import cutlass.cute as cute

BLOCK_THREADS = 128


@cute.kernel
def kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, n: cutlass.Int32):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < n:
        out[2 * index] = a[index]
        out[2 * index + 1] = b[index]


@cute.jit
def solve(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, n: cutlass.Int32):
    kernel(a, b, out, n).launch(
        grid=((n + BLOCK_THREADS - 1) // BLOCK_THREADS, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
    )
'''


_TRANSPOSE = '''import cutlass
import cutlass.cute as cute

TILE_M = 1
TILE_N = 128


@cute.kernel
def kernel(x: cute.Tensor, out: cute.Tensor, rows: cutlass.Int32, cols: cutlass.Int32):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    col = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < rows and col < cols:
        out[col * rows + row] = x[row * cols + col]


@cute.jit
def solve(x: cute.Tensor, out: cute.Tensor, rows: cutlass.Int32, cols: cutlass.Int32):
    kernel(x, out, rows, cols).launch(
        grid=((cols + TILE_N - 1) // TILE_N, (rows + TILE_M - 1) // TILE_M, 1),
        block=(TILE_N, TILE_M, 1),
    )
'''


_MATVEC = '''import cutlass
import cutlass.cute as cute

ROW_THREADS = 128


@cute.kernel
def kernel(
    matrix: cute.Tensor,
    vector: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    row = block_x * block_dim_x + thread_x
    if row < rows:
        total = cutlass.Float32(0.0)
        for col in range(cols):
            total += matrix[row * cols + col] * vector[col]
        out[row] = total


@cute.jit
def solve(
    matrix: cute.Tensor,
    vector: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
):
    kernel(matrix, vector, out, rows, cols).launch(
        grid=((rows + ROW_THREADS - 1) // ROW_THREADS, 1, 1),
        block=(ROW_THREADS, 1, 1),
    )
'''


_CATEGORICAL_NLL = '''import cutlass
import cutlass.cute as cute

ROW_THREADS = 128


@cute.kernel
def kernel(
    logits: cute.Tensor,
    targets: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    row = block_x * block_dim_x + thread_x
    if row < rows:
        start = row * cols
        highest = cutlass.Float32(-1.0e30)
        for col in range(cols):
            highest = max(highest, logits[start + col])
        normalizer = cutlass.Float32(0.0)
        for col in range(cols):
            normalizer += cute.exp(logits[start + col] - highest)
        target = targets[row]
        out[row] = -(logits[start + target] - highest - cute.log(normalizer))


@cute.jit
def solve(
    logits: cute.Tensor,
    targets: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
):
    kernel(logits, targets, out, rows, cols).launch(
        grid=((rows + ROW_THREADS - 1) // ROW_THREADS, 1, 1),
        block=(ROW_THREADS, 1, 1),
    )
'''


_LOGISTIC = '''import cutlass
import cutlass.cute as cute

ROW_THREADS = 128


@cute.kernel
def kernel(
    x: cute.Tensor,
    weight: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
    bias: cutlass.Float32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    row = block_x * block_dim_x + thread_x
    if row < rows:
        score = bias
        for col in range(cols):
            score += x[row * cols + col] * weight[col]
        out[row] = 1.0 / (1.0 + cute.exp(-score))


@cute.jit
def solve(
    x: cute.Tensor,
    weight: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
    bias: cutlass.Float32,
):
    kernel(x, weight, out, rows, cols, bias).launch(
        grid=((rows + ROW_THREADS - 1) // ROW_THREADS, 1, 1),
        block=(ROW_THREADS, 1, 1),
    )
'''


_FEATURE_BATCH_NORM = '''import cutlass
import cutlass.cute as cute

FEATURE_REDUCTION_THREADS = 128


@cute.kernel
def kernel(
    x: cute.Tensor,
    gamma: cute.Tensor,
    beta: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
    eps: cutlass.Float32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    col = block_x * block_dim_x + thread_x
    if col < cols:
        total = cutlass.Float32(0.0)
        for row in range(rows):
            total += x[row * cols + col]
        mean = total / rows
        squares = cutlass.Float32(0.0)
        for row in range(rows):
            delta = x[row * cols + col] - mean
            squares += delta * delta
        scale = cute.sqrt(squares / rows + eps)
        for row in range(rows):
            index = row * cols + col
            out[index] = (x[index] - mean) / scale * gamma[col] + beta[col]


@cute.jit
def solve(
    x: cute.Tensor,
    gamma: cute.Tensor,
    beta: cute.Tensor,
    out: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
    eps: cutlass.Float32,
):
    kernel(x, gamma, beta, out, rows, cols, eps).launch(
        grid=((cols + FEATURE_REDUCTION_THREADS - 1) // FEATURE_REDUCTION_THREADS, 1, 1),
        block=(FEATURE_REDUCTION_THREADS, 1, 1),
    )
'''


_CHANNEL_GROUP_NORM = '''import cutlass
import cutlass.cute as cute

GROUP_THREADS = 128


@cute.kernel
def kernel(
    x: cute.Tensor,
    gamma: cute.Tensor,
    beta: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    channels: cutlass.Int32,
    spatial: cutlass.Int32,
    groups: cutlass.Int32,
    eps: cutlass.Float32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    group = block_x * block_dim_x + thread_x
    local_batch = block_y
    if local_batch < batch and group < groups:
        channels_per_group = channels // groups
        count = channels_per_group * spatial
        total = cutlass.Float32(0.0)
        for channel_offset in range(channels_per_group):
            channel = group * channels_per_group + channel_offset
            for position in range(spatial):
                index = (local_batch * channels + channel) * spatial + position
                total += x[index]
        mean = total / count
        squares = cutlass.Float32(0.0)
        for channel_offset in range(channels_per_group):
            channel = group * channels_per_group + channel_offset
            for position in range(spatial):
                index = (local_batch * channels + channel) * spatial + position
                delta = x[index] - mean
                squares += delta * delta
        scale = cute.sqrt(squares / count + eps)
        for channel_offset in range(channels_per_group):
            channel = group * channels_per_group + channel_offset
            for position in range(spatial):
                index = (local_batch * channels + channel) * spatial + position
                out[index] = (x[index] - mean) / scale * gamma[channel] + beta[channel]


@cute.jit
def solve(
    x: cute.Tensor,
    gamma: cute.Tensor,
    beta: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    channels: cutlass.Int32,
    spatial: cutlass.Int32,
    groups: cutlass.Int32,
    eps: cutlass.Float32,
):
    kernel(x, gamma, beta, out, batch, channels, spatial, groups, eps).launch(
        grid=((groups + GROUP_THREADS - 1) // GROUP_THREADS, batch, 1),
        block=(GROUP_THREADS, 1, 1),
    )
'''


_GROUP_RELATIVE_OBJECTIVE = '''import cutlass
import cutlass.cute as cute

GROUP_THREADS = 128


@cute.kernel
def kernel(
    rewards: cute.Tensor,
    new_logp: cute.Tensor,
    old_logp: cute.Tensor,
    out: cute.Tensor,
    groups: cutlass.Int32,
    width: cutlass.Int32,
    eps: cutlass.Float32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    group = block_x * block_dim_x + thread_x
    if group < groups:
        start = group * width
        total = cutlass.Float32(0.0)
        for index_in_group in range(width):
            total += rewards[start + index_in_group]
        mean = total / width
        squares = cutlass.Float32(0.0)
        for index_in_group in range(width):
            delta = rewards[start + index_in_group] - mean
            squares += delta * delta
        scale = cute.sqrt(squares / width + eps)
        for index_in_group in range(width):
            index = start + index_in_group
            ratio = cute.exp(new_logp[index] - old_logp[index])
            out[index] = -ratio * (rewards[index] - mean) / scale


@cute.jit
def solve(
    rewards: cute.Tensor,
    new_logp: cute.Tensor,
    old_logp: cute.Tensor,
    out: cute.Tensor,
    groups: cutlass.Int32,
    width: cutlass.Int32,
    eps: cutlass.Float32,
):
    kernel(rewards, new_logp, old_logp, out, groups, width, eps).launch(
        grid=((groups + GROUP_THREADS - 1) // GROUP_THREADS, 1, 1),
        block=(GROUP_THREADS, 1, 1),
    )
'''


_PROGRAMS = {
    "interleave": _INTERLEAVE,
    "transpose": _TRANSPOSE,
    "matvec": _MATVEC,
    "cross_entropy": _CATEGORICAL_NLL,
    "logistic": _LOGISTIC,
    "batchnorm": _FEATURE_BATCH_NORM,
    "group_norm": _CHANNEL_GROUP_NORM,
    "grpo": _GROUP_RELATIVE_OBJECTIVE,
}


def authored_program(operation: str) -> str | None:
    """Return the standalone tunable source for an owned operation."""

    return _PROGRAMS.get(operation)


__all__ = ["authored_program"]
