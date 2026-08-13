"""Native-oriented tiled Triton candidates for retained dense rewrites."""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

"""


def _float_matmul(*, batched: bool = False, bias: bool = False, transpose_left: bool = False) -> str:
    batch_argument = ", batch" if batched else ""
    batch_index = "    batch = tl.program_id(2)\n" if batched else ""
    left_batch = "batch * m * k + " if batched else ""
    right_batch = "batch * k * n + " if batched else ""
    output_batch = "batch * m * n + " if batched else ""
    left_pointer = (
        "left + inner[None, :] * m + rows[:, None]"
        if transpose_left
        else f"left + {left_batch}rows[:, None] * k + inner[None, :]"
    )
    signature = "left, right, bias, out" if bias else "left, right, out"
    bias_epilogue = "    accumulator += tl.load(bias + columns, mask=columns < n, other=0.0)[None, :]\n" if bias else ""
    solve_buffers = (
        'buffers["x"], buffers["weight"], buffers["bias"], buffers["out"]'
        if bias
        else 'buffers["a"], buffers["b"], buffers["out"]'
    )
    batch_grid = ', params["batch"]' if batched else ""
    batch_launch = ', params["batch"]' if batched else ""
    return _IMPORTS + f'''@triton.jit
def matmul_kernel({signature}, m, k, n{batch_argument},
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
{batch_index}    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Cooperatively reuse one K tile across the output accumulator tile.
    for block_k in range(0, tl.cdiv(k, BLOCK_K)):
        inner = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        left_values = tl.load(
            {left_pointer},
            mask=(rows[:, None] < m) & (inner[None, :] < k), other=0.0,
        )
        right_values = tl.load(
            right + {right_batch}inner[:, None] * n + columns[None, :],
            mask=(inner[:, None] < k) & (columns[None, :] < n), other=0.0,
        )
        accumulator = tl.dot(left_values, right_values, accumulator, input_precision="ieee")
{bias_epilogue}    pointers = out + {output_batch}rows[:, None] * n + columns[None, :]
    tl.store(pointers, accumulator, mask=(rows[:, None] < m) & (columns[None, :] < n))

def solve(buffers, params):
    TILE_M = 16
    TILE_N = 16
    TILE_K = 16
    grid = (triton.cdiv(params["m"], TILE_M), triton.cdiv(params["n"], TILE_N){batch_grid})
    matmul_kernel[grid]({solve_buffers}, params["m"], params["k"], params["n"]{batch_launch},
                        BLOCK_M=TILE_M, BLOCK_N=TILE_N, BLOCK_K=TILE_K)
'''


_AFFINE = _IMPORTS + '''@triton.jit
def affine_kernel(x, weight, bias, out, batch, inputs, outputs,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Weight is stored output-major; this tile presents its transpose to tl.dot.
    for block_k in range(0, tl.cdiv(inputs, BLOCK_K)):
        inner = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        left = tl.load(x + rows[:, None] * inputs + inner[None, :],
                       mask=(rows[:, None] < batch) & (inner[None, :] < inputs), other=0.0)
        right = tl.load(weight + columns[None, :] * inputs + inner[:, None],
                        mask=(inner[:, None] < inputs) & (columns[None, :] < outputs), other=0.0)
        accumulator = tl.dot(left, right, accumulator, input_precision="ieee")
    accumulator += tl.load(bias + columns, mask=columns < outputs, other=0.0)[None, :]
    pointers = out + rows[:, None] * outputs + columns[None, :]
    tl.store(pointers, accumulator, mask=(rows[:, None] < batch) & (columns[None, :] < outputs))

def solve(buffers, params):
    TILE_M = 16
    TILE_N = 16
    TILE_K = 16
    grid = (triton.cdiv(params["batch"], TILE_M), triton.cdiv(params["outputs"], TILE_N))
    affine_kernel[grid](buffers["x"], buffers["weight"], buffers["bias"], buffers["out"],
                        params["batch"], params["inputs"], params["outputs"],
                        BLOCK_M=TILE_M, BLOCK_N=TILE_N, BLOCK_K=TILE_K)
'''


_INT8 = _IMPORTS + '''@triton.jit
def int8_kernel(a, b, out, m, k, n, scale_a, scale_b,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    # Preserve exact integer products, then apply scales once in the epilogue.
    for block_k in range(0, tl.cdiv(k, BLOCK_K)):
        inner = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        left = tl.load(a + rows[:, None] * k + inner[None, :],
                       mask=(rows[:, None] < m) & (inner[None, :] < k), other=0).to(tl.int8)
        right = tl.load(b + inner[:, None] * n + columns[None, :],
                        mask=(inner[:, None] < k) & (columns[None, :] < n), other=0).to(tl.int8)
        # Triton 3.7 requires the integer dot result dtype explicitly; otherwise
        # its default float32 out_dtype conflicts with this int32 accumulator.
        accumulator += tl.dot(left, right, out_dtype=tl.int32)
    pointers = out + rows[:, None] * n + columns[None, :]
    values = accumulator.to(tl.float32) * scale_a * scale_b
    tl.store(pointers, values, mask=(rows[:, None] < m) & (columns[None, :] < n))

def solve(buffers, params):
    TILE_M = 16
    TILE_N = 16
    TILE_K = 32
    grid = (triton.cdiv(params["m"], TILE_M), triton.cdiv(params["n"], TILE_N))
    int8_kernel[grid](buffers["a"], buffers["b"], buffers["out"],
                      params["m"], params["k"], params["n"], params["scale_a"], params["scale_b"],
                      BLOCK_M=TILE_M, BLOCK_N=TILE_N, BLOCK_K=TILE_K)
'''


_INT4 = _IMPORTS + '''@triton.jit
def int4_kernel(activations, packed, out, m, k, n, scale,
                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Decode one packed weight tile once before the matrix primitive consumes it.
    for block_k in range(0, tl.cdiv(k, BLOCK_K)):
        inner = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        left = tl.load(activations + rows[:, None] * k + inner[None, :],
                       mask=(rows[:, None] < m) & (inner[None, :] < k), other=0.0)
        weight_indices = inner[:, None] * n + columns[None, :]
        weight_mask = (inner[:, None] < k) & (columns[None, :] < n)
        packed_values = tl.load(packed + weight_indices // 2, mask=weight_mask, other=0).to(tl.int32)
        nibbles = (packed_values >> ((weight_indices & 1) * 4)) & 15
        weights = tl.where(nibbles >= 8, nibbles - 16, nibbles).to(tl.float32)
        accumulator = tl.dot(left, weights, accumulator, input_precision="ieee")
    pointers = out + rows[:, None] * n + columns[None, :]
    tl.store(pointers, accumulator * scale, mask=(rows[:, None] < m) & (columns[None, :] < n))

def solve(buffers, params):
    TILE_M = 16
    TILE_N = 16
    TILE_K = 16
    grid = (triton.cdiv(params["m"], TILE_M), triton.cdiv(params["n"], TILE_N))
    int4_kernel[grid](buffers["activations"], buffers["packed"], buffers["out"],
                      params["m"], params["k"], params["n"], params["scale"],
                      BLOCK_M=TILE_M, BLOCK_N=TILE_N, BLOCK_K=TILE_K)
'''


_ATTENTION_BACKWARD = _IMPORTS + '''@triton.jit
def backward_kernel(probabilities, grad_out, grad_value, queries, keys, dim,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    key_offsets = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    features = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # This is P^T @ grad_out; each probability tile is reused across features.
    for query_block in range(0, tl.cdiv(queries, BLOCK_K)):
        query_offsets = query_block * BLOCK_K + tl.arange(0, BLOCK_K)
        probabilities_tile = tl.load(
            probabilities + query_offsets[None, :] * keys + key_offsets[:, None],
            mask=(key_offsets[:, None] < keys) & (query_offsets[None, :] < queries), other=0.0,
        )
        gradient_tile = tl.load(
            grad_out + query_offsets[:, None] * dim + features[None, :],
            mask=(query_offsets[:, None] < queries) & (features[None, :] < dim), other=0.0,
        )
        accumulator = tl.dot(probabilities_tile, gradient_tile, accumulator, input_precision="ieee")
    pointers = grad_value + key_offsets[:, None] * dim + features[None, :]
    tl.store(pointers, accumulator, mask=(key_offsets[:, None] < keys) & (features[None, :] < dim))

def solve(buffers, params):
    TILE_M = 16
    TILE_N = 16
    TILE_K = 16
    grid = (triton.cdiv(params["keys"], TILE_M), triton.cdiv(params["dim"], TILE_N))
    backward_kernel[grid](buffers["probabilities"], buffers["grad_out"], buffers["grad_value"],
                          params["queries"], params["keys"], params["dim"],
                          BLOCK_M=TILE_M, BLOCK_N=TILE_N, BLOCK_K=TILE_K)
'''


_MATRIX_POWER = _IMPORTS + '''@triton.jit
def initialize_kernel(matrix, base, result, count, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    tl.store(base + offsets, tl.load(matrix + offsets, mask=mask, other=0.0), mask=mask)
    rows = offsets // n
    columns = offsets % n
    tl.store(result + offsets, (rows == columns).to(tl.float32), mask=mask)

@triton.jit
def square_matmul_kernel(left, right, out, n,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    # Shared tiled multiply used by both the multiply and square stages below.
    for block_k in range(0, tl.cdiv(n, BLOCK_K)):
        inner = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        left_values = tl.load(left + rows[:, None] * n + inner[None, :],
                              mask=(rows[:, None] < n) & (inner[None, :] < n), other=0.0)
        right_values = tl.load(right + inner[:, None] * n + columns[None, :],
                               mask=(inner[:, None] < n) & (columns[None, :] < n), other=0.0)
        accumulator = tl.dot(left_values, right_values, accumulator, input_precision="ieee")
    tl.store(out + rows[:, None] * n + columns[None, :], accumulator,
             mask=(rows[:, None] < n) & (columns[None, :] < n))

@triton.jit
def copy_kernel(source, destination, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    tl.store(destination + offsets, tl.load(source + offsets, mask=mask, other=0.0), mask=mask)

def solve(buffers, params):
    n = params["n"]
    count = n * n
    base = buffers.scratch(count, like="matrix")
    result = buffers.scratch(count, like="out")
    product = buffers.scratch(count, like="out")
    square = buffers.scratch(count, like="matrix")
    initialize_kernel[(triton.cdiv(count, 256),)](buffers["matrix"], base, result, count, n, BLOCK=256)
    TILE = 16
    grid = (triton.cdiv(n, TILE), triton.cdiv(n, TILE))
    exponent = params["exponent"]
    while exponent > 0:
        if exponent & 1:
            square_matmul_kernel[grid](result, base, product, n, BLOCK_M=TILE, BLOCK_N=TILE, BLOCK_K=TILE)
            result, product = product, result
        exponent //= 2
        if exponent:
            square_matmul_kernel[grid](base, base, square, n, BLOCK_M=TILE, BLOCK_N=TILE, BLOCK_K=TILE)
            base, square = square, base
    copy_kernel[(triton.cdiv(count, 256),)](result, buffers["out"], count, BLOCK=256)
'''


_SOLUTIONS = {
    "matrix_multiply": _float_matmul(),
    "affine_projection": _AFFINE,
    "batched_matmul": _float_matmul(batched=True),
    "integer_matrix_power": _MATRIX_POWER,
    "fp16_batched_matmul": _float_matmul(batched=True),
    "int4_weight_matmul": _INT4,
    "attention_value_backward": _ATTENTION_BACKWARD,
}


def triton_should_dense_solution(task_id: str) -> str | None:
    return _SOLUTIONS.get(task_id)


__all__ = ["triton_should_dense_solution"]
