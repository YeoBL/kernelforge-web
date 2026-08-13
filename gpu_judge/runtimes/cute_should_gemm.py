"""Cooperatively tiled CuTe programs for the GEMM rewrite set."""

from __future__ import annotations

from typing import Mapping


def scratch_sizes(operation: str, params: Mapping[str, int | float]) -> dict[str, int]:
    """Return the private device-workspace sizes for one program."""

    if operation == "matrix_power":
        n = int(params["n"])
        return {"scratch_one": n * n, "scratch_two": n * n}
    return {}


def integer_scratch_names(operation: str) -> frozenset[str]:
    return frozenset()


def authored_program(operation: str) -> str | None:
    """Return a complete CuTe program for one owned operation."""

    if operation == "matrix_power":
        return _matrix_power_program()
    if operation in {
        "matmul", "batched_matmul", "int8_matmul",
        "fp16_batched_matmul", "int4_matmul",
    }:
        return _gemm_program(operation)
    return None


def _gemm_program(operation: str) -> str:
    batched = operation in {"batched_matmul", "fp16_batched_matmul"}
    int8 = operation == "int8_matmul"
    int4 = operation == "int4_matmul"
    left = "activations" if int4 else "a"
    right = "packed" if int4 else "b"
    scalar_parameters = (
        ",\n    batch: cutlass.Int32" if batched else ""
    ) + (
        ",\n    scale_a: cutlass.Float32,\n    scale_b: cutlass.Float32" if int8 else
        ",\n    scale: cutlass.Float32" if int4 else ""
    )
    batch_offset = "batch_index * m * k + " if batched else ""
    right_batch_offset = "batch_index * k * n + " if batched else ""
    output_offset = "batch_index * m * n + " if batched else ""
    accumulator = "cutlass.Int64(0)" if int8 else "cutlass.Float32(0.0)"
    zero = "cutlass.Int64(0)" if int8 else "cutlass.Float32(0.0)"
    if int4:
        right_load = '''weight_index = global_inner_b * n + col
            packed_value = packed[weight_index // 2]
            nibble = packed_value >> (4 * (weight_index % 2)) & 15
            signed_weight = nibble - 16 if nibble >= 8 else nibble
            tile_b[thread_y, thread_x] = cutlass.Float32(signed_weight)'''
    else:
        right_load = (
            f"tile_b[thread_y, thread_x] = {right}[{right_batch_offset}global_inner_b * n + col]"
        )
    output = (
        "cutlass.Float32(total) * scale_a * scale_b" if int8 else
        "total * scale" if int4 else "total"
    )
    return f'''import cutlass
import cutlass.cute as cute


@cute.kernel
def tiled_gemm(
    {left}: cute.Tensor,
    {right}: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    k: cutlass.Int32,
    n: cutlass.Int32{scalar_parameters},
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, batch_index = cute.arch.block_idx()
    row = block_y * 8 + thread_y
    col = block_x * 8 + thread_x
    tile_layout = cute.make_layout((8, 8), stride=(8, 1))
    smem = cutlass.utils.SmemAllocator()
    tile_a = smem.allocate_tensor({'cutlass.Int64' if int8 else 'cutlass.Float32'}, tile_layout)
    tile_b = smem.allocate_tensor({'cutlass.Int64' if int8 else 'cutlass.Float32'}, tile_layout)
    total = {accumulator}
    tile_start = 0
    while tile_start < k:
        global_inner_a = tile_start + thread_x
        global_inner_b = tile_start + thread_y
        if row < m and global_inner_a < k:
            tile_a[thread_y, thread_x] = {left}[{batch_offset}row * k + global_inner_a]
        else:
            tile_a[thread_y, thread_x] = {zero}
        if global_inner_b < k and col < n:
            {right_load}
        else:
            tile_b[thread_y, thread_x] = {zero}
        cute.arch.sync_threads()
        for inner in cutlass.range_constexpr(8):
            total += tile_a[thread_y, inner] * tile_b[inner, thread_x]
        cute.arch.sync_threads()
        tile_start += 8
    if row < m and col < n:
        out[{output_offset}row * n + col] = {output}


@cute.jit
def solve(
    {left}: cute.Tensor,
    {right}: cute.Tensor,
    out: cute.Tensor,
    m: cutlass.Int32,
    k: cutlass.Int32,
    n: cutlass.Int32{scalar_parameters},
):
    tiled_gemm({left}, {right}, out, m, k, n{', batch' if batched else ''}{', scale_a, scale_b' if int8 else ', scale' if int4 else ''}).launch(
        grid=((n + 7) // 8, (m + 7) // 8, {"batch" if batched else "1"}),
        block=(8, 8, 1),
    )
'''


def _matrix_power_program() -> str:
    return '''import cutlass
import cutlass.cute as cute


@cute.kernel
def initialize_identity(out: cute.Tensor, n: cutlass.Int32):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    col = block_x * 8 + thread_x
    row = block_y * 8 + thread_y
    if row < n and col < n:
        out[row * n + col] = 1.0 if row == col else 0.0


@cute.kernel
def tiled_square_product(
    left: cute.Tensor,
    right: cute.Tensor,
    destination: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    row = block_y * 8 + thread_y
    col = block_x * 8 + thread_x
    tile_layout = cute.make_layout((8, 8), stride=(8, 1))
    smem = cutlass.utils.SmemAllocator()
    tile_left = smem.allocate_tensor(cutlass.Float32, tile_layout)
    tile_right = smem.allocate_tensor(cutlass.Float32, tile_layout)
    total = cutlass.Float32(0.0)
    tile_start = 0
    while tile_start < n:
        left_col = tile_start + thread_x
        right_row = tile_start + thread_y
        tile_left[thread_y, thread_x] = left[row * n + left_col] if row < n and left_col < n else 0.0
        tile_right[thread_y, thread_x] = right[right_row * n + col] if right_row < n and col < n else 0.0
        cute.arch.sync_threads()
        for inner in cutlass.range_constexpr(8):
            total += tile_left[thread_y, inner] * tile_right[inner, thread_x]
        cute.arch.sync_threads()
        tile_start += 8
    if row < n and col < n:
        destination[row * n + col] = total


@cute.kernel
def copy_square(source: cute.Tensor, out: cute.Tensor, count: cutlass.Int32):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < count:
        out[index] = source[index]


@cute.jit
def solve(
    matrix: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
    exponent: cutlass.Constexpr[int],
    scratch_one: cute.Tensor,
    scratch_two: cute.Tensor,
):
    matrix_grid = ((n + 7) // 8, (n + 7) // 8, 1)
    initialize_identity(out, n).launch(grid=matrix_grid, block=(8, 8, 1))

    # Slots 0, 1, and 2 are out, scratch_one, and scratch_two.  Matrix is the
    # immutable initial base (slot 3).  Every product writes the one free slot,
    # so exponentiation-by-squaring needs no full copy between products.
    result_slot = 0
    base_slot = 3
    power = exponent
    while cutlass.const_expr(power > 0):
        if cutlass.const_expr(power % 2 == 1):
            destination_slot = 0 if result_slot != 0 and base_slot != 0 else (1 if result_slot != 1 and base_slot != 1 else 2)
            if cutlass.const_expr(result_slot == 0):
                result_source = out
            elif cutlass.const_expr(result_slot == 1):
                result_source = scratch_one
            else:
                result_source = scratch_two
            if cutlass.const_expr(base_slot == 0):
                base_source = out
            elif cutlass.const_expr(base_slot == 1):
                base_source = scratch_one
            elif cutlass.const_expr(base_slot == 2):
                base_source = scratch_two
            else:
                base_source = matrix
            if cutlass.const_expr(destination_slot == 0):
                tiled_square_product(result_source, base_source, out, n).launch(grid=matrix_grid, block=(8, 8, 1))
            elif cutlass.const_expr(destination_slot == 1):
                tiled_square_product(result_source, base_source, scratch_one, n).launch(grid=matrix_grid, block=(8, 8, 1))
            else:
                tiled_square_product(result_source, base_source, scratch_two, n).launch(grid=matrix_grid, block=(8, 8, 1))
            result_slot = destination_slot

        power = power // 2
        if cutlass.const_expr(power > 0):
            destination_slot = 0 if result_slot != 0 and base_slot != 0 else (1 if result_slot != 1 and base_slot != 1 else 2)
            if cutlass.const_expr(base_slot == 0):
                base_source = out
            elif cutlass.const_expr(base_slot == 1):
                base_source = scratch_one
            elif cutlass.const_expr(base_slot == 2):
                base_source = scratch_two
            else:
                base_source = matrix
            if cutlass.const_expr(destination_slot == 0):
                tiled_square_product(base_source, base_source, out, n).launch(grid=matrix_grid, block=(8, 8, 1))
            elif cutlass.const_expr(destination_slot == 1):
                tiled_square_product(base_source, base_source, scratch_one, n).launch(grid=matrix_grid, block=(8, 8, 1))
            else:
                tiled_square_product(base_source, base_source, scratch_two, n).launch(grid=matrix_grid, block=(8, 8, 1))
            base_slot = destination_slot

    count = n * n
    if cutlass.const_expr(result_slot == 1):
        copy_square(scratch_one, out, count).launch(grid=((count + 127) // 128, 1, 1), block=(128, 1, 1))
    elif cutlass.const_expr(result_slot == 2):
        copy_square(scratch_two, out, count).launch(grid=((count + 127) // 128, 1, 1), block=(128, 1, 1))
'''


__all__ = ["authored_program", "integer_scratch_names", "scratch_sizes"]
