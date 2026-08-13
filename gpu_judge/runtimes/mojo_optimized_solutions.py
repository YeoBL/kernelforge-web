"""Authored Mojo GPU references for cooperative and staged operations.

The generic scalar reference generator remains useful for small independent
outputs, but reductions, scans, attention, routing, graph passes, and composite
models need explicit device algorithms. This catalog contains those real Mojo
programs and stays separate so each can be reviewed as Mojo rather than as
translated Python syntax.
"""

from __future__ import annotations

from gpu_judge.runtimes.cuda_emulator import cuda_kernel_contract


BLOCK_SIZE = 256

# These are native-valid correctness references, but intentionally expose the
# algorithm instead of claiming a production performance baseline. In
# particular they retain a serial scan pass, materialize attention scores, use
# comparison-based selection, or perform untiled dense/graph stages.
MOJO_TEACHING_REFERENCE_TASKS = frozenset(
    {
        "inclusive_scan",
        "exclusive_scan",
        "expert_router",
        "grouped_query_attention",
        "integer_matrix_power",
        "all_pairs_paths",
        "swiglu_mlp",
        "low_rank_adapter",
        "transformer_residual_block",
        "gated_transformer_block",
        "flocking_step",
        "decimal_digit_adder",
    }
)

_TEACHING_MARKER = (
    "# KF_TEACHING_REFERENCE: native correctness reference; "
    "exclude from performance calibration.\n"
)


def _contract(task_id: str) -> tuple[str, str, str]:
    """Return kernel signature, solve signature, and launch arguments."""
    _, declarations, _ = cuda_kernel_contract(task_id)
    kernel_parameters: list[str] = []
    solve_parameters = ["ctx: DeviceContext"]
    arguments: list[str] = []
    for declaration in declarations:
        original = declaration.rstrip().split()[-1].lstrip("*")
        name = "output" if original == "out" else original
        arguments.append(name)
        pointer = "*" in declaration
        if "float" in declaration or "double" in declaration:
            scalar, dtype = "Float32", "float32"
        elif "uint32" in declaration or "unsigned int" in declaration:
            scalar, dtype = "UInt32", "uint32"
        elif "64" in declaration or "long" in declaration:
            scalar, dtype = "Int64", "int64"
        else:
            scalar, dtype = "Int32", "int32"
        if pointer:
            kernel_parameters.append(
                f"{name}: UnsafePointer[mut=True, {scalar}, MutAnyOrigin]"
            )
            solve_parameters.append(f"{name}: DeviceBuffer[DType.{dtype}]")
        else:
            # Shape and indexing values are host-sized Ints in the public ABI.
            argument_scalar = scalar if scalar in {"Float32", "UInt32", "Int64"} else "Int"
            kernel_parameters.append(f"{name}: {argument_scalar}")
            solve_parameters.append(f"{name}: {argument_scalar}")
    return ", ".join(kernel_parameters), ", ".join(solve_parameters), ", ".join(arguments)


def _reduction_source(
    task_id: str,
    *,
    length: str,
    initial: str,
    contribution: str,
    reduction: str = "sum",
    result: str = "reduced",
) -> str:
    kernel_signature, solve_signature, arguments = _contract(task_id)
    update = (
        f"local = max(local, {contribution})"
        if reduction == "max"
        else f"local += {contribution}"
    )
    merge = (
        "local = max(local, partials[index])"
        if reduction == "max"
        else "local += partials[index]"
    )
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import exp

comptime BLOCK_SIZE = {BLOCK_SIZE}
comptime ITEMS_PER_THREAD = 4

def kernel({kernel_signature}, partials: UnsafePointer[mut=True, {"Int32" if "Int32" in initial else "Float32"}, MutAnyOrigin]):
    var lane = Int(thread_idx.x)
    var local = {initial}
    var first = Int(block_idx.x) * BLOCK_SIZE * ITEMS_PER_THREAD + lane
    for item in range(ITEMS_PER_THREAD):
        var index = first + item * BLOCK_SIZE
        if index < {length}:
            {update}
    var reduced = block.{reduction}[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        partials[Int(block_idx.x)] = reduced

def finish({kernel_signature}, partials: UnsafePointer[mut=True, {"Int32" if "Int32" in initial else "Float32"}, MutAnyOrigin], partial_count: Int):
    var lane = Int(thread_idx.x)
    var local = {initial}
    for index in range(lane, partial_count, BLOCK_SIZE):
        {merge}
    var reduced = block.{reduction}[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        output[0] = {result}

def solve({solve_signature}) raises:
    var partial_count = ({length} + BLOCK_SIZE * ITEMS_PER_THREAD - 1) // (BLOCK_SIZE * ITEMS_PER_THREAD)
    var partials = ctx.enqueue_create_buffer[DType.{"int32" if "Int32" in initial else "float32"}](partial_count)
    ctx.enqueue_function[kernel]({arguments}, partials, grid_dim=(partial_count, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[finish]({arguments}, partials, partial_count, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _histogram_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("histogram")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}
comptime ITEMS_PER_THREAD = 4

def kernel({kernel_signature}, partials: UnsafePointer[mut=True, Int32, MutAnyOrigin], input_blocks: Int):
    var tile = Int(block_idx.x) // bins
    var wanted_bin = Int(block_idx.x) % bins
    var lane = Int(thread_idx.x)
    var local = Int32(0)
    var first = tile * BLOCK_SIZE * ITEMS_PER_THREAD + lane
    for item in range(ITEMS_PER_THREAD):
        var index = first + item * BLOCK_SIZE
        if index < n and Int(x[index]) == wanted_bin:
            local += Int32(1)
    var count = block.sum[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        partials[tile * bins + wanted_bin] = count

def merge({kernel_signature}, partials: UnsafePointer[mut=True, Int32, MutAnyOrigin], input_blocks: Int):
    var wanted_bin = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var local = Int32(0)
    for tile in range(lane, input_blocks, BLOCK_SIZE):
        local += partials[tile * bins + wanted_bin]
    var count = block.sum[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        output[wanted_bin] = count

def solve({solve_signature}) raises:
    var input_blocks = (n + BLOCK_SIZE * ITEMS_PER_THREAD - 1) // (BLOCK_SIZE * ITEMS_PER_THREAD)
    var partials = ctx.enqueue_create_buffer[DType.int32](input_blocks * bins)
    ctx.enqueue_function[kernel]({arguments}, partials, input_blocks, grid_dim=(input_blocks * bins, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[merge]({arguments}, partials, input_blocks, grid_dim=(bins, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _indexed_sum_source(task_id: str, count: str, input_index: str) -> str:
    """Hierarchical Int32 reduction over a logical range."""
    kernel_signature, solve_signature, arguments = _contract(task_id)
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}
comptime ITEMS_PER_THREAD = 4

def kernel({kernel_signature}, partials: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    var lane = Int(thread_idx.x)
    var item_count = {count}
    var first = Int(block_idx.x) * BLOCK_SIZE * ITEMS_PER_THREAD + lane
    var local = Int32(0)
    for item in range(ITEMS_PER_THREAD):
        var linear = first + item * BLOCK_SIZE
        if linear < item_count:
            local += x[{input_index}]
    var total = block.sum[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        partials[Int(block_idx.x)] = total

def finish({kernel_signature}, partials: UnsafePointer[mut=True, Int32, MutAnyOrigin], partial_count: Int):
    var lane = Int(thread_idx.x)
    var local = Int32(0)
    for index in range(lane, partial_count, BLOCK_SIZE):
        local += partials[index]
    var total = block.sum[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        output[0] = total

def solve({solve_signature}) raises:
    var item_count = {count}
    var partial_count = (item_count + BLOCK_SIZE * ITEMS_PER_THREAD - 1) // (BLOCK_SIZE * ITEMS_PER_THREAD)
    var partials = ctx.enqueue_create_buffer[DType.int32](partial_count)
    ctx.enqueue_function[kernel]({arguments}, partials, grid_dim=(partial_count, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[finish]({arguments}, partials, partial_count, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _scan_source(task_id: str, *, exclusive: bool) -> str:
    kernel_signature, solve_signature, arguments = _contract(task_id)
    value = "prefix - item" if exclusive else "prefix"
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}, block_totals: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    # Phase 1: an inclusive scan inside each block. Invalid tail lanes
    # contribute zero but still participate in the collective.
    var lane = Int(thread_idx.x)
    var index = Int(block_idx.x) * BLOCK_SIZE + lane
    var item = Int32(0)
    if index < n:
        item = x[index]
    var prefix = block.prefix_sum[block_size=BLOCK_SIZE](item)
    if index < n:
        output[index] = {value}
    if lane == BLOCK_SIZE - 1:
        block_totals[Int(block_idx.x)] = prefix

def scan_block_totals(block_totals: UnsafePointer[mut=True, Int32, MutAnyOrigin], num_blocks: Int):
    # Phase 2 is intentionally serial over only O(n / BLOCK_SIZE) values. It
    # establishes cross-block offsets without pretending a grid-wide barrier
    # exists inside a kernel.
    if thread_idx.x == 0:
        var running = Int32(0)
        for block_index in range(num_blocks):
            var current = block_totals[block_index]
            block_totals[block_index] = running
            running += current

def add_block_offsets(output: UnsafePointer[mut=True, Int32, MutAnyOrigin], block_totals: UnsafePointer[mut=True, Int32, MutAnyOrigin], n: Int):
    # Phase 3 adds the exclusive offset of every preceding block.
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n:
        output[index] += block_totals[Int(block_idx.x)]

def solve({solve_signature}) raises:
    var num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    var block_totals = ctx.enqueue_create_buffer[DType.int32](num_blocks)
    ctx.enqueue_function[kernel]({arguments}, block_totals, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[scan_block_totals](block_totals, num_blocks, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    ctx.enqueue_function[add_block_offsets](output, block_totals, n, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    # Keep the scratch allocation alive until every queued consumer completes.
    ctx.synchronize()
'''


def _row_softmax_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("row_softmax")
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import exp

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    # One block owns a row. Every lane participates in both collectives.
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var row_start = row * cols
    var local_max = Float32.MIN_FINITE
    for col in range(lane, cols, BLOCK_SIZE):
        local_max = max(local_max, x[row_start + col])
    var row_max = block.max[block_size=BLOCK_SIZE](local_max)
    var local_sum = Float32(0.0)
    for col in range(lane, cols, BLOCK_SIZE):
        local_sum += exp(x[row_start + col] - row_max)
    var denominator = block.sum[block_size=BLOCK_SIZE](local_sum)
    for col in range(lane, cols, BLOCK_SIZE):
        output[row_start + col] = exp(x[row_start + col] - row_max) / denominator

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(rows, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _row_norm_source(task_id: str, *, rms: bool, residual: bool = False) -> str:
    kernel_signature, solve_signature, arguments = _contract(task_id)
    if rms:
        item = "x[index] + residual[index]" if residual else "x[index]"
        statistics = f'''    var local_square = Float32(0.0)
    for col in range(lane, cols, BLOCK_SIZE):
        var index = row_start + col
        var value = {item}
        local_square += value * value
    var square_sum = block.sum[block_size=BLOCK_SIZE](local_square)
    var inverse_scale = Float32(1.0) / sqrt(square_sum / Float32(cols) + eps)'''
        write = f'''        var index = row_start + col
        output[index] = ({item}) * inverse_scale'''
    else:
        statistics = '''    var local_sum = Float32(0.0)
    for col in range(lane, cols, BLOCK_SIZE):
        local_sum += x[row_start + col]
    var mean = block.sum[block_size=BLOCK_SIZE](local_sum) / Float32(cols)
    var local_square = Float32(0.0)
    for col in range(lane, cols, BLOCK_SIZE):
        var centered = x[row_start + col] - mean
        local_square += centered * centered
    var variance = block.sum[block_size=BLOCK_SIZE](local_square) / Float32(cols)
    var inverse_scale = Float32(1.0) / sqrt(variance + eps)'''
        write = '''        var index = row_start + col
        output[index] = (x[index] - mean) * inverse_scale'''
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import sqrt

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var row_start = row * cols
{statistics}
    for col in range(lane, cols, BLOCK_SIZE):
{write}

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(rows, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _categorical_nll_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("categorical_nll")
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import exp, log

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var row_start = row * cols
    var local_max = Float32.MIN_FINITE
    for col in range(lane, cols, BLOCK_SIZE):
        local_max = max(local_max, logits[row_start + col])
    var row_max = block.max[block_size=BLOCK_SIZE](local_max)
    var local_sum = Float32(0.0)
    for col in range(lane, cols, BLOCK_SIZE):
        local_sum += exp(logits[row_start + col] - row_max)
    var denominator = block.sum[block_size=BLOCK_SIZE](local_sum)
    if lane == 0:
        var target = Int(targets[row])
        output[row] = -(logits[row_start + target] - row_max - log(denominator))

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(rows, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _group_norm_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("channel_group_norm")
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import sqrt

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    # One block owns one (batch, group) reduction domain.
    var group_index = Int(block_idx.x)
    var batch_index = group_index // groups
    var group = group_index % groups
    var lane = Int(thread_idx.x)
    var channels_per_group = channels // groups
    var value_count = channels_per_group * spatial
    var local_sum = Float32(0.0)
    for offset in range(lane, value_count, BLOCK_SIZE):
        var channel = group * channels_per_group + offset // spatial
        var position = offset % spatial
        local_sum += x[(batch_index * channels + channel) * spatial + position]
    var mean = block.sum[block_size=BLOCK_SIZE](local_sum) / Float32(value_count)
    var local_square = Float32(0.0)
    for offset in range(lane, value_count, BLOCK_SIZE):
        var channel = group * channels_per_group + offset // spatial
        var position = offset % spatial
        var centered = x[(batch_index * channels + channel) * spatial + position] - mean
        local_square += centered * centered
    var variance = block.sum[block_size=BLOCK_SIZE](local_square) / Float32(value_count)
    var inverse_scale = Float32(1.0) / sqrt(variance + eps)
    for offset in range(lane, value_count, BLOCK_SIZE):
        var channel = group * channels_per_group + offset // spatial
        var position = offset % spatial
        var index = (batch_index * channels + channel) * spatial + position
        output[index] = (x[index] - mean) * inverse_scale * gamma[channel] + beta[channel]

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(batch * groups, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _parallel_source(task_id: str, *, work: str, body: str, imports: str = "") -> str:
    """Build a native one-work-item-per-output kernel without Python containers."""
    kernel_signature, solve_signature, arguments = _contract(task_id)
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
{imports}
comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var global_index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
{body}

def solve({solve_signature}) raises:
    var work_items = {work}
    var blocks = (work_items + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _radix_order_source(task_id: str, *, signed: bool, top_k: bool = False) -> str:
    """Stable 32-bit radix ordering with one prefix/scatter pipeline per bit."""
    _, solve_signature, _ = _contract(task_id)
    scalar = "Int32" if signed else "UInt32"
    dtype = "int32" if signed else "uint32"
    sign_flip = (
        "        key = key ^ UInt32(2147483648)\n" if signed else ""
    )
    key_load = (
        "        var key = bitcast[DType.uint32](source[index])\n"
        if signed
        else "        var key = source[index]\n"
    )
    output_stage = (
        '''def emit_topk(sorted_values: UnsafePointer[mut=True, Int32, MutAnyOrigin], output: UnsafePointer[mut=True, Int32, MutAnyOrigin], n: Int, k: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < k:
        output[index] = sorted_values[n - 1 - index]
'''
        if top_k
        else f'''def emit_ordered(sorted_values: UnsafePointer[mut=True, {scalar}, MutAnyOrigin], output: UnsafePointer[mut=True, {scalar}, MutAnyOrigin], n: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n:
        output[index] = sorted_values[index]
'''
    )
    final_launch = (
        "    ctx.enqueue_function[emit_topk](scratch_b, output, n, k, grid_dim=((k + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))"
        if top_k
        else "    ctx.enqueue_function[emit_ordered](scratch_b, output, n, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))"
    )
    input_name = "x"
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer, bitcast

comptime BLOCK_SIZE = {BLOCK_SIZE}

def classify(source: UnsafePointer[mut=True, {scalar}, MutAnyOrigin], flags: UnsafePointer[mut=True, Int32, MutAnyOrigin], prefixes: UnsafePointer[mut=True, Int32, MutAnyOrigin], block_zeros: UnsafePointer[mut=True, Int32, MutAnyOrigin], n: Int, bit_index: Int):
    var lane = Int(thread_idx.x)
    var index = Int(block_idx.x) * BLOCK_SIZE + lane
    var is_zero = Int32(0)
    if index < n:
{key_load}{sign_flip}        is_zero = Int32(1) if (key & UInt32(Int(1) << bit_index)) == UInt32(0) else Int32(0)
        flags[index] = is_zero
    var inclusive = block.prefix_sum[block_size=BLOCK_SIZE](is_zero)
    if index < n:
        prefixes[index] = inclusive - is_zero
    if lane == BLOCK_SIZE - 1:
        block_zeros[Int(block_idx.x)] = inclusive

def scan_block_counts(block_zeros: UnsafePointer[mut=True, Int32, MutAnyOrigin], block_offsets: UnsafePointer[mut=True, Int32, MutAnyOrigin], total_zeros: UnsafePointer[mut=True, Int32, MutAnyOrigin], num_blocks: Int):
    if Int(thread_idx.x) == 0:
        var running = Int32(0)
        for block_index in range(num_blocks):
            block_offsets[block_index] = running
            running += block_zeros[block_index]
        total_zeros[0] = running

def kernel(source: UnsafePointer[mut=True, {scalar}, MutAnyOrigin], destination: UnsafePointer[mut=True, {scalar}, MutAnyOrigin], flags: UnsafePointer[mut=True, Int32, MutAnyOrigin], prefixes: UnsafePointer[mut=True, Int32, MutAnyOrigin], block_offsets: UnsafePointer[mut=True, Int32, MutAnyOrigin], total_zeros: UnsafePointer[mut=True, Int32, MutAnyOrigin], n: Int):
    # Scatter the zero-bit partition before the one-bit partition, preserving
    # input order inside each partition so later bit passes remain stable.
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n:
        var zeros_before = block_offsets[Int(block_idx.x)] + prefixes[index]
        var destination_index = Int(zeros_before)
        if flags[index] == Int32(0):
            destination_index = Int(total_zeros[0]) + index - Int(zeros_before)
        destination[destination_index] = source[index]

{output_stage}
def solve({solve_signature}) raises:
    var num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    var scratch_a = ctx.enqueue_create_buffer[DType.{dtype}](n)
    var scratch_b = ctx.enqueue_create_buffer[DType.{dtype}](n)
    var flags = ctx.enqueue_create_buffer[DType.int32](n)
    var prefixes = ctx.enqueue_create_buffer[DType.int32](n)
    var block_zeros = ctx.enqueue_create_buffer[DType.int32](num_blocks)
    var block_offsets = ctx.enqueue_create_buffer[DType.int32](num_blocks)
    var total_zeros = ctx.enqueue_create_buffer[DType.int32](1)

    ctx.enqueue_function[classify]({input_name}, flags, prefixes, block_zeros, n, 0, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[scan_block_counts](block_zeros, block_offsets, total_zeros, num_blocks, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    ctx.enqueue_function[kernel]({input_name}, scratch_a, flags, prefixes, block_offsets, total_zeros, n, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    for bit_index in range(1, 32):
        if bit_index % 2 == 1:
            ctx.enqueue_function[classify](scratch_a, flags, prefixes, block_zeros, n, bit_index, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
            ctx.enqueue_function[scan_block_counts](block_zeros, block_offsets, total_zeros, num_blocks, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
            ctx.enqueue_function[kernel](scratch_a, scratch_b, flags, prefixes, block_offsets, total_zeros, n, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        else:
            ctx.enqueue_function[classify](scratch_b, flags, prefixes, block_zeros, n, bit_index, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
            ctx.enqueue_function[scan_block_counts](block_zeros, block_offsets, total_zeros, num_blocks, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
            ctx.enqueue_function[kernel](scratch_b, scratch_a, flags, prefixes, block_offsets, total_zeros, n, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
{final_launch}
    ctx.synchronize()
'''


def _native_failure_family_sources() -> dict[str, str]:
    """Authored replacements for constructs rejected by the native MAX toolchain."""
    values: dict[str, str] = {}
    values["tanh_kernel"] = _parallel_source(
        "tanh_kernel",
        work="n",
        imports="from std.math import exp",
        body='''    if global_index < n:
        # Avoid the PTX tanh instruction unavailable to this image's assembler.
        var value = x[global_index]
        var magnitude = exp(-Float32(2.0) * abs(value))
        var result = (Float32(1.0) - magnitude) / (Float32(1.0) + magnitude)
        if value < Float32(0.0):
            result = -result
        output[global_index] = result''',
    )
    values["gelu_kernel"] = _parallel_source(
        "gelu_kernel",
        work="n",
        imports="from std.math import exp",
        body='''    if global_index < n:
        var value = x[global_index]
        var argument = Float32(0.7978845608028654) * (value + Float32(0.044715) * value * value * value)
        var magnitude = exp(-Float32(2.0) * abs(argument))
        var tanh_value = (Float32(1.0) - magnitude) / (Float32(1.0) + magnitude)
        if argument < Float32(0.0):
            tanh_value = -tanh_value
        output[global_index] = Float32(0.5) * value * (Float32(1.0) + tanh_value)''',
    )
    values["geglu_gate"] = _parallel_source(
        "geglu_gate",
        work="n",
        imports="from std.math import exp",
        body='''    if global_index < n:
        # Keep the scalar name distinct from the second input buffer.
        var gate_value = gate[global_index]
        var argument = Float32(0.7978845608028654) * (gate_value + Float32(0.044715) * gate_value * gate_value * gate_value)
        var magnitude = exp(-Float32(2.0) * abs(argument))
        var tanh_value = (Float32(1.0) - magnitude) / (Float32(1.0) + magnitude)
        if argument < Float32(0.0):
            tanh_value = -tanh_value
        output[global_index] = Float32(0.5) * gate_value * (Float32(1.0) + tanh_value) * value[global_index]''',
    )
    values["rgb_grayscale"] = _parallel_source(
        "rgb_grayscale",
        work="pixels",
        body='''    if global_index < pixels:
        var base = 3 * global_index
        var red = Float32(rgb[base])
        var green = Float32(rgb[base + 1])
        var blue = Float32(rgb[base + 2])
        output[global_index] = Float32(0.299) * red + Float32(0.587) * green + Float32(0.114) * blue''',
    )
    values["iterated_hash"] = _parallel_source(
        "iterated_hash",
        work="n",
        body='''    if global_index < n:
        # UInt32 arithmetic provides the intended modulo-2^32 wraparound.
        var state = UInt32(seeds[global_index])
        for _ in range(rounds):
            state = state * UInt32(1664525) + UInt32(1013904223)
        output[global_index] = state''',
    )
    values["affine_projection"] = _parallel_source(
        "affine_projection",
        work="batch * outputs",
        body='''    if global_index < batch * outputs:
        var batch_index = global_index // outputs
        var output_feature = global_index % outputs
        var total = bias[output_feature]
        for feature in range(inputs):
            total += x[batch_index * inputs + feature] * weight[output_feature * inputs + feature]
        output[global_index] = total''',
    )
    values["int8_matmul"] = _parallel_source(
        "int8_matmul",
        work="m * n",
        body='''    if global_index < m * n:
        var row = global_index // n
        var col = global_index % n
        var accumulator = Int32(0)
        for inner in range(k):
            accumulator += a[row * k + inner] * b[inner * n + col]
        output[global_index] = Float32(accumulator) * scale_a * scale_b''',
    )
    values["int4_weight_matmul"] = _parallel_source(
        "int4_weight_matmul",
        work="m * n",
        body='''    if global_index < m * n:
        var row = global_index // n
        var col = global_index % n
        var total = Float32(0.0)
        for inner in range(k):
            var weight_index = inner * n + col
            var packed_byte = packed[weight_index // 2]
            var shift = Int32(4 * (weight_index % 2))
            var nibble = (packed_byte >> shift) & Int32(15)
            var signed_weight = nibble - Int32(16) if nibble >= Int32(8) else nibble
            total += activations[row * k + inner] * Float32(signed_weight)
        output[global_index] = total * scale''',
    )
    values["groupwise_dequant"] = _parallel_source(
        "groupwise_dequant",
        work="n",
        body='''    if global_index < n:
        var group = global_index // group_size
        output[global_index] = Float32(values[global_index] - zeros[group]) * scales[group]''',
    )
    for task_id, points_name, centers_name, work in (
        ("kmeans_assignment", "points", "centers", "points_count"),
        ("nearest_point", "queries", "references", "queries_count"),
    ):
        point_count = "points_count" if task_id == "kmeans_assignment" else "queries_count"
        center_count = "centers_count" if task_id == "kmeans_assignment" else "references_count"
        values[task_id] = _parallel_source(
            task_id,
            work=work,
            body=f'''    if global_index < {point_count}:
        var best_index = Int32(0)
        var best_distance = Float32.MAX_FINITE
        for candidate in range({center_count}):
            var distance = Float32(0.0)
            for feature in range(dim):
                var delta = {points_name}[global_index * dim + feature] - {centers_name}[candidate * dim + feature]
                distance += delta * delta
            if distance < best_distance:
                best_index = Int32(candidate)
                best_distance = distance
        output[global_index] = best_index''',
        )
    values["rotary_pairs"] = _parallel_source(
        "rotary_pairs",
        work="seq * (dim // 2)",
        imports="from std.math import cos, exp, log, sin",
        body='''    var pairs = dim // 2
    if global_index < seq * pairs:
        var position = global_index // pairs
        var pair = global_index % pairs
        var exponent = Float32(2 * pair) / Float32(dim)
        var angle = Float32(position) / exp(log(Float32(10000.0)) * exponent)
        var cosine = cos(angle)
        var sine = sin(angle)
        var index = position * dim + 2 * pair
        var left = x[index]
        var right = x[index + 1]
        output[index] = left * cosine - right * sine
        output[index + 1] = left * sine + right * cosine''',
    )

    for task_id, count, offset in (
        (
            "range_sum_2d",
            "(row1 - row0) * (col1 - col0)",
            "(row0 + linear // (col1 - col0)) * cols + col0 + linear % (col1 - col0)",
        ),
        (
            "range_sum_3d",
            "(z1 - z0) * (row1 - row0) * (col1 - col0)",
            "((z0 + linear // ((row1 - row0) * (col1 - col0))) * rows + row0 + (linear // (col1 - col0)) % (row1 - row0)) * cols + col0 + linear % (col1 - col0)",
        ),
    ):
        kernel_signature, solve_signature, arguments = _contract(task_id)
        values[task_id] = f'''from std.gpu import thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var lane = Int(thread_idx.x)
    var item_count = {count}
    var local = Int32(0)
    for linear in range(lane, item_count, BLOCK_SIZE):
        local += x[{offset}]
    var total = block.sum[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        output[0] = total

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''

    kernel_signature, solve_signature, arguments = _contract("decimal_digit_adder")
    values["decimal_digit_adder"] = f'''from std.gpu import thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    # Carry propagation is inherently ordered; one lane owns the digit chain.
    if Int(thread_idx.x) == 0:
        var carry = Int32(0)
        for digit in range(n):
            var total = a[digit] + b[digit] + carry
            output[digit] = total % Int32(10)
            carry = total // Int32(10)
        output[n] = carry

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''

    kernel_signature, solve_signature, arguments = _contract("dft2d")
    values["dft2d"] = f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import cos, sin

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var frequency = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if frequency < rows * cols:
        var frequency_row = frequency // cols
        var frequency_col = frequency % cols
        var real_total = Float64(0.0)
        var imag_total = Float64(0.0)
        for input_row in range(rows):
            for input_col in range(cols):
                var phase = Float32(frequency_row * input_row) / Float32(rows) + Float32(frequency_col * input_col) / Float32(cols)
                var angle = -Float32(2.0) * Float32(3.14159265358979323846) * phase
                var cosine = cos(angle)
                var sine = sin(angle)
                # Exact cardinal roots prevent large inputs amplifying tiny
                # Float32 trig residuals into false nonzero coefficients.
                if abs(cosine) < Float32(0.000001):
                    cosine = Float32(0.0)
                elif abs(cosine - Float32(1.0)) < Float32(0.000001):
                    cosine = Float32(1.0)
                elif abs(cosine + Float32(1.0)) < Float32(0.000001):
                    cosine = Float32(-1.0)
                if abs(sine) < Float32(0.000001):
                    sine = Float32(0.0)
                elif abs(sine - Float32(1.0)) < Float32(0.000001):
                    sine = Float32(1.0)
                elif abs(sine + Float32(1.0)) < Float32(0.000001):
                    sine = Float32(-1.0)
                var input_index = input_row * cols + input_col
                real_total += Float64(real[input_index]) * Float64(cosine) - Float64(imag[input_index]) * Float64(sine)
                imag_total += Float64(real[input_index]) * Float64(sine) + Float64(imag[input_index]) * Float64(cosine)
        out_real[frequency] = Float32(real_total)
        out_imag[frequency] = Float32(imag_total)

def solve({solve_signature}) raises:
    var work_items = rows * cols
    ctx.enqueue_function[kernel]({arguments}, grid_dim=((work_items + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''
    return values


def _simple_native_sources() -> dict[str, str]:
    """Container-free kernels for independent or modest serial-per-item work."""
    values: dict[str, str] = {}
    values["merge_sorted_buffers"] = _parallel_source(
        "merge_sorted_buffers",
        work="m + n",
        body='''    if global_index < m + n:
        # Merge-path finds the stable A/B partition on this output diagonal.
        var low = max(0, global_index - n)
        var high = min(global_index, m)
        while low < high:
            var a_count = (low + high) // 2
            var b_count = global_index - a_count
            if b_count > 0 and a_count < m and b[b_count - 1] >= a[a_count]:
                low = a_count + 1
            else:
                high = a_count
        var a_count = low
        var b_count = global_index - a_count
        if a_count < m and (b_count >= n or a[a_count] <= b[b_count]):
            output[global_index] = a[a_count]
        else:
            output[global_index] = b[b_count]''',
    )
    values["max_pool2d"] = _parallel_source(
        "max_pool2d",
        work="out_rows * out_cols",
        body='''    if global_index < out_rows * out_cols:
        var row = global_index // out_cols
        var col = global_index % out_cols
        var input_start = 2 * row * cols + 2 * col
        var result = max(x[input_start], x[input_start + 1])
        result = max(result, x[input_start + cols])
        result = max(result, x[input_start + cols + 1])
        output[global_index] = result''',
    )
    values["segmented_exclusive_scan"] = _parallel_source(
        "segmented_exclusive_scan",
        work="n",
        body='''    if global_index < n:
        var begin = global_index
        while begin > 0 and starts[begin] == 0:
            begin -= 1
        var total = Int32(0)
        for index in range(begin, global_index):
            total += values[index]
        output[global_index] = total''',
    )
    values["flocking_step"] = _parallel_source(
        "flocking_step",
        work="n",
        body='''    if global_index < n:
        var x_position = positions[2 * global_index]
        var y_position = positions[2 * global_index + 1]
        var x_velocity = velocities[2 * global_index]
        var y_velocity = velocities[2 * global_index + 1]
        var center_x = Float32(0.0)
        var center_y = Float32(0.0)
        var align_x = Float32(0.0)
        var align_y = Float32(0.0)
        var separation_x = Float32(0.0)
        var separation_y = Float32(0.0)
        var neighbors = Int(0)
        for other in range(n):
            if other != global_index:
                var dx = positions[2 * other] - x_position
                var dy = positions[2 * other + 1] - y_position
                if dx * dx + dy * dy <= radius * radius:
                    center_x += positions[2 * other]
                    center_y += positions[2 * other + 1]
                    align_x += velocities[2 * other]
                    align_y += velocities[2 * other + 1]
                    separation_x += x_position - positions[2 * other]
                    separation_y += y_position - positions[2 * other + 1]
                    neighbors += 1
        if neighbors > 0:
            var inverse_count = Float32(1.0) / Float32(neighbors)
            center_x *= inverse_count
            center_y *= inverse_count
            align_x *= inverse_count
            align_y *= inverse_count
            x_velocity += Float32(0.1) * (center_x - x_position) + Float32(0.1) * (align_x - x_velocity) + Float32(0.05) * separation_x
            y_velocity += Float32(0.1) * (center_y - y_position) + Float32(0.1) * (align_y - y_velocity) + Float32(0.05) * separation_y
        output[2 * global_index] = x_velocity
        output[2 * global_index + 1] = y_velocity''',
    )
    values["nucleus_filter"] = _parallel_source(
        "nucleus_filter",
        work="n",
        body='''    if global_index < n:
        # Stable rank without a device-side Python sort or dynamic set.
        var cumulative_before = Float32(0.0)
        for other in range(n):
            if probabilities[other] > probabilities[global_index] or (probabilities[other] == probabilities[global_index] and other < global_index):
                cumulative_before += probabilities[other]
        output[global_index] = probabilities[global_index] if cumulative_before < threshold else Float32(0.0)''',
    )
    values["gae_reverse_scan"] = _parallel_source(
        "gae_reverse_scan",
        work="batch",
        body='''    if global_index < batch:
        var advantage = Float32(0.0)
        for offset in range(length):
            var step = length - 1 - offset
            var reward_index = global_index * length + step
            var value_index = global_index * (length + 1) + step
            var delta = rewards[reward_index] + gamma * values[value_index + 1] - values[value_index]
            advantage = delta + gamma * lam * advantage
            output[reward_index] = advantage''',
    )
    values["low_rank_adapter"] = _lora_source()
    return values


def _bfs_edge_relaxation_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("bfs_edge_relaxation")
    return f'''from std.atomic import Atomic
from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var edge = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if edge < edges_count:
        var source = Int(edges[2 * edge])
        var target = Int(edges[2 * edge + 1])
        var candidate = previous[source] + Int32(1)
        if previous[source] < infinity:
            var observed = distances[target]
            while candidate < observed:
                var expected = observed
                if Atomic[DType.int32].compare_exchange(distances + target, expected, candidate):
                    break
                observed = expected

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=((edges_count + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _segmented_scan_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("segmented_exclusive_scan")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}, tails: UnsafePointer[mut=True, Int32, MutAnyOrigin], first_heads: UnsafePointer[mut=True, Int32, MutAnyOrigin], has_heads: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    # One lane owns each contiguous tile; tiles run concurrently.
    if Int(thread_idx.x) == 0:
        var block_index = Int(block_idx.x)
        var begin = block_index * BLOCK_SIZE
        var end = min(n, begin + BLOCK_SIZE)
        var running = Int32(0)
        var first_head = BLOCK_SIZE
        var saw_head = Int32(0)
        for index in range(begin, end):
            if starts[index] != 0:
                if saw_head == 0:
                    first_head = index - begin
                saw_head = Int32(1)
                running = Int32(0)
            output[index] = running
            running += values[index]
        tails[block_index] = running
        first_heads[block_index] = Int32(first_head)
        has_heads[block_index] = saw_head

def scan_tiles(tails: UnsafePointer[mut=True, Int32, MutAnyOrigin], has_heads: UnsafePointer[mut=True, Int32, MutAnyOrigin], offsets: UnsafePointer[mut=True, Int32, MutAnyOrigin], block_count: Int):
    if Int(thread_idx.x) == 0:
        var carry = Int32(0)
        for block_index in range(block_count):
            offsets[block_index] = carry
            if has_heads[block_index] != 0:
                carry = tails[block_index]
            else:
                carry += tails[block_index]

def add_offsets({kernel_signature}, first_heads: UnsafePointer[mut=True, Int32, MutAnyOrigin], offsets: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n:
        var block_index = index // BLOCK_SIZE
        if index - block_index * BLOCK_SIZE < Int(first_heads[block_index]):
            output[index] += offsets[block_index]

def solve({solve_signature}) raises:
    var block_count = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    var tails = ctx.enqueue_create_buffer[DType.int32](block_count)
    var first_heads = ctx.enqueue_create_buffer[DType.int32](block_count)
    var has_heads = ctx.enqueue_create_buffer[DType.int32](block_count)
    var offsets = ctx.enqueue_create_buffer[DType.int32](block_count)
    ctx.enqueue_function[kernel]({arguments}, tails, first_heads, has_heads, grid_dim=(block_count, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[scan_tiles](tails, has_heads, offsets, block_count, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[add_offsets]({arguments}, first_heads, offsets, grid_dim=(block_count, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _nucleus_filter_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("nucleus_filter")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}, sorted_values: UnsafePointer[mut=True, Float32, MutAnyOrigin], sorted_indices: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n:
        sorted_values[index] = probabilities[index]
        sorted_indices[index] = Int32(index)

def merge(source_values: UnsafePointer[mut=True, Float32, MutAnyOrigin], source_indices: UnsafePointer[mut=True, Int32, MutAnyOrigin], target_values: UnsafePointer[mut=True, Float32, MutAnyOrigin], target_indices: UnsafePointer[mut=True, Int32, MutAnyOrigin], n: Int, width: Int):
    var run = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    var begin = run * 2 * width
    if begin < n:
        var middle = min(n, begin + width)
        var end = min(n, begin + 2 * width)
        var left = begin
        var right = middle
        for destination in range(begin, end):
            var take_left = right >= end
            if left < middle and right < end:
                take_left = source_values[left] > source_values[right] or (source_values[left] == source_values[right] and source_indices[left] < source_indices[right])
            if take_left:
                target_values[destination] = source_values[left]
                target_indices[destination] = source_indices[left]
                left += 1
            else:
                target_values[destination] = source_values[right]
                target_indices[destination] = source_indices[right]
                right += 1

def prefix(sorted_values: UnsafePointer[mut=True, Float32, MutAnyOrigin], cumulative_before: UnsafePointer[mut=True, Float32, MutAnyOrigin], n: Int):
    if Int(thread_idx.x) == 0:
        var running = Float32(0.0)
        for index in range(n):
            cumulative_before[index] = running
            running += sorted_values[index]

def scatter({kernel_signature}, sorted_values: UnsafePointer[mut=True, Float32, MutAnyOrigin], sorted_indices: UnsafePointer[mut=True, Int32, MutAnyOrigin], cumulative_before: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var rank = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if rank < n:
        var original = Int(sorted_indices[rank])
        output[original] = sorted_values[rank] if cumulative_before[rank] < threshold else Float32(0.0)

def solve({solve_signature}) raises:
    var values_a = ctx.enqueue_create_buffer[DType.float32](n)
    var values_b = ctx.enqueue_create_buffer[DType.float32](n)
    var indices_a = ctx.enqueue_create_buffer[DType.int32](n)
    var indices_b = ctx.enqueue_create_buffer[DType.int32](n)
    var cumulative_before = ctx.enqueue_create_buffer[DType.float32](n)
    var blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[kernel]({arguments}, values_a, indices_a, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    var width = 1
    var source_is_a = True
    while width < n:
        var runs = (n + 2 * width - 1) // (2 * width)
        if source_is_a:
            ctx.enqueue_function[merge](values_a, indices_a, values_b, indices_b, n, width, grid_dim=((runs + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        else:
            ctx.enqueue_function[merge](values_b, indices_b, values_a, indices_a, n, width, grid_dim=((runs + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        source_is_a = not source_is_a
        width *= 2
    if source_is_a:
        ctx.enqueue_function[prefix](values_a, cumulative_before, n, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        ctx.enqueue_function[scatter]({arguments}, values_a, indices_a, cumulative_before, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    else:
        ctx.enqueue_function[prefix](values_b, cumulative_before, n, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        ctx.enqueue_function[scatter]({arguments}, values_b, indices_b, cumulative_before, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _affine_scan_source(task_id: str) -> str:
    kernel_signature, solve_signature, arguments = _contract(task_id)
    if task_id == "linear_recurrence":
        imports = ""
        physical = "logical"
        pair_a = "a[physical]"
        pair_b = "x[physical]"
    elif task_id == "selective_state_scan":
        imports = "from std.math import exp\n"
        physical = "logical"
        pair_a = "exp(-delta[physical])"
        pair_b = "(Float32(1.0) - transition) * x[physical]"
    elif task_id == "gae_reverse_scan":
        imports = ""
        physical = "batch_index * length + length - 1 - step"
        pair_a = "gamma * lam"
        pair_b = "rewards[physical] + gamma * values[batch_index * (length + 1) + length - step] - values[batch_index * (length + 1) + length - 1 - step]"
    else:
        raise KeyError(task_id)
    transition_line = (
        f"        var transition = {pair_a}\n" if task_id == "selective_state_scan" else ""
    )
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
{imports}
comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}, scan_a: UnsafePointer[mut=True, Float32, MutAnyOrigin], scan_b: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var logical = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if logical < batch * length:
        var batch_index = logical // length
        var step = logical % length
        var physical = {physical}
{transition_line}        scan_a[logical] = {pair_a}
        scan_b[logical] = {pair_b}

def combine(source_a: UnsafePointer[mut=True, Float32, MutAnyOrigin], source_b: UnsafePointer[mut=True, Float32, MutAnyOrigin], target_a: UnsafePointer[mut=True, Float32, MutAnyOrigin], target_b: UnsafePointer[mut=True, Float32, MutAnyOrigin], batch: Int, length: Int, offset: Int):
    var logical = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if logical < batch * length:
        var step = logical % length
        var current_a = source_a[logical]
        var current_b = source_b[logical]
        if step >= offset:
            var previous = logical - offset
            target_a[logical] = current_a * source_a[previous]
            target_b[logical] = current_a * source_b[previous] + current_b
        else:
            target_a[logical] = current_a
            target_b[logical] = current_b

def emit({kernel_signature}, scan_b: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var logical = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if logical < batch * length:
        var batch_index = logical // length
        var step = logical % length
        var physical = {physical}
        output[physical] = scan_b[logical]

def solve({solve_signature}) raises:
    var count = batch * length
    var blocks = (count + BLOCK_SIZE - 1) // BLOCK_SIZE
    var a_a = ctx.enqueue_create_buffer[DType.float32](count)
    var b_a = ctx.enqueue_create_buffer[DType.float32](count)
    var a_b = ctx.enqueue_create_buffer[DType.float32](count)
    var b_b = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_function[kernel]({arguments}, a_a, b_a, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    var offset = 1
    var source_is_a = True
    while offset < length:
        if source_is_a:
            ctx.enqueue_function[combine](a_a, b_a, a_b, b_b, batch, length, offset, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        else:
            ctx.enqueue_function[combine](a_b, b_b, a_a, b_a, batch, length, offset, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        source_is_a = not source_is_a
        offset *= 2
    if source_is_a:
        ctx.enqueue_function[emit]({arguments}, b_a, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    else:
        ctx.enqueue_function[emit]({arguments}, b_b, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _block_statistics_sources() -> dict[str, str]:
    values: dict[str, str] = {}
    kernel_signature, solve_signature, arguments = _contract("least_squares_fit")
    values["least_squares_fit"] = f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}
comptime ITEMS_PER_THREAD = 4

def kernel({kernel_signature}, partials: UnsafePointer[mut=True, Float32, MutAnyOrigin], partial_count: Int):
    var lane = Int(thread_idx.x)
    var sum_x = Float32(0.0)
    var sum_y = Float32(0.0)
    var sum_xx = Float32(0.0)
    var sum_xy = Float32(0.0)
    var first = Int(block_idx.x) * BLOCK_SIZE * ITEMS_PER_THREAD + lane
    for item in range(ITEMS_PER_THREAD):
        var index = first + item * BLOCK_SIZE
        if index < n:
            var x_value = x[index]
            var y_value = y[index]
            sum_x += x_value
            sum_y += y_value
            sum_xx += x_value * x_value
            sum_xy += x_value * y_value
    sum_x = block.sum[block_size=BLOCK_SIZE](sum_x)
    sum_y = block.sum[block_size=BLOCK_SIZE](sum_y)
    sum_xx = block.sum[block_size=BLOCK_SIZE](sum_xx)
    sum_xy = block.sum[block_size=BLOCK_SIZE](sum_xy)
    if lane == 0:
        var base = Int(block_idx.x) * 4
        partials[base] = sum_x
        partials[base + 1] = sum_y
        partials[base + 2] = sum_xx
        partials[base + 3] = sum_xy

def finish({kernel_signature}, partials: UnsafePointer[mut=True, Float32, MutAnyOrigin], partial_count: Int):
    var lane = Int(thread_idx.x)
    var sum_x = Float32(0.0)
    var sum_y = Float32(0.0)
    var sum_xx = Float32(0.0)
    var sum_xy = Float32(0.0)
    for partial in range(lane, partial_count, BLOCK_SIZE):
        var base = partial * 4
        sum_x += partials[base]
        sum_y += partials[base + 1]
        sum_xx += partials[base + 2]
        sum_xy += partials[base + 3]
    sum_x = block.sum[block_size=BLOCK_SIZE](sum_x)
    sum_y = block.sum[block_size=BLOCK_SIZE](sum_y)
    sum_xx = block.sum[block_size=BLOCK_SIZE](sum_xx)
    sum_xy = block.sum[block_size=BLOCK_SIZE](sum_xy)
    if lane == 0:
        var numerator = sum_xy - sum_x * sum_y / Float32(n)
        var denominator = sum_xx - sum_x * sum_x / Float32(n)
        var slope = numerator / denominator
        output[0] = slope
        output[1] = (sum_y - slope * sum_x) / Float32(n)

def solve({solve_signature}) raises:
    var partial_count = (n + BLOCK_SIZE * ITEMS_PER_THREAD - 1) // (BLOCK_SIZE * ITEMS_PER_THREAD)
    var partials = ctx.enqueue_create_buffer[DType.float32](4 * partial_count)
    ctx.enqueue_function[kernel]({arguments}, partials, partial_count, grid_dim=(partial_count, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[finish]({arguments}, partials, partial_count, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''

    kernel_signature, solve_signature, arguments = _contract("feature_batch_norm")
    values["feature_batch_norm"] = f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import sqrt

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var col = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var local_sum = Float32(0.0)
    for row in range(lane, rows, BLOCK_SIZE):
        local_sum += x[row * cols + col]
    var mean = block.sum[block_size=BLOCK_SIZE](local_sum) / Float32(rows)
    var local_square = Float32(0.0)
    for row in range(lane, rows, BLOCK_SIZE):
        var centered = x[row * cols + col] - mean
        local_square += centered * centered
    var variance = block.sum[block_size=BLOCK_SIZE](local_square) / Float32(rows)
    var inverse_scale = Float32(1.0) / sqrt(variance + eps)
    for row in range(lane, rows, BLOCK_SIZE):
        var index = row * cols + col
        output[index] = (x[index] - mean) * inverse_scale * gamma[col] + beta[col]

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(cols, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''

    kernel_signature, solve_signature, arguments = _contract("group_relative_objective")
    values["group_relative_objective"] = f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import exp, sqrt

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var group = Int(block_idx.x)
    var lane = Int(thread_idx.x)
    var start = group * width
    var local_sum = Float32(0.0)
    for item in range(lane, width, BLOCK_SIZE):
        local_sum += rewards[start + item]
    var mean = block.sum[block_size=BLOCK_SIZE](local_sum) / Float32(width)
    var local_square = Float32(0.0)
    for item in range(lane, width, BLOCK_SIZE):
        var centered = rewards[start + item] - mean
        local_square += centered * centered
    var variance = block.sum[block_size=BLOCK_SIZE](local_square) / Float32(width)
    var inverse_scale = Float32(1.0) / sqrt(variance + eps)
    for item in range(lane, width, BLOCK_SIZE):
        var index = start + item
        var ratio = exp(new_logp[index] - old_logp[index])
        output[index] = -ratio * (rewards[index] - mean) * inverse_scale

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(groups, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''

    kernel_signature, solve_signature, arguments = _contract("range_sum_1d")
    values["range_sum_1d"] = f'''from std.gpu import thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var lane = Int(thread_idx.x)
    var local = Int32(0)
    for index in range(start + lane, end, BLOCK_SIZE):
        local += x[index]
    var total = block.sum[block_size=BLOCK_SIZE, broadcast=False](local)
    if lane == 0:
        output[0] = total

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''

    kernel_signature, solve_signature, arguments = _contract("fixed_window_max_sum")
    values["fixed_window_max_sum"] = f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}
comptime ITEMS_PER_THREAD = 4

def build_prefix({kernel_signature}, prefix: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    if Int(thread_idx.x) == 0:
        prefix[0] = Int32(0)
        for index in range(n):
            prefix[index + 1] = prefix[index] + x[index]

def kernel({kernel_signature}, prefix: UnsafePointer[mut=True, Int32, MutAnyOrigin], partials: UnsafePointer[mut=True, Int32, MutAnyOrigin], window_count: Int):
    var lane = Int(thread_idx.x)
    var local_max = Int32(-2147483648)
    var first = Int(block_idx.x) * BLOCK_SIZE * ITEMS_PER_THREAD + lane
    for item in range(ITEMS_PER_THREAD):
        var start = first + item * BLOCK_SIZE
        if start < window_count:
            local_max = max(local_max, prefix[start + width] - prefix[start])
    var result = block.max[block_size=BLOCK_SIZE, broadcast=False](local_max)
    if lane == 0:
        partials[Int(block_idx.x)] = result

def finish({kernel_signature}, partials: UnsafePointer[mut=True, Int32, MutAnyOrigin], partial_count: Int):
    var lane = Int(thread_idx.x)
    var local_max = Int32(-2147483648)
    for index in range(lane, partial_count, BLOCK_SIZE):
        local_max = max(local_max, partials[index])
    var result = block.max[block_size=BLOCK_SIZE, broadcast=False](local_max)
    if lane == 0:
        output[0] = Float32(result)

def solve({solve_signature}) raises:
    var window_count = n - width + 1
    var partial_count = (window_count + BLOCK_SIZE * ITEMS_PER_THREAD - 1) // (BLOCK_SIZE * ITEMS_PER_THREAD)
    var prefix = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var partials = ctx.enqueue_create_buffer[DType.int32](partial_count)
    ctx.enqueue_function[build_prefix]({arguments}, prefix, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[kernel]({arguments}, prefix, partials, window_count, grid_dim=(partial_count, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[finish]({arguments}, partials, partial_count, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''
    return values


def _lora_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("low_rank_adapter")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def project_low(x: UnsafePointer[mut=True, Float32, MutAnyOrigin], a: UnsafePointer[mut=True, Float32, MutAnyOrigin], low: UnsafePointer[mut=True, Float32, MutAnyOrigin], batch: Int, inputs: Int, rank: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < batch * rank:
        var batch_index = index // rank
        var rank_index = index % rank
        var value = Float32(0.0)
        for feature in range(inputs):
            value += x[batch_index * inputs + feature] * a[rank_index * inputs + feature]
        low[index] = value

def kernel({kernel_signature}, low: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < batch * outputs:
        var batch_index = index // outputs
        var output_index = index % outputs
        var base_value = Float32(0.0)
        for feature in range(inputs):
            base_value += x[batch_index * inputs + feature] * base[output_index * inputs + feature]
        var adapter = Float32(0.0)
        for rank_index in range(rank):
            adapter += low[batch_index * rank + rank_index] * b[output_index * rank + rank_index]
        output[index] = base_value + alpha / Float32(rank) * adapter

def solve({solve_signature}) raises:
    var low = ctx.enqueue_create_buffer[DType.float32](batch * rank)
    ctx.enqueue_function[project_low](x, a, low, batch, inputs, rank, grid_dim=((batch * rank + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[kernel]({arguments}, low, grid_dim=((batch * outputs + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _attention_source(task_id: str, kind: str) -> str:
    """Build one cooperative streaming-softmax CTA per output row/tile."""
    kernel_signature, solve_signature, arguments = _contract(task_id)
    if kind == "dense":
        domain_count, key_count, feature_count = "seq", "seq", "value_dim"
        derive = "    var query_index = domain"
        q_index = "query_index * dim + d"
        k_index = "key_index * dim + d"
        v_index = "key_index * value_dim + feature"
        key_setup = "    var active_keys = seq"
        key_map = "        var key_index = key_slot"
        bias = ""
    elif kind == "causal":
        domain_count, key_count, feature_count = "seq", "seq", "value_dim"
        derive = "    var query_index = domain"
        q_index = "query_index * dim + d"
        k_index = "key_index * dim + d"
        v_index = "key_index * value_dim + feature"
        key_setup = "    var active_keys = query_index + 1"
        key_map = "        var key_index = key_slot"
        bias = ""
    elif kind in {"alibi", "decay", "sink"}:
        domain_count, key_count, feature_count = "seq", "seq", "dim"
        derive = "    var query_index = domain"
        q_index = "query_index * dim + d"
        k_index = "key_index * dim + d"
        v_index = "key_index * dim + feature"
        if kind == "sink":
            key_setup = '''    var sink_keys = min(sink_count, query_index + 1)
    var local_start = max(sink_keys, max(0, query_index - window + 1))
    var active_keys = sink_keys + query_index - local_start + 1'''
            key_map = '''        var key_index = key_slot
        if key_slot >= sink_keys:
            key_index = local_start + key_slot - sink_keys'''
        else:
            key_setup = "    var active_keys = query_index + 1"
            key_map = "        var key_index = key_slot"
        bias = (
            "        score -= slope * Float32(query_index - key_index)" if kind == "alibi"
            else "        score -= decay * Float32(query_index - key_index)" if kind == "decay"
            else ""
        )
    elif kind in {"mha", "mhca"}:
        domain_count, key_count, feature_count = "heads * queries", "keys", "dim"
        derive = "    var head = domain // queries\n    var query_index = domain % queries"
        q_index = "(head * queries + query_index) * dim + d"
        k_index = "(head * keys + key_index) * dim + d"
        v_index = "(head * keys + key_index) * dim + feature"
        key_setup = "    var active_keys = keys"
        key_map = "        var key_index = key_slot"
        bias = ""
    elif kind == "quantized":
        domain_count, key_count, feature_count = "1", "seq", "dim"
        derive = "    var query_index = Int(0)"
        q_index = "d"
        k_index = "key_index * dim + d"
        v_index = "key_index * dim + feature"
        key_setup = "    var active_keys = seq"
        key_map = "        var key_index = key_slot"
        bias = ""
    else:
        raise KeyError(kind)

    q_value = f"q[{q_index}]" if kind != "quantized" else f"query[{q_index}]"
    k_value = f"k[{k_index}]" if kind != "quantized" else f"Float32(keys[{k_index}]) * key_scale"
    v_value = f"v[{v_index}]" if kind != "quantized" else f"Float32(values[{v_index}]) * value_scale"
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import exp, sqrt

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var lane = Int(thread_idx.x)
    var feature_tiles = ({feature_count} + BLOCK_SIZE - 1) // BLOCK_SIZE
    var domain = Int(block_idx.x) // feature_tiles
    var feature = (Int(block_idx.x) % feature_tiles) * BLOCK_SIZE + lane
{derive}
{key_setup}
    # Lanes share each query-key dot product, then own separate value features.
    var highest = Float32.MIN_FINITE
    for key_slot in range(active_keys):
{key_map}
        var partial_dot = Float32(0.0)
        for d in range(lane, dim, BLOCK_SIZE):
            partial_dot += {q_value} * {k_value}
        var score = block.sum[block_size=BLOCK_SIZE](partial_dot) / sqrt(Float32(dim))
{bias}
        highest = max(highest, score)
    var denominator = Float32(0.0)
    var result = Float32(0.0)
    for key_slot in range(active_keys):
{key_map}
        var partial_dot = Float32(0.0)
        for d in range(lane, dim, BLOCK_SIZE):
            partial_dot += {q_value} * {k_value}
        var score = block.sum[block_size=BLOCK_SIZE](partial_dot) / sqrt(Float32(dim))
{bias}
        var weight = exp(score - highest)
        denominator += weight
        if feature < {feature_count}:
            result += weight * {v_value}
    if feature < {feature_count}:
        output[domain * ({feature_count}) + feature] = result / denominator

def solve({solve_signature}) raises:
    var feature_tiles = ({feature_count} + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[kernel]({arguments}, grid_dim=({domain_count} * feature_tiles, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _linear_attention_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("kernelized_attention")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def build_statistics({kernel_signature}, statistics: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    var stride = value_dim + 1
    if index < dim * stride:
        var feature = index // stride
        var slot = index % stride
        var total = Float32(0.0)
        for key_index in range(seq):
            var key_feature = max(k[key_index * dim + feature], Float32(0.0)) + Float32(1.0)
            if slot == 0:
                total += key_feature
            else:
                total += key_feature * v[key_index * value_dim + slot - 1]
        statistics[index] = total

def kernel({kernel_signature}, statistics: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < seq * value_dim:
        var query_index = index // value_dim
        var value_feature = index % value_dim
        var denominator = Float32(0.0)
        var numerator = Float32(0.0)
        var stride = value_dim + 1
        for feature in range(dim):
            var query_feature = max(q[query_index * dim + feature], Float32(0.0)) + Float32(1.0)
            denominator += query_feature * statistics[feature * stride]
            numerator += query_feature * statistics[feature * stride + value_feature + 1]
        output[index] = numerator / denominator

def solve({solve_signature}) raises:
    # Reassociate phi(Q) @ (phi(K)^T @ V): linear in sequence length and only
    # O(dim * value_dim) scratch instead of a quadratic score matrix.
    var statistics_count = dim * (value_dim + 1)
    var statistics = ctx.enqueue_create_buffer[DType.float32](statistics_count)
    ctx.enqueue_function[build_statistics]({arguments}, statistics, grid_dim=((statistics_count + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[kernel]({arguments}, statistics, grid_dim=((seq * value_dim + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _sliding_attention_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("sliding_attention")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import exp, sqrt

comptime BLOCK_SIZE = {BLOCK_SIZE}

def compute_window_scores({kernel_signature}, scores: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var score_width = 2 * window + 1
    var score_index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if score_index < seq * score_width:
        var query_index = score_index // score_width
        var key_index = query_index + score_index % score_width - window
        var score = Float32.MIN_FINITE
        if key_index >= 0 and key_index < seq:
            score = Float32(0.0)
            for feature in range(dim):
                score += q[query_index * dim + feature] * k[key_index * dim + feature]
            score /= sqrt(Float32(dim))
        scores[score_index] = score

def kernel({kernel_signature}, scores: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < seq * value_dim:
        var query_index = index // value_dim
        var value_feature = index % value_dim
        var first_key = max(0, query_index - window)
        var last_key = min(seq - 1, query_index + window)
        var score_width = 2 * window + 1
        var score_start = query_index * score_width
        var highest = Float32.MIN_FINITE
        for key_index in range(first_key, last_key + 1):
            var score_offset = key_index - query_index + window
            highest = max(highest, scores[score_start + score_offset])
        var denominator = Float32(0.0)
        var numerator = Float32(0.0)
        for key_index in range(first_key, last_key + 1):
            var score_offset = key_index - query_index + window
            var weight = exp(scores[score_start + score_offset] - highest)
            denominator += weight
            numerator += weight * v[key_index * value_dim + value_feature]
        output[index] = numerator / denominator

def solve({solve_signature}) raises:
    # Materialize only the local band so query-key dot products are reused by
    # every value feature: O(seq*window*(dim + value_dim)), not quadratic.
    var score_width = 2 * window + 1
    var score_count = seq * score_width
    var output_count = seq * value_dim
    var scores = ctx.enqueue_create_buffer[DType.float32](score_count)
    ctx.enqueue_function[compute_window_scores]({arguments}, scores, grid_dim=((score_count + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[kernel]({arguments}, scores, grid_dim=((output_count + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _gqa_streaming_source() -> str:
    """One cooperative block per query/feature tile, without score scratch.

    A tile recomputes each score once per softmax pass, while its lanes share
    the query/key dot product and accumulate different value features. This is
    substantially cheaper to compile and launch than two separately
    specialized kernels plus a dynamic score allocation, while retaining a
    bounded-memory attention algorithm for realistic head dimensions.
    """
    kernel_signature, solve_signature, arguments = _contract(
        "grouped_query_attention"
    )
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import exp, sqrt

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var lane = Int(thread_idx.x)
    var feature_tiles = (dim + BLOCK_SIZE - 1) // BLOCK_SIZE
    var tile_block = Int(block_idx.x)
    var domain = tile_block // feature_tiles
    var feature = (tile_block % feature_tiles) * BLOCK_SIZE + lane
    var head = domain // seq
    var query_index = domain % seq
    var kv_head = head // group

    # Stream scores twice: once for the stable softmax maximum and once for
    # normalization/value accumulation. No O(heads * seq^2) score buffer is
    # needed, and all lanes cooperate on each query/key dot product.
    var highest = Float32.MIN_FINITE
    for key_index in range(seq):
        var partial_dot = Float32(0.0)
        for d in range(lane, dim, BLOCK_SIZE):
            partial_dot += q[(head * seq + query_index) * dim + d] * k[(kv_head * seq + key_index) * dim + d]
        var score = block.sum[block_size=BLOCK_SIZE](partial_dot) / sqrt(Float32(dim))
        highest = max(highest, score)

    var denominator = Float32(0.0)
    var result = Float32(0.0)
    for key_index in range(seq):
        var partial_dot = Float32(0.0)
        for d in range(lane, dim, BLOCK_SIZE):
            partial_dot += q[(head * seq + query_index) * dim + d] * k[(kv_head * seq + key_index) * dim + d]
        var score = block.sum[block_size=BLOCK_SIZE](partial_dot) / sqrt(Float32(dim))
        var weight = exp(score - highest)
        denominator += weight
        if feature < dim:
            result += weight * v[(kv_head * seq + key_index) * dim + feature]
    if feature < dim:
        output[(head * seq + query_index) * dim + feature] = result / denominator

def solve({solve_signature}) raises:
    var feature_tiles = (dim + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[kernel]({arguments}, grid_dim=(heads * seq * feature_tiles, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _attention_sources() -> dict[str, str]:
    return {
        "dense_attention": _attention_source("dense_attention", "dense"),
        "causal_attention": _attention_source("causal_attention", "causal"),
        "sliding_attention": _sliding_attention_source(),
        "alibi_attention": _attention_source("alibi_attention", "alibi"),
        "decayed_causal_attention": _attention_source("decayed_causal_attention", "decay"),
        "sink_augmented_attention": _attention_source("sink_augmented_attention", "sink"),
        "grouped_query_attention": _gqa_streaming_source(),
        "multihead_attention": _attention_source("multihead_attention", "mha"),
        "multihead_cross_attention": _attention_source("multihead_cross_attention", "mhca"),
        "quantized_cache_attention": _attention_source("quantized_cache_attention", "quantized"),
        "kernelized_attention": _linear_attention_source(),
    }


def _stream_compaction_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("stream_compaction")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def scan_flags({kernel_signature}, offsets: UnsafePointer[mut=True, Int32, MutAnyOrigin], block_totals: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    var lane = Int(thread_idx.x)
    var index = Int(block_idx.x) * BLOCK_SIZE + lane
    var flag = Int32(0)
    if index < n:
        flag = Int32(1) if x[index] > 0 else Int32(0)
    var prefix = block.prefix_sum[block_size=BLOCK_SIZE](flag)
    if index < n:
        offsets[index] = prefix - flag
    if lane == BLOCK_SIZE - 1:
        block_totals[Int(block_idx.x)] = prefix

def scan_totals(block_totals: UnsafePointer[mut=True, Int32, MutAnyOrigin], num_blocks: Int):
    if thread_idx.x == 0:
        var running = Int32(0)
        for block_index in range(num_blocks):
            var current = block_totals[block_index]
            block_totals[block_index] = running
            running += current

def scatter({kernel_signature}, offsets: UnsafePointer[mut=True, Int32, MutAnyOrigin], block_totals: UnsafePointer[mut=True, Int32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n:
        var destination = offsets[index] + block_totals[Int(block_idx.x)]
        var keep = Int32(1) if x[index] > 0 else Int32(0)
        if keep != 0:
            output[Int(destination)] = x[index]
        if index == n - 1:
            count[0] = destination + keep

def kernel():
    pass

def solve({solve_signature}) raises:
    var num_blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    var offsets = ctx.enqueue_create_buffer[DType.int32](n)
    var block_totals = ctx.enqueue_create_buffer[DType.int32](num_blocks)
    ctx.enqueue_function[scan_flags]({arguments}, offsets, block_totals, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[scan_totals](block_totals, num_blocks, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    ctx.enqueue_function[scatter]({arguments}, offsets, block_totals, grid_dim=(num_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _expert_router_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("expert_router")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import exp

comptime BLOCK_SIZE = {BLOCK_SIZE}

def kernel({kernel_signature}):
    var token = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if token < tokens:
        var score_start = token * experts
        var result_start = token * topk
        # Write selected expert IDs directly into the provided result buffer;
        # prior ranks form a small fixed-capacity selection workspace.
        for rank_index in range(topk):
            var best_expert = Int(-1)
            var best_score = Float32.MIN_FINITE
            for expert in range(experts):
                var already_selected = False
                for previous in range(rank_index):
                    if Int(indices[result_start + previous]) == expert:
                        already_selected = True
                var score = scores[score_start + expert]
                if not already_selected and (score > best_score or (score == best_score and (best_expert < 0 or expert < best_expert))):
                    best_expert = expert
                    best_score = score
            indices[result_start + rank_index] = Int32(best_expert)
        var highest = scores[score_start + Int(indices[result_start])]
        var denominator = Float32(0.0)
        for rank_index in range(topk):
            var expert = Int(indices[result_start + rank_index])
            denominator += exp(scores[score_start + expert] - highest)
        for rank_index in range(topk):
            var expert = Int(indices[result_start + rank_index])
            weights[result_start + rank_index] = exp(scores[score_start + expert] - highest) / denominator

def solve({solve_signature}) raises:
    ctx.enqueue_function[kernel]({arguments}, grid_dim=((tokens + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _matrix_power_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("integer_matrix_power")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def initialize_identity(output: UnsafePointer[mut=True, Float32, MutAnyOrigin], n: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n * n:
        output[index] = Float32(1.0) if index // n == index % n else Float32(0.0)

def multiply(left: UnsafePointer[mut=True, Float32, MutAnyOrigin], right: UnsafePointer[mut=True, Float32, MutAnyOrigin], destination: UnsafePointer[mut=True, Float32, MutAnyOrigin], n: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n * n:
        var row = index // n
        var col = index % n
        var total = Float32(0.0)
        for inner in range(n):
            total += left[row * n + inner] * right[inner * n + col]
        destination[index] = total

def copy_matrix(source: UnsafePointer[mut=True, Float32, MutAnyOrigin], destination: UnsafePointer[mut=True, Float32, MutAnyOrigin], count: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < count:
        destination[index] = source[index]

def kernel():
    pass

def solve({solve_signature}) raises:
    var count = n * n
    var blocks = (count + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Two base buffers let squaring alternate without overwriting an operand;
    # one result buffer alternates with the public output in the same way.
    var base_a = ctx.enqueue_create_buffer[DType.float32](count)
    var base_b = ctx.enqueue_create_buffer[DType.float32](count)
    var result_scratch = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_function[initialize_identity](output, n, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[copy_matrix](matrix, base_a, count, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))

    # Binary exponentiation needs at most two matrix products per exponent bit:
    # multiply the selected power into the result, then square the base.
    var remaining = exponent
    var result_in_output = True
    var base_in_a = True
    while remaining > 0:
        if remaining % 2 == 1:
            if result_in_output:
                if base_in_a:
                    ctx.enqueue_function[multiply](output, base_a, result_scratch, n, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
                else:
                    ctx.enqueue_function[multiply](output, base_b, result_scratch, n, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
            else:
                if base_in_a:
                    ctx.enqueue_function[multiply](result_scratch, base_a, output, n, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
                else:
                    ctx.enqueue_function[multiply](result_scratch, base_b, output, n, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
            result_in_output = not result_in_output

        remaining = remaining // 2
        if remaining > 0:
            if base_in_a:
                ctx.enqueue_function[multiply](base_a, base_a, base_b, n, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
            else:
                ctx.enqueue_function[multiply](base_b, base_b, base_a, n, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
            base_in_a = not base_in_a

    # Keep the public ABI stable even when the final selected bit wrote to the
    # scratch result buffer.
    if not result_in_output:
        ctx.enqueue_function[copy_matrix](result_scratch, output, count, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _all_pairs_paths_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("all_pairs_paths")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def copy_matrix(source: UnsafePointer[mut=True, Float32, MutAnyOrigin], destination: UnsafePointer[mut=True, Float32, MutAnyOrigin], count: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < count:
        destination[index] = source[index]

def relax(distances: UnsafePointer[mut=True, Float32, MutAnyOrigin], n: Int, middle: Int):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < n * n:
        var row = index // n
        var col = index % n
        # With the usual zero diagonal, row/column `middle` are invariant in
        # this Floyd-Warshall phase, so every cell can update in place.
        distances[index] = min(distances[index], distances[row * n + middle] + distances[middle * n + col])

def kernel():
    pass

def solve({solve_signature}) raises:
    var count = n * n
    var blocks = (count + BLOCK_SIZE - 1) // BLOCK_SIZE
    ctx.enqueue_function[copy_matrix](weights, output, count, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    for middle in range(n):
        ctx.enqueue_function[relax](output, n, middle, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
'''


def _grid_shortest_path_source() -> str:
    _, solve_signature, _ = _contract("grid_shortest_path")
    return f'''from std.atomic import Atomic
from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer

comptime BLOCK_SIZE = {BLOCK_SIZE}

def initialize(distances: UnsafePointer[mut=True, Int32, MutAnyOrigin], queue: UnsafePointer[mut=True, Int32, MutAnyOrigin], queue_count: UnsafePointer[mut=True, Int32, MutAnyOrigin], count: Int, source: Int, infinity: Int):
    var cell = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if cell < count:
        distances[cell] = Int32(0) if cell == source else Int32(infinity)
    if cell == 0:
        queue[0] = Int32(source)
        queue_count[0] = Int32(1)

def kernel(grid: UnsafePointer[mut=True, Int32, MutAnyOrigin], distances: UnsafePointer[mut=True, Int32, MutAnyOrigin], queue_a: UnsafePointer[mut=True, Int32, MutAnyOrigin], queue_b: UnsafePointer[mut=True, Int32, MutAnyOrigin], count_a: UnsafePointer[mut=True, Int32, MutAnyOrigin], count_b: UnsafePointer[mut=True, Int32, MutAnyOrigin], rows: Int, cols: Int, infinity: Int):
    var lane = Int(thread_idx.x)
    var use_a = True
    var lane_count = count_a[0] if lane == 0 else Int32(0)
    var frontier_count = Int(block.sum[block_size=BLOCK_SIZE](lane_count))
    while frontier_count > 0:
        if lane == 0:
            if use_a:
                count_b[0] = Int32(0)
            else:
                count_a[0] = Int32(0)
        _ = block.sum[block_size=BLOCK_SIZE](Int32(0))
        for frontier_index in range(lane, frontier_count, BLOCK_SIZE):
            var cell = Int(queue_a[frontier_index] if use_a else queue_b[frontier_index])
            var row = cell // cols
            var col = cell % cols
            var next_distance = distances[cell] + Int32(1)
            for direction in range(4):
                var neighbor = Int(-1)
                if direction == 0 and row > 0:
                    neighbor = cell - cols
                elif direction == 1 and row + 1 < rows:
                    neighbor = cell + cols
                elif direction == 2 and col > 0:
                    neighbor = cell - 1
                elif direction == 3 and col + 1 < cols:
                    neighbor = cell + 1
                if neighbor >= 0 and grid[neighbor] == Int32(0):
                    var expected = Int32(infinity)
                    if Atomic[DType.int32].compare_exchange(distances + neighbor, expected, next_distance):
                        if use_a:
                            var slot = Atomic[DType.int32].fetch_add(count_b, Int32(1))
                            queue_b[Int(slot)] = Int32(neighbor)
                        else:
                            var slot = Atomic[DType.int32].fetch_add(count_a, Int32(1))
                            queue_a[Int(slot)] = Int32(neighbor)
        _ = block.sum[block_size=BLOCK_SIZE](Int32(0))
        lane_count = (count_b[0] if use_a else count_a[0]) if lane == 0 else Int32(0)
        frontier_count = Int(block.sum[block_size=BLOCK_SIZE](lane_count))
        use_a = not use_a

def solve({solve_signature}) raises:
    var count = rows * cols
    var blocks = (count + BLOCK_SIZE - 1) // BLOCK_SIZE
    var queue_a = ctx.enqueue_create_buffer[DType.int32](count)
    var queue_b = ctx.enqueue_create_buffer[DType.int32](count)
    var count_a = ctx.enqueue_create_buffer[DType.int32](1)
    var count_b = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[initialize](distances, queue_a, count_a, count, source, infinity, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    # A persistent cooperative frontier visits each open cell once and checks
    # each grid edge once: O(vertices + edges), with atomic claiming preventing
    # duplicate queue entries from converging paths.
    ctx.enqueue_function[kernel](grid, distances, queue_a, queue_b, count_a, count_b, rows, cols, infinity, grid_dim=(1, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _fft1d_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("fft1d")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import cos, sin

comptime BLOCK_SIZE = {BLOCK_SIZE}

def bit_reverse({kernel_signature}, stages: Int):
    var sample = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if sample < n:
        var remaining = sample
        var reversed_index = Int(0)
        for _ in range(stages):
            reversed_index = 2 * reversed_index + remaining % 2
            remaining = remaining // 2
        out_real[reversed_index] = real[sample]
        out_imag[reversed_index] = imag[sample]

def kernel(out_real: UnsafePointer[mut=True, Float32, MutAnyOrigin], out_imag: UnsafePointer[mut=True, Float32, MutAnyOrigin], n: Int, width: Int):
    var butterfly = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if butterfly < n // 2:
        var half = width // 2
        var group = butterfly // half
        var offset = butterfly % half
        var even_index = group * width + offset
        var odd_index = even_index + half
        var angle = -Float32(2.0) * Float32(3.14159265358979323846) * Float32(offset) / Float32(width)
        var cosine = cos(angle)
        var sine = sin(angle)
        if abs(cosine) < Float32(0.000001):
            cosine = Float32(0.0)
        elif abs(cosine - Float32(1.0)) < Float32(0.000001):
            cosine = Float32(1.0)
        elif abs(cosine + Float32(1.0)) < Float32(0.000001):
            cosine = Float32(-1.0)
        if abs(sine) < Float32(0.000001):
            sine = Float32(0.0)
        elif abs(sine - Float32(1.0)) < Float32(0.000001):
            sine = Float32(1.0)
        elif abs(sine + Float32(1.0)) < Float32(0.000001):
            sine = Float32(-1.0)
        var even_real = out_real[even_index]
        var even_imag = out_imag[even_index]
        var odd_real = out_real[odd_index]
        var odd_imag = out_imag[odd_index]
        var rotated_real = odd_real * cosine - odd_imag * sine
        var rotated_imag = odd_real * sine + odd_imag * cosine
        out_real[even_index] = even_real + rotated_real
        out_imag[even_index] = even_imag + rotated_imag
        out_real[odd_index] = even_real - rotated_real
        out_imag[odd_index] = even_imag - rotated_imag

def direct_spectrum({kernel_signature}):
    var frequency = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if frequency < n:
        # NVIDIA's Mojo math library does not expose Float64 sin/cos. Compute
        # supported Float32 phases, snap the cardinal roots of unity exactly,
        # and retain Float64 accumulation for cancellation-heavy spectra.
        var real_total = Float64(0.0)
        var imag_total = Float64(0.0)
        for sample in range(n):
            var angle = -Float32(2.0) * Float32(3.14159265358979323846) * Float32(frequency) * Float32(sample) / Float32(n)
            var cosine = cos(angle)
            var sine = sin(angle)
            if abs(cosine) < Float32(0.000001):
                cosine = Float32(0.0)
            elif abs(cosine - Float32(1.0)) < Float32(0.000001):
                cosine = Float32(1.0)
            elif abs(cosine + Float32(1.0)) < Float32(0.000001):
                cosine = Float32(-1.0)
            if abs(sine) < Float32(0.000001):
                sine = Float32(0.0)
            elif abs(sine - Float32(1.0)) < Float32(0.000001):
                sine = Float32(1.0)
            elif abs(sine + Float32(1.0)) < Float32(0.000001):
                sine = Float32(-1.0)
            real_total += Float64(real[sample]) * Float64(cosine) - Float64(imag[sample]) * Float64(sine)
            imag_total += Float64(real[sample]) * Float64(sine) + Float64(imag[sample]) * Float64(cosine)
        out_real[frequency] = Float32(real_total)
        out_imag[frequency] = Float32(imag_total)

def solve({solve_signature}) raises:
    var blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    var stages = Int(0)
    var power_of_two = Int(1)
    while power_of_two < n:
        power_of_two *= 2
        stages += 1
    if power_of_two == n:
        ctx.enqueue_function[bit_reverse]({arguments}, stages, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
        var width = Int(2)
        var butterfly_blocks = (n // 2 + BLOCK_SIZE - 1) // BLOCK_SIZE
        while width <= n:
            ctx.enqueue_function[kernel](out_real, out_imag, n, width, grid_dim=(butterfly_blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
            width *= 2
    else:
        # The task contract promises O(n log n) for power-of-two lengths; a
        # direct fallback keeps arbitrary small curriculum cases well-defined.
        ctx.enqueue_function[direct_spectrum]({arguments}, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _separable_dft2d_source() -> str:
    _, solve_signature, _ = _contract("dft2d")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import cos, sin

comptime BLOCK_SIZE = {BLOCK_SIZE}

def transform_rows(real: UnsafePointer[mut=True, Float32, MutAnyOrigin], imag: UnsafePointer[mut=True, Float32, MutAnyOrigin], scratch_real: UnsafePointer[mut=True, Float32, MutAnyOrigin], scratch_imag: UnsafePointer[mut=True, Float32, MutAnyOrigin], rows: Int, cols: Int):
    var frequency = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if frequency < rows * cols:
        var row = frequency // cols
        var frequency_col = frequency % cols
        var real_total = Float64(0.0)
        var imag_total = Float64(0.0)
        for input_col in range(cols):
            var angle = -Float32(2.0) * Float32(3.14159265358979323846) * Float32(frequency_col * input_col) / Float32(cols)
            var cosine = cos(angle)
            var sine = sin(angle)
            if abs(cosine) < Float32(0.000001):
                cosine = Float32(0.0)
            elif abs(cosine - Float32(1.0)) < Float32(0.000001):
                cosine = Float32(1.0)
            elif abs(cosine + Float32(1.0)) < Float32(0.000001):
                cosine = Float32(-1.0)
            if abs(sine) < Float32(0.000001):
                sine = Float32(0.0)
            elif abs(sine - Float32(1.0)) < Float32(0.000001):
                sine = Float32(1.0)
            elif abs(sine + Float32(1.0)) < Float32(0.000001):
                sine = Float32(-1.0)
            var input_index = row * cols + input_col
            real_total += Float64(real[input_index]) * Float64(cosine) - Float64(imag[input_index]) * Float64(sine)
            imag_total += Float64(real[input_index]) * Float64(sine) + Float64(imag[input_index]) * Float64(cosine)
        scratch_real[frequency] = Float32(real_total)
        scratch_imag[frequency] = Float32(imag_total)

def kernel(scratch_real: UnsafePointer[mut=True, Float32, MutAnyOrigin], scratch_imag: UnsafePointer[mut=True, Float32, MutAnyOrigin], out_real: UnsafePointer[mut=True, Float32, MutAnyOrigin], out_imag: UnsafePointer[mut=True, Float32, MutAnyOrigin], rows: Int, cols: Int):
    var frequency = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if frequency < rows * cols:
        var frequency_row = frequency // cols
        var col = frequency % cols
        var real_total = Float64(0.0)
        var imag_total = Float64(0.0)
        for input_row in range(rows):
            var angle = -Float32(2.0) * Float32(3.14159265358979323846) * Float32(frequency_row * input_row) / Float32(rows)
            var cosine = cos(angle)
            var sine = sin(angle)
            if abs(cosine) < Float32(0.000001):
                cosine = Float32(0.0)
            elif abs(cosine - Float32(1.0)) < Float32(0.000001):
                cosine = Float32(1.0)
            elif abs(cosine + Float32(1.0)) < Float32(0.000001):
                cosine = Float32(-1.0)
            if abs(sine) < Float32(0.000001):
                sine = Float32(0.0)
            elif abs(sine - Float32(1.0)) < Float32(0.000001):
                sine = Float32(1.0)
            elif abs(sine + Float32(1.0)) < Float32(0.000001):
                sine = Float32(-1.0)
            var input_index = input_row * cols + col
            real_total += Float64(scratch_real[input_index]) * Float64(cosine) - Float64(scratch_imag[input_index]) * Float64(sine)
            imag_total += Float64(scratch_real[input_index]) * Float64(sine) + Float64(scratch_imag[input_index]) * Float64(cosine)
        out_real[frequency] = Float32(real_total)
        out_imag[frequency] = Float32(imag_total)

def solve({solve_signature}) raises:
    var count = rows * cols
    var blocks = (count + BLOCK_SIZE - 1) // BLOCK_SIZE
    var scratch_real = ctx.enqueue_create_buffer[DType.float32](count)
    var scratch_imag = ctx.enqueue_create_buffer[DType.float32](count)
    # Separability gives O(rows*cols*(rows+cols)) rather than a full 2-D
    # frequency bin scanning every input coordinate in one quadratic product.
    ctx.enqueue_function[transform_rows](real, imag, scratch_real, scratch_imag, rows, cols, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[kernel](scratch_real, scratch_imag, out_real, out_imag, rows, cols, grid_dim=(blocks, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _swiglu_mlp_source() -> str:
    kernel_signature, solve_signature, arguments = _contract("swiglu_mlp")
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import exp

comptime BLOCK_SIZE = {BLOCK_SIZE}

def project_hidden({kernel_signature}, hidden_values: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < batch * hidden:
        var batch_index = index // hidden
        var hidden_index = index % hidden
        var gate_value = Float32(0.0)
        var up_value = Float32(0.0)
        for feature in range(model):
            var input_value = x[batch_index * model + feature]
            gate_value += input_value * gate[hidden_index * model + feature]
            up_value += input_value * up[hidden_index * model + feature]
        hidden_values[index] = gate_value / (Float32(1.0) + exp(-gate_value)) * up_value

def kernel({kernel_signature}, hidden_values: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < batch * model:
        var batch_index = index // model
        var output_index = index % model
        var result = Float32(0.0)
        for hidden_index in range(hidden):
            result += hidden_values[batch_index * hidden + hidden_index] * down[output_index * hidden + hidden_index]
        output[index] = result

def solve({solve_signature}) raises:
    var hidden_values = ctx.enqueue_create_buffer[DType.float32](batch * hidden)
    ctx.enqueue_function[project_hidden]({arguments}, hidden_values, grid_dim=((batch * hidden + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[kernel]({arguments}, hidden_values, grid_dim=((batch * model + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _transformer_block_source(task_id: str, *, rms: bool) -> str:
    kernel_signature, solve_signature, arguments = _contract(task_id)
    if rms:
        normalize_coordinates = '''    var row = Int(block_idx.x)
    var lane = Int(thread_idx.x)'''
        norm_stats = '''    var local_square = Float32(0.0)
    for feature in range(lane, dim, BLOCK_SIZE):
        var value = x[row * dim + feature]
        local_square += value * value
    var square_sum = block.sum[block_size=BLOCK_SIZE](local_square)
    var inverse_scale = Float32(1.0) / sqrt(square_sum / Float32(dim) + eps)
    for feature in range(lane, dim, BLOCK_SIZE):
        normalized[row * dim + feature] = x[row * dim + feature] * inverse_scale'''
        activation_lines = "            var activated = value / (Float32(1.0) + exp(-value)) * value"
        math_imports = "exp, sqrt"
        normalize_grid = "rows"
        normalize_block = "BLOCK_SIZE"
    else:
        # The current MAX compiler failed the otherwise-valid block-reduction
        # variant when it was combined with the two following staged kernels.
        # Parallelize by output element and recompute the short row statistic;
        # this retains coalesced writes and avoids a native compiler corner.
        normalize_coordinates = '''    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index >= rows * dim:
        return
    var row = index // dim'''
        norm_stats = '''    var mean = Float32(0.0)
    for feature in range(dim):
        mean += x[row * dim + feature]
    mean /= Float32(dim)
    var variance = Float32(0.0)
    for feature in range(dim):
        var centered = x[row * dim + feature] - mean
        variance += centered * centered
    variance /= Float32(dim)
    normalized[index] = (x[index] - mean) / sqrt(variance + eps)'''
        # Avoid std.math.tanh: the current MAX image lowers it to a PTX 7.0
        # instruction while its ptxas target is older. This stable exponential
        # identity has the same tanh-GELU semantics without that ISA mismatch.
        activation_lines = '''            var gelu_argument = Float32(0.7978845608028654) * (value + Float32(0.044715) * value * value * value)
            var tanh_magnitude = exp(-Float32(2.0) * abs(gelu_argument))
            var tanh_value = (Float32(1.0) - tanh_magnitude) / (Float32(1.0) + tanh_magnitude)
            if gelu_argument < Float32(0.0):
                tanh_value = -tanh_value
            var activated = Float32(0.5) * value * (Float32(1.0) + tanh_value)'''
        math_imports = "exp, sqrt"
        normalize_grid = "(element_count + BLOCK_SIZE - 1) // BLOCK_SIZE"
        normalize_block = "BLOCK_SIZE"
    return f'''from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu.primitives import block
from std.memory import UnsafePointer
from std.math import {math_imports}

comptime BLOCK_SIZE = {BLOCK_SIZE}

def normalize({kernel_signature}, normalized: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
{normalize_coordinates}
{norm_stats}

def mix_projection({kernel_signature}, normalized: UnsafePointer[mut=True, Float32, MutAnyOrigin], mixed: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < rows * dim:
        var row = index // dim
        var output_feature = index % dim
        var projected = Float32(0.0)
        for feature in range(dim):
            projected += normalized[row * dim + feature] * mix[output_feature * dim + feature]
        mixed[index] = x[index] + projected

def kernel({kernel_signature}, mixed: UnsafePointer[mut=True, Float32, MutAnyOrigin]):
    var index = Int(block_idx.x) * BLOCK_SIZE + Int(thread_idx.x)
    if index < rows * dim:
        var row = index // dim
        var output_feature = index % dim
        var projected = Float32(0.0)
        for feature in range(dim):
            var value = mixed[row * dim + feature]
{activation_lines}
            projected += activated * ff[output_feature * dim + feature]
        output[index] = mixed[index] + projected

def solve({solve_signature}) raises:
    var element_count = rows * dim
    var normalized = ctx.enqueue_create_buffer[DType.float32](element_count)
    var mixed = ctx.enqueue_create_buffer[DType.float32](element_count)
    ctx.enqueue_function[normalize]({arguments}, normalized, grid_dim=({normalize_grid}, 1, 1), block_dim=({normalize_block}, 1, 1))
    ctx.enqueue_function[mix_projection]({arguments}, normalized, mixed, grid_dim=((element_count + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.enqueue_function[kernel]({arguments}, mixed, grid_dim=((element_count + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1), block_dim=(BLOCK_SIZE, 1, 1))
    ctx.synchronize()
'''


def _build_overrides() -> dict[str, str]:
    values = {
        "parallel_sort": _radix_order_source("parallel_sort", signed=True),
        "top_k": _radix_order_source("top_k", signed=True, top_k=True),
        "unsigned_radix_sort": _radix_order_source(
            "unsigned_radix_sort", signed=False
        ),
        "reduce_sum": _reduction_source(
            "reduce_sum", length="n", initial="Float32(0.0)", contribution="x[index]"
        ),
        "reduce_max": _reduction_source(
            "reduce_max", length="n", initial="Float32.MIN_FINITE",
            contribution="x[index]", reduction="max", result="reduced",
        ),
        "dot_product": _reduction_source(
            "dot_product", length="n", initial="Float32(0.0)", contribution="a[index] * b[index]"
        ),
        "count_matches": _reduction_source(
            "count_matches", length="n", initial="Int32(0)", contribution="Int32(1) if x[index] == target else Int32(0)"
        ),
        "count_grid_value": _reduction_source(
            "count_grid_value", length="rows * cols", initial="Int32(0)", contribution="Int32(1) if x[index] == target else Int32(0)"
        ),
        "count_volume_value": _reduction_source(
            "count_volume_value", length="depth * rows * cols", initial="Int32(0)", contribution="Int32(1) if x[index] == target else Int32(0)"
        ),
        "mean_squared_error": _reduction_source(
            "mean_squared_error", length="n", initial="Float32(0.0)", contribution="(prediction[index] - target[index]) * (prediction[index] - target[index])", result="reduced / Float32(n)"
        ),
        "sampled_integral": _reduction_source(
            "sampled_integral", length="n", initial="Float32(0.0)", contribution="values[index]", result="reduced * (high - low) / Float32(n)"
        ),
        "fp16_dot": _reduction_source(
            "fp16_dot", length="n", initial="Float32(0.0)", contribution="a[index] * b[index]"
        ),
        "monte_carlo_circle": _reduction_source(
            "monte_carlo_circle", length="n", initial="Int32(0)", contribution="Int32(1) if points[2 * index] * points[2 * index] + points[2 * index + 1] * points[2 * index + 1] <= Float32(1.0) else Int32(0)"
        ),
        "ppo_clipped_objective": _reduction_source(
            "ppo_clipped_objective", length="n", initial="Float32(0.0)",
            contribution="-min(exp(new_logp[index] - old_logp[index]) * advantages[index], min(max(exp(new_logp[index] - old_logp[index]), Float32(1.0) - clip), Float32(1.0) + clip) * advantages[index]) / Float32(n)",
        ),
        "histogram": _histogram_source(),
        "inclusive_scan": _scan_source("inclusive_scan", exclusive=False),
        "exclusive_scan": _scan_source("exclusive_scan", exclusive=True),
        "row_softmax": _row_softmax_source(),
        "layer_norm": _row_norm_source("layer_norm", rms=False),
        "rms_norm": _row_norm_source("rms_norm", rms=True),
        "residual_rms_fusion": _row_norm_source("residual_rms_fusion", rms=True, residual=True),
        "categorical_nll": _categorical_nll_source(),
        "channel_group_norm": _group_norm_source(),
    }
    values.update(_simple_native_sources())
    values.update(_native_failure_family_sources())
    values.update(_block_statistics_sources())
    values.update(_attention_sources())
    values.update(
        {
            "stream_compaction": _stream_compaction_source(),
            "segmented_exclusive_scan": _segmented_scan_source(),
            "nucleus_filter": _nucleus_filter_source(),
            "bfs_edge_relaxation": _bfs_edge_relaxation_source(),
            "linear_recurrence": _affine_scan_source("linear_recurrence"),
            "selective_state_scan": _affine_scan_source("selective_state_scan"),
            "gae_reverse_scan": _affine_scan_source("gae_reverse_scan"),
            "range_sum_1d": _indexed_sum_source(
                "range_sum_1d", "end - start", "start + linear"
            ),
            "range_sum_2d": _indexed_sum_source(
                "range_sum_2d",
                "(row1 - row0) * (col1 - col0)",
                "(row0 + linear // (col1 - col0)) * cols + col0 + linear % (col1 - col0)",
            ),
            "range_sum_3d": _indexed_sum_source(
                "range_sum_3d",
                "(z1 - z0) * (row1 - row0) * (col1 - col0)",
                "((z0 + linear // ((row1 - row0) * (col1 - col0))) * rows + row0 + (linear // (col1 - col0)) % (row1 - row0)) * cols + col0 + linear % (col1 - col0)",
            ),
            "expert_router": _expert_router_source(),
            "integer_matrix_power": _matrix_power_source(),
            "all_pairs_paths": _all_pairs_paths_source(),
            "grid_shortest_path": _grid_shortest_path_source(),
            "fft1d": _fft1d_source(),
            "dft2d": _separable_dft2d_source(),
            "swiglu_mlp": _swiglu_mlp_source(),
            "transformer_residual_block": _transformer_block_source(
                "transformer_residual_block", rms=False
            ),
            "gated_transformer_block": _transformer_block_source(
                "gated_transformer_block", rms=True
            ),
        }
    )
    for task_id in MOJO_TEACHING_REFERENCE_TASKS & values.keys():
        values[task_id] = _TEACHING_MARKER + values[task_id]
    return values


MOJO_OPTIMIZED_SOLUTIONS = _build_overrides()


def optimized_mojo_solution(task_id: str) -> str | None:
    """Return an authored cooperative solution, if this task has one."""
    return MOJO_OPTIMIZED_SOLUTIONS.get(task_id)


def optimized_mojo_task_ids() -> tuple[str, ...]:
    return tuple(MOJO_OPTIMIZED_SOLUTIONS)


__all__ = [
    "BLOCK_SIZE",
    "MOJO_OPTIMIZED_SOLUTIONS",
    "MOJO_TEACHING_REFERENCE_TASKS",
    "optimized_mojo_solution",
    "optimized_mojo_task_ids",
]
