"""Authored CuTe DSL plans for kernels that need more than scalar lowering.

The generic model emitter is intentionally conservative.  This module owns
the small set of reusable tensor/tiling plans and the explicit loop bodies
needed when the canonical Python reference uses containers or generators that
the real CuTe frontend cannot lower.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CuteKernelPlan:
    """Optional changes to the generic CuTe kernel and its launch."""

    body: str | None = None
    prelude: str = ""
    logical: tuple[str, str, str] | None = None
    block: tuple[int, int, int] | None = None
    tile_x: int | None = None
    teaching_reference: bool = False


def authored_program(operation: str) -> str | None:
    """Return a complete multi-kernel CuTe program when orchestration matters."""
    if operation != "matrix_power":
        return None
    return '''import cutlass
import cutlass.cute as cute


@cute.kernel
def initialize_power(
    matrix: cute.Tensor,
    scratch_base: cute.Tensor,
    scratch_result: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    count = n * n
    if index < count:
        scratch_base[index] = matrix[index]
        row = index // n
        col = index - row * n
        scratch_result[index] = 1.0 if row == col else 0.0


@cute.kernel
def multiply_square(
    left: cute.Tensor,
    right: cute.Tensor,
    destination: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    col = block_x * block_dim_x + thread_x
    row = block_y * block_dim_y + thread_y
    if row < n and col < n:
        total = cutlass.Float32(0.0)
        for inner in range(n):
            total += left[row * n + inner] * right[inner * n + col]
        destination[row * n + col] = total


@cute.kernel
def copy_square(source: cute.Tensor, destination: cute.Tensor, count: cutlass.Int32):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    index = block_x * block_dim_x + thread_x
    if index < count:
        destination[index] = source[index]


@cute.jit
def solve(
    matrix: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
    exponent: cutlass.Constexpr[int],
    scratch_base: cute.Tensor,
    scratch_result: cute.Tensor,
):
    # The runner supplies two real device-global n-by-n workspaces.  Keeping
    # orchestration here makes every multiplication an ordinary tiled GPU grid.
    count = n * n
    linear_grid = ((count + 127) // 128, 1, 1)
    matrix_grid = ((n + 15) // 16, (n + 15) // 16, 1)
    initialize_power(matrix, scratch_base, scratch_result, n).launch(
        grid=linear_grid, block=(128, 1, 1)
    )

    # exponent is constexpr, so this loop expands to O(log exponent) launches
    # rather than becoming serial device work.
    power = exponent
    while cutlass.const_expr(power > 0):
        if cutlass.const_expr(power % 2 == 1):
            multiply_square(scratch_result, scratch_base, out, n).launch(
                grid=matrix_grid, block=(16, 16, 1)
            )
            copy_square(out, scratch_result, count).launch(
                grid=linear_grid, block=(128, 1, 1)
            )
        power = power // 2
        if cutlass.const_expr(power > 0):
            multiply_square(scratch_base, scratch_base, out, n).launch(
                grid=matrix_grid, block=(16, 16, 1)
            )
            copy_square(out, scratch_base, count).launch(
                grid=linear_grid, block=(128, 1, 1)
            )

    copy_square(scratch_result, out, count).launch(
        grid=linear_grid, block=(128, 1, 1)
    )
'''


_VECTOR_EXPRESSIONS = {
    "copy": ("out", "x", "x[global_x]"),
    "add": ("out", "a,b", "a[global_x] + b[global_x]"),
    "sub": ("out", "a,b", "a[global_x] - b[global_x]"),
    "mul": ("out", "a,b", "a[global_x] * b[global_x]"),
    "saxpy": ("out", "a,b", "alpha * a[global_x] + b[global_x]"),
    "relu": ("out", "x", "max(x[global_x], 0.0)"),
    "leaky_relu": (
        "out", "x",
        "x[global_x] if x[global_x] >= 0.0 else slope * x[global_x]",
    ),
    "sigmoid": (
        "out", "x",
        "1.0 / (1.0 + cute.exp(-x[global_x])) if x[global_x] >= 0.0 "
        "else cute.exp(x[global_x]) / (1.0 + cute.exp(x[global_x]))",
    ),
    "silu": (
        "out", "x",
        "x[global_x] / (1.0 + cute.exp(-x[global_x]))",
    ),
    "tanh": ("out", "x", "cute.tanh(x[global_x])"),
    "gelu": (
        "out", "x",
        "0.5 * x[global_x] * (1.0 + cute.tanh(0.7978845608028654 * "
        "(x[global_x] + 0.044715 * x[global_x] ** 3)))",
    ),
    "clamp": (
        "out", "x",
        "min(high, max(low, x[global_x]))",
    ),
    "threshold": (
        "out", "x",
        "1.0 if x[global_x] >= threshold else 0.0",
    ),
    "invert": ("out", "x", "255.0 - x[global_x]"),
    "swiglu_gate": (
        "out", "gate,value",
        "gate[global_x] / (1.0 + cute.exp(-gate[global_x])) * value[global_x]",
    ),
    "geglu_gate": (
        "out", "gate,value",
        "0.5 * gate[global_x] * (1.0 + cute.tanh(0.7978845608028654 * "
        "(gate[global_x] + 0.044715 * gate[global_x] ** 3))) * value[global_x]",
    ),
    "dequant": (
        "out", "values",
        "cutlass.Float32(values[global_x] - zeros[global_x // group_size]) * "
        "scales[global_x // group_size]",
    ),
}


def _vector_plan(operation: str) -> CuteKernelPlan | None:
    expression = _VECTOR_EXPRESSIONS.get(operation)
    if expression is None:
        return None
    output, _, value = expression
    body = f"""if global_x < n:
    {output}[global_x] = {value}"""
    return CuteKernelPlan(
        body=body,
        block=(128, 1, 1),
        tile_x=128,
    )


def _matrix_plan(operation: str) -> CuteKernelPlan | None:
    """SIMT tiled matrix kernels using explicit CuTe tensor views."""
    if operation == "matrix_add":
        body = """if global_y < rows and global_x < cols:
    index = global_y * cols + global_x
    out[index] = a[index] + b[index]"""
        return CuteKernelPlan(body=body, block=(16, 16, 1))

    if operation == "matmul":
        body = """if global_y < m and global_x < n:
    accumulator = 0.0
    for inner in range(k):
        accumulator += a[global_y * k + inner] * b[inner * n + global_x]
    out[global_y * n + global_x] = accumulator"""
        return CuteKernelPlan(body=body, block=(16, 16, 1))
    return None


def _cooperative_reduction_plan(operation: str) -> CuteKernelPlan | None:
    """One CTA consumes a reduction through register-strided partials."""
    expressions = {
        "reduce_sum": ("0.0", "partial += x[index]", "cute.arch.atomic_add(out.iterator, partial)"),
        "dot": ("0.0", "partial += a[index] * b[index]", "cute.arch.atomic_add(out.iterator, partial)"),
        "fp16_dot": ("0.0", "partial += a[index] * b[index]", "cute.arch.atomic_add(out.iterator, partial)"),
        "count": ("cutlass.Int64(0)", "partial += cutlass.Int64(1) if x[index] == target else cutlass.Int64(0)", "cute.arch.atomic_add(out.iterator, partial)"),
        "count2d": ("cutlass.Int64(0)", "partial += cutlass.Int64(1) if x[index] == target else cutlass.Int64(0)", "cute.arch.atomic_add(out.iterator, partial)"),
        "count3d": ("cutlass.Int64(0)", "partial += cutlass.Int64(1) if x[index] == target else cutlass.Int64(0)", "cute.arch.atomic_add(out.iterator, partial)"),
        "mse": ("0.0", "delta = prediction[index] - target[index]\n    partial += delta * delta / n", "cute.arch.atomic_add(out.iterator, partial)"),
        "monte_carlo_integral": ("0.0", "partial += values[index] * (high - low) / n", "cute.arch.atomic_add(out.iterator, partial)"),
        "monte_carlo": ("cutlass.Int64(0)", "point_x = points[2 * index]\n    point_y = points[2 * index + 1]\n    partial += cutlass.Int64(1) if point_x * point_x + point_y * point_y <= 1.0 else cutlass.Int64(0)", "cute.arch.atomic_add(out.iterator, partial)"),
        "ppo": ("0.0", "ratio = cute.exp(new_logp[index] - old_logp[index])\n    clipped = min(1.0 + clip, max(1.0 - clip, ratio))\n    partial -= min(ratio * advantages[index], clipped * advantages[index]) / n", "cute.arch.atomic_add(out.iterator, partial)"),
        "reduce_max": ("-1.0e30", "partial = max(partial, x[index])", "cute.arch.atomic_fmax(out.iterator, partial)"),
    }
    if operation == "histogram":
        return CuteKernelPlan(
            body="""index = thread_x
while index < n:
    cute.arch.atomic_add(out.iterator + x[index], cutlass.Int64(1))
    index += block_dim_x""",
            logical=("1", "1", "1"),
            block=(128, 1, 1),
        )
    selected = expressions.get(operation)
    if selected is None:
        return None
    initial, update, commit = selected
    length = "depth * rows * cols" if operation in {"count2d", "count3d"} else "n"
    body = f"""partial = {initial}
index = thread_x
while index < {length}:
    {update}
    index += block_dim_x
{commit}"""
    return CuteKernelPlan(
        body=body,
        logical=("1", "1", "1"),
        block=(128, 1, 1),
    )


def _rowwise_plan(operation: str) -> CuteKernelPlan | None:
    """Give each row CTA parallel, coalesced column ownership."""
    if operation not in {"softmax", "layernorm", "rmsnorm", "fused_residual_rms"}:
        return None
    if operation == "softmax":
        calculation = """highest = -1.0e30
    for index in range(cols):
        highest = max(highest, x[row * cols + index])
    total = 0.0
    for index in range(cols):
        total += cute.exp(x[row * cols + index] - highest)
    out[row * cols + col] = cute.exp(x[row * cols + col] - highest) / total"""
    elif operation == "layernorm":
        calculation = """total = 0.0
    for index in range(cols):
        total += x[row * cols + index]
    mean = total / cols
    squares = 0.0
    for index in range(cols):
        delta = x[row * cols + index] - mean
        squares += delta * delta
    out[row * cols + col] = (x[row * cols + col] - mean) / cute.sqrt(squares / cols + eps)"""
    else:
        value = "x[row * cols + index] + residual[row * cols + index]" if operation == "fused_residual_rms" else "x[row * cols + index]"
        output_value = "x[row * cols + col] + residual[row * cols + col]" if operation == "fused_residual_rms" else "x[row * cols + col]"
        calculation = f"""squares = 0.0
    for index in range(cols):
        value = {value}
        squares += value * value
    out[row * cols + col] = ({output_value}) / cute.sqrt(squares / cols + eps)"""
    body = f"""col, row = global_x, global_y
if row < rows and col < cols:
    {calculation}"""
    return CuteKernelPlan(
        body=body,
        logical=("cols", "rows", "1"),
        block=(128, 1, 1),
        teaching_reference=True,
    )


def kernel_plan(operation: str) -> CuteKernelPlan:
    """Return the authored plan for an operation, or an empty plan."""
    plan = (
        _vector_plan(operation)
        or _matrix_plan(operation)
        or _cooperative_reduction_plan(operation)
        or _rowwise_plan(operation)
    )
    if plan is not None:
        return plan

    # These contracts have a dummy compatibility parameter whose value happened
    # to be one in tiny fixtures.  It is not a logical ownership dimension.
    if operation in {"attention", "causal_attention", "sliding_attention"}:
        return CuteKernelPlan(
            logical=("value_dim", "seq", "1"), teaching_reference=True
        )
    if operation in {"decaying_attention", "attention_sinks"}:
        return CuteKernelPlan(logical=("dim", "seq", "1"), teaching_reference=True)
    if operation in {
        "inclusive_scan", "exclusive_scan", "compact", "segmented_scan",
        "spmv", "spmm", "gqa", "mha", "mhca", "linear_attention",
        "bfs", "max_window_sum",
    }:
        return CuteKernelPlan(teaching_reference=True)
    return CuteKernelPlan()


def _attention_body(
    *,
    query_count: str,
    key_count: str,
    dim: str,
    q_index: str,
    k_index: str,
    v_index: str,
    out_index: str,
    key_first: str = "0",
    key_last: str | None = None,
    score_bias: str = "0.0",
) -> str:
    """Build a container-free three-pass online-softmax reference."""
    last = key_last or key_count
    return f"""feature, query, head = global_x, global_y, global_z
if query < {query_count} and feature < {dim}:
    first_key = {key_first}
    last_key = {last}
    highest = -1.0e30
    for key in range(first_key, last_key):
        score = 0.0
        for d in range({dim}):
            score += buffer_q[{q_index}] * buffer_k[{k_index}]
        score = score / cute.sqrt({dim} * 1.0) + ({score_bias})
        highest = max(highest, score)
    total = 0.0
    result = 0.0
    for key in range(first_key, last_key):
        score = 0.0
        for d in range({dim}):
            score += buffer_q[{q_index}] * buffer_k[{k_index}]
        score = score / cute.sqrt({dim} * 1.0) + ({score_bias})
        weight = cute.exp(score - highest)
        total += weight
        result += weight * buffer_v[{v_index}]
    buffer_out[{out_index}] = result / total"""


_SAFE_BODIES: dict[str, str] = {
    "inclusive_scan": """i = global_x
if i < parameter_n:
    total = cutlass.Int64(0)
    for j in range(i + 1):
        total += buffer_x[j]
    buffer_out[i] = total""",
    "exclusive_scan": """i = global_x
if i < parameter_n:
    total = cutlass.Int64(0)
    for j in range(i):
        total += buffer_x[j]
    buffer_out[i] = total""",
    "compact": """i = global_x
if i < parameter_n and buffer_x[i] > 0:
    destination = 0
    for j in range(i):
        if buffer_x[j] > 0:
            destination += 1
    buffer_out[destination] = buffer_x[i]
    buffer_count[0] += 1""",
    "maxpool2d": """col, row = global_x, global_y
if row < parameter_out_rows and col < parameter_out_cols:
    highest = -1.0e30
    for dr in range(2):
        for dc in range(2):
            value = buffer_x[(2 * row + dr) * parameter_cols + 2 * col + dc]
            highest = max(highest, value)
    buffer_out[row * parameter_out_cols + col] = highest""",
    "softmax": """row = global_x
if row < parameter_rows:
    start = row * parameter_cols
    highest = -1.0e30
    for col in range(parameter_cols):
        highest = max(highest, buffer_x[start + col])
    total = 0.0
    for col in range(parameter_cols):
        total += cute.exp(buffer_x[start + col] - highest)
    for col in range(parameter_cols):
        buffer_out[start + col] = cute.exp(buffer_x[start + col] - highest) / total""",
    "layernorm": """row = global_x
if row < parameter_rows:
    start = row * parameter_cols
    total = 0.0
    for col in range(parameter_cols):
        total += buffer_x[start + col]
    mean = total / parameter_cols
    squares = 0.0
    for col in range(parameter_cols):
        delta = buffer_x[start + col] - mean
        squares += delta * delta
    scale = cute.sqrt(squares / parameter_cols + parameter_eps)
    for col in range(parameter_cols):
        buffer_out[start + col] = (buffer_x[start + col] - mean) / scale""",
    "rmsnorm": """row = global_x
if row < parameter_rows:
    start = row * parameter_cols
    squares = 0.0
    for col in range(parameter_cols):
        value = buffer_x[start + col]
        squares += value * value
    scale = cute.sqrt(squares / parameter_cols + parameter_eps)
    for col in range(parameter_cols):
        buffer_out[start + col] = buffer_x[start + col] / scale""",
    "nbody": """body = global_x
if body < parameter_bodies:
    x = buffer_positions[2 * body]
    y = buffer_positions[2 * body + 1]
    ax = 0.0
    ay = 0.0
    for other in range(parameter_bodies):
        if other != body:
            dx = buffer_positions[2 * other] - x
            dy = buffer_positions[2 * other + 1] - y
            inv = (dx * dx + dy * dy + parameter_softening ** 2) ** (-1.5)
            ax += dx * inv
            ay += dy * inv
    buffer_out[2 * body] = ax
    buffer_out[2 * body + 1] = ay""",
    "cross_entropy": """row = global_x
if row < parameter_rows:
    start = row * parameter_cols
    highest = -1.0e30
    for col in range(parameter_cols):
        highest = max(highest, buffer_logits[start + col])
    normalizer = 0.0
    for col in range(parameter_cols):
        normalizer += cute.exp(buffer_logits[start + col] - highest)
    target = buffer_targets[row]
    buffer_out[row] = -(buffer_logits[start + target] - highest - cute.log(normalizer))""",
    "gaussian_blur2d": """col, row = global_x, global_y
if row < parameter_rows and col < parameter_cols:
    total = 0.0
    weight_sum = 0.0
    for dr in range(-1, 2):
        for dc in range(-1, 2):
            source_row = row + dr
            source_col = col + dc
            if 0 <= source_row < parameter_rows and 0 <= source_col < parameter_cols:
                row_weight = 2 if dr == 0 else 1
                col_weight = 2 if dc == 0 else 1
                weight = row_weight * col_weight
                total += weight * buffer_image[source_row * parameter_cols + source_col]
                weight_sum += weight
    buffer_out[row * parameter_cols + col] = total / weight_sum""",
    "ols": """i = global_x
if i == 0:
    total_x = 0.0
    total_y = 0.0
    for j in range(parameter_n):
        total_x += buffer_x[j]
        total_y += buffer_y[j]
    mean_x = total_x / parameter_n
    mean_y = total_y / parameter_n
    numerator = 0.0
    denominator = 0.0
    for j in range(parameter_n):
        centered = buffer_x[j] - mean_x
        numerator += centered * (buffer_y[j] - mean_y)
        denominator += centered * centered
    slope = numerator / denominator
    buffer_out[0] = slope
    buffer_out[1] = mean_y - slope * mean_x""",
    "batchnorm": """col = global_x
if col < parameter_cols:
    total = 0.0
    for row in range(parameter_rows):
        total += buffer_x[row * parameter_cols + col]
    mean = total / parameter_rows
    squares = 0.0
    for row in range(parameter_rows):
        delta = buffer_x[row * parameter_cols + col] - mean
        squares += delta * delta
    scale = cute.sqrt(squares / parameter_rows + parameter_eps)
    for row in range(parameter_rows):
        index = row * parameter_cols + col
        buffer_out[index] = (buffer_x[index] - mean) / scale * buffer_gamma[col] + buffer_beta[col]""",
    "subarray1d": """i = global_x
if i == 0:
    total = cutlass.Int64(0)
    for j in range(parameter_start, parameter_end):
        total += buffer_x[j]
    buffer_out[0] = total""",
    "max_window_sum": """start = global_x
if start + parameter_width <= parameter_n:
    total = cutlass.Int64(0)
    for offset in range(parameter_width):
        total += buffer_x[start + offset]
    buffer_out[0] = max(buffer_out[0], cutlass.Float32(total))""",
    "segmented_scan": """i = global_x
if i < parameter_n:
    begin = i
    while begin > 0 and not buffer_starts[begin]:
        begin -= 1
    total = cutlass.Int64(0)
    for j in range(begin, i):
        total += buffer_values[j]
    buffer_out[i] = total""",
    "fused_residual_rms": """row = global_x
if row < parameter_rows:
    start = row * parameter_cols
    squares = 0.0
    for col in range(parameter_cols):
        value = buffer_x[start + col] + buffer_residual[start + col]
        squares += value * value
    scale = cute.sqrt(squares / parameter_cols + parameter_eps)
    for col in range(parameter_cols):
        value = buffer_x[start + col] + buffer_residual[start + col]
        buffer_out[start + col] = value / scale""",
    "lora": """output, local_batch = global_x, global_y
if local_batch < parameter_batch and output < parameter_outputs:
    local_base = 0.0
    for feature in range(parameter_inputs):
        local_base += buffer_x[local_batch * parameter_inputs + feature] * buffer_base[output * parameter_inputs + feature]
    adapter = 0.0
    for local_rank in range(parameter_rank):
        low = 0.0
        for feature in range(parameter_inputs):
            low += buffer_x[local_batch * parameter_inputs + feature] * buffer_a[local_rank * parameter_inputs + feature]
        adapter += low * buffer_b[output * parameter_rank + local_rank]
    buffer_out[local_batch * parameter_outputs + output] = local_base + parameter_alpha / parameter_rank * adapter""",
    "grpo": """group = global_x
if group < parameter_groups:
    start = group * parameter_width
    total = 0.0
    for i in range(parameter_width):
        total += buffer_rewards[start + i]
    mean = total / parameter_width
    squares = 0.0
    for i in range(parameter_width):
        delta = buffer_rewards[start + i] - mean
        squares += delta * delta
    scale = cute.sqrt(squares / parameter_width + parameter_eps)
    for i in range(parameter_width):
        index = start + i
        ratio = cute.exp(buffer_new_logp[index] - buffer_old_logp[index])
        buffer_out[index] = -ratio * (buffer_rewards[index] - mean) / scale""",
    "top_p": """i = global_x
if i < parameter_n:
    rank = 0
    for other in range(parameter_n):
        if buffer_probabilities[other] > buffer_probabilities[i] or (buffer_probabilities[other] == buffer_probabilities[i] and other < i):
            rank += 1
    mass_before = 0.0
    for candidate in range(parameter_n):
        candidate_rank = 0
        for other in range(parameter_n):
            if buffer_probabilities[other] > buffer_probabilities[candidate] or (buffer_probabilities[other] == buffer_probabilities[candidate] and other < candidate):
                candidate_rank += 1
        if candidate_rank < rank:
            mass_before += buffer_probabilities[candidate]
    buffer_out[i] = buffer_probabilities[i] if mass_before < parameter_threshold else 0.0""",
    "moe_topk": """token = global_x
if token < parameter_tokens:
    start = token * parameter_experts
    highest = -1.0e30
    for expert in range(parameter_experts):
        rank = 0
        for other in range(parameter_experts):
            if buffer_scores[start + other] > buffer_scores[start + expert] or (buffer_scores[start + other] == buffer_scores[start + expert] and other < expert):
                rank += 1
        if rank < parameter_topk:
            highest = max(highest, buffer_scores[start + expert])
    total = 0.0
    for expert in range(parameter_experts):
        rank = 0
        for other in range(parameter_experts):
            if buffer_scores[start + other] > buffer_scores[start + expert] or (buffer_scores[start + other] == buffer_scores[start + expert] and other < expert):
                rank += 1
        if rank < parameter_topk:
            total += cute.exp(buffer_scores[start + expert] - highest)
            buffer_indices[token * parameter_topk + rank] = expert
    for rank in range(parameter_topk):
        expert_at_rank = 0
        for expert in range(parameter_experts):
            expert_rank = 0
            for other in range(parameter_experts):
                if buffer_scores[start + other] > buffer_scores[start + expert] or (buffer_scores[start + other] == buffer_scores[start + expert] and other < expert):
                    expert_rank += 1
            if expert_rank == rank:
                expert_at_rank = expert
        buffer_weights[token * parameter_topk + rank] = cute.exp(buffer_scores[start + expert_at_rank] - highest) / total""",
    "swiglu_mlp": """output, local_batch = global_x, global_y
if local_batch < parameter_batch and output < parameter_model:
    result = 0.0
    for local_hidden in range(parameter_hidden):
        local_gate = 0.0
        local_up = 0.0
        for d in range(parameter_model):
            value = buffer_x[local_batch * parameter_model + d]
            local_gate += value * buffer_gate[local_hidden * parameter_model + d]
            local_up += value * buffer_up[local_hidden * parameter_model + d]
        hidden_value = local_gate / (1.0 + cute.exp(-local_gate)) * local_up
        result += hidden_value * buffer_down[output * parameter_hidden + local_hidden]
    buffer_out[local_batch * parameter_model + output] = result""",
    "group_norm": """group, local_batch = global_x, global_y
if local_batch < parameter_batch and group < parameter_groups:
    channels_per_group = parameter_channels // parameter_groups
    count = channels_per_group * parameter_spatial
    total = 0.0
    for channel_offset in range(channels_per_group):
        channel = group * channels_per_group + channel_offset
        for position in range(parameter_spatial):
            index = (local_batch * parameter_channels + channel) * parameter_spatial + position
            total += buffer_x[index]
    mean = total / count
    squares = 0.0
    for channel_offset in range(channels_per_group):
        channel = group * channels_per_group + channel_offset
        for position in range(parameter_spatial):
            index = (local_batch * parameter_channels + channel) * parameter_spatial + position
            delta = buffer_x[index] - mean
            squares += delta * delta
    scale = cute.sqrt(squares / count + parameter_eps)
    for channel_offset in range(channels_per_group):
        channel = group * channels_per_group + channel_offset
        for position in range(parameter_spatial):
            index = (local_batch * parameter_channels + channel) * parameter_spatial + position
            buffer_out[index] = (buffer_x[index] - mean) / scale * buffer_gamma[channel] + buffer_beta[channel]""",
    "boids": """i = global_x
if i < parameter_n:
    x = buffer_positions[2 * i]
    y = buffer_positions[2 * i + 1]
    vx = buffer_velocities[2 * i]
    vy = buffer_velocities[2 * i + 1]
    count = 0
    center_x = 0.0
    center_y = 0.0
    align_x = 0.0
    align_y = 0.0
    separation_x = 0.0
    separation_y = 0.0
    for other in range(parameter_n):
        if other != i:
            dx = buffer_positions[2 * other] - x
            dy = buffer_positions[2 * other + 1] - y
            if dx * dx + dy * dy <= parameter_radius ** 2:
                count += 1
                center_x += buffer_positions[2 * other]
                center_y += buffer_positions[2 * other + 1]
                align_x += buffer_velocities[2 * other]
                align_y += buffer_velocities[2 * other + 1]
                separation_x -= dx
                separation_y -= dy
    if count > 0:
        center_x = center_x / count
        center_y = center_y / count
        align_x = align_x / count
        align_y = align_y / count
        vx += 0.1 * (center_x - x) + 0.1 * (align_x - vx) + 0.05 * separation_x
        vy += 0.1 * (center_y - y) + 0.1 * (align_y - vy) + 0.05 * separation_y
    buffer_out[2 * i] = vx
    buffer_out[2 * i + 1] = vy""",
    "linear_attention": """feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_value_dim:
    denominator = 0.0
    result = 0.0
    for key in range(parameter_seq):
        score = 0.0
        for d in range(parameter_dim):
            q_value = max(buffer_q[query * parameter_dim + d], 0.0) + 1.0
            k_value = max(buffer_k[key * parameter_dim + d], 0.0) + 1.0
            score += q_value * k_value
        denominator += score
        result += score * buffer_v[key * parameter_value_dim + feature]
    buffer_out[query * parameter_value_dim + feature] = result / denominator""",
    "apsp": """i = global_x
if i == 0:
    for index in range(parameter_n * parameter_n):
        buffer_out[index] = buffer_weights[index]
    for middle in range(parameter_n):
        for source in range(parameter_n):
            for target in range(parameter_n):
                index = source * parameter_n + target
                candidate = buffer_out[source * parameter_n + middle] + buffer_out[middle * parameter_n + target]
                buffer_out[index] = min(buffer_out[index], candidate)""",
    "gae": """local_batch = global_x
if local_batch < parameter_batch:
    advantage = 0.0
    for offset in range(parameter_length):
        step = parameter_length - offset - 1
        reward_index = local_batch * parameter_length + step
        value_index = local_batch * (parameter_length + 1) + step
        delta = buffer_rewards[reward_index] + parameter_gamma * buffer_values[value_index + 1] - buffer_values[value_index]
        advantage = delta + parameter_gamma * parameter_lam * advantage
        buffer_out[reward_index] = advantage""",
    "grayscale": """pixel = global_x
if pixel < parameter_pixels:
    base = 3 * pixel
    red = cutlass.Float32(buffer_rgb[base])
    green = cutlass.Float32(buffer_rgb[base + 1])
    blue = cutlass.Float32(buffer_rgb[base + 2])
    buffer_out[pixel] = 0.299 * red + 0.587 * green + 0.114 * blue""",
    "int8_matmul": """col, row = global_x, global_y
if row < parameter_m and col < parameter_n:
    accumulator = cutlass.Int64(0)
    for inner in range(parameter_k):
        accumulator += buffer_a[row * parameter_k + inner] * buffer_b[inner * parameter_n + col]
    scaled = cutlass.Float32(accumulator) * parameter_scale_a * parameter_scale_b
    buffer_out[row * parameter_n + col] = scaled""",
    "rope": """pair, position = global_x, global_y
if position < parameter_seq and 2 * pair + 1 < parameter_dim:
    exponent = cutlass.Float32(2 * pair) / cutlass.Float32(parameter_dim)
    frequency = cute.exp(9.210340371976184 * exponent)
    angle = cutlass.Float32(position) / frequency
    cosine = cute.cos(angle)
    sine = cute.sin(angle)
    index = position * parameter_dim + 2 * pair
    left = buffer_x[index]
    right = buffer_x[index + 1]
    buffer_out[index] = left * cosine - right * sine
    buffer_out[index + 1] = left * sine + right * cosine""",
    "digit_adder": """i = global_x
if i == 0:
    carry = cutlass.Int64(0)
    for digit in range(parameter_n):
        total = buffer_a[digit] + buffer_b[digit] + carry
        buffer_out[digit] = total % cutlass.Int64(10)
        carry = total // cutlass.Int64(10)
    buffer_out[parameter_n] = carry""",
    "int4_matmul": """col, row = global_x, global_y
if row < parameter_m and col < parameter_n:
    total = cutlass.Float32(0.0)
    for inner in range(parameter_k):
        weight_index = inner * parameter_n + col
        byte = buffer_packed[weight_index // 2]
        nibble = byte >> (4 * (weight_index % 2)) & 15
        weight = nibble - 16 if nibble >= 8 else nibble
        total += buffer_activations[row * parameter_k + inner] * cutlass.Float32(weight)
    buffer_out[row * parameter_n + col] = total * parameter_scale""",
}


def native_safe_body(operation: str) -> str | None:
    """Return a CuTe-frontend-safe body for dynamic-Python references."""
    body = _SAFE_BODIES.get(operation)
    if body is not None:
        return body

    if operation == "alibi_attention":
        return _attention_body(
            query_count="parameter_seq", key_count="parameter_seq",
            dim="parameter_dim",
            q_index="query * parameter_dim + d",
            k_index="key * parameter_dim + d",
            v_index="key * parameter_dim + feature",
            out_index="query * parameter_dim + feature",
            key_last="query + 1",
            score_bias="-parameter_slope * (query - key)",
        )
    if operation in {"mha", "mhca"}:
        return _attention_body(
            query_count="parameter_queries", key_count="parameter_keys",
            dim="parameter_dim",
            q_index="(head * parameter_queries + query) * parameter_dim + d",
            k_index="(head * parameter_keys + key) * parameter_dim + d",
            v_index="(head * parameter_keys + key) * parameter_dim + feature",
            out_index="(head * parameter_queries + query) * parameter_dim + feature",
        )
    if operation == "gqa":
        prefix = "kv_head = head // parameter_group\n    "
        return _attention_body(
            query_count="parameter_seq", key_count="parameter_seq",
            dim="parameter_dim",
            q_index="(head * parameter_seq + query) * parameter_dim + d",
            k_index="(kv_head * parameter_seq + key) * parameter_dim + d",
            v_index="(kv_head * parameter_seq + key) * parameter_dim + feature",
            out_index="(head * parameter_seq + query) * parameter_dim + feature",
        ).replace(
            "if query < parameter_seq and feature < parameter_dim:\n    ",
            "if head < parameter_heads and query < parameter_seq and feature < parameter_dim:\n    " + prefix,
        )
    if operation == "decaying_attention":
        return _attention_body(
            query_count="parameter_seq", key_count="parameter_seq",
            dim="parameter_dim",
            q_index="query * parameter_dim + d",
            k_index="key * parameter_dim + d",
            v_index="key * parameter_dim + feature",
            out_index="query * parameter_dim + feature",
            key_last="query + 1",
            score_bias="-parameter_decay * (query - key)",
        )
    if operation == "int8_kv_attention":
        body = _attention_body(
            query_count="1", key_count="parameter_seq", dim="parameter_dim",
            q_index="d", k_index="key * parameter_dim + d",
            v_index="key * parameter_dim + feature",
            out_index="feature",
        )
        return body.replace("buffer_q[", "buffer_query[").replace(
            "buffer_k[key * parameter_dim + d]",
            "cutlass.Float32(buffer_keys[key * parameter_dim + d]) * parameter_key_scale",
        ).replace(
            "buffer_v[key * parameter_dim + feature]",
            "cutlass.Float32(buffer_values[key * parameter_dim + feature]) * parameter_value_scale",
        )
    if operation == "attention_sinks":
        return """feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_dim:
    local_first = max(0, query - parameter_window + 1)
    highest = -1.0e30
    for key in range(query + 1):
        if key < parameter_sink_count or key >= local_first:
            score = 0.0
            for d in range(parameter_dim):
                score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
            highest = max(highest, score / cute.sqrt(parameter_dim * 1.0))
    total = 0.0
    result = 0.0
    for key in range(query + 1):
        if key < parameter_sink_count or key >= local_first:
            score = 0.0
            for d in range(parameter_dim):
                score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
            weight = cute.exp(score / cute.sqrt(parameter_dim * 1.0) - highest)
            total += weight
            result += weight * buffer_v[key * parameter_dim + feature]
    buffer_out[query * parameter_dim + feature] = result / total"""
    if operation == "gpt2_block":
        return """row = global_x
if row < parameter_rows:
    start = row * parameter_dim
    total = 0.0
    for d in range(parameter_dim):
        total += buffer_x[start + d]
    mean = total / parameter_dim
    squares = 0.0
    for d in range(parameter_dim):
        delta = buffer_x[start + d] - mean
        squares += delta * delta
    norm_scale = cute.sqrt(squares / parameter_dim + parameter_eps)
    for output in range(parameter_dim):
        mixed_output = buffer_x[start + output]
        for d in range(parameter_dim):
            normalized = (buffer_x[start + d] - mean) / norm_scale
            mixed_output += normalized * buffer_mix[output * parameter_dim + d]
        result = mixed_output
        for hidden in range(parameter_dim):
            mixed_hidden = buffer_x[start + hidden]
            for d in range(parameter_dim):
                normalized = (buffer_x[start + d] - mean) / norm_scale
                mixed_hidden += normalized * buffer_mix[hidden * parameter_dim + d]
            activated = 0.5 * mixed_hidden * (1.0 + cute.tanh(0.7978845608028654 * (mixed_hidden + 0.044715 * mixed_hidden ** 3)))
            result += activated * buffer_ff[output * parameter_dim + hidden]
        buffer_out[start + output] = result"""
    if operation == "llama_block":
        return """row = global_x
if row < parameter_rows:
    start = row * parameter_dim
    squares = 0.0
    for d in range(parameter_dim):
        value = buffer_x[start + d]
        squares += value * value
    norm_scale = cute.sqrt(squares / parameter_dim + parameter_eps)
    for output in range(parameter_dim):
        mixed_output = buffer_x[start + output]
        for d in range(parameter_dim):
            normalized = buffer_x[start + d] / norm_scale
            mixed_output += normalized * buffer_mix[output * parameter_dim + d]
        result = mixed_output
        for hidden in range(parameter_dim):
            mixed_hidden = buffer_x[start + hidden]
            for d in range(parameter_dim):
                normalized = buffer_x[start + d] / norm_scale
                mixed_hidden += normalized * buffer_mix[hidden * parameter_dim + d]
            activated = mixed_hidden / (1.0 + cute.exp(-mixed_hidden)) * mixed_hidden
            result += activated * buffer_ff[output * parameter_dim + hidden]
        buffer_out[start + output] = result"""
    return None


__all__ = ["CuteKernelPlan", "authored_program", "kernel_plan", "native_safe_body"]
