"""Authored CuTe programs for cooperative normalization and attention.

These programs deliberately split reusable row statistics and attention
scores into device workspaces.  The generic scalar emitter cannot express
that orchestration without recomputing the same reduction for every output.
"""

from __future__ import annotations


_ROW_OPERATION_BY_TASK = {
    "softmax": "softmax",
    "layernorm": "layernorm",
    "rmsnorm": "rmsnorm",
    "fused_residual_rms": "fused_residual_rms",
}

_ATTENTION_OPERATION_BY_TASK = {
    "attention": "dense",
    "causal_attention": "causal",
    "sliding_attention": "sliding",
    "alibi_attention": "alibi",
    "gqa": "gqa",
    "decaying_attention": "decay",
    "int8_kv_attention": "quantized",
    "attention_sinks": "sinks",
    "mha": "mha",
    "mhca": "mhca",
}


def authored_program(operation: str) -> str | None:
    """Return a complete CuTe program for a critical row/attention kernel."""
    row_kind = _ROW_OPERATION_BY_TASK.get(operation)
    if row_kind is not None:
        return _row_program(row_kind)
    attention_kind = _ATTENTION_OPERATION_BY_TASK.get(operation)
    if attention_kind is not None:
        return _attention_program(attention_kind)
    if operation == "linear_attention":
        return _linear_attention_program()
    return None


def _row_program(kind: str) -> str:
    if kind == "softmax":
        inputs = "x: cute.Tensor, out: cute.Tensor"
        solve_inputs = inputs
        first_name, second_name = "scratch_max", "scratch_sum"
        first_initial, second_initial = "-1.0e30", "0.0"
        first_update = "cute.arch.atomic_fmax(scratch_first.iterator + row, x[index])"
        second_value = "cute.exp(x[index] - scratch_first[row])"
        output_value = (
            "cute.exp(x[index] - scratch_first[row]) / scratch_second[row]"
        )
    elif kind == "layernorm":
        inputs = "x: cute.Tensor, out: cute.Tensor"
        solve_inputs = inputs
        first_name, second_name = "scratch_sum", "scratch_sumsq"
        first_initial = second_initial = "0.0"
        first_update = "cute.arch.atomic_add(scratch_first.iterator + row, x[index])"
        second_value = "x[index] * x[index]"
        output_value = (
            "(x[index] - mean) / cute.sqrt(max(scratch_second[row] / cols "
            "- mean * mean, 0.0) + eps)"
        )
    elif kind == "rmsnorm":
        inputs = "x: cute.Tensor, out: cute.Tensor"
        solve_inputs = inputs
        first_name, second_name = "scratch_unused", "scratch_sumsq"
        first_initial = second_initial = "0.0"
        first_update = (
            "cute.arch.atomic_add(scratch_first.iterator + row, "
            "cutlass.Float32(0.0))"
        )
        second_value = "x[index] * x[index]"
        output_value = "x[index] / cute.sqrt(scratch_second[row] / cols + eps)"
    else:
        inputs = "x: cute.Tensor, residual: cute.Tensor, out: cute.Tensor"
        solve_inputs = inputs
        first_name, second_name = "scratch_unused", "scratch_sumsq"
        first_initial = second_initial = "0.0"
        first_update = (
            "cute.arch.atomic_add(scratch_first.iterator + row, "
            "cutlass.Float32(0.0))"
        )
        second_value = "value * value"
        output_value = "value / cute.sqrt(scratch_second[row] / cols + eps)"

    value_load = (
        "value = x[index] + residual[index]"
        if kind == "fused_residual_rms"
        else "value = x[index]"
    )
    mean_line = (
        "mean = scratch_first[row] / cols"
        if kind == "layernorm"
        else "mean = 0.0"
    )
    return f'''import cutlass
import cutlass.cute as cute


@cute.kernel
def initialize_row_stats(
    scratch_first: cute.Tensor,
    scratch_second: cute.Tensor,
    rows: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    row = block_x * block_dim_x + thread_x
    if row < rows:
        scratch_first[row] = {first_initial}
        scratch_second[row] = {second_initial}


@cute.kernel
def reduce_row_first(
    {inputs},
    scratch_first: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    if row < rows:
        col = thread_x
        while col < cols:
            index = row * cols + col
            {first_update}
            col += 128


@cute.kernel
def reduce_row_second(
    {inputs},
    scratch_first: cute.Tensor,
    scratch_second: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    if row < rows:
        col = thread_x
        while col < cols:
            index = row * cols + col
            {value_load}
            contribution = {second_value}
            cute.arch.atomic_add(scratch_second.iterator + row, contribution)
            col += 128


@cute.kernel
def apply_row_result(
    {inputs},
    scratch_first: cute.Tensor,
    scratch_second: cute.Tensor,
    rows: cutlass.Int32,
    cols: cutlass.Int32,
    eps: cutlass.Float32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    if row < rows:
        {mean_line}
        col = thread_x
        while col < cols:
            index = row * cols + col
            {value_load}
            out[index] = {output_value}
            col += 128


@cute.jit
def solve(
    {solve_inputs},
    rows: cutlass.Int32,
    cols: cutlass.Int32,
    eps: cutlass.Float32,
    {first_name}: cute.Tensor,
    {second_name}: cute.Tensor,
):
    # One CTA cooperates on each row.  The two row-sized workspaces preserve
    # reduction results so every output feature only performs its final map.
    stats_grid = ((rows + 127) // 128, 1, 1)
    row_grid = (rows, 1, 1)
    initialize_row_stats({first_name}, {second_name}, rows).launch(
        grid=stats_grid, block=(128, 1, 1)
    )
    reduce_row_first({', '.join(name.split(':')[0].strip() for name in inputs.split(', '))}, {first_name}, rows, cols).launch(
        grid=row_grid, block=(128, 1, 1)
    )
    reduce_row_second({', '.join(name.split(':')[0].strip() for name in inputs.split(', '))}, {first_name}, {second_name}, rows, cols).launch(
        grid=row_grid, block=(128, 1, 1)
    )
    apply_row_result({', '.join(name.split(':')[0].strip() for name in inputs.split(', '))}, {first_name}, {second_name}, rows, cols, eps).launch(
        grid=row_grid, block=(128, 1, 1)
    )
'''


def _attention_program(kind: str) -> str:
    if kind in {"dense", "causal", "sliding"}:
        signature = (
            "q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor, "
            "seq: cutlass.Int32, dim: cutlass.Int32, "
            "value_dim: cutlass.Int32, window: cutlass.Int32"
        )
        arguments = "q, k, v, out, seq, dim, value_dim, window"
        rows, key_count, output_dim = "seq", "seq", "value_dim"
        query_index = "query_position * dim + inner"
        key_index = "key * dim + inner"
        value_index = "key * value_dim + feature"
        output_index = "query_position * value_dim + feature"
        allowed = {
            "dense": "True",
            "causal": "key <= query_position",
            "sliding": "key >= max(0, query_position - window) and key < min(seq, query_position + window + 1)",
        }[kind]
        bias = "0.0"
    elif kind in {"alibi", "decay", "sinks"}:
        scalar = "slope: cutlass.Float32" if kind == "alibi" else (
            "decay: cutlass.Float32" if kind == "decay" else "decay: cutlass.Float32"
        )
        signature = (
            "q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor, "
            f"seq: cutlass.Int32, dim: cutlass.Int32, {scalar}, "
            "sink_count: cutlass.Int32, window: cutlass.Int32"
        )
        arguments = (
            "q, k, v, out, seq, dim, "
            + ("slope" if kind == "alibi" else "decay")
            + ", sink_count, window"
        )
        # ALiBi's public contract omits the two sink parameters.
        if kind == "alibi":
            signature = (
                "q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor, "
                "seq: cutlass.Int32, dim: cutlass.Int32, slope: cutlass.Float32"
            )
            arguments = "q, k, v, out, seq, dim, slope"
        rows, key_count, output_dim = "seq", "seq", "dim"
        query_index = "query_position * dim + inner"
        key_index = "key * dim + inner"
        value_index = "key * dim + feature"
        output_index = "query_position * dim + feature"
        allowed = (
            "key <= query_position" if kind != "sinks" else
            "key < sink_count or (key <= query_position and key >= query_position - window + 1)"
        )
        bias = (
            "-slope * (query_position - key)" if kind == "alibi" else
            "-decay * (query_position - key)" if kind == "decay" else "0.0"
        )
    elif kind == "quantized":
        signature = (
            "query: cute.Tensor, keys: cute.Tensor, values: cute.Tensor, "
            "out: cute.Tensor, seq: cutlass.Int32, dim: cutlass.Int32, "
            "key_scale: cutlass.Float32, value_scale: cutlass.Float32"
        )
        arguments = "query, keys, values, out, seq, dim, key_scale, value_scale"
        rows, key_count, output_dim = "1", "seq", "dim"
        query_index = "inner"
        key_index = "key * dim + inner"
        value_index = "key * dim + feature"
        output_index = "feature"
        allowed, bias = "True", "0.0"
    elif kind == "gqa":
        signature = (
            "q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor, "
            "heads: cutlass.Int32, kv_heads: cutlass.Int32, seq: cutlass.Int32, "
            "dim: cutlass.Int32, group: cutlass.Int32"
        )
        arguments = "q, k, v, out, heads, kv_heads, seq, dim, group"
        rows, key_count, output_dim = "heads * seq", "seq", "dim"
        query_index = "(head * seq + query_position) * dim + inner"
        key_index = "((head // group) * seq + key) * dim + inner"
        value_index = "((head // group) * seq + key) * dim + feature"
        output_index = "(head * seq + query_position) * dim + feature"
        allowed, bias = "True", "0.0"
    else:
        signature = (
            "q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor, "
            "heads: cutlass.Int32, queries: cutlass.Int32, keys: cutlass.Int32, "
            "dim: cutlass.Int32"
        )
        arguments = "q, k, v, out, heads, queries, keys, dim"
        rows, key_count, output_dim = "heads * queries", "keys", "dim"
        query_index = "(head * queries + query_position) * dim + inner"
        key_index = "(head * keys + key) * dim + inner"
        value_index = "(head * keys + key) * dim + feature"
        output_index = "(head * queries + query_position) * dim + feature"
        allowed, bias = "True", "0.0"

    q_name = "query" if kind == "quantized" else "q"
    k_name = "keys" if kind == "quantized" else "k"
    v_name = "values" if kind == "quantized" else "v"
    key_value = (
        f"cutlass.Float32({k_name}[{key_index}]) * key_scale"
        if kind == "quantized" else f"{k_name}[{key_index}]"
    )
    value_value = (
        f"cutlass.Float32({v_name}[{value_index}]) * value_scale"
        if kind == "quantized" else f"{v_name}[{value_index}]"
    )
    head_partitioned = kind in {"gqa", "mha", "mhca"}
    query_extent = "seq" if kind == "gqa" else "queries"
    if head_partitioned:
        # Flatten (head, query) into Y.  Native CuTe's dynamic 3-D launch path
        # produced incorrect head selection for transformed fixtures, while
        # this equivalent 2-D mapping is also simpler and fully coalesced.
        attention_coordinates = f'''row = block_y * block_dim_y + thread_y
    head = row // {query_extent}
    query_position = row - head * {query_extent}'''
        grid_rows = rows
        grid_heads = "1"
    else:
        attention_coordinates = f'''query_position = block_y * block_dim_y + thread_y
    head = block_z
    row = head * {rows} + query_position'''
        grid_rows = "seq" if kind not in {"mha", "mhca"} else "queries"
        grid_heads = "1"
    return f'''import cutlass
import cutlass.cute as cute


@cute.kernel
def initialize_attention_rows(
    scratch_max: cute.Tensor,
    scratch_sum: cute.Tensor,
    row_count: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    row = block_x * block_dim_x + thread_x
    if row < row_count:
        scratch_max[row] = -1.0e30
        scratch_sum[row] = 0.0


@cute.kernel
def build_attention_scores(
    {signature},
    scratch_scores: cute.Tensor,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, block_z = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    key = block_x * block_dim_x + thread_x
    {attention_coordinates}
    if row < {rows} and key < {key_count}:
        if {allowed}:
            score = cutlass.Float32(0.0)
            for inner in range(dim):
                score += {q_name}[{query_index}] * ({key_value})
            scratch_scores[row * {key_count} + key] = score / cute.sqrt(dim * 1.0) + ({bias})
        else:
            scratch_scores[row * {key_count} + key] = -1.0e30


@cute.kernel
def reduce_attention_max(
    scratch_scores: cute.Tensor,
    scratch_max: cute.Tensor,
    row_count: cutlass.Int32,
    key_count: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    if row < row_count:
        key = thread_x
        while key < key_count:
            cute.arch.atomic_fmax(
                scratch_max.iterator + row, scratch_scores[row * key_count + key]
            )
            key += 128


@cute.kernel
def reduce_attention_sum(
    scratch_scores: cute.Tensor,
    scratch_max: cute.Tensor,
    scratch_sum: cute.Tensor,
    row_count: cutlass.Int32,
    key_count: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    if row < row_count:
        key = thread_x
        while key < key_count:
            weight = cute.exp(
                scratch_scores[row * key_count + key] - scratch_max[row]
            )
            cute.arch.atomic_add(scratch_sum.iterator + row, weight)
            key += 128


@cute.kernel
def apply_attention_values(
    {signature},
    scratch_scores: cute.Tensor,
    scratch_max: cute.Tensor,
    scratch_sum: cute.Tensor,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, block_z = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    feature = block_x * block_dim_x + thread_x
    {attention_coordinates}
    if row < {rows} and feature < {output_dim}:
        total = cutlass.Float32(0.0)
        for key in range({key_count}):
            weight = cute.exp(
                scratch_scores[row * {key_count} + key] - scratch_max[row]
            ) / scratch_sum[row]
            total += weight * ({value_value})
        out[{output_index}] = total


@cute.jit
def solve(
    {signature},
    scratch_scores: cute.Tensor,
    scratch_max: cute.Tensor,
    scratch_sum: cute.Tensor,
):
    # Scores are produced once per query/key pair.  Cooperative row reductions
    # reuse them for stable softmax before output features blend values.
    row_count = {rows}
    key_count = {key_count}
    score_grid = ((key_count + 15) // 16, ({grid_rows} + 7) // 8, {grid_heads})
    output_grid = (({output_dim} + 15) // 16, ({grid_rows} + 7) // 8, {grid_heads})
    init_grid = ((row_count + 127) // 128, 1, 1)
    initialize_attention_rows(scratch_max, scratch_sum, row_count).launch(
        grid=init_grid, block=(128, 1, 1)
    )
    build_attention_scores({arguments}, scratch_scores).launch(
        grid=score_grid, block=(16, 8, 1)
    )
    reduce_attention_max(scratch_scores, scratch_max, row_count, key_count).launch(
        grid=(row_count, 1, 1), block=(128, 1, 1)
    )
    reduce_attention_sum(scratch_scores, scratch_max, scratch_sum, row_count, key_count).launch(
        grid=(row_count, 1, 1), block=(128, 1, 1)
    )
    apply_attention_values({arguments}, scratch_scores, scratch_max, scratch_sum).launch(
        grid=output_grid, block=(16, 8, 1)
    )
'''


def _linear_attention_program() -> str:
    return '''import cutlass
import cutlass.cute as cute


@cute.kernel
def build_linear_summary(
    k: cute.Tensor,
    v: cute.Tensor,
    scratch_summary: cute.Tensor,
    scratch_key_sum: cute.Tensor,
    seq: cutlass.Int32,
    dim: cutlass.Int32,
    value_dim: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    feature = block_x * block_dim_x + thread_x
    inner = block_y * block_dim_y + thread_y
    if inner < dim and feature < value_dim:
        total = cutlass.Float32(0.0)
        for key in range(seq):
            key_phi = max(k[key * dim + inner], 0.0) + 1.0
            total += key_phi * v[key * value_dim + feature]
        scratch_summary[inner * value_dim + feature] = total
    if inner < dim and feature == 0:
        total = cutlass.Float32(0.0)
        for key in range(seq):
            total += max(k[key * dim + inner], 0.0) + 1.0
        scratch_key_sum[inner] = total


@cute.kernel
def apply_linear_summary(
    q: cute.Tensor,
    out: cute.Tensor,
    scratch_summary: cute.Tensor,
    scratch_key_sum: cute.Tensor,
    seq: cutlass.Int32,
    dim: cutlass.Int32,
    value_dim: cutlass.Int32,
):
    thread_x, thread_y, _ = cute.arch.thread_idx()
    block_x, block_y, _ = cute.arch.block_idx()
    block_dim_x, block_dim_y, _ = cute.arch.block_dim()
    feature = block_x * block_dim_x + thread_x
    query = block_y * block_dim_y + thread_y
    if query < seq and feature < value_dim:
        numerator = cutlass.Float32(0.0)
        denominator = cutlass.Float32(0.0)
        for inner in range(dim):
            query_phi = max(q[query * dim + inner], 0.0) + 1.0
            numerator += query_phi * scratch_summary[inner * value_dim + feature]
            denominator += query_phi * scratch_key_sum[inner]
        out[query * value_dim + feature] = numerator / denominator


@cute.jit
def solve(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    out: cute.Tensor,
    seq: cutlass.Int32,
    dim: cutlass.Int32,
    value_dim: cutlass.Int32,
    scratch_summary: cute.Tensor,
    scratch_key_sum: cute.Tensor,
):
    # Reassociation forms phi(K)^T V once.  This restores linear sequence
    # complexity while keeping both feature axes tiled across ordinary CTAs.
    summary_grid = ((value_dim + 15) // 16, (dim + 7) // 8, 1)
    output_grid = ((value_dim + 15) // 16, (seq + 7) // 8, 1)
    build_linear_summary(
        k, v, scratch_summary, scratch_key_sum, seq, dim, value_dim
    ).launch(grid=summary_grid, block=(16, 8, 1))
    apply_linear_summary(
        q, out, scratch_summary, scratch_key_sum, seq, dim, value_dim
    ).launch(grid=output_grid, block=(16, 8, 1))
'''


__all__ = ["authored_program"]
