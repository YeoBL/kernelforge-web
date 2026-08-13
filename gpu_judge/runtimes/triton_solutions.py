"""Authored Triton references for operations that need structural GPU kernels.

The generic scalar translator remains useful for small elementwise exercises.
This catalog owns reductions, scans, sparse rows, attention, selection, and
graph operations whose natural Triton implementation needs vector tiles or
multiple explicitly launched helpers.
"""

from __future__ import annotations

from gpu_judge.engine import _SPECS_BY_ID
from gpu_judge.runtimes.triton_must_composites import triton_must_composite_solution
from gpu_judge.runtimes.triton_must_reductions import triton_must_reduction_solution
from gpu_judge.runtimes.triton_must_scans_selection import triton_must_scan_selection_solution
from gpu_judge.runtimes.triton_must_spectral_graph import triton_must_spectral_graph_solution
from gpu_judge.runtimes.triton_should_attention import triton_should_attention_solution
from gpu_judge.runtimes.triton_should_dense import triton_should_dense_solution
from gpu_judge.runtimes.triton_should_scans_apsp import triton_should_scans_apsp_solution
from gpu_judge.runtimes.triton_should_stats_sparse import triton_should_stats_sparse_solution


_IMPORTS = """import triton
import triton.language as tl

"""

# These sources deliberately favor a compact, inspectable statement of the
# algorithm over a production-scale multi-CTA implementation.  Keep the marker
# in generated source so native calibration can exclude them automatically.
_TEACHING_REFERENCE = "# KF_TEACHING_REFERENCE: correctness-oriented; exclude from performance calibration.\n\n"


def _sliding_attention_candidate(operation: str) -> str | None:
    if operation != "sliding_attention":
        return None
    return _IMPORTS + """@triton.jit
def sliding_kernel(q, k, v, out, seq, dim, value_dim, window, WINDOW: tl.constexpr, DIM: tl.constexpr, VALUE_DIM: tl.constexpr, BLOCK_DIM: tl.constexpr, BLOCK_VALUE: tl.constexpr):
    query = tl.program_id(0)
    value_offsets = tl.program_id(1) * BLOCK_VALUE + tl.arange(0, BLOCK_VALUE)
    value_mask = value_offsets < value_dim
    features = tl.arange(0, BLOCK_DIM)
    feature_mask = features < dim
    query_values = tl.load(q + query * dim + features, mask=feature_mask, other=0.0)
    highest = -float("inf")
    for relative in tl.static_range(-WINDOW, WINDOW + 1):
        key = query + relative
        active = (key >= 0) & (key < seq)
        key_values = tl.load(k + key * dim + features, mask=feature_mask & active, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0)
        highest = tl.maximum(highest, tl.where(active, score, -float("inf")))
    denominator = 0.0
    result = tl.zeros((BLOCK_VALUE,), tl.float32)
    for relative in tl.static_range(-WINDOW, WINDOW + 1):
        key = query + relative
        active = (key >= 0) & (key < seq)
        key_values = tl.load(k + key * dim + features, mask=feature_mask & active, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0)
        weight = tl.where(active, tl.exp(score - highest), 0.0)
        values = tl.load(v + key * value_dim + value_offsets, mask=value_mask & active, other=0.0)
        denominator += weight
        result += weight * values
    tl.store(out + query * value_dim + value_offsets, result / denominator, mask=value_mask)

def solve(buffers, params):
    block_dim = triton.next_power_of_2(params["dim"])
    block_value = min(64, triton.next_power_of_2(params["value_dim"]))
    grid = (params["seq"], triton.cdiv(params["value_dim"], block_value))
    sliding_kernel[grid](buffers["q"], buffers["k"], buffers["v"], buffers["out"], params["seq"], params["dim"], params["value_dim"], params["window"], WINDOW=params["window"], DIM=params["dim"], VALUE_DIM=params["value_dim"], BLOCK_DIM=block_dim, BLOCK_VALUE=block_value)
"""


def _row_reduction(operation: str) -> str | None:
    bodies = {
        "softmax": """@triton.jit
def row_kernel(x, out, rows, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < cols
    values = tl.load(x + row * cols + offsets, mask=mask, other=-float("inf"))
    highest = tl.max(values, axis=0)
    numerator = tl.exp(values - highest)
    denominator = tl.sum(tl.where(mask, numerator, 0.0), axis=0)
    tl.store(out + row * cols + offsets, numerator / denominator, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["cols"])
    row_kernel[(params["rows"],)](buffers["x"], buffers["out"], params["rows"], params["cols"], params["eps"], BLOCK=block)
""",
        "layernorm": """@triton.jit
def row_kernel(x, out, rows, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < cols
    values = tl.load(x + row * cols + offsets, mask=mask, other=0.0)
    anchor = tl.load(x + row * cols)
    offset_values = tl.where(mask, values - anchor, 0.0)
    offset_mean = tl.sum(offset_values, axis=0) / cols
    centered = tl.where(mask, offset_values - offset_mean, 0.0)
    constant_row = tl.sum((offset_values != 0.0).to(tl.int32), axis=0) == 0
    centered = tl.where(constant_row, 0.0, centered)
    variance = tl.sum(centered * centered, axis=0) / cols
    tl.store(out + row * cols + offsets, centered / tl.sqrt(variance + eps), mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["cols"])
    row_kernel[(params["rows"],)](buffers["x"], buffers["out"], params["rows"], params["cols"], params["eps"], BLOCK=block)
""",
        "rmsnorm": """@triton.jit
def row_kernel(x, out, rows, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < cols
    values = tl.load(x + row * cols + offsets, mask=mask, other=0.0)
    mean_square = tl.sum(values * values, axis=0) / cols
    tl.store(out + row * cols + offsets, values / tl.sqrt(mean_square + eps), mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["cols"])
    row_kernel[(params["rows"],)](buffers["x"], buffers["out"], params["rows"], params["cols"], params["eps"], BLOCK=block)
""",
        "cross_entropy": """@triton.jit
def row_kernel(logits, targets, out, rows, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < cols
    values = tl.load(logits + row * cols + offsets, mask=mask, other=-float("inf"))
    highest = tl.max(values, axis=0)
    normalizer = tl.sum(tl.exp(values - highest), axis=0)
    target = tl.load(targets + row)
    selected = tl.load(logits + row * cols + target)
    tl.store(out + row, -(selected - highest - tl.log(normalizer)))

def solve(buffers, params):
    block = triton.next_power_of_2(params["cols"])
    row_kernel[(params["rows"],)](buffers["logits"], buffers["targets"], buffers["out"], params["rows"], params["cols"], BLOCK=block)
""",
        "ols": """@triton.jit
def regression_kernel(x, y, out, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    x_values = tl.load(x + offsets, mask=mask, other=0.0)
    y_values = tl.load(y + offsets, mask=mask, other=0.0)
    mean_x = tl.sum(x_values, axis=0) / n
    mean_y = tl.sum(y_values, axis=0) / n
    centered_x = tl.where(mask, x_values - mean_x, 0.0)
    centered_y = tl.where(mask, y_values - mean_y, 0.0)
    slope = tl.sum(centered_x * centered_y, axis=0) / tl.sum(centered_x * centered_x, axis=0)
    tl.store(out, slope)
    tl.store(out + 1, mean_y - slope * mean_x)

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    regression_kernel[(1,)](buffers["x"], buffers["y"], buffers["out"], params["n"], BLOCK=block)
""",
        "batchnorm": """@triton.jit
def feature_kernel(x, gamma, beta, out, rows, cols, eps, BLOCK: tl.constexpr):
    feature = tl.program_id(0)
    row_offsets = tl.arange(0, BLOCK)
    mask = row_offsets < rows
    indices = row_offsets * cols + feature
    values = tl.load(x + indices, mask=mask, other=0.0)
    anchor = tl.load(x + feature)
    offset_values = tl.where(mask, values - anchor, 0.0)
    offset_mean = tl.sum(offset_values, axis=0) / rows
    centered = tl.where(mask, offset_values - offset_mean, 0.0)
    constant_feature = tl.sum((offset_values != 0.0).to(tl.int32), axis=0) == 0
    centered = tl.where(constant_feature, 0.0, centered)
    variance = tl.sum(centered * centered, axis=0) / rows
    scale = tl.load(gamma + feature)
    shift = tl.load(beta + feature)
    tl.store(out + indices, centered / tl.sqrt(variance + eps) * scale + shift, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["rows"])
    feature_kernel[(params["cols"],)](buffers["x"], buffers["gamma"], buffers["beta"], buffers["out"], params["rows"], params["cols"], params["eps"], BLOCK=block)
""",
        "fused_residual_rms": """@triton.jit
def row_kernel(x, residual, out, rows, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < cols
    indices = row * cols + offsets
    combined = tl.load(x + indices, mask=mask, other=0.0) + tl.load(residual + indices, mask=mask, other=0.0)
    mean_square = tl.sum(combined * combined, axis=0) / cols
    tl.store(out + indices, combined / tl.sqrt(mean_square + eps), mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["cols"])
    row_kernel[(params["rows"],)](buffers["x"], buffers["residual"], buffers["out"], params["rows"], params["cols"], params["eps"], BLOCK=block)
""",
        "group_norm": """@triton.jit
def group_kernel(x, gamma, beta, out, batch, channels, spatial, groups, eps, BLOCK: tl.constexpr):
    local_batch = tl.program_id(0)
    group = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    channels_per_group = channels // groups
    group_items = channels_per_group * spatial
    mask = offsets < group_items
    channel_in_group = offsets // spatial
    position = offsets % spatial
    channel = group * channels_per_group + channel_in_group
    indices = (local_batch * channels + channel) * spatial + position
    values = tl.load(x + indices, mask=mask, other=0.0)
    anchor = tl.load(x + (local_batch * channels + group * channels_per_group) * spatial)
    offset_values = tl.where(mask, values - anchor, 0.0)
    offset_mean = tl.sum(offset_values, axis=0) / group_items
    centered = tl.where(mask, offset_values - offset_mean, 0.0)
    constant_group = tl.sum((offset_values != 0.0).to(tl.int32), axis=0) == 0
    centered = tl.where(constant_group, 0.0, centered)
    variance = tl.sum(centered * centered, axis=0) / group_items
    scale = tl.load(gamma + channel, mask=mask, other=0.0)
    shift = tl.load(beta + channel, mask=mask, other=0.0)
    tl.store(out + indices, centered / tl.sqrt(variance + eps) * scale + shift, mask=mask)

def solve(buffers, params):
    items = (params["channels"] // params["groups"]) * params["spatial"]
    block = triton.next_power_of_2(items)
    group_kernel[(params["batch"], params["groups"])](buffers["x"], buffers["gamma"], buffers["beta"], buffers["out"], params["batch"], params["channels"], params["spatial"], params["groups"], params["eps"], BLOCK=block)
""",
        "grpo": """@triton.jit
def group_kernel(rewards, new_logp, old_logp, out, groups, width, eps, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < width
    indices = group * width + offsets
    reward = tl.load(rewards + indices, mask=mask, other=0.0)
    anchor = tl.load(rewards + group * width)
    offset_reward = tl.where(mask, reward - anchor, 0.0)
    offset_mean = tl.sum(offset_reward, axis=0) / width
    centered = tl.where(mask, offset_reward - offset_mean, 0.0)
    constant_group = tl.sum((offset_reward != 0.0).to(tl.int32), axis=0) == 0
    centered = tl.where(constant_group, 0.0, centered)
    variance = tl.sum(centered * centered, axis=0) / width
    new_value = tl.load(new_logp + indices, mask=mask, other=0.0)
    old_value = tl.load(old_logp + indices, mask=mask, other=0.0)
    result = -tl.exp(new_value - old_value) * centered / tl.sqrt(variance + eps)
    tl.store(out + indices, result, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["width"])
    group_kernel[(params["groups"],)](buffers["rewards"], buffers["new_logp"], buffers["old_logp"], buffers["out"], params["groups"], params["width"], params["eps"], BLOCK=block)
""",
    }
    body = bodies.get(operation)
    return None if body is None else _IMPORTS + body


def _scan_or_compaction(operation: str) -> str | None:
    if operation == "compact":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def compact_kernel(x, out, count, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(x + offsets, mask=mask, other=0)
    keep = mask & (values > 0)
    destinations = tl.cumsum(keep.to(tl.int32), axis=0) - 1
    tl.store(out + destinations, values, mask=keep)
    tl.store(count, tl.sum(keep.to(tl.int32), axis=0))

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    compact_kernel[(1,)](buffers["x"], buffers["out"], buffers["count"], params["n"], BLOCK=block)
"""
    if operation == "segmented_scan":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def segment_combine(left_value, left_start, right_value, right_start):
    value = tl.where(right_start, right_value, left_value + right_value)
    return value, left_start | right_start

@triton.jit
def segmented_kernel(values, starts, out, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    items = tl.load(values + offsets, mask=mask, other=0)
    flags = tl.load(starts + offsets, mask=mask, other=0) != 0
    inclusive, ignored = tl.associative_scan((items, flags), axis=0, combine_fn=segment_combine)
    exclusive = tl.where(flags, 0, inclusive - items)
    tl.store(out + offsets, exclusive, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    segmented_kernel[(1,)](buffers["values"], buffers["starts"], buffers["out"], params["n"], BLOCK=block)
"""
    return None


def _sparse(operation: str) -> str | None:
    if operation == "spmv":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def spmv_kernel(row_ptr, col_idx, values, vector, out, rows):
    row = tl.program_id(0)
    entry = tl.load(row_ptr + row)
    end = tl.load(row_ptr + row + 1)
    total = 0.0
    while entry < end:
        column = tl.load(col_idx + entry)
        total += tl.load(values + entry) * tl.load(vector + column)
        entry += 1
    tl.store(out + row, total)

def solve(buffers, params):
    NUM_WARPS = 4
    spmv_kernel[(params["rows"],)](buffers["row_ptr"], buffers["col_idx"], buffers["values"], buffers["vector"], buffers["out"], params["rows"], num_warps=NUM_WARPS)
"""
    if operation == "spmm":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def spmm_kernel(row_ptr, col_idx, values, dense, out, rows, cols):
    row = tl.program_id(0)
    column = tl.program_id(1)
    entry = tl.load(row_ptr + row)
    end = tl.load(row_ptr + row + 1)
    total = 0.0
    while entry < end:
        source_row = tl.load(col_idx + entry)
        total += tl.load(values + entry) * tl.load(dense + source_row * cols + column)
        entry += 1
    tl.store(out + row * cols + column, total)

def solve(buffers, params):
    spmm_kernel[(params["rows"], params["cols"])](buffers["row_ptr"], buffers["col_idx"], buffers["values"], buffers["dense"], buffers["out"], params["rows"], params["cols"])
"""
    return None


def _single_head_attention(operation: str) -> str | None:
    if operation not in {"attention", "causal_attention", "sliding_attention", "alibi_attention", "decaying_attention", "attention_sinks", "linear_attention"}:
        return None
    if operation in {"attention", "causal_attention", "sliding_attention"}:
        signature = "q, k, v, out, seq, dim, value_dim, window"
        arguments = 'buffers["q"], buffers["k"], buffers["v"], buffers["out"], params["seq"], params["dim"], params["value_dim"], params["window"]'
        value_dim = 'params["value_dim"]'
        kernel_value_dim = "VALUE_DIM"
        extras = "window"
    elif operation in {"alibi_attention", "decaying_attention"}:
        scalar = "slope" if operation == "alibi_attention" else "decay"
        trailing = "" if operation == "alibi_attention" else ", sink_count, window"
        signature = f"q, k, v, out, seq, dim, {scalar}{trailing}"
        arguments = f'buffers["q"], buffers["k"], buffers["v"], buffers["out"], params["seq"], params["dim"], params["{scalar}"]'
        if operation == "decaying_attention":
            arguments += ', params["sink_count"], params["window"]'
        value_dim = 'params["dim"]'
        kernel_value_dim = "DIM"
        extras = scalar + trailing
    elif operation == "attention_sinks":
        signature = "q, k, v, out, seq, dim, decay, sink_count, window"
        arguments = 'buffers["q"], buffers["k"], buffers["v"], buffers["out"], params["seq"], params["dim"], params["decay"], params["sink_count"], params["window"]'
        value_dim = 'params["dim"]'
        kernel_value_dim = "DIM"
        extras = "decay, sink_count, window"
    else:
        signature = "q, k, v, out, seq, dim, value_dim"
        arguments = 'buffers["q"], buffers["k"], buffers["v"], buffers["out"], params["seq"], params["dim"], params["value_dim"]'
        value_dim = 'params["value_dim"]'
        kernel_value_dim = "VALUE_DIM"
        extras = ""

    active = "True"
    bias = "0.0"
    if operation in {"causal_attention", "alibi_attention", "decaying_attention"}:
        active = "key <= query"
    elif operation == "sliding_attention":
        active = "(key + window >= query) & (key <= query + window)"
    elif operation == "attention_sinks":
        active = "(key < sink_count) | ((key <= query) & (key + window > query))"
    if operation == "alibi_attention":
        bias = "-slope * (query - key)"
    elif operation == "decaying_attention":
        bias = "-decay * (query - key)"

    if operation == "linear_attention":
        loop = f"""    denominator = 0.0
    result = tl.zeros((BLOCK_VALUE,), tl.float32)
    for key in tl.static_range(0, SEQ):
        key_values = tl.load(k + key * DIM + feature_offsets, mask=feature_mask, other=0.0)
        query_features = tl.where(feature_mask, tl.maximum(query_values, 0.0) + 1.0, 0.0)
        key_features = tl.where(feature_mask, tl.maximum(key_values, 0.0) + 1.0, 0.0)
        score = tl.sum(query_features * key_features, axis=0)
        denominator += score
        value = tl.load(v + key * VALUE_DIM + value_offsets, mask=value_mask, other=0.0)
        result += score * value
    tl.store(out + query * VALUE_DIM + value_offsets, result / denominator, mask=value_mask)"""
    else:
        loop = f"""    highest = -float("inf")
    for key in tl.static_range(0, SEQ):
        key_values = tl.load(k + key * DIM + feature_offsets, mask=feature_mask, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(DIM * 1.0) + ({bias})
        score = tl.where({active}, score, -float("inf"))
        highest = tl.maximum(highest, score)
    denominator = 0.0
    result = tl.zeros((BLOCK_VALUE,), tl.float32)
    for key in tl.static_range(0, SEQ):
        key_values = tl.load(k + key * DIM + feature_offsets, mask=feature_mask, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(DIM * 1.0) + ({bias})
        active = {active}
        weight = tl.where(active, tl.exp(score - highest), 0.0)
        value = tl.load(v + key * {kernel_value_dim} + value_offsets, mask=value_mask, other=0.0)
        denominator += weight
        result += weight * value
    tl.store(out + query * {kernel_value_dim} + value_offsets, result / denominator, mask=value_mask)"""

    kernel_extras = f", {extras}" if extras else ""
    return _IMPORTS + _TEACHING_REFERENCE + f"""@triton.jit
def attention_kernel({signature}, SEQ: tl.constexpr, DIM: tl.constexpr, VALUE_DIM: tl.constexpr, BLOCK_DIM: tl.constexpr, BLOCK_VALUE: tl.constexpr):
    query = tl.program_id(0)
    value_offsets = tl.program_id(1) * BLOCK_VALUE + tl.arange(0, BLOCK_VALUE)
    value_mask = value_offsets < {kernel_value_dim}
    feature_offsets = tl.arange(0, BLOCK_DIM)
    feature_mask = feature_offsets < DIM
    query_values = tl.load(q + query * DIM + feature_offsets, mask=feature_mask, other=0.0)
{loop}

def solve(buffers, params):
    block_dim = triton.next_power_of_2(params["dim"])
    block_value = min(64, triton.next_power_of_2({value_dim}))
    grid = (params["seq"], triton.cdiv({value_dim}, block_value))
    attention_kernel[grid]({arguments}, SEQ=params["seq"], DIM=params["dim"], VALUE_DIM={value_dim}, BLOCK_DIM=block_dim, BLOCK_VALUE=block_value)
"""


def _quantized_attention(operation: str) -> str | None:
    if operation != "int8_kv_attention":
        return None
    return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def decode_kernel(query, keys, values, out, seq, dim, key_scale, value_scale, SEQ: tl.constexpr, DIM: tl.constexpr, BLOCK_DIM: tl.constexpr):
    feature_offsets = tl.arange(0, BLOCK_DIM)
    feature_mask = feature_offsets < DIM
    query_values = tl.load(query + feature_offsets, mask=feature_mask, other=0.0)
    highest = -float("inf")
    for key in tl.static_range(0, SEQ):
        key_values = tl.load(keys + key * DIM + feature_offsets, mask=feature_mask, other=0).to(tl.float32) * key_scale
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(DIM * 1.0)
        highest = tl.maximum(highest, score)
    denominator = 0.0
    result = tl.zeros((BLOCK_DIM,), tl.float32)
    for key in tl.static_range(0, SEQ):
        key_values = tl.load(keys + key * DIM + feature_offsets, mask=feature_mask, other=0).to(tl.float32) * key_scale
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(DIM * 1.0)
        weight = tl.exp(score - highest)
        value = tl.load(values + key * DIM + feature_offsets, mask=feature_mask, other=0).to(tl.float32) * value_scale
        denominator += weight
        result += weight * value
    tl.store(out + feature_offsets, result / denominator, mask=feature_mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["dim"])
    decode_kernel[(1,)](buffers["query"], buffers["keys"], buffers["values"], buffers["out"], params["seq"], params["dim"], params["key_scale"], params["value_scale"], SEQ=params["seq"], DIM=params["dim"], BLOCK_DIM=block)
"""


def _head_attention(operation: str) -> str | None:
    if operation not in {"gqa", "mha", "mhca"}:
        return None
    if operation == "gqa":
        signature = "q, k, v, out, heads, kv_heads, seq, dim, group"
        query_count = "seq"
        key_count = "seq"
        kv_head = "head // group"
        solve_args = 'buffers["q"], buffers["k"], buffers["v"], buffers["out"], params["heads"], params["kv_heads"], params["seq"], params["dim"], params["group"]'
        solve_counts = 'params["seq"], params["seq"]'
        solve_queries = 'params["seq"]'
    else:
        signature = "q, k, v, out, heads, queries, keys, dim"
        query_count = "queries"
        key_count = "keys"
        kv_head = "head"
        solve_args = 'buffers["q"], buffers["k"], buffers["v"], buffers["out"], params["heads"], params["queries"], params["keys"], params["dim"]'
        solve_counts = 'params["queries"], params["keys"]'
        solve_queries = 'params["queries"]'
    return _IMPORTS + _TEACHING_REFERENCE + f"""@triton.jit
def head_kernel({signature}, QUERIES: tl.constexpr, KEYS: tl.constexpr, DIM: tl.constexpr, BLOCK_DIM: tl.constexpr):
    query = tl.program_id(0)
    head = tl.program_id(1)
    offsets = tl.arange(0, BLOCK_DIM)
    mask = offsets < DIM
    query_values = tl.load(q + (head * QUERIES + query) * DIM + offsets, mask=mask, other=0.0)
    kv_head = {kv_head}
    highest = -float("inf")
    for key in tl.static_range(0, KEYS):
        key_values = tl.load(k + (kv_head * KEYS + key) * DIM + offsets, mask=mask, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(DIM * 1.0)
        highest = tl.maximum(highest, score)
    denominator = 0.0
    result = tl.zeros((BLOCK_DIM,), tl.float32)
    for key in tl.static_range(0, KEYS):
        key_values = tl.load(k + (kv_head * KEYS + key) * DIM + offsets, mask=mask, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(DIM * 1.0)
        weight = tl.exp(score - highest)
        value = tl.load(v + (kv_head * KEYS + key) * DIM + offsets, mask=mask, other=0.0)
        denominator += weight
        result += weight * value
    tl.store(out + (head * QUERIES + query) * DIM + offsets, result / denominator, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["dim"])
    head_kernel[({solve_queries}, params["heads"])]({solve_args}, QUERIES={solve_counts.split(', ')[0]}, KEYS={solve_counts.split(', ')[1]}, DIM=params["dim"], BLOCK_DIM=block)
"""


def _selection(operation: str) -> str | None:
    if operation in {"sort", "radix_sort"}:
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def sort_kernel(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(x + offsets, mask=mask, other=0xFFFFFFFF)
    ordered = tl.sort(values, dim=0)
    tl.store(out + offsets, ordered, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    sort_kernel[(1,)](buffers["x"], buffers["out"], params["n"], BLOCK=block)
"""
    if operation == "topk":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def topk_kernel(x, out, n, k, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(x + offsets, mask=mask, other=-0x7FFFFFFF)
    ordered = -tl.sort(-values, dim=0)
    tl.store(out + offsets, ordered, mask=offsets < k)

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    topk_kernel[(1,)](buffers["x"], buffers["out"], params["n"], params["k"], BLOCK=block)
"""
    if operation == "parallel_merge":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def merge_kernel(a, b, out, m, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    total = m + n
    from_a = offsets < m
    left = tl.load(a + offsets, mask=from_a, other=0)
    right = tl.load(b + (offsets - m), mask=(offsets >= m) & (offsets < total), other=0x7FFFFFFF)
    values = tl.where(from_a, left, right)
    ordered = tl.sort(values, dim=0)
    tl.store(out + offsets, ordered, mask=offsets < total)

def solve(buffers, params):
    block = triton.next_power_of_2(params["m"] + params["n"])
    merge_kernel[(1,)](buffers["a"], buffers["b"], buffers["out"], params["m"], params["n"], BLOCK=block)
"""
    if operation == "top_p":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def nucleus_kernel(probabilities, out, n, threshold, BLOCK: tl.constexpr):
    index = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(probabilities + offsets, mask=mask, other=0.0)
    probability = tl.load(probabilities + index)
    comes_before = mask & ((values > probability) | ((values == probability) & (offsets < index)))
    mass_before = tl.sum(tl.where(comes_before, values, 0.0), axis=0)
    tl.store(out + index, tl.where(mass_before < threshold, probability, 0.0))

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    nucleus_kernel[(params["n"],)](buffers["probabilities"], buffers["out"], params["n"], params["threshold"], BLOCK=block)
"""
    if operation == "moe_topk":
        return _IMPORTS + """@triton.jit
def router_select_kernel(scores, indices, weights, tokens, experts, topk, EXPERT_BLOCK: tl.constexpr, TOPK: tl.constexpr):
    token = tl.program_id(0)
    offsets = tl.arange(0, EXPERT_BLOCK)
    mask = offsets < experts
    values = tl.load(scores + token * experts + offsets, mask=mask, other=-float("inf"))
    for rank in tl.static_range(0, TOPK):
        selected_index = tl.argmax(values, axis=0, tie_break_left=True)
        selected_value = tl.max(values, axis=0)
        tl.store(indices + token * topk + rank, selected_index)
        tl.store(weights + token * topk + rank, selected_value)
        values = tl.where(offsets == selected_index, -float("inf"), values)

@triton.jit
def router_normalize_kernel(weights, tokens, topk, TOPK_BLOCK: tl.constexpr):
    token = tl.program_id(0)
    ranks = tl.arange(0, TOPK_BLOCK)
    mask = ranks < topk
    selected = tl.load(weights + token * topk + ranks, mask=mask, other=-float("inf"))
    highest = tl.max(selected, axis=0)
    unnormalized = tl.where(mask, tl.exp(selected - highest), 0.0)
    normalized = unnormalized / tl.sum(unnormalized, axis=0)
    tl.store(weights + token * topk + ranks, normalized, mask=mask)

def solve(buffers, params):
    EXPERT_BLOCK = triton.next_power_of_2(params["experts"])
    TOPK_BLOCK = triton.next_power_of_2(params["topk"])
    NUM_WARPS = 4
    grid = (params["tokens"],)
    router_select_kernel[grid](buffers["scores"], buffers["indices"], buffers["weights"], params["tokens"], params["experts"], params["topk"], EXPERT_BLOCK=EXPERT_BLOCK, TOPK=params["topk"], num_warps=NUM_WARPS)
    router_normalize_kernel[grid](buffers["weights"], params["tokens"], params["topk"], TOPK_BLOCK=TOPK_BLOCK, num_warps=NUM_WARPS)
"""
    return None


def _graph(operation: str) -> str | None:
    if operation == "apsp":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def copy_kernel(weights, out, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    tl.store(out + offsets, tl.load(weights + offsets, mask=mask), mask=mask)

@triton.jit
def relax_kernel(distances, n, middle, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    source = offsets // n
    target = offsets % n
    direct = tl.load(distances + offsets, mask=mask, other=float("inf"))
    through_middle = tl.load(distances + source * n + middle, mask=mask, other=float("inf")) + tl.load(distances + middle * n + target, mask=mask, other=float("inf"))
    tl.store(distances + offsets, tl.minimum(direct, through_middle), mask=mask)

def solve(buffers, params):
    block = 128
    count = params["n"] * params["n"]
    grid = (triton.cdiv(count, block),)
    copy_kernel[grid](buffers["weights"], buffers["out"], count, BLOCK=block)
    for middle in range(params["n"]):
        relax_kernel[grid](buffers["out"], params["n"], middle, count, BLOCK=block)
"""
    if operation != "bfs":
        return None
    return _IMPORTS + """@triton.jit
def relax_kernel(edges, previous, distances, edges_count, infinity, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < edges_count
    sources = tl.load(edges + 2 * offsets, mask=mask, other=0)
    targets = tl.load(edges + 2 * offsets + 1, mask=mask, other=0)
    source_distance = tl.load(previous + sources, mask=mask, other=infinity)
    reachable = mask & (source_distance < infinity)
    tl.atomic_min(distances + targets, source_distance + 1, mask=reachable)

def solve(buffers, params):
    block = 128
    grid = (triton.cdiv(params["edges_count"], block),)
    relax_kernel[grid](buffers["edges"], buffers["previous"], buffers["distances"], params["edges_count"], params["infinity"], BLOCK=block)
"""


def _transformer_block(operation: str) -> str | None:
    if operation not in {"gpt2_block", "llama_block"}:
        return None
    if operation == "gpt2_block":
        normalization = """    anchor = tl.load(x + row * dim)
    offset_values = tl.where(mask, values - anchor, 0.0)
    offset_mean = tl.sum(offset_values, axis=0) / dim
    centered = tl.where(mask, offset_values - offset_mean, 0.0)
    constant_row = tl.sum((offset_values != 0.0).to(tl.int32), axis=0) == 0
    centered = tl.where(constant_row, 0.0, centered)
    variance = tl.sum(centered * centered, axis=0) / dim
    normalized = centered / tl.sqrt(variance + eps)"""
        activation = """        gelu_argument = 0.7978845608028654 * (mixed + 0.044715 * mixed * mixed * mixed)
        gelu_magnitude = tl.maximum(gelu_argument, -gelu_argument)
        gelu_decay = tl.exp(-2.0 * gelu_magnitude)
        gelu_tanh = tl.where(gelu_argument >= 0.0, (1.0 - gelu_decay) / (1.0 + gelu_decay), (gelu_decay - 1.0) / (gelu_decay + 1.0))
        activated = 0.5 * mixed * (1.0 + gelu_tanh)"""
    else:
        normalization = """    mean_square = tl.sum(values * values, axis=0) / dim
    normalized = values / tl.sqrt(mean_square + eps)"""
        activation = "        activated = mixed / (1.0 + tl.exp(-mixed)) * mixed"
    return _IMPORTS + _TEACHING_REFERENCE + f"""@triton.jit
def transformer_kernel(x, mix, ff, out, rows, dim, eps, DIM: tl.constexpr, BLOCK_DIM: tl.constexpr):
    index = tl.program_id(0)
    row = index // dim
    output = index % dim
    offsets = tl.arange(0, BLOCK_DIM)
    mask = offsets < dim
    values = tl.load(x + row * dim + offsets, mask=mask, other=0.0)
{normalization}
    weights = tl.load(mix + output * dim + offsets, mask=mask, other=0.0)
    result = tl.load(x + index) + tl.sum(normalized * weights, axis=0)
    for hidden in tl.static_range(0, DIM):
        hidden_weights = tl.load(mix + hidden * dim + offsets, mask=mask, other=0.0)
        mixed = tl.load(x + row * dim + hidden) + tl.sum(normalized * hidden_weights, axis=0)
{activation}
        result += activated * tl.load(ff + output * dim + hidden)
    tl.store(out + index, result)

def solve(buffers, params):
    block = triton.next_power_of_2(params["dim"])
    grid = (params["rows"] * params["dim"],)
    transformer_kernel[grid](buffers["x"], buffers["mix"], buffers["ff"], buffers["out"], params["rows"], params["dim"], params["eps"], DIM=params["dim"], BLOCK_DIM=block)
"""


def _native_blockers(operation: str) -> str | None:
    if operation in {"conv1d", "blur1d"}:
        return _IMPORTS + """@triton.jit
def stencil_kernel(x, filter, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    result = tl.zeros((BLOCK,), tl.float32)
    for tap in tl.static_range(0, 3):
        source = offsets + tap - 1
        source_mask = mask & (source >= 0) & (source < n)
        result += tl.load(x + source, mask=source_mask, other=0.0) * tl.load(filter + tap)
    tl.store(out + offsets, result, mask=mask)

def solve(buffers, params):
    block = 128
    stencil_kernel[(triton.cdiv(params["n"], block),)](buffers["x"], buffers["filter"], buffers["out"], params["n"], BLOCK=block)
"""
    if operation == "maxpool2d":
        return _IMPORTS + """@triton.jit
def pool_kernel(x, out, rows, cols, out_rows, out_cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = out_rows * out_cols
    mask = offsets < count
    row = offsets // out_cols
    col = offsets % out_cols
    base = 2 * row * cols + 2 * col
    result = tl.maximum(tl.load(x + base, mask=mask), tl.load(x + base + 1, mask=mask))
    result = tl.maximum(result, tl.load(x + base + cols, mask=mask))
    result = tl.maximum(result, tl.load(x + base + cols + 1, mask=mask))
    tl.store(out + offsets, result, mask=mask)

def solve(buffers, params):
    block = 128
    count = params["out_rows"] * params["out_cols"]
    pool_kernel[(triton.cdiv(count, block),)](buffers["x"], buffers["out"], params["rows"], params["cols"], params["out_rows"], params["out_cols"], BLOCK=block)
"""
    if operation == "nbody":
        return _IMPORTS + """@triton.jit
def nbody_kernel(positions, out, bodies, softening, BLOCK: tl.constexpr):
    body = tl.program_id(0)
    others = tl.arange(0, BLOCK)
    mask = (others < bodies) & (others != body)
    x = tl.load(positions + 2 * body)
    y = tl.load(positions + 2 * body + 1)
    dx = tl.load(positions + 2 * others, mask=mask, other=0.0) - x
    dy = tl.load(positions + 2 * others + 1, mask=mask, other=0.0) - y
    distance_sq = dx * dx + dy * dy + softening * softening
    inverse_cube = tl.where(mask, 1.0 / (distance_sq * tl.sqrt(distance_sq)), 0.0)
    tl.store(out + 2 * body, tl.sum(dx * inverse_cube, axis=0))
    tl.store(out + 2 * body + 1, tl.sum(dy * inverse_cube, axis=0))

def solve(buffers, params):
    block = triton.next_power_of_2(params["bodies"])
    nbody_kernel[(params["bodies"],)](buffers["positions"], buffers["out"], params["bodies"], params["softening"], BLOCK=block)
"""
    if operation == "conv2d":
        return _IMPORTS + """@triton.jit
def conv_kernel(x, filter, out, rows, cols, filter_size, FILTER: tl.constexpr):
    col = tl.program_id(0)
    row = tl.program_id(1)
    result = 0.0
    radius = FILTER // 2
    for filter_row in tl.static_range(0, FILTER):
        for filter_col in tl.static_range(0, FILTER):
            source_row = row + filter_row - radius
            source_col = col + filter_col - radius
            valid = (source_row >= 0) & (source_row < rows) & (source_col >= 0) & (source_col < cols)
            value = tl.load(x + source_row * cols + source_col, mask=valid, other=0.0)
            result += value * tl.load(filter + filter_row * FILTER + filter_col)
    tl.store(out + row * cols + col, result)

def solve(buffers, params):
    NUM_WARPS = 4
    conv_kernel[(params["cols"], params["rows"])](buffers["x"], buffers["filter"], buffers["out"], params["rows"], params["cols"], params["filter_size"], FILTER=params["filter_size"], num_warps=NUM_WARPS)
"""
    if operation == "conv3d":
        return _IMPORTS + """@triton.jit
def conv_kernel(x, filter, out, depth, rows, cols):
    col = tl.program_id(0)
    row = tl.program_id(1)
    plane = tl.program_id(2)
    result = 0.0
    for fd in tl.static_range(0, 3):
        for fr in tl.static_range(0, 3):
            for fc in tl.static_range(0, 3):
                sd = plane + fd - 1
                sr = row + fr - 1
                sc = col + fc - 1
                valid = (sd >= 0) & (sd < depth) & (sr >= 0) & (sr < rows) & (sc >= 0) & (sc < cols)
                value = tl.load(x + (sd * rows + sr) * cols + sc, mask=valid, other=0.0)
                result += value * tl.load(filter + (fd * 3 + fr) * 3 + fc)
    tl.store(out + (plane * rows + row) * cols + col, result)

def solve(buffers, params):
    NUM_WARPS = 4
    conv_kernel[(params["cols"], params["rows"], params["depth"])](buffers["x"], buffers["filter"], buffers["out"], params["depth"], params["rows"], params["cols"], num_warps=NUM_WARPS)
"""
    if operation == "gaussian_blur2d":
        return _IMPORTS + """@triton.jit
def blur_kernel(image, out, rows, cols):
    col = tl.program_id(0)
    row = tl.program_id(1)
    result = 0.0
    weight_sum = 0.0
    for dr in tl.static_range(-1, 2):
        for dc in tl.static_range(-1, 2):
            sr = row + dr
            sc = col + dc
            valid = (sr >= 0) & (sr < rows) & (sc >= 0) & (sc < cols)
            weight = (2 - dr * dr) * (2 - dc * dc)
            result += tl.load(image + sr * cols + sc, mask=valid, other=0.0) * weight
            weight_sum += tl.where(valid, weight, 0)
    tl.store(out + row * cols + col, result / weight_sum)

def solve(buffers, params):
    blur_kernel[(params["cols"], params["rows"])](buffers["image"], buffers["out"], params["rows"], params["cols"])
"""
    if operation == "matrix_power":
        return _IMPORTS + """@triton.jit
def identity_kernel(out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = n * n
    mask = offsets < count
    tl.store(out + offsets, (offsets // n == offsets % n).to(tl.float32), mask=mask)

@triton.jit
def copy_kernel(source, destination, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    tl.store(destination + offsets, tl.load(source + offsets, mask=mask), mask=mask)

@triton.jit
def matmul_kernel(left, right, destination, n, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_N)
    mask = columns < n
    result = tl.zeros((BLOCK_N,), tl.float32)
    for inner in tl.static_range(0, N):
        coefficient = tl.load(left + row * n + inner)
        right_row = tl.load(right + inner * n + columns, mask=mask, other=0.0)
        result += coefficient * right_row
    tl.store(destination + row * n + columns, result, mask=mask)

def solve(buffers, params):
    # Binary exponentiation needs only logarithmically many matrix products.
    # Scratch is runner-owned, keeping this host orchestration backend-neutral.
    block = 128
    count = params["n"] * params["n"]
    grid = (triton.cdiv(count, block),)
    base = buffers.scratch_like("matrix")
    base_tmp = buffers.scratch_like("matrix")
    result_tmp = buffers.scratch_like("out")
    copy_kernel[grid](buffers["matrix"], base, count, BLOCK=block)
    identity_kernel[(triton.cdiv(count, block),)](buffers["out"], params["n"], BLOCK=block)
    block_n = triton.next_power_of_2(params["n"])
    result = buffers["out"]
    power = params["exponent"]
    while power > 0:
        if power & 1:
            matmul_kernel[(params["n"],)](result, base, result_tmp, params["n"], N=params["n"], BLOCK_N=block_n)
            result, result_tmp = result_tmp, result
        power //= 2
        if power > 0:
            matmul_kernel[(params["n"],)](base, base, base_tmp, params["n"], N=params["n"], BLOCK_N=block_n)
            base, base_tmp = base_tmp, base
    if result is not buffers["out"]:
        copy_kernel[grid](result, buffers["out"], count, BLOCK=block)
"""
    if operation == "subarray1d":
        return _IMPORTS + """@triton.jit
def range_kernel(x, out, start, end, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = (offsets >= start) & (offsets < end) & (offsets < n)
    values = tl.load(x + offsets, mask=mask, other=0)
    tl.store(out, tl.sum(values, axis=0))

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    range_kernel[(1,)](buffers["x"], buffers["out"], params["start"], params["end"], params["n"], BLOCK=block)
"""
    if operation == "max_window_sum":
        return _IMPORTS + """@triton.jit
def window_kernel(x, out, n, width, N: tl.constexpr, WIDTH: tl.constexpr, BLOCK_WIDTH: tl.constexpr):
    lanes = tl.arange(0, BLOCK_WIDTH)
    best = -float("inf")
    for start in tl.static_range(0, N - WIDTH + 1):
        values = tl.load(x + start + lanes, mask=lanes < width, other=0)
        best = tl.maximum(best, tl.sum(values, axis=0))
    tl.store(out, best)

def solve(buffers, params):
    block = triton.next_power_of_2(params["width"])
    window_kernel[(1,)](buffers["x"], buffers["out"], params["n"], params["width"], N=params["n"], WIDTH=params["width"], BLOCK_WIDTH=block)
"""
    if operation == "rope":
        return _IMPORTS + """@triton.jit
def rope_kernel(x, out, seq, dim):
    pair = tl.program_id(0)
    position = tl.program_id(1)
    base = position * dim + 2 * pair
    exponent = 2.0 * pair / dim
    scale = tl.exp(exponent * 9.210340371976184)
    angle = position / scale
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    left = tl.load(x + base)
    right = tl.load(x + base + 1)
    tl.store(out + base, left * cosine - right * sine)
    tl.store(out + base + 1, left * sine + right * cosine)

def solve(buffers, params):
    NUM_WARPS = 4
    rope_kernel[(params["dim"] // 2, params["seq"])](buffers["x"], buffers["out"], params["seq"], params["dim"], num_warps=NUM_WARPS)
"""
    if operation == "swiglu_mlp":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def swiglu_kernel(x, gate, up, down, out, batch, model, hidden, MODEL: tl.constexpr, HIDDEN: tl.constexpr, BLOCK_MODEL: tl.constexpr):
    output = tl.program_id(0)
    local_batch = tl.program_id(1)
    features = tl.arange(0, BLOCK_MODEL)
    feature_mask = features < model
    inputs = tl.load(x + local_batch * model + features, mask=feature_mask, other=0.0)
    result = 0.0
    for local_hidden in tl.static_range(0, HIDDEN):
        gate_weights = tl.load(gate + local_hidden * model + features, mask=feature_mask, other=0.0)
        up_weights = tl.load(up + local_hidden * model + features, mask=feature_mask, other=0.0)
        gate_value = tl.sum(inputs * gate_weights, axis=0)
        up_value = tl.sum(inputs * up_weights, axis=0)
        hidden_value = gate_value / (1.0 + tl.exp(-gate_value)) * up_value
        result += hidden_value * tl.load(down + output * hidden + local_hidden)
    tl.store(out + local_batch * model + output, result)

def solve(buffers, params):
    block = triton.next_power_of_2(params["model"])
    swiglu_kernel[(params["model"], params["batch"])](buffers["x"], buffers["gate"], buffers["up"], buffers["down"], buffers["out"], params["batch"], params["model"], params["hidden"], MODEL=params["model"], HIDDEN=params["hidden"], BLOCK_MODEL=block)
"""
    if operation == "lora":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def lora_kernel(x, base, a, b, out, batch, inputs, outputs, rank, alpha, INPUTS: tl.constexpr, RANK: tl.constexpr, BLOCK_INPUTS: tl.constexpr):
    output = tl.program_id(0)
    local_batch = tl.program_id(1)
    features = tl.arange(0, BLOCK_INPUTS)
    mask = features < inputs
    values = tl.load(x + local_batch * inputs + features, mask=mask, other=0.0)
    base_weights = tl.load(base + output * inputs + features, mask=mask, other=0.0)
    result = tl.sum(values * base_weights, axis=0)
    update = 0.0
    for local_rank in tl.static_range(0, RANK):
        a_weights = tl.load(a + local_rank * inputs + features, mask=mask, other=0.0)
        projected = tl.sum(values * a_weights, axis=0)
        update += projected * tl.load(b + output * rank + local_rank)
    tl.store(out + local_batch * outputs + output, result + alpha / rank * update)

def solve(buffers, params):
    block = triton.next_power_of_2(params["inputs"])
    lora_kernel[(params["outputs"], params["batch"])](buffers["x"], buffers["base"], buffers["a"], buffers["b"], buffers["out"], params["batch"], params["inputs"], params["outputs"], params["rank"], params["alpha"], INPUTS=params["inputs"], RANK=params["rank"], BLOCK_INPUTS=block)
"""
    if operation == "dpo":
        return _IMPORTS + """@triton.jit
def dpo_kernel(chosen, rejected, ref_chosen, ref_rejected, out, n, beta, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    margin = tl.load(chosen + offsets, mask=mask) - tl.load(rejected + offsets, mask=mask) - tl.load(ref_chosen + offsets, mask=mask) + tl.load(ref_rejected + offsets, mask=mask)
    z = -beta * margin
    magnitude = tl.maximum(z, -z)
    softplus = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-magnitude))
    tl.store(out + offsets, softplus, mask=mask)

def solve(buffers, params):
    block = 128
    dpo_kernel[(triton.cdiv(params["n"], block),)](buffers["chosen"], buffers["rejected"], buffers["ref_chosen"], buffers["ref_rejected"], buffers["out"], params["n"], params["beta"], BLOCK=block)
"""
    if operation == "gae":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def gae_kernel(rewards, values, out, batch, length, gamma, lam, LENGTH: tl.constexpr):
    local_batch = tl.program_id(0)
    advantage = 0.0
    for reverse_step in tl.static_range(0, LENGTH):
        step = LENGTH - 1 - reverse_step
        index = local_batch * length + step
        value_index = local_batch * (length + 1) + step
        next_value = tl.load(values + value_index + 1)
        delta = tl.load(rewards + index) + gamma * next_value - tl.load(values + value_index)
        advantage = delta + gamma * lam * advantage
        tl.store(out + index, advantage)

def solve(buffers, params):
    gae_kernel[(params["batch"],)](buffers["rewards"], buffers["values"], buffers["out"], params["batch"], params["length"], params["gamma"], params["lam"], LENGTH=params["length"])
"""
    if operation == "boids":
        return _IMPORTS + _TEACHING_REFERENCE + """@triton.jit
def boids_kernel(positions, velocities, out, n, radius, BLOCK: tl.constexpr):
    bird = tl.program_id(0)
    others = tl.arange(0, BLOCK)
    x = tl.load(positions + 2 * bird)
    y = tl.load(positions + 2 * bird + 1)
    vx = tl.load(velocities + 2 * bird)
    vy = tl.load(velocities + 2 * bird + 1)
    other_x = tl.load(positions + 2 * others, mask=others < n, other=0.0)
    other_y = tl.load(positions + 2 * others + 1, mask=others < n, other=0.0)
    dx = other_x - x
    dy = other_y - y
    neighbor = (others < n) & (others != bird) & (dx * dx + dy * dy <= radius * radius)
    count = tl.sum(neighbor.to(tl.float32), axis=0)
    denominator = tl.maximum(count, 1.0)
    center_x = tl.sum(tl.where(neighbor, other_x, 0.0), axis=0) / denominator
    center_y = tl.sum(tl.where(neighbor, other_y, 0.0), axis=0) / denominator
    align_x = tl.sum(tl.load(velocities + 2 * others, mask=neighbor, other=0.0), axis=0) / denominator
    align_y = tl.sum(tl.load(velocities + 2 * others + 1, mask=neighbor, other=0.0), axis=0) / denominator
    separation_x = tl.sum(tl.where(neighbor, x - other_x, 0.0), axis=0)
    separation_y = tl.sum(tl.where(neighbor, y - other_y, 0.0), axis=0)
    next_vx = vx + 0.1 * (center_x - x) + 0.1 * (align_x - vx) + 0.05 * separation_x
    next_vy = vy + 0.1 * (center_y - y) + 0.1 * (align_y - vy) + 0.05 * separation_y
    tl.store(out + 2 * bird, tl.where(count > 0, next_vx, vx))
    tl.store(out + 2 * bird + 1, tl.where(count > 0, next_vy, vy))

def solve(buffers, params):
    block = triton.next_power_of_2(params["n"])
    boids_kernel[(params["n"],)](buffers["positions"], buffers["velocities"], buffers["out"], params["n"], params["radius"], BLOCK=block)
"""
    return None


def triton_solution_for(task_id: str) -> str | None:
    """Return an authored Triton source module when the operation needs one."""
    must_rewrite = triton_must_composite_solution(task_id)
    if must_rewrite is not None:
        return must_rewrite
    must_rewrite = triton_must_reduction_solution(task_id)
    if must_rewrite is not None:
        return must_rewrite
    must_rewrite = triton_must_scan_selection_solution(task_id)
    if must_rewrite is not None:
        return must_rewrite
    must_rewrite = triton_must_spectral_graph_solution(task_id)
    if must_rewrite is not None:
        return must_rewrite
    should_rewrite = triton_should_attention_solution(task_id)
    if should_rewrite is not None:
        return should_rewrite
    should_rewrite = triton_should_dense_solution(task_id)
    if should_rewrite is not None:
        return should_rewrite
    should_rewrite = triton_should_scans_apsp_solution(task_id)
    if should_rewrite is not None:
        return should_rewrite
    should_rewrite = triton_should_stats_sparse_solution(task_id)
    if should_rewrite is not None:
        return should_rewrite
    operation = _SPECS_BY_ID[task_id].operation
    for builder in (
        _sliding_attention_candidate,
        _row_reduction,
        _scan_or_compaction,
        _sparse,
        _single_head_attention,
        _quantized_attention,
        _head_attention,
        _selection,
        _graph,
        _transformer_block,
        _native_blockers,
    ):
        source = builder(operation)
        if source is not None:
            return source
    return None


__all__ = ["triton_solution_for"]
