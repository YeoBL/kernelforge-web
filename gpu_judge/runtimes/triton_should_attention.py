"""Online-softmax Triton references for retained attention rewrites.

Each output row is produced in one pass over its active keys.  Updating the
running maximum rescales the accumulated numerator and denominator, so these
kernels never materialize a score matrix or make a second pass over K/V.
"""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

"""


def _single_head(*, mode: str) -> str:
    if mode in {"dense", "causal"}:
        signature = "q, k, v, out, seq, dim, value_dim"
        key_begin = "0"
        active = "True" if mode == "dense" else "key <= query"
        bias = "0.0"
        value_dim = "value_dim"
        solve_args = 'params["seq"], params["dim"], params["value_dim"]'
        solve_block_value = 'params["value_dim"]'
    else:
        scalar = "slope" if mode == "alibi" else "decay" if mode == "decay" else None
        signature = "q, k, v, out, seq, dim"
        solve_args = 'params["seq"], params["dim"]'
        if scalar is not None:
            signature += f", {scalar}"
            solve_args += f', params["{scalar}"]'
        key_begin = "0"
        active = "key <= query"
        bias = (
            "-slope * (query - key)" if mode == "alibi"
            else "-decay * (query - key)" if mode == "decay"
            else "0.0"
        )
        value_dim = "dim"
        solve_block_value = 'params["dim"]'

    return _IMPORTS + f'''@triton.jit
def online_attention_kernel({signature}, SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr, BLOCK_VALUE: tl.constexpr):
    query = tl.program_id(0)
    feature_offsets = tl.arange(0, BLOCK_DIM)
    feature_mask = feature_offsets < dim
    value_offsets = tl.arange(0, BLOCK_VALUE)
    value_mask = value_offsets < {value_dim}
    query_values = tl.load(q + query * dim + feature_offsets, mask=feature_mask, other=0.0)

    # Online softmax keeps only one output row and two scalar statistics live.
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((BLOCK_VALUE,), tl.float32)
    for key in tl.static_range(0, SEQ):
        active = {active}
        key_values = tl.load(k + key * dim + feature_offsets, mask=feature_mask & active, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0) + ({bias})
        score = tl.where(active, score, -float("inf"))
        next_max = tl.maximum(running_max, score)
        previous_scale = tl.exp(running_max - next_max)
        weight = tl.exp(score - next_max)
        values = tl.load(v + key * {value_dim} + value_offsets, mask=value_mask & active, other=0.0)
        accumulator = accumulator * previous_scale + weight * values
        running_sum = running_sum * previous_scale + weight
        running_max = next_max

    tl.store(out + query * {value_dim} + value_offsets, accumulator / running_sum, mask=value_mask)

def solve(buffers, params):
    block_dim = triton.next_power_of_2(params["dim"])
    block_value = triton.next_power_of_2({solve_block_value})
    online_attention_kernel[(params["seq"],)](
        buffers["q"], buffers["k"], buffers["v"], buffers["out"],
        {solve_args}, SEQ=params["seq"], BLOCK_DIM=block_dim, BLOCK_VALUE=block_value,
    )
'''


def _sink_attention() -> str:
    return _IMPORTS + '''@triton.jit
def sink_attention_kernel(q, k, v, out, seq, dim, sink_count, window,
                          SINK_COUNT: tl.constexpr, WINDOW: tl.constexpr,
                          BLOCK_DIM: tl.constexpr):
    query = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_DIM)
    mask = offsets < dim
    query_values = tl.load(q + query * dim + offsets, mask=mask, other=0.0)
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((BLOCK_DIM,), tl.float32)

    # The two compact ranges form the exact union without scoring duplicates.
    for key in tl.static_range(0, SINK_COUNT):
        active = key < seq
        key_values = tl.load(k + key * dim + offsets, mask=mask & active, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0)
        score = tl.where(active, score, -float("inf"))
        next_max = tl.maximum(running_max, score)
        previous_scale = tl.exp(running_max - next_max)
        weight = tl.exp(score - next_max)
        values = tl.load(v + key * dim + offsets, mask=mask & active, other=0.0)
        accumulator = accumulator * previous_scale + weight * values
        running_sum = running_sum * previous_scale + weight
        running_max = next_max

    for relative in tl.static_range(0, WINDOW):
        key = query - WINDOW + 1 + relative
        active = (key >= SINK_COUNT) & (key >= 0) & (key < seq)
        safe_key = tl.where(active, key, 0)
        key_values = tl.load(k + safe_key * dim + offsets, mask=mask & active, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0)
        score = tl.where(active, score, -float("inf"))
        next_max = tl.maximum(running_max, score)
        previous_scale = tl.exp(running_max - next_max)
        weight = tl.exp(score - next_max)
        values = tl.load(v + safe_key * dim + offsets, mask=mask & active, other=0.0)
        accumulator = accumulator * previous_scale + weight * values
        running_sum = running_sum * previous_scale + weight
        running_max = next_max

    tl.store(out + query * dim + offsets, accumulator / running_sum, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["dim"])
    sink_attention_kernel[(params["seq"],)](
        buffers["q"], buffers["k"], buffers["v"], buffers["out"],
        params["seq"], params["dim"], params["sink_count"], params["window"],
        SINK_COUNT=params["sink_count"], WINDOW=params["window"], BLOCK_DIM=block,
    )
'''


def _grouped_query_attention() -> str:
    return _IMPORTS + '''@triton.jit
def grouped_query_kernel(q, k, v, out, heads, kv_heads, seq, dim, group,
                         SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr):
    query = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // group  # Query heads in a group share the same K/V cache.
    offsets = tl.arange(0, BLOCK_DIM)
    mask = offsets < dim
    query_values = tl.load(q + (head * seq + query) * dim + offsets, mask=mask, other=0.0)
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((BLOCK_DIM,), tl.float32)
    for key in tl.static_range(0, SEQ):
        key_base = (kv_head * seq + key) * dim
        key_values = tl.load(k + key_base + offsets, mask=mask, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0)
        next_max = tl.maximum(running_max, score)
        previous_scale = tl.exp(running_max - next_max)
        weight = tl.exp(score - next_max)
        values = tl.load(v + key_base + offsets, mask=mask, other=0.0)
        accumulator = accumulator * previous_scale + weight * values
        running_sum = running_sum * previous_scale + weight
        running_max = next_max
    output = (head * seq + query) * dim + offsets
    tl.store(out + output, accumulator / running_sum, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["dim"])
    grouped_query_kernel[(params["seq"], params["heads"])](
        buffers["q"], buffers["k"], buffers["v"], buffers["out"],
        params["heads"], params["kv_heads"], params["seq"], params["dim"], params["group"],
        SEQ=params["seq"], BLOCK_DIM=block,
    )
'''


def _quantized_cache_attention() -> str:
    return _IMPORTS + '''@triton.jit
def quantized_cache_kernel(query, keys, values, out, seq, dim, key_scale, value_scale,
                           SEQ: tl.constexpr, BLOCK_DIM: tl.constexpr):
    offsets = tl.arange(0, BLOCK_DIM)
    mask = offsets < dim
    query_values = tl.load(query + offsets, mask=mask, other=0.0)
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((BLOCK_DIM,), tl.float32)
    for key in tl.static_range(0, SEQ):
        cache_offset = key * dim + offsets
        key_values = tl.load(keys + cache_offset, mask=mask, other=0).to(tl.float32) * key_scale
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0)
        next_max = tl.maximum(running_max, score)
        previous_scale = tl.exp(running_max - next_max)
        weight = tl.exp(score - next_max)
        cached_values = tl.load(values + cache_offset, mask=mask, other=0).to(tl.float32) * value_scale
        accumulator = accumulator * previous_scale + weight * cached_values
        running_sum = running_sum * previous_scale + weight
        running_max = next_max
    tl.store(out + offsets, accumulator / running_sum, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["dim"])
    quantized_cache_kernel[(1,)](
        buffers["query"], buffers["keys"], buffers["values"], buffers["out"],
        params["seq"], params["dim"], params["key_scale"], params["value_scale"],
        SEQ=params["seq"], BLOCK_DIM=block,
    )
'''


def _multihead_attention() -> str:
    return _IMPORTS + '''@triton.jit
def multihead_kernel(q, k, v, out, heads, queries, keys, dim,
                     KEYS: tl.constexpr, BLOCK_DIM: tl.constexpr):
    query = tl.program_id(0)
    head = tl.program_id(1)
    offsets = tl.arange(0, BLOCK_DIM)
    mask = offsets < dim
    query_values = tl.load(q + (head * queries + query) * dim + offsets, mask=mask, other=0.0)
    running_max = -float("inf")
    running_sum = 0.0
    accumulator = tl.zeros((BLOCK_DIM,), tl.float32)
    for key in tl.static_range(0, KEYS):
        cache_offset = (head * keys + key) * dim + offsets
        key_values = tl.load(k + cache_offset, mask=mask, other=0.0)
        score = tl.sum(query_values * key_values, axis=0) / tl.sqrt(dim * 1.0)
        next_max = tl.maximum(running_max, score)
        previous_scale = tl.exp(running_max - next_max)
        weight = tl.exp(score - next_max)
        value = tl.load(v + cache_offset, mask=mask, other=0.0)
        accumulator = accumulator * previous_scale + weight * value
        running_sum = running_sum * previous_scale + weight
        running_max = next_max
    output = (head * queries + query) * dim + offsets
    tl.store(out + output, accumulator / running_sum, mask=mask)

def solve(buffers, params):
    block = triton.next_power_of_2(params["dim"])
    multihead_kernel[(params["queries"], params["heads"])](
        buffers["q"], buffers["k"], buffers["v"], buffers["out"],
        params["heads"], params["queries"], params["keys"], params["dim"],
        KEYS=params["keys"], BLOCK_DIM=block,
    )
'''


def triton_should_attention_solution(task_id: str) -> str | None:
    """Return an authored source for this catalog's exact retained task set."""
    builders = {
        "dense_attention": lambda: _single_head(mode="dense"),
        "causal_attention": lambda: _single_head(mode="causal"),
        "alibi_attention": lambda: _single_head(mode="alibi"),
        "decayed_causal_attention": lambda: _single_head(mode="decay"),
        "grouped_query_attention": _grouped_query_attention,
        "quantized_cache_attention": _quantized_cache_attention,
        "sink_augmented_attention": _sink_attention,
        "multihead_attention": _multihead_attention,
        "multihead_cross_attention": _multihead_attention,
    }
    builder = builders.get(task_id)
    return None if builder is None else builder()


__all__ = ["triton_should_attention_solution"]
