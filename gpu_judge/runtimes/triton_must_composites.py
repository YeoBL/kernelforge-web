"""Scalable authored Triton solutions for composite MUST-rewrite tasks.

These kernels stage reusable projections in runner-owned device scratch.  That
keeps the host API backend-neutral while avoiding the redundant inner products
in the compact correctness references.
"""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

"""


def _swiglu_mlp() -> str:
    return _IMPORTS + """@triton.jit
def hidden_projection_kernel(x, gate, up, hidden_values, batch, model, hidden, BLOCK_MODEL: tl.constexpr):
    local_batch = tl.program_id(0)
    hidden_index = tl.program_id(1)
    features = tl.arange(0, BLOCK_MODEL)
    mask = features < model
    inputs = tl.load(x + local_batch * model + features, mask=mask, other=0.0)
    gate_weights = tl.load(gate + hidden_index * model + features, mask=mask, other=0.0)
    up_weights = tl.load(up + hidden_index * model + features, mask=mask, other=0.0)
    gate_value = tl.sum(inputs * gate_weights, axis=0)
    up_value = tl.sum(inputs * up_weights, axis=0)
    activated = gate_value / (1.0 + tl.exp(-gate_value))
    tl.store(hidden_values + local_batch * hidden + hidden_index, activated * up_value)

@triton.jit
def down_projection_kernel(hidden_values, down, out, batch, model, hidden, BLOCK_HIDDEN: tl.constexpr):
    local_batch = tl.program_id(0)
    output = tl.program_id(1)
    hidden_offsets = tl.arange(0, BLOCK_HIDDEN)
    mask = hidden_offsets < hidden
    values = tl.load(hidden_values + local_batch * hidden + hidden_offsets, mask=mask, other=0.0)
    weights = tl.load(down + output * hidden + hidden_offsets, mask=mask, other=0.0)
    tl.store(out + local_batch * model + output, tl.sum(values * weights, axis=0))

def solve(buffers, params):
    hidden_values = buffers.scratch(params["batch"] * params["hidden"], like="x")
    block_model = triton.next_power_of_2(params["model"])
    block_hidden = triton.next_power_of_2(params["hidden"])
    hidden_projection_kernel[(params["batch"], params["hidden"])](
        buffers["x"], buffers["gate"], buffers["up"], hidden_values,
        params["batch"], params["model"], params["hidden"], BLOCK_MODEL=block_model,
    )
    down_projection_kernel[(params["batch"], params["model"])](
        hidden_values, buffers["down"], buffers["out"],
        params["batch"], params["model"], params["hidden"], BLOCK_HIDDEN=block_hidden,
    )
"""


def _low_rank_adapter() -> str:
    return _IMPORTS + """@triton.jit
def adapter_projection_kernel(x, a, projected, batch, inputs, rank, BLOCK_INPUTS: tl.constexpr):
    local_batch = tl.program_id(0)
    rank_index = tl.program_id(1)
    features = tl.arange(0, BLOCK_INPUTS)
    mask = features < inputs
    values = tl.load(x + local_batch * inputs + features, mask=mask, other=0.0)
    weights = tl.load(a + rank_index * inputs + features, mask=mask, other=0.0)
    tl.store(projected + local_batch * rank + rank_index, tl.sum(values * weights, axis=0))

@triton.jit
def output_projection_kernel(x, base, projected, b, out, batch, inputs, outputs, rank, alpha, BLOCK_INPUTS: tl.constexpr, BLOCK_RANK: tl.constexpr):
    local_batch = tl.program_id(0)
    output = tl.program_id(1)
    input_offsets = tl.arange(0, BLOCK_INPUTS)
    input_mask = input_offsets < inputs
    values = tl.load(x + local_batch * inputs + input_offsets, mask=input_mask, other=0.0)
    base_weights = tl.load(base + output * inputs + input_offsets, mask=input_mask, other=0.0)
    rank_offsets = tl.arange(0, BLOCK_RANK)
    rank_mask = rank_offsets < rank
    low_values = tl.load(projected + local_batch * rank + rank_offsets, mask=rank_mask, other=0.0)
    low_weights = tl.load(b + output * rank + rank_offsets, mask=rank_mask, other=0.0)
    frozen = tl.sum(values * base_weights, axis=0)
    update = tl.sum(low_values * low_weights, axis=0)
    tl.store(out + local_batch * outputs + output, frozen + alpha / rank * update)

def solve(buffers, params):
    projected = buffers.scratch(params["batch"] * params["rank"], like="x")
    block_inputs = triton.next_power_of_2(params["inputs"])
    block_rank = triton.next_power_of_2(params["rank"])
    adapter_projection_kernel[(params["batch"], params["rank"])](
        buffers["x"], buffers["a"], projected,
        params["batch"], params["inputs"], params["rank"], BLOCK_INPUTS=block_inputs,
    )
    output_projection_kernel[(params["batch"], params["outputs"])](
        buffers["x"], buffers["base"], projected, buffers["b"], buffers["out"],
        params["batch"], params["inputs"], params["outputs"], params["rank"], params["alpha"],
        BLOCK_INPUTS=block_inputs, BLOCK_RANK=block_rank,
    )
"""


def _kernelized_attention() -> str:
    return _IMPORTS + """@triton.jit
def key_sum_kernel(k, key_sum, seq, dim, BLOCK_SEQ: tl.constexpr):
    feature = tl.program_id(0)
    keys = tl.arange(0, BLOCK_SEQ)
    mask = keys < seq
    values = tl.load(k + keys * dim + feature, mask=mask, other=0.0)
    mapped = tl.where(mask, tl.maximum(values, 0.0) + 1.0, 0.0)
    tl.store(key_sum + feature, tl.sum(mapped, axis=0))

@triton.jit
def feature_value_summary_kernel(k, v, summary, seq, dim, value_dim, BLOCK_SEQ: tl.constexpr):
    feature = tl.program_id(0)
    value_feature = tl.program_id(1)
    keys = tl.arange(0, BLOCK_SEQ)
    mask = keys < seq
    key_values = tl.load(k + keys * dim + feature, mask=mask, other=0.0)
    mapped_keys = tl.where(mask, tl.maximum(key_values, 0.0) + 1.0, 0.0)
    values = tl.load(v + keys * value_dim + value_feature, mask=mask, other=0.0)
    tl.store(summary + feature * value_dim + value_feature, tl.sum(mapped_keys * values, axis=0))

@triton.jit
def attention_output_kernel(q, key_sum, summary, out, seq, dim, value_dim, BLOCK_DIM: tl.constexpr):
    query = tl.program_id(0)
    value_feature = tl.program_id(1)
    features = tl.arange(0, BLOCK_DIM)
    mask = features < dim
    query_values = tl.load(q + query * dim + features, mask=mask, other=0.0)
    mapped_query = tl.where(mask, tl.maximum(query_values, 0.0) + 1.0, 0.0)
    totals = tl.load(key_sum + features, mask=mask, other=0.0)
    summary_values = tl.load(summary + features * value_dim + value_feature, mask=mask, other=0.0)
    numerator = tl.sum(mapped_query * summary_values, axis=0)
    denominator = tl.sum(mapped_query * totals, axis=0)
    tl.store(out + query * value_dim + value_feature, numerator / denominator)

def solve(buffers, params):
    key_sum = buffers.scratch(params["dim"], like="q")
    summary = buffers.scratch(params["dim"] * params["value_dim"], like="out")
    block_seq = triton.next_power_of_2(params["seq"])
    block_dim = triton.next_power_of_2(params["dim"])
    key_sum_kernel[(params["dim"],)](
        buffers["k"], key_sum, params["seq"], params["dim"], BLOCK_SEQ=block_seq,
    )
    feature_value_summary_kernel[(params["dim"], params["value_dim"])](
        buffers["k"], buffers["v"], summary,
        params["seq"], params["dim"], params["value_dim"], BLOCK_SEQ=block_seq,
    )
    attention_output_kernel[(params["seq"], params["value_dim"])](
        buffers["q"], key_sum, summary, buffers["out"],
        params["seq"], params["dim"], params["value_dim"], BLOCK_DIM=block_dim,
    )
"""


def _transformer_block(*, rms: bool) -> str:
    if rms:
        normalization = """    mean_square = tl.sum(values * values, axis=0) / dim
    normalized_values = values / tl.sqrt(mean_square + eps)"""
        activation = """    activated = mixed_values / (1.0 + tl.exp(-mixed_values)) * mixed_values"""
    else:
        normalization = """    anchor = tl.load(x + row * dim)
    offsets_from_anchor = tl.where(mask, values - anchor, 0.0)
    offset_mean = tl.sum(offsets_from_anchor, axis=0) / dim
    centered = tl.where(mask, offsets_from_anchor - offset_mean, 0.0)
    constant_row = tl.sum(tl.where(mask, tl.abs(offsets_from_anchor), 0.0), axis=0) == 0.0
    centered = tl.where(constant_row, 0.0, centered)
    variance = tl.sum(centered * centered, axis=0) / dim
    normalized_values = centered / tl.sqrt(variance + eps)"""
        activation = """    argument = 0.7978845608028654 * (mixed_values + 0.044715 * mixed_values * mixed_values * mixed_values)
    magnitude = tl.maximum(argument, -argument)
    decay = tl.exp(-2.0 * magnitude)
    tanh_value = tl.where(argument >= 0.0, (1.0 - decay) / (1.0 + decay), (decay - 1.0) / (decay + 1.0))
    activated = 0.5 * mixed_values * (1.0 + tanh_value)"""
    return _IMPORTS + f"""@triton.jit
def normalize_kernel(x, normalized, rows, dim, eps, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    features = tl.arange(0, BLOCK_DIM)
    mask = features < dim
    values = tl.load(x + row * dim + features, mask=mask, other=0.0)
{normalization}
    tl.store(normalized + row * dim + features, normalized_values, mask=mask)

@triton.jit
def mix_projection_kernel(x, normalized, mix, mixed, rows, dim, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    output = tl.program_id(1)
    features = tl.arange(0, BLOCK_DIM)
    mask = features < dim
    values = tl.load(normalized + row * dim + features, mask=mask, other=0.0)
    weights = tl.load(mix + output * dim + features, mask=mask, other=0.0)
    result = tl.load(x + row * dim + output) + tl.sum(values * weights, axis=0)
    tl.store(mixed + row * dim + output, result)

@triton.jit
def feed_forward_kernel(mixed, ff, out, rows, dim, BLOCK_DIM: tl.constexpr):
    row = tl.program_id(0)
    output = tl.program_id(1)
    features = tl.arange(0, BLOCK_DIM)
    mask = features < dim
    mixed_values = tl.load(mixed + row * dim + features, mask=mask, other=0.0)
{activation}
    weights = tl.load(ff + output * dim + features, mask=mask, other=0.0)
    residual = tl.load(mixed + row * dim + output)
    tl.store(out + row * dim + output, residual + tl.sum(activated * weights, axis=0))

def solve(buffers, params):
    count = params["rows"] * params["dim"]
    normalized = buffers.scratch(count, like="x")
    mixed = buffers.scratch(count, like="out")
    block_dim = triton.next_power_of_2(params["dim"])
    normalize_kernel[(params["rows"],)](
        buffers["x"], normalized, params["rows"], params["dim"], params["eps"], BLOCK_DIM=block_dim,
    )
    mix_projection_kernel[(params["rows"], params["dim"])](
        buffers["x"], normalized, buffers["mix"], mixed,
        params["rows"], params["dim"], BLOCK_DIM=block_dim,
    )
    feed_forward_kernel[(params["rows"], params["dim"])](
        mixed, buffers["ff"], buffers["out"], params["rows"], params["dim"], BLOCK_DIM=block_dim,
    )
"""


def triton_must_composite_solution(task_id: str) -> str | None:
    """Return a staged Triton implementation for a composite MUST rewrite."""
    if task_id == "swiglu_mlp":
        return _swiglu_mlp()
    if task_id == "low_rank_adapter":
        return _low_rank_adapter()
    if task_id == "kernelized_attention":
        return _kernelized_attention()
    if task_id == "transformer_residual_block":
        return _transformer_block(rms=False)
    if task_id == "gated_transformer_block":
        return _transformer_block(rms=True)
    return None


__all__ = ["triton_must_composite_solution"]
