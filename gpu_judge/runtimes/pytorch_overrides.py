"""Reviewed, performance-oriented PyTorch reference bodies.

The shared model-solution generator also emits JAX and DSL references.  Keep
PyTorch-only choices here so using a fused ATen/cuDNN primitive cannot
accidentally change another dialect.
"""

from __future__ import annotations


_BODIES: dict[str, str] = {
    # Prefer one native/fused operation to eager pointwise chains.
    "saxpy": "out = xp.add(b, a, alpha=alpha)",
    "relu": "out = xp.relu(x)",
    "leaky_relu": "out = xp.nn.functional.leaky_relu(x, negative_slope=slope)",
    "sigmoid": "out = xp.sigmoid(x)",
    "silu": "out = xp.nn.functional.silu(x)",
    "gelu": "out = xp.nn.functional.gelu(x, approximate='tanh')",
    "dot": "out = xp.dot(a, b).reshape(1)",
    "topk": "out = xp.topk(x, k, largest=True, sorted=True).values",
    "conv1d": "out = xp.nn.functional.conv1d(x[None, None, :], filter[None, None, :], padding=1).reshape(-1)",
    "blur1d": "out = xp.nn.functional.conv1d(x[None, None, :], filter[None, None, :], padding=1).reshape(-1)",
    "jacobi2d": "matrix = x.reshape(rows, cols)\nout = matrix.clone()\nout[1:-1, 1:-1] = 0.25 * (matrix[:-2, 1:-1] + matrix[2:, 1:-1] + matrix[1:-1, :-2] + matrix[1:-1, 2:])\nout = out.reshape(-1)",
    "maxpool2d": "out = xp.nn.functional.max_pool2d(x.reshape(1, 1, rows, cols), kernel_size=2, stride=2).reshape(-1)",
    "softmax": "out = xp.softmax(x.reshape(rows, cols), dim=1).reshape(-1)",
    "layernorm": "out = xp.nn.functional.layer_norm(x.reshape(rows, cols), (cols,), eps=eps).reshape(-1)",
    "rmsnorm": "out = xp.nn.functional.rms_norm(x.reshape(rows, cols), (cols,), eps=eps).reshape(-1)",
    "affine_projection": "out = xp.nn.functional.linear(x.reshape(batch, inputs), weight.reshape(outputs, inputs), bias).reshape(-1)",
    "swiglu_gate": "out = xp.nn.functional.silu(gate) * value",
    "geglu_gate": "out = xp.nn.functional.gelu(gate, approximate='tanh') * value",
    "cross_entropy": "out = xp.nn.functional.cross_entropy(logits.reshape(rows, cols), targets.long(), reduction='none')",
    "mse": "out = xp.nn.functional.mse_loss(prediction, target).reshape(1)",
    "logistic": "out = xp.sigmoid(x.reshape(rows, cols) @ weight + bias)",
    "fp16_batched_matmul": "out = (a.float().reshape(batch, m, k) @ b.float().reshape(batch, k, n)).reshape(-1)",
    "fp16_dot": "out = xp.dot(a.float(), b.float()).reshape(1)",
    # A constant predictor is the deterministic least-squares solution when x
    # has zero variance: slope 0 and intercept mean(y).
    "ols": "mean_x, mean_y = x.mean(), y.mean()\ncentered_x = x - mean_x\ndenominator = xp.dot(centered_x, centered_x)\nnumerator = xp.dot(centered_x, y - mean_y)\nslope = xp.where(denominator != 0, numerator / denominator, xp.zeros_like(denominator))\nout = xp.stack((slope, mean_y - slope * mean_x))",
    "dpo": "margin = (chosen - rejected) - (ref_chosen - ref_rejected)\nout = xp.nn.functional.softplus(-beta * margin)",
    # ATen's public guards allow 8-wide k/n, but cuBLASLt on the native T4
    # rejects some otherwise-valid tiny shapes (for example 24x8 @ 8x8).
    # A 32-wide tile is supported by its INT8 tensor-core path. Zero-padding
    # whole tiles preserves signed INT8 inputs and exact INT32 accumulation.
    "int8_matmul": """padded_m = max(32, ((m + 31) // 32) * 32)
padded_k = max(32, ((k + 31) // 32) * 32)
padded_n = max(32, ((n + 31) // 32) * 32)
left = xp.zeros((padded_m, padded_k), device=a.device, dtype=xp.int8)
right = xp.zeros((padded_k, padded_n), device=b.device, dtype=xp.int8)
left[:m, :k] = a.reshape(m, k).to(xp.int8)
right[:k, :n] = b.reshape(k, n).to(xp.int8)
accumulator = xp._int_mm(left, right)[:m, :n]
out = (accumulator.float() * scale_a * scale_b).reshape(-1)""",
    "batchnorm": "matrix = x.reshape(rows, cols)\nvariance, mean = xp.var_mean(matrix, dim=0, correction=0, keepdim=True)\nout = (((matrix - mean) / xp.sqrt(variance + eps)) * gamma + beta).reshape(-1)",
    "grpo": "reward_matrix = rewards.reshape(groups, width)\nvariance, mean = xp.var_mean(reward_matrix, dim=1, correction=0, keepdim=True)\nadvantage = (reward_matrix - mean) / xp.sqrt(variance + eps)\nratio = xp.exp(new_logp.reshape(groups, width) - old_logp.reshape(groups, width))\nout = (-ratio * advantage).reshape(-1)",
    "fused_residual_rms": "combined = x.reshape(rows, cols) + residual.reshape(rows, cols)\nout = xp.nn.functional.rms_norm(combined, (cols,), eps=eps).reshape(-1)",
    "group_norm": "matrix = x.reshape(batch, channels, spatial)\nout = xp.nn.functional.group_norm(matrix, groups, gamma, beta, eps).reshape(-1)",
    "swiglu_mlp": "matrix = x.reshape(batch, model)\ngate_values = xp.nn.functional.linear(matrix, gate.reshape(hidden, model))\nup_values = xp.nn.functional.linear(matrix, up.reshape(hidden, model))\nhidden_values = xp.nn.functional.silu(gate_values) * up_values\nout = xp.nn.functional.linear(hidden_values, down.reshape(model, hidden)).reshape(-1)",
    # A prefix rank plus scatter is stable O(n) compaction; sorting is not.
    "compact": "keep = x > 0\nrank = keep.long().cumsum(0) - 1\nindices = xp.where(keep, rank, xp.zeros_like(rank))\nout = xp.zeros_like(x)\nout.scatter_add_(0, indices, xp.where(keep, x, xp.zeros_like(x)))\ncount = keep.sum().reshape(1)",
    # Avoid a dense rows-by-nnz membership matrix.
    "spmv": "row_counts = (row_ptr[1:] - row_ptr[:-1]).long()\nrow_ids = xp.repeat_interleave(xp.arange(rows, device=values.device), row_counts, output_size=values.numel())\ncontributions = values * vector[col_idx.long()]\nout = xp.zeros(rows, device=values.device, dtype=values.dtype)\nout.scatter_add_(0, row_ids, contributions)",
    "spmm": "dense_matrix = dense.reshape(-1, cols)\nmatrix = xp.sparse_csr_tensor(row_ptr.long(), col_idx.long(), values, size=(rows, dense_matrix.shape[0]), device=values.device)\nout = xp.sparse.mm(matrix, dense_matrix).reshape(-1)",
    "dequant": "groups = xp.arange(n, device=values.device) // group_size\nout = (values - zeros[groups]) * scales[groups]",
    "top_p": "order = xp.argsort(probabilities, descending=True, stable=True)\nsorted_values = probabilities[order]\nprefix_before = xp.cumsum(sorted_values, 0) - sorted_values\nselected = xp.where(prefix_before < threshold, sorted_values, 0)\nout = xp.zeros_like(probabilities)\nout.scatter_(0, order, selected)",
    "moe_topk": "matrix = scores.reshape(tokens, experts)\nindices_matrix = xp.argsort(matrix, dim=1, descending=True, stable=True)[:, :topk]\nselected = xp.gather(matrix, 1, indices_matrix)\nindices = indices_matrix.reshape(-1)\nweights = xp.softmax(selected, dim=1).reshape(-1)",
    # Global prefix sums plus the latest reset baseline make the segmented scan
    # one device-wide vector program instead of n scalar launches.
    "segmented_scan": "index = xp.arange(n, device=values.device)\nexclusive = xp.cumsum(values, 0) - values\nstart_index = xp.where(starts != 0, index, xp.zeros_like(index))\nlast_start = xp.cummax(start_index, 0).values\nout = exclusive - exclusive[last_start]",
    # Decimal carry recurrence: a sum of 9 propagates the incoming carry; every
    # other sum determines it. cummax locates that most recent decision.
    "digit_adder": "total = a + b\nindex = xp.arange(n, device=a.device)\ndecisive = total != 9\nlast_decisive = xp.cummax(xp.where(decisive, index, -xp.ones_like(index)), 0).values\ngenerated = total >= 10\ncarry_out = xp.where(last_decisive >= 0, generated[last_decisive.clamp_min(0)], xp.zeros_like(generated))\ncarry_in = xp.cat((xp.zeros_like(carry_out[:1]), carry_out[:-1])).to(total.dtype)\ndigits = (total + carry_in) % 10\nout = xp.cat((digits, carry_out[-1:].to(total.dtype)))",
    # Decode adjacent nibbles directly; a k*n int64 gather-index tensor is much
    # larger than the packed input and is unnecessary.
    "int4_matmul": "low = packed & 15\nhigh = (packed >> 4) & 15\nnibbles = xp.stack((low, high), dim=1).reshape(-1)[:k * n]\nweights = xp.where(nibbles >= 8, nibbles - 16, nibbles).to(activations.dtype).reshape(k, n)\nout = (activations.reshape(m, k) @ weights * scale).reshape(-1)",
    # Rotate complete adjacent pairs and preserve a possible unpaired tail.
    "rope": "matrix = x.reshape(seq, dim)\npaired_dim = dim - dim % 2\npairs = matrix[:, :paired_dim].reshape(seq, paired_dim // 2, 2)\nposition = xp.arange(seq, device=x.device)[:, None]\nfeature = xp.arange(paired_dim // 2, device=x.device)[None, :]\nangle = position / (10000 ** (2 * feature / dim))\ncosine, sine = xp.cos(angle), xp.sin(angle)\nleft = pairs[:, :, 0] * cosine - pairs[:, :, 1] * sine\nright = pairs[:, :, 0] * sine + pairs[:, :, 1] * cosine\nrotated = xp.stack((left, right), dim=-1).reshape(seq, paired_dim)\nout = xp.cat((rotated, matrix[:, paired_dim:]), dim=1).reshape(-1)",
    # A zero-probability draft token is accepted only when the target assigns
    # it positive mass; 0/0 has zero acceptance rather than producing NaN.
    "speculative_verify": "positive_draft = draft > 0\nsafe_draft = xp.where(positive_draft, draft, xp.ones_like(draft))\nregular_ratio = xp.minimum(xp.ones_like(draft), target / safe_draft)\nzero_draft_ratio = (target > 0).to(draft.dtype)\nacceptance = xp.where(positive_draft, regular_ratio, zero_draft_ratio)\nout = (uniform < acceptance).to(out.dtype)",
}


def _attention_body(operation: str) -> str | None:
    if operation in {"attention", "causal_attention"}:
        causal = "True" if operation == "causal_attention" else "False"
        return (
            "query = q.reshape(1, 1, seq, dim)\n"
            "key = k.reshape(1, 1, seq, dim)\n"
            "value = v.reshape(1, 1, seq, value_dim)\n"
            f"out = xp.nn.functional.scaled_dot_product_attention(query, key, value, is_causal={causal}).reshape(-1)"
        )
    if operation == "sliding_attention":
        return """query = q.reshape(seq, dim)
key = k.reshape(seq, dim)
value = v.reshape(seq, value_dim)
offset = xp.arange(-window, window + 1, device=q.device)
key_index = xp.arange(seq, device=q.device)[:, None] + offset[None, :]
valid = (key_index >= 0) & (key_index < seq)
safe_index = key_index.clamp(0, seq - 1)
key_window = key[safe_index]
value_window = value[safe_index]
scores = xp.einsum('sd,swd->sw', query, key_window) / math.sqrt(dim)
scores = scores.masked_fill(~valid, float('-inf'))
weights = xp.softmax(scores, dim=1)
out = xp.einsum('sw,swv->sv', weights, value_window).reshape(-1)"""
    if operation == "alibi_attention":
        # The shared checker has a deliberately strict tolerance. On T4/CPU,
        # fused SDPA's accumulation order can differ just beyond it for ALiBi,
        # so retain GEMMs while delegating the stable normalization to PyTorch.
        return """query = q.reshape(seq, dim)
key = k.reshape(seq, dim)
value = v.reshape(seq, dim)
query_position = xp.arange(seq, device=q.device)[:, None]
key_position = xp.arange(seq, device=q.device)[None, :]
scores = query @ key.T / math.sqrt(dim) - slope * (query_position - key_position)
scores = scores.masked_fill(key_position > query_position, float('-inf'))
out = (xp.softmax(scores, dim=1) @ value).reshape(-1)"""
    if operation in {"decaying_attention", "attention_sinks"}:
        penalty = "slope" if operation == "alibi_attention" else "decay"
        prefix = "query = q.reshape(1, 1, seq, dim)\nkey = k.reshape(1, 1, seq, dim)\nvalue = v.reshape(1, 1, seq, dim)\nquery_position = xp.arange(seq, device=q.device)[:, None]\nkey_position = xp.arange(seq, device=q.device)[None, :]\n"
        if operation == "attention_sinks":
            mask = "allowed = (key_position <= query_position) & ((key_position < sink_count) | (key_position >= query_position - window + 1))\nattention_mask = allowed"
        else:
            mask = f"allowed = key_position <= query_position\nbias = -{penalty} * (query_position - key_position)\nattention_mask = xp.where(allowed, bias, float('-inf'))"
        return prefix + mask + "\nout = xp.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask).reshape(-1)"
    if operation in {"mha", "mhca"}:
        return "query = q.reshape(1, heads, queries, dim)\nkey = k.reshape(1, heads, keys, dim)\nvalue = v.reshape(1, heads, keys, dim)\nout = xp.nn.functional.scaled_dot_product_attention(query, key, value).reshape(-1)"
    if operation == "gqa":
        return "query = q.reshape(1, heads, seq, dim)\nkey = k.reshape(1, kv_heads, seq, dim)\nvalue = v.reshape(1, kv_heads, seq, dim)\nout = xp.nn.functional.scaled_dot_product_attention(query, key, value, enable_gqa=True).reshape(-1)"
    if operation == "int8_kv_attention":
        return "query_view = query.reshape(1, 1, 1, dim)\nkey = (keys.reshape(1, 1, seq, dim) * key_scale)\nvalue = (values.reshape(1, 1, seq, dim) * value_scale)\nout = xp.nn.functional.scaled_dot_product_attention(query_view, key, value).reshape(-1)"
    return None


def _transformer_body(operation: str) -> str | None:
    if operation == "gpt2_block":
        return """matrix = x.reshape(rows, dim)
normalized = xp.nn.functional.layer_norm(matrix, (dim,), eps=eps)
# Parallel LayerNorm reductions can leave a tiny nonzero result for an exactly
# constant row. Its mathematical normalization is exactly zero; enforcing that
# identity prevents the error from being amplified by both dense projections.
constant_rows = (matrix == matrix[:, :1]).all(dim=1, keepdim=True)
normalized = xp.where(constant_rows, xp.zeros_like(normalized), normalized)
mixed = matrix + xp.nn.functional.linear(normalized, mix.reshape(dim, dim))
activated = xp.nn.functional.gelu(mixed, approximate='tanh')
out = (mixed + xp.nn.functional.linear(activated, ff.reshape(dim, dim))).reshape(-1)"""
    if operation == "llama_block":
        return """matrix = x.reshape(rows, dim)
normalized = xp.nn.functional.rms_norm(matrix, (dim,), eps=eps)
mixed = matrix + xp.nn.functional.linear(normalized, mix.reshape(dim, dim))
activated = xp.nn.functional.silu(mixed) * mixed
out = (mixed + xp.nn.functional.linear(activated, ff.reshape(dim, dim))).reshape(-1)"""
    return None


def pytorch_body(operation: str) -> str | None:
    """Return a reviewed PyTorch body, or ``None`` for the shared fallback."""
    if operation == "nbody":
        return """CHUNK_SIZE = 256
points = positions.reshape(bodies, 2)
other_index = xp.arange(bodies, device=positions.device)[None, :]
chunks = []
for start in range(0, bodies, CHUNK_SIZE):
    stop = min(start + CHUNK_SIZE, bodies)
    delta = points[None, :, :] - points[start:stop, None, :]
    distance_squared = (delta * delta).sum(dim=2) + softening * softening
    inverse_cube = distance_squared ** -1.5
    focal_index = xp.arange(start, stop, device=positions.device)[:, None]
    inverse_cube = inverse_cube.masked_fill(focal_index == other_index, 0)
    chunks.append((delta * inverse_cube[:, :, None]).sum(dim=1))
out = xp.cat(chunks).reshape(-1)"""
    if operation == "boids":
        return """CHUNK_SIZE = 256
point = positions.reshape(n, 2)
velocity = velocities.reshape(n, 2)
other_index = xp.arange(n, device=positions.device)[None, :]
chunks = []
for start in range(0, n, CHUNK_SIZE):
    stop = min(start + CHUNK_SIZE, n)
    focal_point = point[start:stop]
    focal_velocity = velocity[start:stop]
    delta = point[None, :, :] - focal_point[:, None, :]
    focal_index = xp.arange(start, stop, device=positions.device)[:, None]
    mask = ((delta * delta).sum(dim=2) <= radius * radius) & (focal_index != other_index)
    weight = mask.to(dtype=positions.dtype)
    count = weight.sum(dim=1, keepdim=True)
    safe_count = count.clamp_min(1)
    center = (weight @ point) / safe_count
    alignment = (weight @ velocity) / safe_count
    separation = -(delta * weight[:, :, None]).sum(dim=1)
    change = 0.1 * (center - focal_point) + 0.1 * (alignment - focal_velocity) + 0.05 * separation
    chunks.append(xp.where(count > 0, focal_velocity + change, focal_velocity))
out = xp.cat(chunks).reshape(-1)"""
    if operation == "linear_recurrence":
        return """coefficients = a.reshape(batch, length)
inputs = x.reshape(batch, length)
def compose(left, right):
    left_scale, left_bias = left
    right_scale, right_bias = right
    return right_scale * left_scale, right_scale * left_bias + right_bias
# Prefix composition of affine maps gives every recurrent state with linear
# work and logarithmic CUDA depth instead of one host launch per time step.
_, sequence = xp._higher_order_ops.associative_scan(
    compose,
    (coefficients, inputs),
    dim=1,
    combine_mode='pointwise' if inputs.is_cuda else 'generic',
)
out = sequence.reshape(-1)"""
    if operation == "ssm_scan":
        return """inputs = x.reshape(batch, length)
transition = xp.exp(-delta.reshape(batch, length))
bias = (1 - transition) * inputs
def compose(left, right):
    left_scale, left_bias = left
    right_scale, right_bias = right
    return right_scale * left_scale, right_scale * left_bias + right_bias
_, sequence = xp._higher_order_ops.associative_scan(
    compose,
    (transition, bias),
    dim=1,
    combine_mode='pointwise' if inputs.is_cuda else 'generic',
)
out = sequence.reshape(-1)"""
    if operation == "gae":
        return """reward_matrix = rewards.reshape(batch, length)
value_matrix = values.reshape(batch, length + 1)
delta_value = reward_matrix + gamma * value_matrix[:, 1:] - value_matrix[:, :-1]
decay = xp.full_like(delta_value, gamma * lam)
def compose(left, right):
    left_scale, left_bias = left
    right_scale, right_bias = right
    return right_scale * left_scale, right_scale * left_bias + right_bias
_, sequence = xp._higher_order_ops.associative_scan(
    compose,
    (decay, delta_value),
    dim=1,
    reverse=True,
    combine_mode='pointwise' if delta_value.is_cuda else 'generic',
)
out = sequence.reshape(-1)"""
    if operation == "bfs_grid":
        return """open_cells = grid.reshape(rows, cols) == 0
frontier = (xp.arange(rows * cols, device=grid.device) == source).reshape(rows, cols)
distances = xp.full((rows, cols), infinity, device=grid.device, dtype=grid.dtype)
distances = xp.where(frontier, xp.zeros_like(distances), distances)
level = xp.zeros((), device=grid.device, dtype=grid.dtype)
def has_frontier(frontier, distances, level):
    return frontier.any()
def expand_frontier(frontier, distances, level):
    padded = xp.nn.functional.pad(frontier, (1, 1, 1, 1))
    neighbors = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    next_frontier = neighbors & open_cells & (distances == infinity)
    next_level = level + 1
    next_distances = xp.where(next_frontier, next_level, distances)
    return next_frontier, next_distances, next_level
# torch.while_loop captures the wavefront on device; Python does not dispatch
# one full-grid relaxation for every possible vertex.
_, distances, _ = xp.while_loop(
    has_frontier, expand_frontier, (frontier, distances, level)
)
distances = distances.reshape(-1)"""
    if operation == "apsp":
        return """matrix = weights.reshape(n, n)
middle = xp.zeros((), device=weights.device, dtype=xp.int64)
def has_intermediate(middle, matrix):
    return middle < n
def relax_intermediate(middle, matrix):
    index = middle.reshape(1)
    column = xp.index_select(matrix, 1, index)
    row = xp.index_select(matrix, 0, index)
    return middle + 1, xp.minimum(matrix, column + row)
# The n Floyd-Warshall dependencies remain, but their orchestration is compiled
# into device control flow rather than n Python-triggered CUDA launches.
_, matrix = xp.while_loop(has_intermediate, relax_intermediate, (middle, matrix))
out = matrix.reshape(-1)"""
    if operation == "iterated_hash":
        return """modulus = 1 << 32
result_multiplier, result_increment = 1, 0
step_multiplier, step_increment = 1664525, 1013904223
remaining = rounds
while remaining:
    if remaining & 1:
        result_multiplier = (step_multiplier * result_multiplier) % modulus
        result_increment = (step_multiplier * result_increment + step_increment) % modulus
    step_increment = (step_multiplier * step_increment + step_increment) % modulus
    step_multiplier = (step_multiplier * step_multiplier) % modulus
    remaining >>= 1
out = (seeds.to(xp.int64) * result_multiplier + result_increment) & 0xFFFFFFFF"""
    if operation == "nearest_neighbor":
        return """query_matrix = queries.reshape(queries_count, dim).float()
reference_matrix = references.reshape(references_count, dim).float()
# Bound the temporary distance matrix to roughly four million entries.
chunk_size = max(1, min(queries_count, 4_000_000 // references_count))
nearest = []
for start in range(0, queries_count, chunk_size):
    nearest.append(xp.cdist(query_matrix[start:start + chunk_size], reference_matrix).argmin(dim=1))
out = xp.cat(nearest)"""
    if operation == "kmeans":
        return """point_matrix = points.reshape(points_count, dim).float()
center_matrix = centers.reshape(centers_count, dim).float()
chunk_size = max(1, min(points_count, 4_000_000 // centers_count))
assignments = []
for start in range(0, points_count, chunk_size):
    assignments.append(xp.cdist(point_matrix[start:start + chunk_size], center_matrix).argmin(dim=1))
out = xp.cat(assignments)"""
    return _BODIES.get(operation) or _attention_body(operation) or _transformer_body(operation)
