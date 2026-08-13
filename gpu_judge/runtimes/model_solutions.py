"""Dialect-specific reference solutions for the GPU curriculum.

Every public reference remains in its selected accelerator runtime.  PyTorch
and JAX use whole-tensor framework primitives, while Triton, Mojo, and CuTe DSL
emit native device programs.  There is deliberately no host/Python fallback:
adding a curriculum operation requires an explicitly reviewed implementation
for every supported dialect.
"""

from __future__ import annotations

import ast
import re
from textwrap import indent

from gpu_judge.engine import _SPECS_BY_ID, _base_cases, _solution_body
from gpu_judge.runtimes.cuda_emulator import _logical_expressions, cuda_kernel_contract
from gpu_judge.runtimes.triton_solutions import triton_solution_for
from gpu_judge.runtimes.cute_model_overrides import (
    authored_program as core_cute_program,
    kernel_plan,
    native_safe_body,
)
from gpu_judge.runtimes.cute_critical_attention import (
    authored_program as critical_attention_program,
)
from gpu_judge.runtimes.cute_critical_dense import (
    authored_program as critical_dense_program,
)
from gpu_judge.runtimes.cute_critical_scans import (
    authored_program as critical_scan_program,
)
from gpu_judge.runtimes.cute_should_gemm import (
    authored_program as should_gemm_program,
)
from gpu_judge.runtimes.cute_should_reductions import (
    authored_program as should_reduction_program,
)
from gpu_judge.runtimes.cute_should_scans import (
    authored_program as should_scan_program,
)
from gpu_judge.runtimes.cute_should_tunables import (
    authored_program as should_tunable_program,
)


_SERIAL_SCALAR_MODEL_OPERATIONS = frozenset(
    {
        "bfs", "compact", "count", "count2d", "count3d", "dot",
        "fp16_dot", "histogram", "max_window_sum", "monte_carlo",
        "monte_carlo_integral", "mse", "ppo", "reduce_max", "reduce_sum",
    }
)

_TRITON_KEEP_TUNABLE_TASKS = frozenset(
    {
        "binary_threshold", "causal_depthwise_filter", "color_inversion",
        "draft_token_verification", "embedding_lookup", "geglu_gate",
        "gelu_kernel", "groupwise_dequant", "interleave_vectors",
        "iterated_hash", "jacobi2d", "kmeans_assignment",
        "leaky_relu_kernel", "logistic_predictions", "matrix_add",
        "matrix_transpose", "matrix_vector", "nearest_point", "relu_kernel",
        "reverse_buffer", "rgb_grayscale", "saxpy", "sigmoid_kernel",
        "silu_kernel", "swiglu_gate", "tanh_kernel", "value_clamp",
        "vector_add", "vector_copy", "vector_multiply", "vector_subtract",
    }
)

_MOJO_NAMED_TUNABLE_TASKS = frozenset(
    {
        "inclusive_scan", "exclusive_scan", "row_softmax", "layer_norm",
        "rms_norm", "kmeans_assignment", "nbody_acceleration", "conv2d",
        "conv3d", "gaussian_blur2d", "nearest_point",
        "grouped_query_attention", "residual_rms_fusion",
        "channel_group_norm", "attention_value_backward", "flocking_step",
        "matrix_transpose", "matrix_vector", "matrix_multiply",
        "affine_projection", "batched_matmul", "int8_matmul",
        "logistic_predictions", "integer_matrix_power",
        "feature_batch_norm", "fp16_batched_matmul", "expert_router",
        "int4_weight_matmul", "swiglu_mlp", "low_rank_adapter",
    }
)

def _normalised_kernel_body(operation: str) -> str:
    lines = _solution_body(operation).splitlines()
    return "\n".join(
        line if index == 0 else (line[4:] if line.startswith("    ") else line)
        for index, line in enumerate(lines)
    )


def _native_tensor_body(operation: str, runtime_id: str) -> str | None:
    """Return an idiomatic whole-tensor implementation when one is available."""
    if runtime_id == "pytorch":
        from .pytorch_overrides import pytorch_body

        reviewed_body = pytorch_body(operation)
        if reviewed_body is not None:
            return reviewed_body
    axis = "dim" if runtime_id == "pytorch" else "axis"
    clone = "x.clone()" if runtime_id == "pytorch" else "x + xp.zeros_like(x)"
    descending_sort = (
        "xp.sort(x, descending=True).values"
        if runtime_id == "pytorch"
        else "xp.sort(x)[::-1]"
    )
    bincount = (
        "xp.bincount(x.to(dtype=xp.int64), minlength=bins)"
        if runtime_id == "pytorch"
        else "xp.bincount(x, minlength=bins)"
    )
    bodies: dict[str, str] = {
        "copy": "out = " + clone,
        "add": "out = a + b",
        "sub": "out = a - b",
        "mul": "out = a * b",
        "saxpy": "out = xp.add(b, a, alpha=alpha)" if runtime_id == "pytorch" else "out = alpha * a + b",
        "relu": "out = xp.where(x > 0, x, 0)",
        "leaky_relu": "out = xp.where(x >= 0, x, slope * x)",
        "sigmoid": "out = xp.sigmoid(x)" if runtime_id == "pytorch" else "out = 1 / (1 + xp.exp(-x))",
        "silu": "out = xp.nn.functional.silu(x)" if runtime_id == "pytorch" else "out = x / (1 + xp.exp(-x))",
        "tanh": "out = xp.tanh(x)",
        "gelu": "out = xp.nn.functional.gelu(x, approximate='tanh')" if runtime_id == "pytorch" else "out = 0.5 * x * (1 + xp.tanh((2 / math.pi) ** 0.5 * (x + 0.044715 * x ** 3)))",
        "clamp": "out = xp.clip(x, low, high)",
        "threshold": "out = (x >= threshold).to(dtype=x.dtype)" if runtime_id == "pytorch" else "out = (x >= threshold).astype(x.dtype)",
        "invert": "out = 255 - x",
        "grayscale": "pixels_view = rgb.reshape(pixels, 3)\nout = 0.299 * pixels_view[:, 0] + 0.587 * pixels_view[:, 1] + 0.114 * pixels_view[:, 2]",
        "reverse": "out = xp.flip(x, (0,))" if runtime_id == "pytorch" else "out = xp.flip(x, axis=0)",
        "interleave": f"out = xp.stack((a, b), {axis}=-1).reshape(-1)",
        "matrix_add": "out = a + b",
        "transpose": "out = x.reshape(rows, cols).transpose(0, 1).reshape(-1)" if runtime_id == "pytorch" else "out = x.reshape(rows, cols).T.reshape(-1)",
        "matvec": "out = matrix.reshape(rows, cols) @ vector",
        "matmul": "out = (a.reshape(m, k) @ b.reshape(k, n)).reshape(-1)",
        "reduce_sum": "out = x.sum().reshape(1)",
        "reduce_max": "out = x.max().reshape(1)",
        "dot": "out = xp.dot(a, b).reshape(1)" if runtime_id == "pytorch" else "out = (a * b).sum().reshape(1)",
        "histogram": f"out = {bincount}",
        "count": "out = (x == target).sum().reshape(1)",
        "inclusive_scan": "out = xp.cumsum(x, 0)",
        "exclusive_scan": "out = xp.concatenate((xp.zeros_like(x[:1]), xp.cumsum(x, 0)[:-1]))",
        "sort": "out = xp.sort(x).values" if runtime_id == "pytorch" else "out = xp.sort(x)",
        "radix_sort": "out = xp.sort(x).values" if runtime_id == "pytorch" else "out = xp.sort(x)",
        "topk": "out = xp.topk(x, k, largest=True, sorted=True).values" if runtime_id == "pytorch" else f"out = {descending_sort}[:k]",
        "conv1d": "out = xp.nn.functional.conv1d(x.reshape(1, 1, n), filter.reshape(1, 1, 3), padding=1).reshape(-1)" if runtime_id == "pytorch" else "padded = xp.concatenate((xp.zeros_like(x[:1]), x, xp.zeros_like(x[:1])))\nout = padded[:n] * filter[0] + padded[1:n + 1] * filter[1] + padded[2:n + 2] * filter[2]",
        "blur1d": "out = xp.nn.functional.conv1d(x.reshape(1, 1, n), filter.reshape(1, 1, 3), padding=1).reshape(-1)" if runtime_id == "pytorch" else "padded = xp.concatenate((xp.zeros_like(x[:1]), x, xp.zeros_like(x[:1])))\nout = padded[:n] * filter[0] + padded[1:n + 1] * filter[1] + padded[2:n + 2] * filter[2]",
        "softmax": "out = xp.softmax(x.reshape(rows, cols), dim=1).reshape(-1)" if runtime_id == "pytorch" else "matrix = x.reshape(rows, cols)\nshifted = matrix - matrix.max(axis=1, keepdims=True)",
        "layernorm": "matrix = x.reshape(rows, cols)\nout = xp.nn.functional.layer_norm(matrix, (cols,), eps=eps).reshape(-1)" if runtime_id == "pytorch" else "matrix = x.reshape(rows, cols)\nmean = matrix.mean(axis=1, keepdims=True)\nvariance = ((matrix - mean) ** 2).mean(axis=1, keepdims=True)\nout = ((matrix - mean) / xp.sqrt(variance + eps)).reshape(-1)",
        "rmsnorm": "matrix = x.reshape(rows, cols)\nout = xp.nn.functional.rms_norm(matrix, (cols,), eps=eps).reshape(-1)" if runtime_id == "pytorch" else "matrix = x.reshape(rows, cols)\nscale = xp.sqrt((matrix * matrix).mean(axis=1, keepdims=True) + eps)\nout = (matrix / scale).reshape(-1)",
        "embedding": "out = table.reshape(vocab, dim)[tokens].reshape(-1)",
        "monte_carlo": "coords = points.reshape(n, 2)\nout = ((coords * coords).sum(" + axis + "=1) <= 1).sum().reshape(1)",
        "affine_projection": "out = xp.nn.functional.linear(x.reshape(batch, inputs), weight.reshape(outputs, inputs), bias).reshape(-1)" if runtime_id == "pytorch" else "out = (x.reshape(batch, inputs) @ weight.reshape(outputs, inputs).T + bias).reshape(-1)",
        "swiglu_gate": "out = xp.nn.functional.silu(gate) * value" if runtime_id == "pytorch" else "out = (gate / (1 + xp.exp(-gate))) * value",
        "geglu_gate": "out = xp.nn.functional.gelu(gate, approximate='tanh') * value" if runtime_id == "pytorch" else "activated = 0.5 * gate * (1 + xp.tanh((2 / math.pi) ** 0.5 * (gate + 0.044715 * gate ** 3)))\nout = activated * value",
        "mse": "out = ((prediction - target) ** 2).mean().reshape(1)",
        "batched_matmul": "out = (a.reshape(batch, m, k) @ b.reshape(batch, k, n)).reshape(-1)",
        "fp16_batched_matmul": "out = (a.reshape(batch, m, k) @ b.reshape(batch, k, n)).reshape(-1)",
        "int8_matmul": "out = ((a.reshape(m, k) @ b.reshape(k, n)) * scale_a * scale_b).reshape(-1)",
        "logistic": "scores = x.reshape(rows, cols) @ weight + bias\nout = xp.sigmoid(scores)" if runtime_id == "pytorch" else "scores = x.reshape(rows, cols) @ weight + bias\nout = 1 / (1 + xp.exp(-scores))",
        "monte_carlo_integral": "out = (values.mean() * (high - low)).reshape(1)",
        "nearest_neighbor": f"query_matrix = queries.reshape(queries_count, dim)\nreference_matrix = references.reshape(references_count, dim)\ndistance = ((query_matrix[:, None, :] - reference_matrix[None, :, :]) ** 2).sum({axis}=2)\nout = distance.argmin({axis}=1)",
        "batchnorm": f"matrix = x.reshape(rows, cols)\nmean = matrix.mean({axis}=0, keepdim=True)\nvariance = ((matrix - mean) ** 2).mean({axis}=0, keepdim=True)\nout = (((matrix - mean) / xp.sqrt(variance + eps)) * gamma + beta).reshape(-1)" if runtime_id == "pytorch" else "matrix = x.reshape(rows, cols)\nmean = matrix.mean(axis=0, keepdims=True)\nvariance = ((matrix - mean) ** 2).mean(axis=0, keepdims=True)\nout = (((matrix - mean) / xp.sqrt(variance + eps)) * gamma + beta).reshape(-1)",
        "count2d": "out = (x == target).sum().reshape(1)",
        "count3d": "out = (x == target).sum().reshape(1)",
        "subarray1d": "out = x[start:end].sum().reshape(1)",
        "subarray2d": "out = x.reshape(rows, cols)[row0:row1, col0:col1].sum().reshape(1)",
        "subarray3d": "out = x.reshape(depth, rows, cols)[z0:z1, row0:row1, col0:col1].sum().reshape(1)",
        "fp16_dot": "out = (a * b).sum().reshape(1)",
        "dequant": "groups = xp.arange(n, device=values.device) // group_size\nout = (values - zeros[groups]) * scales[groups]" if runtime_id == "pytorch" else "groups = xp.arange(n) // group_size\nout = (values - zeros[groups]) * scales[groups]",
        "parallel_merge": "out = xp.sort(xp.concatenate((a, b))).values" if runtime_id == "pytorch" else "out = xp.sort(xp.concatenate((a, b)))",
        "dft2d": "transformed = xp.fft.fft2(real.reshape(rows, cols) + 1j * imag.reshape(rows, cols))\nout_real = transformed.real.reshape(-1)\nout_imag = transformed.imag.reshape(-1)",
        "fft1d": "transformed = xp.fft.fft(real + 1j * imag)\nout_real = transformed.real\nout_imag = transformed.imag",
        "linear_attention": "query = xp.where(q.reshape(seq, dim) > 0, q.reshape(seq, dim), 0) + 1\nkey = xp.where(k.reshape(seq, dim) > 0, k.reshape(seq, dim), 0) + 1\nvalue = v.reshape(seq, value_dim)\nsummary = key.T @ value\ndenominator = query @ key.sum(" + axis + "=0)\nout = ((query @ summary) / denominator[:, None]).reshape(-1)",
        "gpt2_block": "matrix = x.reshape(rows, dim)\nnormalized = xp.nn.functional.layer_norm(matrix, (dim,), eps=eps)\nmixed = matrix + xp.nn.functional.linear(normalized, mix.reshape(dim, dim))\nactivated = xp.nn.functional.gelu(mixed, approximate='tanh')\nout = (mixed + xp.nn.functional.linear(activated, ff.reshape(dim, dim))).reshape(-1)" if runtime_id == "pytorch" else "matrix = x.reshape(rows, dim)\nmean = matrix.mean(axis=1, keepdims=True)\nvariance = ((matrix - mean) ** 2).mean(axis=1, keepdims=True)\nnormalized = (matrix - mean) / xp.sqrt(variance + eps)\nmixed = matrix + normalized @ mix.reshape(dim, dim).T\nactivated = 0.5 * mixed * (1 + xp.tanh((2 / math.pi) ** 0.5 * (mixed + 0.044715 * mixed ** 3)))\nout = (mixed + activated @ ff.reshape(dim, dim).T).reshape(-1)",
        "llama_block": "matrix = x.reshape(rows, dim)\nnormalized = xp.nn.functional.rms_norm(matrix, (dim,), eps=eps)\nmixed = matrix + xp.nn.functional.linear(normalized, mix.reshape(dim, dim))\nactivated = xp.nn.functional.silu(mixed) * mixed\nout = (mixed + xp.nn.functional.linear(activated, ff.reshape(dim, dim))).reshape(-1)" if runtime_id == "pytorch" else "matrix = x.reshape(rows, dim)\nnormalized = matrix / xp.sqrt((matrix * matrix).mean(axis=1, keepdims=True) + eps)\nmixed = matrix + normalized @ mix.reshape(dim, dim).T\nactivated = (mixed / (1 + xp.exp(-mixed))) * mixed\nout = (mixed + activated @ ff.reshape(dim, dim).T).reshape(-1)",
    }
    if operation == "compact":
        if runtime_id == "pytorch":
            body = "keep = x > 0\nranks = xp.cumsum(keep.to(dtype=xp.int64), 0) - 1\ncount = keep.sum().reshape(1)\nout = xp.zeros_like(x)\nout.scatter_add_(0, ranks.clamp_min(0), xp.where(keep, x, 0))"
        else:
            body = "keep = x > 0\nranks = xp.cumsum(keep.astype(xp.int32), 0) - 1\ncount = keep.sum().reshape(1)\nout = jax.ops.segment_sum(xp.where(keep, x, 0), xp.maximum(ranks, 0), num_segments=n)"
        return body
    if operation == "jacobi2d":
        device = ", device=x.device" if runtime_id == "pytorch" else ""
        pad = "xp.nn.functional.pad(matrix, (1, 1, 1, 1))" if runtime_id == "pytorch" else "xp.pad(matrix, ((1, 1), (1, 1)))"
        return f"matrix = x.reshape(rows, cols)\npadded = {pad}\naverage = 0.25 * (padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:])\nrow_index = xp.arange(rows{device})[:, None]\ncol_index = xp.arange(cols{device})[None, :]\ninterior = (row_index > 0) & (row_index + 1 < rows) & (col_index > 0) & (col_index + 1 < cols)\nout = xp.where(interior, average, matrix).reshape(-1)"
    if operation == "maxpool2d":
        if runtime_id == "pytorch":
            return "matrix = x.reshape(1, 1, out_rows * 2, out_cols * 2)\nout = xp.nn.functional.max_pool2d(matrix, 2, 2).reshape(-1)"
        reduction = "values.amax(dim=(1, 3))" if runtime_id == "pytorch" else "values.max(axis=(1, 3))"
        return f"values = x.reshape(out_rows, 2, out_cols, 2)\nout = {reduction}.reshape(-1)"
    if operation in {"attention", "causal_attention", "sliding_attention"}:
        if runtime_id == "pytorch":
            if operation == "sliding_attention":
                return """query = q.reshape(seq, dim)
key = k.reshape(seq, dim)
value = v.reshape(seq, value_dim)
# Gather only the local window instead of materializing a dense seq-by-seq matrix.
position = xp.arange(seq, device=q.device)
offset = xp.arange(-window, window + 1, device=q.device)
neighbor = position[:, None] + offset[None, :]
valid = (neighbor >= 0) & (neighbor < seq)
neighbor = neighbor.clamp(0, seq - 1)
local_key = key[neighbor]
local_value = value[neighbor]
scores = xp.einsum('sd,swd->sw', query, local_key) / math.sqrt(dim)
scores = scores.masked_fill(~valid, -xp.inf)
weights = xp.softmax(scores, dim=1)
out = xp.einsum('sw,swd->sd', weights, local_value).reshape(-1)"""
            causal = "True" if operation == "causal_attention" else "False"
            return f"""query = q.reshape(1, 1, seq, dim)
key = k.reshape(1, 1, seq, dim)
value = v.reshape(1, 1, seq, value_dim)
# SDPA selects Flash Attention or the memory-efficient CUDA backend when eligible.
out = xp.nn.functional.scaled_dot_product_attention(
    query, key, value, is_causal={causal}
).reshape(-1)"""
        score = "query @ key.T / math.sqrt(dim)"
        mask = ""
        if operation == "causal_attention":
            mask = "\npositions = xp.arange(seq, device=q.device)" if runtime_id == "pytorch" else "\npositions = xp.arange(seq)"
            mask += "\nscores = xp.where(positions[None, :] <= positions[:, None], scores, -1.0e30)"
        elif operation == "sliding_attention":
            mask = "\npositions = xp.arange(seq, device=q.device)" if runtime_id == "pytorch" else "\npositions = xp.arange(seq)"
            mask += "\nscores = xp.where(abs(positions[None, :] - positions[:, None]) <= window, scores, -1.0e30)"
        maximum = "scores.max(dim=1, keepdim=True).values" if runtime_id == "pytorch" else "scores.max(axis=1, keepdims=True)"
        total = "weights.sum(dim=1, keepdim=True)" if runtime_id == "pytorch" else "weights.sum(axis=1, keepdims=True)"
        return f"query = q.reshape(seq, dim)\nkey = k.reshape(seq, dim)\nvalue = v.reshape(seq, value_dim)\nscores = {score}{mask}\nweights = xp.exp(scores - {maximum})\nweights = weights / {total}\nout = (weights @ value).reshape(-1)"
    if operation == "kmeans":
        if runtime_id == "pytorch":
            return "point_matrix = points.reshape(points_count, dim)\ncenter_matrix = centers.reshape(centers_count, dim)\nout = xp.cdist(point_matrix, center_matrix).argmin(dim=1)"
        reduction = "distance.sum(dim=2)" if runtime_id == "pytorch" else "distance.sum(axis=2)"
        argmin = "distance.argmin(dim=1)" if runtime_id == "pytorch" else "distance.argmin(axis=1)"
        return f"point_matrix = points.reshape(points_count, dim)\ncenter_matrix = centers.reshape(centers_count, dim)\ndistance = (point_matrix[:, None, :] - center_matrix[None, :, :]) ** 2\ndistance = {reduction}\nout = {argmin}"
    if operation == "nearest_neighbor" and runtime_id == "pytorch":
        return "query_matrix = queries.reshape(queries_count, dim)\nreference_matrix = references.reshape(references_count, dim)\nout = xp.cdist(query_matrix, reference_matrix).argmin(dim=1)"
    if operation == "nbody":
        diagonal = "xp.eye(bodies, device=positions.device, dtype=xp.bool)" if runtime_id == "pytorch" else "xp.eye(bodies, dtype=bool)"
        total = "acceleration.sum(dim=1)" if runtime_id == "pytorch" else "acceleration.sum(axis=1)"
        return f"points = positions.reshape(bodies, 2)\ndelta = points[None, :, :] - points[:, None, :]\ndistance_squared = (delta * delta).sum({axis}=2) + softening * softening\ninverse_cube = distance_squared ** -1.5\ninverse_cube = xp.where({diagonal}, 0, inverse_cube)\nacceleration = delta * inverse_cube[:, :, None]\nout = {total}.reshape(-1)"
    if operation == "bfs":
        if runtime_id == "pytorch":
            return "pairs = edges.reshape(edges_count, 2)\nsource = pairs[:, 0].to(dtype=xp.int64)\ntarget_vertex = pairs[:, 1].to(dtype=xp.int64)\ncandidates = xp.where(previous[source] < infinity, previous[source] + 1, infinity)\ndistances = distances.clone()\ndistances.scatter_reduce_(0, target_vertex, candidates, reduce='amin', include_self=True)"
        return "pairs = edges.reshape(edges_count, 2)\nsource, target_vertex = pairs[:, 0], pairs[:, 1]\ncandidates = xp.where(previous[source] < infinity, previous[source] + 1, infinity)\nreduced = jax.ops.segment_min(candidates, target_vertex, num_segments=distances.shape[0])\ndistances = xp.minimum(distances, reduced)"
    if operation == "iterated_hash":
        if runtime_id == "jax":
            return "value = seeds.astype(xp.uint32)\nvalue = jax.lax.fori_loop(0, rounds, lambda _, carry: carry * xp.uint32(1664525) + xp.uint32(1013904223), value)\nout = value"
        cast = "seeds.to(dtype=xp.int64)" if runtime_id == "pytorch" else "seeds.astype(xp.uint32)"
        modulus = "\n    value = value & 0xFFFFFFFF" if runtime_id == "pytorch" else ""
        return f"value = {cast}\nfor _ in range(rounds):\n    value = value * 1664525 + 1013904223{modulus}\nout = value"
    if operation == "cross_entropy":
        if runtime_id == "pytorch":
            return "matrix = logits.reshape(rows, cols)\nout = xp.nn.functional.cross_entropy(matrix, targets.to(dtype=xp.int64), reduction='none')"
        gather = "matrix[xp.arange(rows, device=logits.device), targets.to(dtype=xp.int64)]" if runtime_id == "pytorch" else "matrix[xp.arange(rows), targets]"
        maximum = "matrix.max(dim=1, keepdim=True).values" if runtime_id == "pytorch" else "matrix.max(axis=1, keepdims=True)"
        normalizer = "xp.exp(shifted).sum(dim=1)" if runtime_id == "pytorch" else "xp.exp(shifted).sum(axis=1)"
        return f"matrix = logits.reshape(rows, cols)\nmaximum = {maximum}\nshifted = matrix - maximum\nselected = {gather} - maximum.reshape(-1)\nout = -(selected - xp.log({normalizer}))"
    if operation == "ols":
        return "mean_x = x.mean()\nmean_y = y.mean()\ncentered_x = x - mean_x\nslope = (centered_x * (y - mean_y)).sum() / (centered_x * centered_x).sum()\nout = xp.stack((slope, mean_y - slope * mean_x))"
    if operation == "max_window_sum":
        return "prefix = xp.concatenate((xp.zeros_like(x[:1]), xp.cumsum(x, 0)))\nout = (prefix[width:] - prefix[:-width]).max().reshape(1)"
    if operation == "rope":
        device = ", device=x.device" if runtime_id == "pytorch" else ""
        return f"matrix = x.reshape(seq, dim)\npairs = matrix.reshape(seq, dim // 2, 2)\nposition = xp.arange(seq{device})[:, None]\nfeature = xp.arange(dim // 2{device})[None, :]\nangle = position / (10000 ** (2 * feature / dim))\nleft = pairs[:, :, 0] * xp.cos(angle) - pairs[:, :, 1] * xp.sin(angle)\nright = pairs[:, :, 0] * xp.sin(angle) + pairs[:, :, 1] * xp.cos(angle)\nout = xp.stack((left, right), {axis}=-1).reshape(-1)"
    if operation == "fused_residual_rms":
        if runtime_id == "pytorch":
            return "combined = x.reshape(rows, cols) + residual.reshape(rows, cols)\nout = xp.nn.functional.rms_norm(combined, (cols,), eps=eps).reshape(-1)"
        mean = "(combined * combined).mean(dim=1, keepdim=True)" if runtime_id == "pytorch" else "(combined * combined).mean(axis=1, keepdims=True)"
        return f"combined = x.reshape(rows, cols) + residual.reshape(rows, cols)\nout = (combined / xp.sqrt({mean} + eps)).reshape(-1)"
    if operation == "swiglu_mlp":
        if runtime_id == "pytorch":
            return "matrix = x.reshape(batch, model)\ngate_values = xp.nn.functional.linear(matrix, gate.reshape(hidden, model))\nup_values = xp.nn.functional.linear(matrix, up.reshape(hidden, model))\nhidden_values = xp.nn.functional.silu(gate_values) * up_values\nout = xp.nn.functional.linear(hidden_values, down.reshape(model, hidden)).reshape(-1)"
        return "matrix = x.reshape(batch, model)\ngate_values = matrix @ gate.reshape(hidden, model).T\nup_values = matrix @ up.reshape(hidden, model).T\nhidden_values = (gate_values / (1 + xp.exp(-gate_values))) * up_values\nout = (hidden_values @ down.reshape(model, hidden).T).reshape(-1)"
    if operation == "lora":
        if runtime_id == "pytorch":
            return "matrix = x.reshape(batch, inputs)\nbase_output = xp.nn.functional.linear(matrix, base.reshape(outputs, inputs))\nadapter = xp.nn.functional.linear(xp.nn.functional.linear(matrix, a.reshape(rank, inputs)), b.reshape(outputs, rank))\nout = (base_output + alpha / rank * adapter).reshape(-1)"
        return "matrix = x.reshape(batch, inputs)\nbase_output = matrix @ base.reshape(outputs, inputs).T\nadapter = (matrix @ a.reshape(rank, inputs).T) @ b.reshape(outputs, rank).T\nout = (base_output + alpha / rank * adapter).reshape(-1)"
    if operation == "speculative_verify":
        condition = "(uniform < xp.minimum(xp.ones_like(draft), target / draft)).to(dtype=out.dtype)" if runtime_id == "pytorch" else "(uniform < xp.minimum(xp.ones_like(draft), target / draft)).astype(out.dtype)"
        return f"out = {condition}"
    if operation == "int8_kv_attention":
        if runtime_id == "pytorch":
            return "key_matrix = (keys.reshape(1, 1, seq, dim) * key_scale)\nvalue_matrix = (values.reshape(1, 1, seq, dim) * value_scale)\nquery_matrix = query.reshape(1, 1, 1, dim)\nout = xp.nn.functional.scaled_dot_product_attention(query_matrix, key_matrix, value_matrix).reshape(-1)"
        maximum = "scores.max()"
        return f"key_matrix = keys.reshape(seq, dim) * key_scale\nvalue_matrix = values.reshape(seq, dim) * value_scale\nscores = key_matrix @ query / math.sqrt(dim)\nweights = xp.exp(scores - {maximum})\nweights = weights / weights.sum()\nout = weights @ value_matrix"
    if operation == "group_norm":
        if runtime_id == "pytorch":
            return "matrix = x.reshape(batch, channels, spatial)\nout = xp.nn.functional.group_norm(matrix, groups, gamma, beta, eps).reshape(-1)"
        mean = "groups_view.mean(dim=(2, 3), keepdim=True)" if runtime_id == "pytorch" else "groups_view.mean(axis=(2, 3), keepdims=True)"
        variance = "((groups_view - mean) ** 2).mean(dim=(2, 3), keepdim=True)" if runtime_id == "pytorch" else "((groups_view - mean) ** 2).mean(axis=(2, 3), keepdims=True)"
        return f"groups_view = x.reshape(batch, groups, channels // groups, spatial)\nmean = {mean}\nvariance = {variance}\nnormalized = ((groups_view - mean) / xp.sqrt(variance + eps)).reshape(batch, channels, spatial)\nout = (normalized * gamma[None, :, None] + beta[None, :, None]).reshape(-1)"
    if operation == "ppo":
        return "ratio = xp.exp(new_logp - old_logp)\nclipped = xp.clip(ratio, 1 - clip, 1 + clip)\nout = (-xp.minimum(ratio * advantages, clipped * advantages).mean()).reshape(1)"
    if operation == "dpo":
        if runtime_id == "pytorch":
            return "margin = (chosen - rejected) - (ref_chosen - ref_rejected)\nout = xp.nn.functional.softplus(-beta * margin)"
        logaddexp = "xp.logaddexp(xp.zeros_like(chosen), -beta * ((chosen - rejected) - (ref_chosen - ref_rejected)))"
        return f"out = {logaddexp}"
    if operation == "grpo":
        mean = "reward_matrix.mean(dim=1, keepdim=True)" if runtime_id == "pytorch" else "reward_matrix.mean(axis=1, keepdims=True)"
        variance = "((reward_matrix - mean) ** 2).mean(dim=1, keepdim=True)" if runtime_id == "pytorch" else "((reward_matrix - mean) ** 2).mean(axis=1, keepdims=True)"
        return f"reward_matrix = rewards.reshape(groups, width)\nmean = {mean}\nvariance = {variance}\nadvantage = (reward_matrix - mean) / xp.sqrt(variance + eps)\nratio = xp.exp(new_logp.reshape(groups, width) - old_logp.reshape(groups, width))\nout = (-ratio * advantage).reshape(-1)"
    if operation == "attention_backward":
        return "out_matrix = probabilities.reshape(queries, keys).T @ grad_out.reshape(queries, dim)\ngrad_value = out_matrix.reshape(-1)"
    if operation == "apsp":
        if runtime_id == "jax":
            return "matrix = weights.reshape(n, n)\ndef relax(middle, state):\n    column = jax.lax.dynamic_slice_in_dim(state, middle, 1, axis=1)\n    row = jax.lax.dynamic_slice_in_dim(state, middle, 1, axis=0)\n    return xp.minimum(state, column + row)\nout = jax.lax.fori_loop(0, n, relax, matrix).reshape(-1)"
        return "matrix = weights.reshape(n, n)\nfor middle in range(n):\n    matrix = xp.minimum(matrix, matrix[:, middle:middle + 1] + matrix[middle:middle + 1, :])\nout = matrix.reshape(-1)"
    if operation in {"alibi_attention", "decaying_attention", "attention_sinks"}:
        if runtime_id == "pytorch" and operation != "alibi_attention":
            if operation == "attention_sinks":
                return """query = q.reshape(1, 1, seq, dim)
key = k.reshape(1, 1, seq, dim)
value = v.reshape(1, 1, seq, dim)
query_position = xp.arange(seq, device=q.device)[:, None]
key_position = xp.arange(seq, device=q.device)[None, :]
allowed = (key_position < sink_count) | ((key_position <= query_position) & (key_position >= query_position - window + 1))
mask = xp.where(allowed, 0.0, -xp.inf)
out = xp.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask).reshape(-1)"""
            penalty_name = "slope" if operation == "alibi_attention" else "decay"
            return f"""query = q.reshape(1, 1, seq, dim)
key = k.reshape(1, 1, seq, dim)
value = v.reshape(1, 1, seq, dim)
query_position = xp.arange(seq, device=q.device)[:, None]
key_position = xp.arange(seq, device=q.device)[None, :]
allowed = key_position <= query_position
mask = -{penalty_name} * (query_position - key_position)
mask = mask.masked_fill(~allowed, -xp.inf)
out = xp.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask).reshape(-1)"""
        device = ", device=q.device" if runtime_id == "pytorch" else ""
        maximum = "scores.max(dim=1, keepdim=True).values" if runtime_id == "pytorch" else "scores.max(axis=1, keepdims=True)"
        total = "weights.sum(dim=1, keepdim=True)" if runtime_id == "pytorch" else "weights.sum(axis=1, keepdims=True)"
        penalty = "slope" if operation == "alibi_attention" else ("decay" if operation == "decaying_attention" else "0.0")
        allowed_expression = "key_position <= query_position"
        if operation == "attention_sinks":
            allowed_expression = "(key_position < sink_count) | ((key_position <= query_position) & (key_position >= query_position - window + 1))"
        return f"query = q.reshape(seq, dim)\nkey = k.reshape(seq, dim)\nvalue = v.reshape(seq, dim)\nquery_position = xp.arange(seq{device})[:, None]\nkey_position = xp.arange(seq{device})[None, :]\nscores = query @ key.T / math.sqrt(dim) - {penalty} * (query_position - key_position)\nallowed = {allowed_expression}\nscores = xp.where(allowed, scores, -xp.inf)\nweights = xp.exp(scores - {maximum})\nweights = weights / {total}\nout = (weights @ value).reshape(-1)"
    if operation in {"gqa", "mha", "mhca"}:
        if runtime_id == "pytorch":
            if operation == "gqa":
                return "query = q.reshape(1, heads, seq, dim)\nkey = k.reshape(1, kv_heads, seq, dim)\nvalue = v.reshape(1, kv_heads, seq, dim)\nout = xp.nn.functional.scaled_dot_product_attention(query, key, value, enable_gqa=True).reshape(-1)"
            return "query = q.reshape(1, heads, queries, dim)\nkey = k.reshape(1, heads, keys, dim)\nvalue = v.reshape(1, heads, keys, dim)\nout = xp.nn.functional.scaled_dot_product_attention(query, key, value).reshape(-1)"
        if operation == "gqa":
            setup = "query = q.reshape(heads, seq, dim)\nhead_index = xp.arange(heads, device=q.device) // group" if runtime_id == "pytorch" else "query = q.reshape(heads, seq, dim)\nhead_index = xp.arange(heads) // group"
            setup += "\nkey = k.reshape(kv_heads, seq, dim)[head_index]\nvalue = v.reshape(kv_heads, seq, dim)[head_index]"
            query_count = "seq"
        else:
            setup = "query = q.reshape(heads, queries, dim)\nkey = k.reshape(heads, keys, dim)\nvalue = v.reshape(heads, keys, dim)"
            query_count = "queries"
        maximum = "scores.max(dim=2, keepdim=True).values" if runtime_id == "pytorch" else "scores.max(axis=2, keepdims=True)"
        total = "weights.sum(dim=2, keepdim=True)" if runtime_id == "pytorch" else "weights.sum(axis=2, keepdims=True)"
        return f"{setup}\nscores = xp.einsum('hqd,hkd->hqk', query, key) / math.sqrt(dim)\nweights = xp.exp(scores - {maximum})\nweights = weights / {total}\nout = xp.einsum('hqk,hkd->hqd', weights, value).reshape(-1)"
    if operation == "top_p":
        order = "xp.argsort(probabilities, descending=True, stable=True)" if runtime_id == "pytorch" else "xp.argsort(-probabilities, stable=True)"
        if runtime_id == "pytorch":
            return f"order = {order}\nsorted_values = probabilities[order]\nprefix_before = xp.cumsum(sorted_values, 0) - sorted_values\nselected = xp.where(prefix_before < threshold, sorted_values, 0)\nout = xp.zeros_like(probabilities).scatter(0, order, selected)"
        return f"order = {order}\nsorted_values = probabilities[order]\nprefix_before = xp.cumsum(sorted_values, 0) - sorted_values\nselected = xp.where(prefix_before < threshold, sorted_values, 0)\nrank = xp.argsort(order)\nout = selected[rank]"
    if operation == "moe_topk":
        if runtime_id == "pytorch":
            # ``topk`` does not guarantee the task's lower-index tie break, so
            # retain a stable descending order before the fused softmax.
            return "matrix = scores.reshape(tokens, experts)\nindices_matrix = xp.argsort(matrix, dim=1, descending=True, stable=True)[:, :topk]\nselected = xp.gather(matrix, 1, indices_matrix)\nindices = indices_matrix.reshape(-1)\nweights = xp.softmax(selected, dim=1).reshape(-1)"
        return "matrix = scores.reshape(tokens, experts)\nindices_matrix = xp.argsort(-matrix, axis=1, stable=True)[:, :topk]\nselected = xp.take_along_axis(matrix, indices_matrix, axis=1)\nshifted = selected - selected.max(axis=1, keepdims=True)\nindices = indices_matrix.reshape(-1)\nweights = (xp.exp(shifted) / xp.exp(shifted).sum(axis=1, keepdims=True)).reshape(-1)"
    if operation == "spmv":
        if runtime_id == "pytorch":
            return "row_counts = (row_ptr[1:] - row_ptr[:-1]).to(dtype=xp.int64)\nrow_ids = xp.repeat_interleave(xp.arange(rows, device=values.device), row_counts, output_size=values.numel())\ncontributions = values * vector[col_idx.to(dtype=xp.int64)]\nout = xp.zeros(rows, device=values.device, dtype=values.dtype)\nout.scatter_add_(0, row_ids, contributions)"
        return "row_ids = xp.searchsorted(row_ptr[1:], xp.arange(values.shape[0]), side='right')\ncontributions = values * vector[col_idx]\nout = jax.ops.segment_sum(contributions, row_ids, num_segments=rows)"
    if operation == "spmm":
        if runtime_id == "pytorch":
            return "matrix = xp.sparse_csr_tensor(row_ptr.to(dtype=xp.int64), col_idx.to(dtype=xp.int64), values, size=(rows, dense.numel() // cols), device=values.device)\nout = xp.sparse.mm(matrix, dense.reshape(-1, cols)).reshape(-1)"
        return "row_ids = xp.searchsorted(row_ptr[1:], xp.arange(values.shape[0]), side='right')\ncontributions = values[:, None] * dense.reshape(-1, cols)[col_idx]\nout = jax.ops.segment_sum(contributions, row_ids, num_segments=rows).reshape(-1)"
    if operation == "int4_matmul":
        device = ", device=packed.device" if runtime_id == "pytorch" else ""
        cast = ".to(dtype=activations.dtype)" if runtime_id == "pytorch" else ".astype(activations.dtype)"
        return f"indices = xp.arange(k * n{device})\nbytes_view = packed[indices // 2]\nnibbles = (bytes_view >> (4 * (indices % 2))) & 15\nweights = xp.where(nibbles >= 8, nibbles - 16, nibbles){cast}.reshape(k, n)\nout = (activations.reshape(m, k) @ weights * scale).reshape(-1)"
    if operation == "linear_recurrence":
        if runtime_id == "jax":
            return "coefficients = a.reshape(batch, length).T\ninputs_matrix = x.reshape(batch, length).T\ndef step(state, item):\n    coefficient, input_value = item\n    state = coefficient * state + input_value\n    return state, state\n_, sequence = jax.lax.scan(step, xp.zeros_like(inputs_matrix[0]), (coefficients, inputs_matrix))\nout = sequence.T.reshape(-1)"
        stack = "xp.stack(outputs, dim=1)" if runtime_id == "pytorch" else "xp.stack(outputs, axis=1)"
        return f"coefficients = a.reshape(batch, length)\ninputs_matrix = x.reshape(batch, length)\nstate = xp.zeros_like(inputs_matrix[:, 0])\noutputs = []\nfor step in range(length):\n    state = coefficients[:, step] * state + inputs_matrix[:, step]\n    outputs.append(state)\nout = {stack}.reshape(-1)"
    if operation == "ssm_scan":
        if runtime_id == "jax":
            return "inputs_matrix = x.reshape(batch, length).T\ndelta_matrix = delta.reshape(batch, length).T\ndef step(state, item):\n    input_value, delta_value = item\n    transition = xp.exp(-delta_value)\n    state = transition * state + (1 - transition) * input_value\n    return state, state\n_, sequence = jax.lax.scan(step, xp.zeros_like(inputs_matrix[0]), (inputs_matrix, delta_matrix))\nout = sequence.T.reshape(-1)"
        stack = "xp.stack(outputs, dim=1)" if runtime_id == "pytorch" else "xp.stack(outputs, axis=1)"
        return f"inputs_matrix = x.reshape(batch, length)\ndelta_matrix = delta.reshape(batch, length)\nstate = xp.zeros_like(inputs_matrix[:, 0])\noutputs = []\nfor step in range(length):\n    transition = xp.exp(-delta_matrix[:, step])\n    state = transition * state + (1 - transition) * inputs_matrix[:, step]\n    outputs.append(state)\nout = {stack}.reshape(-1)"
    if operation == "depthwise_causal":
        if runtime_id == "pytorch":
            return """# Treat channels as independent convolution groups.
matrix = x.reshape(batch, length, channels).transpose(1, 2)
weights = kernel.reshape(channels, 1, width)
padded = xp.nn.functional.pad(matrix, (width - 1, 0))
out = xp.nn.functional.conv1d(padded, weights, groups=channels).transpose(1, 2).reshape(-1)"""
        if runtime_id == "jax":
            return "matrix = x.reshape(batch, length, channels)\nweights = kernel.reshape(channels, width).T[:, None, :]\nout = jax.lax.conv_general_dilated(matrix, weights, (1,), ((width - 1, 0),), dimension_numbers=('NWC', 'WIO', 'NWC'), feature_group_count=channels).reshape(-1)"
        stack = "xp.stack(outputs, dim=1)" if runtime_id == "pytorch" else "xp.stack(outputs, axis=1)"
        return f"matrix = x.reshape(batch, length, channels)\nweights_matrix = kernel.reshape(channels, width)\noutputs = []\nfor step in range(length):\n    total = xp.zeros_like(matrix[:, 0, :])\n    for offset in range(width):\n        source = step - (width - 1 - offset)\n        if source >= 0:\n            total = total + matrix[:, source, :] * weights_matrix[:, offset]\n    outputs.append(total)\nout = {stack}.reshape(-1)"
    if operation == "gae":
        if runtime_id == "jax":
            return "reward_matrix = rewards.reshape(batch, length).T\nvalue_matrix = values.reshape(batch, length + 1)\ndelta_value = reward_matrix + gamma * value_matrix[:, 1:].T - value_matrix[:, :-1].T\ndef step(advantage, temporal_difference):\n    advantage = temporal_difference + gamma * lam * advantage\n    return advantage, advantage\n_, sequence = jax.lax.scan(step, xp.zeros_like(delta_value[0]), delta_value, reverse=True)\nout = sequence.T.reshape(-1)"
        stack = "xp.stack(outputs[::-1], dim=1)" if runtime_id == "pytorch" else "xp.stack(outputs[::-1], axis=1)"
        return f"reward_matrix = rewards.reshape(batch, length)\nvalue_matrix = values.reshape(batch, length + 1)\nadvantage = xp.zeros_like(reward_matrix[:, 0])\noutputs = []\nfor step in range(length - 1, -1, -1):\n    delta_value = reward_matrix[:, step] + gamma * value_matrix[:, step + 1] - value_matrix[:, step]\n    advantage = delta_value + gamma * lam * advantage\n    outputs.append(advantage)\nout = {stack}.reshape(-1)"
    if operation == "boids":
        diagonal = "xp.eye(n, device=positions.device, dtype=xp.bool)" if runtime_id == "pytorch" else "xp.eye(n, dtype=bool)"
        sum_axis = "dim=1" if runtime_id == "pytorch" else "axis=1"
        cast = ".to(dtype=positions.dtype)" if runtime_id == "pytorch" else ".astype(positions.dtype)"
        return f"point = positions.reshape(n, 2)\nvelocity = velocities.reshape(n, 2)\ndelta = point[None, :, :] - point[:, None, :]\nmask = ((delta * delta).sum({axis}=2) <= radius * radius) & ~{diagonal}\nweight = mask{cast}\ncount = weight.sum({axis}=1, keepdims=True)\nsafe_count = xp.maximum(count, xp.ones_like(count))\ncenter = (weight @ point) / safe_count\nalignment = (weight @ velocity) / safe_count\nseparation = -(delta * weight[:, :, None]).sum({sum_axis})\nchange = 0.1 * (center - point) + 0.1 * (alignment - velocity) + 0.05 * separation\nout = xp.where(count > 0, velocity + change, velocity).reshape(-1)"
    if operation == "bfs_grid":
        device = ", device=grid.device" if runtime_id == "pytorch" else ""
        pad = "xp.nn.functional.pad(matrix, (1, 1, 1, 1), value=infinity)" if runtime_id == "pytorch" else "xp.pad(matrix, ((1, 1), (1, 1)), constant_values=infinity)"
        if runtime_id == "jax":
            return f"total = rows * cols\nindices = xp.arange(total)\ncurrent = xp.where(indices == source, 0, infinity).reshape(rows, cols)\nopen_cells = grid.reshape(rows, cols) == 0\ndef relax(_, matrix):\n    padded = {pad}\n    neighbor = xp.minimum(xp.minimum(padded[:-2, 1:-1], padded[2:, 1:-1]), xp.minimum(padded[1:-1, :-2], padded[1:-1, 2:]))\n    return xp.where(open_cells, xp.minimum(matrix, neighbor + 1), matrix)\ndistances = jax.lax.fori_loop(0, total, relax, current).reshape(-1)"
        return f"total = rows * cols\nindices = xp.arange(total{device})\ncurrent = xp.where(indices == source, 0, infinity).reshape(rows, cols)\nopen_cells = grid.reshape(rows, cols) == 0\nfor _ in range(total):\n    matrix = current\n    padded = {pad}\n    neighbor = xp.minimum(xp.minimum(padded[:-2, 1:-1], padded[2:, 1:-1]), xp.minimum(padded[1:-1, :-2], padded[1:-1, 2:]))\n    current = xp.where(open_cells, xp.minimum(matrix, neighbor + 1), matrix)\ndistances = current.reshape(-1)"
    if operation in {"conv2d", "gaussian_blur2d"}:
        if runtime_id == "pytorch":
            if operation == "conv2d":
                return """# cuDNN selects the convolution algorithm; reshape only adds singleton batch/channel axes.
image = x.reshape(1, 1, rows, cols)
weights = filter.reshape(1, 1, 3, 3)
out = xp.nn.functional.conv2d(image, weights, padding=1).reshape(-1)"""
            return """# Normalize the fixed Gaussian stencil at boundaries where zero padding removes taps.
image = image.reshape(1, 1, rows, cols)
weights = xp.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], device=image.device, dtype=image.dtype).reshape(1, 1, 3, 3)
weighted = xp.nn.functional.conv2d(image, weights, padding=1)
normalizer = xp.nn.functional.conv2d(xp.ones_like(image), weights, padding=1)
out = (weighted / normalizer).reshape(-1)"""
        pad = "xp.nn.functional.pad(image, (1, 1, 1, 1))" if runtime_id == "pytorch" else "xp.pad(image, ((1, 1), (1, 1)))"
        if operation == "conv2d":
            return f"image = x.reshape(rows, cols)\npadded = {pad}\nweights_matrix = filter.reshape(3, 3)\nresult = xp.zeros_like(image)\nfor filter_row in range(3):\n    for filter_col in range(3):\n        result = result + padded[filter_row:filter_row + rows, filter_col:filter_col + cols] * weights_matrix[filter_row, filter_col]\nout = result.reshape(-1)"
        ones_pad = "xp.nn.functional.pad(xp.ones_like(image), (1, 1, 1, 1))" if runtime_id == "pytorch" else "xp.pad(xp.ones_like(image), ((1, 1), (1, 1)))"
        return f"image = image.reshape(rows, cols)\npadded = {pad}\nvalid = {ones_pad}\nweights_matrix = xp.asarray([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=image.dtype)" + (".to(device=image.device)" if runtime_id == "pytorch" else "") + "\nresult = xp.zeros_like(image)\nweight_sum = xp.zeros_like(image)\nfor filter_row in range(3):\n    for filter_col in range(3):\n        weight = weights_matrix[filter_row, filter_col]\n        result = result + padded[filter_row:filter_row + rows, filter_col:filter_col + cols] * weight\n        weight_sum = weight_sum + valid[filter_row:filter_row + rows, filter_col:filter_col + cols] * weight\nout = (result / weight_sum).reshape(-1)"
    if operation == "conv3d":
        if runtime_id == "pytorch":
            return """# Let cuDNN execute the full three-dimensional stencil in one operation.
volume = x.reshape(1, 1, depth, rows, cols)
weights = filter.reshape(1, 1, 3, 3, 3)
out = xp.nn.functional.conv3d(volume, weights, padding=1).reshape(-1)"""
        pad = "xp.nn.functional.pad(volume, (1, 1, 1, 1, 1, 1))" if runtime_id == "pytorch" else "xp.pad(volume, ((1, 1), (1, 1), (1, 1)))"
        return f"volume = x.reshape(depth, rows, cols)\npadded = {pad}\nweights_volume = filter.reshape(3, 3, 3)\nresult = xp.zeros_like(volume)\nfor filter_depth in range(3):\n    for filter_row in range(3):\n        for filter_col in range(3):\n            result = result + padded[filter_depth:filter_depth + depth, filter_row:filter_row + rows, filter_col:filter_col + cols] * weights_volume[filter_depth, filter_row, filter_col]\nout = result.reshape(-1)"
    if operation == "segmented_scan":
        if runtime_id == "pytorch":
            return "index = xp.arange(n, device=values.device)\nexclusive = xp.cumsum(values, 0) - values\nsegment_start = xp.where(starts != 0, index, xp.zeros_like(index))\nlast_start = xp.cummax(segment_start, 0).values\nout = exclusive - exclusive[last_start]"
        if runtime_id == "jax":
            return "def step(running, item):\n    value, start = item\n    output = xp.where(start != 0, xp.zeros_like(running), running)\n    return output + value, output\n_, out = jax.lax.scan(step, xp.zeros_like(values[0]), (values, starts))"
        stack = "xp.stack(outputs)" if runtime_id == "pytorch" else "xp.stack(outputs, axis=0)"
        return f"running = xp.zeros_like(values[0])\noutputs = []\nfor index in range(n):\n    running = xp.where(starts[index] != 0, xp.zeros_like(running), running)\n    outputs.append(running)\n    running = running + values[index]\nout = {stack}"
    if operation == "digit_adder":
        if runtime_id == "pytorch":
            return "total = a + b\nindex = xp.arange(n, device=a.device)\ndecisive = total != 9\nlast_decisive = xp.cummax(xp.where(decisive, index, -xp.ones_like(index)), 0).values\ngenerated = total >= 10\ncarry_out = xp.where(last_decisive >= 0, generated[last_decisive.clamp_min(0)], xp.zeros_like(generated))\ncarry_in = xp.cat((xp.zeros_like(carry_out[:1]), carry_out[:-1]))\ndigits = (total + carry_in.to(total.dtype)) % 10\nout = xp.cat((digits, carry_out[-1:].to(total.dtype)))"
        if runtime_id == "jax":
            return "def step(carry, item):\n    left, right = item\n    total = left + right + carry\n    return total // 10, total % 10\ncarry, digits = jax.lax.scan(step, xp.zeros_like(a[0]), (a, b))\nout = xp.concatenate((digits, carry.reshape(1)))"
        stack = "xp.stack(outputs)" if runtime_id == "pytorch" else "xp.stack(outputs, axis=0)"
        return f"carry = xp.zeros_like(a[0])\noutputs = []\nfor index in range(n):\n    total = a[index] + b[index] + carry\n    outputs.append(total % 10)\n    carry = total // 10\noutputs.append(carry)\nout = {stack}"
    body = bodies.get(operation)
    if operation == "softmax" and body is not None and runtime_id != "pytorch":
        body += f"\nnormalizer = xp.exp(shifted).sum({axis}=1, keepdim=True)" if runtime_id == "pytorch" else "\nnormalizer = xp.exp(shifted).sum(axis=1, keepdims=True)"
        body += "\nout = (xp.exp(shifted) / normalizer).reshape(-1)"
    return body


def _tensor_model_code(task_id: str, runtime_id: str) -> str:
    spec = _SPECS_BY_ID[task_id]
    if spec.operation == "matrix_power":
        if runtime_id == "pytorch":
            return '''import torch

def solve(buffers, params):
    n = params["n"]
    matrix = buffers["matrix"].reshape(n, n)
    powered = torch.linalg.matrix_power(matrix, params["exponent"])
    return {"out": powered.reshape(-1)}
'''
        return '''import jax.numpy as jnp

def solve(buffers, params):
    n = params["n"]
    matrix = buffers["matrix"].reshape((n, n))
    return {"out": jnp.linalg.matrix_power(matrix, params["exponent"]).reshape(-1)}
'''
    first = _base_cases(spec)[0]
    outputs = tuple(first["expected"])
    native_body = _native_tensor_body(spec.operation, runtime_id)
    if native_body is not None:
        framework_import = "import torch as xp" if runtime_id == "pytorch" else "import jax\nimport jax.numpy as xp"
        buffer_aliases = "\n".join(
            f"    {name} = buffers[{name!r}]" for name in first["buffers"]
        )
        parameter_aliases = "\n".join(
            f"    {name} = params[{name!r}]" for name in first["params"]
        )
        results = ", ".join(f"{name!r}: {name}.reshape(-1)" for name in outputs)
        return f'''{framework_import}
import math

def solve(buffers, params):
    # Keep the complete operation on the selected accelerator. Reshapes are
    # views; framework primitives own fusion, parallel scheduling, and kernels.
{buffer_aliases}
{parameter_aliases}
{indent(native_body, "    ")}
    return {{{results}}}
'''
    raise RuntimeError(
        f"No device-native {runtime_id} model solution is authored for "
        f"operation '{spec.operation}'."
    )


class _DirectBody(ast.NodeTransformer):
    """Turn the canonical ctx/buffers/params body into direct scalar code."""

    def __init__(self, buffer_names: set[str], parameter_names: set[str]) -> None:
        self.buffer_names = buffer_names
        self.parameter_names = parameter_names

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.buffer_names or node.id in self.parameter_names:
            return ast.copy_location(ast.Name(id=f"local_{node.id}", ctx=node.ctx), node)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in {"buffers", "params"} and isinstance(node.slice, ast.Constant):
                prefix = "buffer" if node.value.id == "buffers" else "parameter"
                return ast.copy_location(ast.Name(id=f"{prefix}_{node.slice.value}", ctx=node.ctx), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ctx"
            and node.func.attr == "global_id"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            return ast.copy_location(ast.Name(id=("global_x", "global_y", "global_z")[int(node.args[0].value)], ctx=ast.Load()), node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        node = self.generic_visit(node)
        call = node.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "ctx"
            and call.func.attr in {"atomic_add", "atomic_min", "atomic_max"}
            and len(call.args) == 3
        ):
            return node
        buffer, index, value = call.args
        target = ast.Subscript(value=buffer, slice=index, ctx=ast.Store())
        if call.func.attr == "atomic_add":
            return ast.copy_location(ast.AugAssign(target=target, op=ast.Add(), value=value), node)
        function = "min" if call.func.attr == "atomic_min" else "max"
        current = ast.Subscript(value=buffer, slice=index, ctx=ast.Load())
        return ast.copy_location(ast.Assign(targets=[target], value=ast.Call(func=ast.Name(function, ast.Load()), args=[current, value], keywords=[])), node)


def _direct_body(task_id: str) -> str:
    spec = _SPECS_BY_ID[task_id]
    ordered_overrides = {
        "sort": '''i = global_x
if i < parameter_n:
    for candidate in range(parameter_n):
        rank = 0
        for other in range(parameter_n):
            if buffer_x[other] < buffer_x[candidate] or (buffer_x[other] == buffer_x[candidate] and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = buffer_x[candidate]
''',
        "radix_sort": '''i = global_x
if i < parameter_n:
    for candidate in range(parameter_n):
        rank = 0
        for other in range(parameter_n):
            if buffer_x[other] < buffer_x[candidate] or (buffer_x[other] == buffer_x[candidate] and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = buffer_x[candidate]
''',
        "topk": '''i = global_x
if i < parameter_k:
    for candidate in range(parameter_n):
        rank = 0
        for other in range(parameter_n):
            if buffer_x[other] > buffer_x[candidate] or (buffer_x[other] == buffer_x[candidate] and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = buffer_x[candidate]
''',
        "parallel_merge": '''i = global_x
if i < parameter_m + parameter_n:
    total_count = parameter_m + parameter_n
    for candidate in range(total_count):
        candidate_value = buffer_a[candidate] if candidate < parameter_m else buffer_b[candidate - parameter_m]
        rank = 0
        for other in range(total_count):
            other_value = buffer_a[other] if other < parameter_m else buffer_b[other - parameter_m]
            if other_value < candidate_value or (other_value == candidate_value and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = candidate_value
''',
        "attention": '''feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_value_dim:
    highest = -1.0e30
    for key in range(parameter_seq):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        highest = max(highest, score / math.sqrt(parameter_dim * 1.0))
    normalizer = 0.0
    result = 0.0
    for key in range(parameter_seq):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        weight = math.exp(score / math.sqrt(parameter_dim * 1.0) - highest)
        normalizer += weight
        result += weight * buffer_v[key * parameter_value_dim + feature]
    buffer_out[query * parameter_value_dim + feature] = result / normalizer''',
        "causal_attention": '''feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_value_dim:
    highest = -1.0e30
    for key in range(query + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        highest = max(highest, score / math.sqrt(parameter_dim * 1.0))
    normalizer = 0.0
    result = 0.0
    for key in range(query + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        weight = math.exp(score / math.sqrt(parameter_dim * 1.0) - highest)
        normalizer += weight
        result += weight * buffer_v[key * parameter_value_dim + feature]
    buffer_out[query * parameter_value_dim + feature] = result / normalizer''',
        "sliding_attention": '''feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_value_dim:
    first_key = max(0, query - parameter_window)
    last_key = min(parameter_seq - 1, query + parameter_window)
    highest = -1.0e30
    for key in range(first_key, last_key + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        highest = max(highest, score / math.sqrt(parameter_dim * 1.0))
    normalizer = 0.0
    result = 0.0
    for key in range(first_key, last_key + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        weight = math.exp(score / math.sqrt(parameter_dim * 1.0) - highest)
        normalizer += weight
        result += weight * buffer_v[key * parameter_value_dim + feature]
    buffer_out[query * parameter_value_dim + feature] = result / normalizer''',
        "bfs_grid": '''i = global_x
if i == 0:
    total = parameter_rows * parameter_cols
    for index in range(parameter_rows * parameter_cols):
        buffer_distances[index] = parameter_infinity
    buffer_distances[parameter_source] = 0
    for iteration in range(parameter_rows * parameter_cols):
        for cell in range(parameter_rows * parameter_cols):
            row = cell // parameter_cols
            col = cell % parameter_cols
            best = buffer_distances[cell]
            if buffer_grid[cell] == 0:
                if row > 0:
                    best = min(best, buffer_distances[cell - parameter_cols] + 1)
                if row + 1 < parameter_rows:
                    best = min(best, buffer_distances[cell + parameter_cols] + 1)
                if col > 0:
                    best = min(best, buffer_distances[cell - 1] + 1)
                if col + 1 < parameter_cols:
                    best = min(best, buffer_distances[cell + 1] + 1)
                buffer_distances[cell] = min(best, parameter_infinity)''',
    }
    if spec.operation in ordered_overrides:
        return ordered_overrides[spec.operation]
    parameters, _ = _contract(task_id)
    buffers = {name for name, _, pointer in parameters if pointer}
    scalars = {name for name, _, pointer in parameters if not pointer}
    wrapped = ast.parse("def reference():\n" + indent(_normalised_kernel_body(spec.operation), "    "), mode="exec")
    tree = ast.Module(body=wrapped.body[0].body, type_ignores=[])
    tree = _DirectBody(buffers, scalars).visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _contract(task_id: str) -> tuple[list[tuple[str, str, bool]], tuple[str, str, str]]:
    _, declarations, _ = cuda_kernel_contract(task_id)
    values: list[tuple[str, str, bool]] = []
    for declaration in declarations:
        name = declaration.rstrip().split()[-1].lstrip("*")
        pointer = "*" in declaration
        if "float" in declaration or "double" in declaration:
            kind = "float"
        elif "uint32" in declaration or "unsigned int" in declaration:
            kind = "uint32"
        elif "64" in declaration or "long" in declaration:
            kind = "int64"
        else:
            kind = "int"
        values.append((name, kind, pointer))
    logical = tuple(value.replace(" / ", " // ") for value in _logical_expressions(task_id))
    return values, logical


def _cute_model_code(task_id: str) -> str:
    spec = _SPECS_BY_ID[task_id]
    complete_program = (
        should_gemm_program(spec.operation)
        or should_reduction_program(spec.operation)
        or should_scan_program(spec.operation)
        or should_tunable_program(spec.operation)
        or critical_attention_program(spec.operation)
        or critical_dense_program(spec.operation)
        or critical_scan_program(spec.operation)
        or core_cute_program(spec.operation)
    )
    if complete_program is not None:
        return complete_program
    parameters, logical = _contract(task_id)
    plan = kernel_plan(spec.operation)
    if plan.logical is not None:
        logical = plan.logical
    annotations = {
        "float": "cutlass.Float32", "uint32": "cutlass.Uint32",
        "int64": "cutlass.Int64", "int": "cutlass.Int32",
    }
    signature = ", ".join(
        f"{name}: {'cute.Tensor' if pointer else annotations[kind]}"
        for name, kind, pointer in parameters
    )
    arguments = ", ".join(name for name, _, _ in parameters)
    kernel_name = "task_kernel" if any(name == "kernel" for name, _, _ in parameters) else "kernel"
    aliases = "\n".join(
        f"    {'buffer' if pointer else 'parameter'}_{name} = {name}"
        for name, _, pointer in parameters
    )
    # Canonical references are ordinary Python.  Authored bodies remove
    # generators and mutable containers which the native CuTe frontend rejects.
    source_body = plan.body or native_safe_body(spec.operation) or _direct_body(task_id)
    cute_tree = ast.parse(source_body, mode="exec")

    # Native fixtures expose Python integer buffers as Int64 tensors.  A plain
    # ``total = 0`` is inferred as Int32, so a later ``total += tensor[i]``
    # creates an illegal Int32/Int64 loop-carried join in MLIR.  Promote only
    # accumulators which actually consume a pointer value; rank/index counters
    # remain Int32 and avoid unnecessarily widening coordinate arithmetic.
    pointer_roots = {
        root
        for name, _, pointer in parameters
        if pointer
        for root in (name, f"buffer_{name}")
    }

    def reads_pointer(node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Subscript)
            and isinstance(child.value, ast.Name)
            and child.value.id in pointer_roots
            for child in ast.walk(node)
        )

    int64_accumulators = {
        node.target.id
        for node in ast.walk(cute_tree)
        if isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Name)
        and reads_pointer(node.value)
    }

    class CuteIntegerAccumulators(ast.NodeTransformer):
        def visit_Assign(self, node: ast.Assign) -> ast.AST:
            node = self.generic_visit(node)
            if (
                len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in int64_accumulators
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, int)
                and not isinstance(node.value.value, bool)
            ):
                node.value = ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="cutlass", ctx=ast.Load()),
                        attr="Int64",
                        ctx=ast.Load(),
                    ),
                    args=[node.value],
                    keywords=[],
                )
            return node

    cute_tree = CuteIntegerAccumulators().visit(cute_tree)

    class CuteMath(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            node = self.generic_visit(node)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr == "pi":
                    return ast.copy_location(ast.Constant(3.141592653589793), node)
                return ast.copy_location(ast.Attribute(ast.Name("cute", ast.Load()), node.attr, ast.Load()), node)
            return node

    cute_tree = CuteMath().visit(cute_tree)
    ast.fix_missing_locations(cute_tree)
    # An authored block plan supersedes the legacy single-thread fallback.
    serial = spec.operation in _SERIAL_SCALAR_MODEL_OPERATIONS and plan.block is None
    body = indent(ast.unparse(cute_tree), " " * (16 if serial else 4))
    prelude = indent(plan.prelude, "    ") + "\n" if plan.prelude else ""
    coordinates = (
        f'''    for global_z in range({logical[2]}):
        for global_y in range({logical[1]}):
            for global_x in range({logical[0]}):
{body}'''
        if serial
        else f'''    thread_x, thread_y, thread_z = cute.arch.thread_idx()
    block_x, block_y, block_z = cute.arch.block_idx()
    block_dim_x, block_dim_y, block_dim_z = cute.arch.block_dim()
    global_x = block_x * block_dim_x + thread_x
    global_y = block_y * block_dim_y + thread_y
    global_z = block_z * block_dim_z + thread_z
{prelude}{body}'''
    )
    # Use a conventional 128-thread CTA for independent outputs. The previous
    # one-thread CTA was correct in the compatibility interpreter but wasted a
    # complete block allocation for every scalar result on real NVIDIA GPUs.
    block_shape = plan.block or (128, 1, 1)
    block = "(1, 1, 1)" if serial else repr(block_shape)
    grid = (
        "(1, 1, 1)"
        if serial
        else (
            f"((({logical[0]}) + {block_shape[0] - 1}) // {block_shape[0]}, "
            f"(({logical[1]}) + {block_shape[1] - 1}) // {block_shape[1]}, "
            f"(({logical[2]}) + {block_shape[2] - 1}) // {block_shape[2]})"
        )
    )
    reference_note = (
        "    # KF_TEACHING_REFERENCE: correctness reference; exclude from performance calibration.\n"
        if plan.teaching_reference
        else ""
    )
    return f'''import math
import cutlass
import cutlass.cute as cute

@cute.kernel
def {kernel_name}({signature}):
{aliases}
{coordinates}

@cute.jit
def solve({signature}):
{reference_note}    # Adjacent outputs share a CTA, producing coalesced scalar memory traffic.
    {kernel_name}({arguments}).launch(grid={grid}, block={block})
'''


def _scalar_mojo_model_code(task_id: str) -> str:
    """Build the scalar source used by the deliberately small local checker."""
    spec = _SPECS_BY_ID[task_id]
    parameters, logical = _contract(task_id)
    mojo_name = lambda name: "output" if name == "out" else name
    scalar = {"float": "Float32", "uint32": "UInt32", "int64": "Int64", "int": "Int"}
    pointer_scalar = {"float": "Float32", "uint32": "UInt32", "int64": "Int64", "int": "Int32"}
    dtype = {"float": "float32", "uint32": "uint32", "int64": "int64", "int": "int32"}
    kernel_signature = ", ".join(
        f"{mojo_name(name)}: UnsafePointer[mut=True, {pointer_scalar[kind]}, MutAnyOrigin]" if pointer else f"{mojo_name(name)}: {scalar[kind]}"
        for name, kind, pointer in parameters
    )
    solve_signature = ", ".join(
        ["ctx: DeviceContext"] + [
            f"{mojo_name(name)}: DeviceBuffer[DType.{dtype[kind]}]" if pointer else f"{mojo_name(name)}: {scalar[kind]}"
            for name, kind, pointer in parameters
        ]
    )
    arguments = ", ".join(mojo_name(name) for name, _, _ in parameters)
    kernel_name = "task_kernel" if any(name == "kernel" for name, _, _ in parameters) else "kernel"
    required_kernel = "def kernel():\n    pass\n\n" if kernel_name != "kernel" else ""
    aliases = "\n".join(
        f"    {'buffer' if pointer else 'parameter'}_{name} = {mojo_name(name)}"
        for name, _, pointer in parameters
    )
    mojo_tree = ast.parse(_direct_body(task_id), mode="exec")

    class MojoTypes(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, float):
                return ast.copy_location(ast.Call(ast.Name("Float32", ast.Load()), [node], []), node)
            return node

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            node = self.generic_visit(node)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr == "pi":
                    return ast.copy_location(ast.Call(ast.Name("Float32", ast.Load()), [ast.Constant(3.141592653589793)], []), node)
                return ast.copy_location(ast.Name(node.attr, ast.Load()), node)
            return node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "float" and node.args:
                return ast.copy_location(ast.Attribute(ast.Name("Float32", ast.Load()), "inf", ast.Load()), node)
            return node

    mojo_tree = MojoTypes().visit(mojo_tree)
    ast.fix_missing_locations(mojo_tree)
    serial = spec.operation in _SERIAL_SCALAR_MODEL_OPERATIONS
    body = indent(ast.unparse(mojo_tree), " " * (16 if serial else 4))
    coordinates = (
        f'''    for global_z in range({logical[2]}):
        for global_y in range({logical[1]}):
            for global_x in range({logical[0]}):
{body}'''
        if serial
        else f'''    var global_x = block_idx.x * block_dim.x + thread_idx.x
    var global_y = block_idx.y * block_dim.y + thread_idx.y
    var global_z = block_idx.z * block_dim.z + thread_idx.z
{body}'''
    )
    # One 128-thread block covers adjacent x coordinates. Keeping y/z in the
    # grid preserves the task's logical ownership without launching one block
    # per scalar output.
    named_block = task_id in _MOJO_NAMED_TUNABLE_TASKS
    block = "(1, 1, 1)" if serial else "(BLOCK_SIZE, 1, 1)" if named_block else "(128, 1, 1)"
    grid = (
        "(1, 1, 1)"
        if serial
        else f"((({logical[0]}) + BLOCK_SIZE - 1) // BLOCK_SIZE, {logical[1]}, {logical[2]})"
        if named_block
        else f"((({logical[0]}) + 127) // 128, {logical[1]}, {logical[2]})"
    )
    return f'''from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import cos, exp, log, log1p, sin, sqrt, tanh

{"comptime BLOCK_SIZE = 128" if named_block else ""}
{required_kernel}def {kernel_name}({kernel_signature}):
{aliases}
{coordinates}

def solve({solve_signature}) raises:
    # Adjacent outputs share a block, matching normal CUDA-style launch usage.
    ctx.enqueue_function[{kernel_name}]({arguments}, grid_dim={grid}, block_dim={block})
'''


def _mojo_model_code(task_id: str) -> str:
    # Cooperative algorithms need authored launch orchestration rather than
    # scalar Python-to-Mojo translation.
    from .mojo_optimized_solutions import (
        MOJO_TEACHING_REFERENCE_TASKS,
        optimized_mojo_solution,
    )

    optimized = optimized_mojo_solution(task_id)
    if optimized is not None:
        return optimized
    source = _scalar_mojo_model_code(task_id)
    if task_id in MOJO_TEACHING_REFERENCE_TASKS:
        return (
            "# KF_TEACHING_REFERENCE: native correctness reference; "
            "exclude from performance calibration.\n" + source
        )
    return source


class _TritonBody(_DirectBody):
    pointer_names: set[str]

    def __init__(self, pointer_names: set[str], parameter_names: set[str]) -> None:
        super().__init__(pointer_names, parameter_names)
        self.pointer_names = {f"buffer_{name}" for name in pointer_names}

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        node = super().visit_Subscript(node)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.pointer_names:
            pointer = ast.BinOp(left=ast.Name(node.value.id, ast.Load()), op=ast.Add(), right=node.slice)
            if isinstance(node.ctx, ast.Load):
                return ast.copy_location(ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "load", ast.Load()), args=[pointer], keywords=[]), node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        transformed = super().visit_Expr(node)
        if isinstance(transformed, ast.AugAssign):
            return self.visit_AugAssign(transformed)
        if isinstance(transformed, ast.Assign):
            return self.visit_Assign(transformed)
        return transformed

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        original_targets = node.targets
        node = self.generic_visit(node)
        if len(original_targets) == 1 and isinstance(original_targets[0], ast.Subscript):
            target = original_targets[0]
            direct = _DirectBody(set(), set()).visit_Subscript(target)
            if isinstance(direct, ast.Subscript) and isinstance(direct.value, ast.Name) and direct.value.id in self.pointer_names:
                pointer = ast.BinOp(left=ast.Name(direct.value.id, ast.Load()), op=ast.Add(), right=self.visit(direct.slice))
                return ast.copy_location(ast.Expr(ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "store", ast.Load()), args=[pointer, node.value], keywords=[])), node)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        target = node.target
        if isinstance(target, ast.Subscript):
            direct = _DirectBody(set(), set()).visit_Subscript(target)
            if isinstance(direct, ast.Subscript) and isinstance(direct.value, ast.Name) and direct.value.id in self.pointer_names:
                pointer = ast.BinOp(left=ast.Name(direct.value.id, ast.Load()), op=ast.Add(), right=self.visit(direct.slice))
                current = ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "load", ast.Load()), args=[pointer], keywords=[])
                value = self.visit(node.value)
                combined = ast.BinOp(left=current, op=node.op, right=value)
                return ast.copy_location(ast.Expr(ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "store", ast.Load()), args=[pointer, combined], keywords=[])), node)
        return self.generic_visit(node)

    def visit_For(self, node: ast.For) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
            node.iter.func = ast.Attribute(ast.Name("tl", ast.Load()), "static_range", ast.Load())
            class ConstexprAliases(ast.NodeTransformer):
                def visit_Name(self, item: ast.Name) -> ast.AST:
                    if item.id.startswith("parameter_"):
                        return ast.copy_location(ast.Name(item.id.removeprefix("parameter_"), item.ctx), item)
                    return item
            node.iter.args = [ConstexprAliases().visit(arg) for arg in node.iter.args]
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        left = self.visit(node.left)
        right = self.visit(node.right)
        if not isinstance(node.op, ast.Pow):
            return ast.copy_location(ast.BinOp(left, node.op, right), node)
        if isinstance(right, ast.Constant) and isinstance(right.value, int) and 1 <= right.value <= 4:
            product = left
            for _ in range(right.value - 1):
                product = ast.BinOp(product, ast.Mult(), left)
            return ast.copy_location(product, node)
        if (
            isinstance(right, ast.UnaryOp)
            and isinstance(right.op, ast.USub)
            and isinstance(right.operand, ast.Constant)
            and right.operand.value == 1.5
        ):
            denominator = ast.BinOp(
                left,
                ast.Mult(),
                ast.Call(
                    func=ast.Attribute(ast.Name("tl", ast.Load()), "sqrt", ast.Load()),
                    args=[left],
                    keywords=[],
                ),
            )
            return ast.copy_location(ast.BinOp(ast.Constant(1.0), ast.Div(), denominator), node)
        logarithm = ast.Call(
            func=ast.Attribute(ast.Name("tl", ast.Load()), "log", ast.Load()),
            args=[left],
            keywords=[],
        )
        return ast.copy_location(
            ast.Call(
                func=ast.Attribute(ast.Name("tl", ast.Load()), "exp", ast.Load()),
                args=[ast.BinOp(right, ast.Mult(), logarithm)],
                keywords=[],
            ),
            node,
        )

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
            and node.func.attr == "tanh"
            and len(node.args) == 1
            and not node.keywords
        ):
            argument = self.visit(node.args[0])
            magnitude = ast.Call(
                func=ast.Attribute(ast.Name("tl", ast.Load()), "maximum", ast.Load()),
                args=[argument, ast.UnaryOp(ast.USub(), argument)],
                keywords=[],
            )
            decay = ast.Call(
                func=ast.Attribute(ast.Name("tl", ast.Load()), "exp", ast.Load()),
                args=[ast.BinOp(ast.Constant(-2.0), ast.Mult(), magnitude)],
                keywords=[],
            )
            denominator = ast.BinOp(ast.Constant(1.0), ast.Add(), decay)
            positive = ast.BinOp(
                ast.BinOp(ast.Constant(1.0), ast.Sub(), decay),
                ast.Div(),
                denominator,
            )
            negative = ast.BinOp(
                ast.BinOp(decay, ast.Sub(), ast.Constant(1.0)),
                ast.Div(),
                denominator,
            )
            return ast.copy_location(
                ast.Call(
                    func=ast.Attribute(ast.Name("tl", ast.Load()), "where", ast.Load()),
                    args=[ast.Compare(argument, [ast.GtE()], [ast.Constant(0.0)]), positive, negative],
                    keywords=[],
                ),
                node,
            )
        return self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
            if node.attr == "pi":
                return ast.copy_location(ast.Constant(3.141592653589793), node)
            return ast.copy_location(ast.Attribute(ast.Name("tl", ast.Load()), node.attr, ast.Load()), node)
        return node


def _triton_reduction_model_code(task_id: str) -> str | None:
    """Use one vectorized Triton program for whole-output reductions."""
    spec = _SPECS_BY_ID[task_id]
    parameters, _ = _contract(task_id)
    signature = ", ".join(
        [name if pointer else f"{name}: tl.constexpr" for name, _, pointer in parameters]
        + ["KF_REDUCTION_BLOCK: tl.constexpr"]
    )
    length = "n" if any(name == "n" for name, _, _ in parameters) else "depth * rows * cols"
    prelude = f"""    # Load one power-of-two tile and mask the padded lanes.
    offsets = tl.arange(0, KF_REDUCTION_BLOCK)
    mask = offsets < {length}"""
    bodies = {
        "reduce_sum": "values = tl.load(x + offsets, mask=mask, other=0.0)\n    tl.store(out, tl.sum(values, axis=0))",
        "reduce_max": "values = tl.load(x + offsets, mask=mask, other=-float('inf'))\n    tl.store(out, tl.max(values, axis=0))",
        "dot": "left = tl.load(a + offsets, mask=mask, other=0.0)\n    right = tl.load(b + offsets, mask=mask, other=0.0)\n    tl.store(out, tl.sum(left * right, axis=0))",
        "fp16_dot": "left = tl.load(a + offsets, mask=mask, other=0.0)\n    right = tl.load(b + offsets, mask=mask, other=0.0)\n    tl.store(out, tl.sum(left * right, axis=0))",
        "count": "values = tl.load(x + offsets, mask=mask, other=0)\n    matches = mask & (values == target)\n    tl.store(out, tl.sum(matches.to(tl.int32), axis=0))",
        "count2d": "values = tl.load(x + offsets, mask=mask, other=0)\n    matches = mask & (values == target)\n    tl.store(out, tl.sum(matches.to(tl.int32), axis=0))",
        "count3d": "values = tl.load(x + offsets, mask=mask, other=0)\n    matches = mask & (values == target)\n    tl.store(out, tl.sum(matches.to(tl.int32), axis=0))",
        "mse": "predicted = tl.load(prediction + offsets, mask=mask, other=0.0)\n    expected = tl.load(target + offsets, mask=mask, other=0.0)\n    error = predicted - expected\n    tl.store(out, tl.sum(error * error, axis=0) / n)",
        "monte_carlo_integral": "samples = tl.load(values + offsets, mask=mask, other=0.0)\n    tl.store(out, tl.sum(samples, axis=0) * (high - low) / n)",
        "monte_carlo": "point_x = tl.load(points + 2 * offsets, mask=mask, other=0.0)\n    point_y = tl.load(points + 2 * offsets + 1, mask=mask, other=0.0)\n    inside = (mask & (point_x * point_x + point_y * point_y <= 1.0)).to(tl.int32)\n    tl.store(out, tl.sum(inside, axis=0))",
        "ppo": "new_value = tl.load(new_logp + offsets, mask=mask, other=0.0)\n    old_value = tl.load(old_logp + offsets, mask=mask, other=0.0)\n    advantage = tl.load(advantages + offsets, mask=mask, other=0.0)\n    ratio = tl.exp(new_value - old_value)\n    clipped = tl.maximum(1.0 - clip, tl.minimum(1.0 + clip, ratio))\n    objective = tl.minimum(ratio * advantage, clipped * advantage)\n    tl.store(out, -tl.sum(objective, axis=0) / n)",
    }
    body = bodies.get(spec.operation)
    if body is None:
        return None
    return f'''import triton
import triton.language as tl

@triton.jit
def kernel({signature}):
{prelude}
    # Reduce in registers; Triton lowers this to a cooperative block reduction.
    {body}
'''


def _triton_scan_model_code(task_id: str) -> str | None:
    """Use Triton's native associative scan instead of a serial prefix loop."""
    spec = _SPECS_BY_ID[task_id]
    if spec.operation not in {"inclusive_scan", "exclusive_scan"}:
        return None
    parameters, _ = _contract(task_id)
    signature = ", ".join(
        [name if pointer else f"{name}: tl.constexpr" for name, _, pointer in parameters]
        + ["KF_REDUCTION_BLOCK: tl.constexpr"]
    )
    result = "prefix" if spec.operation == "inclusive_scan" else "prefix - values"
    return f'''import triton
import triton.language as tl

@triton.jit
def kernel({signature}):
    # A single cooperative tile performs the work-efficient device scan.
    offsets = tl.arange(0, KF_REDUCTION_BLOCK)
    mask = offsets < n
    values = tl.load(x + offsets, mask=mask, other=0)
    prefix = tl.cumsum(values, axis=0)
    tl.store(out + offsets, {result}, mask=mask)
'''


def _triton_model_code(task_id: str) -> str:
    authored = triton_solution_for(task_id)
    if authored is not None:
        return authored
    spec = _SPECS_BY_ID[task_id]
    reduction = _triton_reduction_model_code(task_id)
    if reduction is not None:
        return reduction
    scan = _triton_scan_model_code(task_id)
    if scan is not None:
        return scan
    parameters, logical = _contract(task_id)
    pointers = {name for name, _, pointer in parameters if pointer}
    scalars = {name for name, _, pointer in parameters if not pointer}
    tree = ast.parse(_direct_body(task_id), mode="exec")
    tree = _TritonBody(pointers, scalars).visit(tree)
    ast.fix_missing_locations(tree)
    serial = spec.operation in _SERIAL_SCALAR_MODEL_OPERATIONS
    body = indent(ast.unparse(tree), " " * (16 if serial else 4))
    signature = ", ".join(
        [name if pointer else f"{name}: tl.constexpr" for name, _, pointer in parameters]
        + ["KF_SINGLE_PROGRAM: tl.constexpr" if serial else "KF_SCALAR_MODEL: tl.constexpr"]
    )
    aliases = "\n".join(
        f"    {'buffer' if pointer else 'parameter'}_{name} = {name}"
        for name, _, pointer in parameters
    )
    coordinates = (
        f'''    for global_z in tl.static_range(0, {logical[2]}):
        for global_y in tl.static_range(0, {logical[1]}):
            for global_x in tl.static_range(0, {logical[0]}):
{body}'''
        if serial
        else f'''    # Each program owns one independent logical output.
    global_x = tl.program_id(0)
    global_y = tl.program_id(1)
    global_z = tl.program_id(2)
{body}'''
    )
    orchestrator = ""
    if task_id in _TRITON_KEEP_TUNABLE_TASKS:
        scalar_names = [name for name, _, pointer in parameters if not pointer]
        scalar_pattern = re.compile(
            r"\b(" + "|".join(re.escape(name) for name in scalar_names) + r")\b"
        )
        host_logical = tuple(
            scalar_pattern.sub(lambda match: f'params["{match.group(0)}"]', expression)
            for expression in logical
        )
        arguments = ", ".join(
            f'buffers["{name}"]' if pointer else f'params["{name}"]'
            for name, _, pointer in parameters
        )
        orchestrator = f'''

def solve(buffers, params):
    # Launch shape is unchanged; keep its warp choice visible for later tuning.
    NUM_WARPS = 4
    grid = ({host_logical[0]}, {host_logical[1]}, {host_logical[2]})
    kernel[grid]({arguments}, KF_SCALAR_MODEL=1, num_warps=NUM_WARPS)
'''
    return f'''import triton
import triton.language as tl

@triton.jit
def kernel({signature}):
{aliases}
{coordinates}
{orchestrator}'''


def model_solution_for(task_id: str, runtime_id: str) -> str:
    """Return the authored reference for one supported public dialect."""
    if runtime_id == "jax":
        # Keep JAX-specific primitives isolated from the shared tensor emitter.
        from gpu_judge.runtimes.jax_solutions import jax_model_override

        override = jax_model_override(task_id)
        if override is not None:
            return override
        return _tensor_model_code(task_id, runtime_id)
    if runtime_id == "pytorch":
        return _tensor_model_code(task_id, runtime_id)
    if runtime_id == "triton":
        return _triton_model_code(task_id)
    if runtime_id == "mojo":
        return _mojo_model_code(task_id)
    if runtime_id == "cute":
        return _cute_model_code(task_id)
    return ""


__all__ = ["model_solution_for"]
