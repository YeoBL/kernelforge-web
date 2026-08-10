"""Original KernelForge challenges inspired by common GPU programming topics.

This module intentionally uses original titles, wording, fixtures, and model
kernels.  The tiny deterministic inputs keep the offline simulator responsive
while still exercising indexing, reductions, quantization, sequence models,
and graph algorithms.
"""

from __future__ import annotations

import math
from typing import Any, Callable


# id, title, difficulty, category, operation, original summary
EXTENDED_SPECS = [
    ("iterated_hash", "Parallel Hash Chain", "Easy", "Integer Kernels", "iterated_hash", "Advance every integer seed through a fixed number of independent mixing rounds."),
    ("affine_projection", "Batched Affine Projection", "Easy", "ML Kernels", "affine_projection", "Evaluate a compact dense layer by assigning one work item to each batch/output pair."),
    ("swiglu_gate", "Elementwise SwiGLU Gate", "Easy", "ML Kernels", "swiglu_gate", "Fuse a SiLU-activated gate with a companion value vector."),
    ("geglu_gate", "Elementwise GEGLU Gate", "Easy", "ML Kernels", "geglu_gate", "Apply the GELU approximation to a gate vector and multiply it by a value vector."),
    ("conv2d", "Padded 2D Filter", "Medium", "Stencils", "conv2d", "Convolve a row-major image with a centered two-dimensional filter and zero padding."),
    ("conv3d", "Volumetric 3D Filter", "Medium", "Stencils", "conv3d", "Apply a centered filter across depth, height, and width of a small volume."),
    ("sparse_matvec", "CSR Sparse Matrix–Vector Product", "Medium", "Sparse Linear Algebra", "spmv", "Multiply a matrix stored in compressed sparse row form by a dense vector."),
    ("categorical_nll", "Batched Negative Log-Likelihood", "Medium", "Losses", "cross_entropy", "Compute stable categorical cross-entropy directly from a row of logits and a target class."),
    ("mean_squared_error", "Parallel Squared-Error Mean", "Easy", "Losses", "mse", "Accumulate squared prediction errors and divide by the number of observations."),
    ("gaussian_blur2d", "Separable-Like Image Blur", "Medium", "Stencils", "gaussian_blur2d", "Apply a normalized 3×3 Gaussian-weighted neighborhood to a grayscale image."),
    ("batched_matmul", "Strided Batched Matrix Product", "Medium", "Matrices", "batched_matmul", "Multiply corresponding matrix pairs stored in contiguous batch-major buffers."),
    ("int8_matmul", "Scaled INT8 Matrix Product", "Medium", "Quantization", "int8_matmul", "Accumulate signed 8-bit products in integer precision and apply runtime scales."),
    ("least_squares_fit", "Closed-Form Line Fit", "Medium", "Regression", "ols", "Fit a slope and intercept to one-dimensional samples using sufficient statistics."),
    ("logistic_predictions", "Logistic Regression Forward", "Easy", "Regression", "logistic", "Produce binary-class probabilities from dense features, weights, and a bias."),
    ("sampled_integral", "Sample-Mean Integration", "Easy", "Simulation", "monte_carlo_integral", "Estimate an integral over a finite interval from uniformly spaced function samples."),
    ("integer_matrix_power", "Integer Matrix Exponentiation", "Hard", "Matrices", "matrix_power", "Raise a small square matrix to a non-negative integer power."),
    ("nearest_point", "3D Nearest-Point Search", "Medium", "Selection", "nearest_neighbor", "Find the closest reference point for every three-dimensional query."),
    ("feature_batch_norm", "Feature-Wise Batch Normalization", "Medium", "ML Kernels", "batchnorm", "Normalize each feature across a batch and apply learned scale and shift."),
    ("count_grid_value", "2D Grid Match Counter", "Easy", "Reductions", "count2d", "Count occurrences of a target integer in a rectangular row-major grid."),
    ("count_volume_value", "3D Volume Match Counter", "Easy", "Reductions", "count3d", "Count occurrences of a target integer across a three-dimensional volume."),
    ("range_sum_1d", "Indexed 1D Range Sum", "Easy", "Reductions", "subarray1d", "Sum the values inside a half-open interval of a flat integer array."),
    ("range_sum_2d", "Rectangular Region Sum", "Easy", "Reductions", "subarray2d", "Sum a half-open rectangular region from a row-major matrix."),
    ("range_sum_3d", "Cuboid Region Sum", "Easy", "Reductions", "subarray3d", "Sum a half-open cuboid region from a flattened volume."),
    ("fixed_window_max_sum", "Maximum Fixed-Window Sum", "Medium", "Selection", "max_window_sum", "Find the largest sum among all contiguous windows of a specified length."),
    ("alibi_attention", "Distance-Biased Attention", "Hard", "Attention", "alibi_attention", "Add a linear distance penalty to causal attention scores before normalization."),
    ("fp16_batched_matmul", "Rounded-Input Batched MatMul", "Medium", "Numerical Formats", "fp16_batched_matmul", "Model half-precision inputs while accumulating each batched matrix product in full precision."),
    ("fp16_dot", "Rounded-Input Dot Product", "Easy", "Numerical Formats", "fp16_dot", "Compute a dot product from values rounded to a compact floating-point representation."),
    ("nucleus_filter", "Nucleus Probability Filter", "Medium", "Selection", "top_p", "Keep the smallest descending probability prefix whose cumulative mass reaches a threshold."),
    ("rotary_pairs", "Rotary Feature-Pair Transform", "Medium", "ML Kernels", "rope", "Rotate adjacent feature pairs using position-dependent sine and cosine values."),
    ("groupwise_dequant", "Groupwise Weight Reconstruction", "Easy", "Quantization", "dequant", "Reconstruct floating-point weights from integer values and per-group scale/offset parameters."),
    ("expert_router", "Sparse Expert Router", "Hard", "ML Kernels", "moe_topk", "Select and normalize the highest-scoring experts independently for each token."),
    ("segmented_exclusive_scan", "Segment-Aware Exclusive Scan", "Medium", "Scans", "segmented_scan", "Restart an exclusive prefix sum wherever a segment-start flag is set."),
    ("merge_sorted_buffers", "Parallel Sorted Merge", "Medium", "Selection", "parallel_merge", "Merge two ascending buffers into one ascending output without changing duplicates."),
    ("sparse_dense_product", "CSR Sparse–Dense Product", "Medium", "Sparse Linear Algebra", "spmm", "Multiply a CSR matrix by a dense multi-column matrix."),
    ("decimal_digit_adder", "Parallel Decimal Digit Add", "Easy", "Sequence Kernels", "digit_adder", "Add two little-endian decimal digit buffers while propagating carries deterministically."),
    ("dft2d", "Direct 2D Frequency Transform", "Medium", "Fourier", "dft2d", "Compute complex two-dimensional frequency coefficients from a small spatial signal."),
    ("grouped_query_attention", "Shared-Key Group Attention", "Hard", "Attention", "gqa", "Map several query heads onto a smaller set of shared key/value heads."),
    ("int4_weight_matmul", "Packed-Nibble Weight Product", "Medium", "Quantization", "int4_matmul", "Decode signed 4-bit weights and multiply them by floating-point activations."),
    ("linear_recurrence", "Batched First-Order Recurrence", "Easy", "Sequence Kernels", "linear_recurrence", "Evaluate a per-batch recurrent sequence where each state depends on the prior state."),
    ("residual_rms_fusion", "Fused Residual RMS Normalize", "Medium", "ML Kernels", "fused_residual_rms", "Add a residual vector and immediately apply row-wise RMS normalization."),
    ("swiglu_mlp", "Compact SwiGLU Feed-Forward", "Medium", "ML Kernels", "swiglu_mlp", "Compute gate and value projections, apply SwiGLU, then project back to the model width."),
    ("low_rank_adapter", "Low-Rank Linear Update", "Medium", "ML Kernels", "lora", "Add a scaled low-rank adapter path to a frozen dense projection."),
    ("draft_token_verification", "Draft Token Acceptance", "Easy", "Decoding", "speculative_verify", "Compare deterministic acceptance uniforms against target-to-draft probability ratios."),
    ("causal_depthwise_filter", "Channelwise Causal Sequence Filter", "Medium", "Stencils", "depthwise_causal", "Convolve each sequence channel independently without reading future positions."),
    ("decayed_causal_attention", "Recency-Decayed Causal Attention", "Hard", "Attention", "decaying_attention", "Penalize older keys exponentially while preserving causal masking."),
    ("selective_state_scan", "Input-Selective State Scan", "Easy", "Sequence Kernels", "ssm_scan", "Advance a diagonal recurrent state with input-dependent transition and input coefficients."),
    ("quantized_cache_attention", "Dequantized KV-Cache Decode", "Medium", "Quantization", "int8_kv_attention", "Attend from one query to an integer key/value cache using per-cache scales."),
    ("channel_group_norm", "Grouped Channel Normalization", "Medium", "ML Kernels", "group_norm", "Normalize channels in independent groups for each sample and spatial location set."),
    ("ppo_clipped_objective", "Clipped Policy-Ratio Objective", "Medium", "RL Losses", "ppo", "Compute the negative mean of the conservative unclipped and clipped policy-ratio terms."),
    ("preference_pair_loss", "Pairwise Preference Logistic Loss", "Easy", "RL Losses", "dpo", "Compare policy preference margins against reference-model margins with a logistic loss."),
    ("group_relative_objective", "Group-Relative Policy Objective", "Medium", "RL Losses", "grpo", "Normalize rewards inside prompt groups and weight policy ratios by those advantages."),
    ("gae_reverse_scan", "Reverse-Time Advantage Scan", "Medium", "RL Kernels", "gae", "Compute generalized advantage estimates by scanning rewards and values backward in time."),
    ("attention_value_backward", "Attention Value Gradient", "Medium", "Attention", "attention_backward", "Backpropagate output gradients through a supplied attention-probability matrix into values."),
    ("sink_augmented_attention", "Persistent-Sink Attention", "Hard", "Attention", "attention_sinks", "Let each position attend to a fixed prefix of sink tokens plus its local causal context."),
    ("multihead_attention", "Head-Partitioned Self-Attention", "Hard", "Attention", "mha", "Evaluate independent attention heads over packed query, key, and value buffers."),
    ("flocking_step", "Neighborhood Flocking Update", "Hard", "Simulation", "boids", "Combine cohesion, alignment, and separation terms for one step of a particle flock."),
    ("multihead_cross_attention", "Head-Partitioned Cross Attention", "Hard", "Attention", "mhca", "Attend decoder query heads over a separately sized encoder key/value sequence."),
    ("unsigned_radix_sort", "Bitwise Unsigned Rank Sort", "Hard", "Selection", "radix_sort", "Order unsigned integers using their numeric bit-pattern ranking."),
    ("fft1d", "Direct Complex Spectrum", "Medium", "Fourier", "fft1d", "Compute a small complex spectrum using the discrete Fourier transform definition."),
    ("grid_shortest_path", "Grid Wavefront Distances", "Hard", "Graphs", "bfs_grid", "Compute four-neighbor shortest-path distances from a source while respecting blocked cells."),
    ("kernelized_attention", "Feature-Map Linear Attention", "Medium", "Attention", "linear_attention", "Use a positive feature map and reassociation to avoid materializing a full score matrix."),
    ("all_pairs_paths", "Dense All-Pairs Path Relaxation", "Hard", "Graphs", "apsp", "Compute shortest directed-path distances through repeated intermediate-vertex relaxation."),
    ("transformer_residual_block", "Pre-Norm Transformer Residual Block", "Hard", "Transformer Blocks", "gpt2_block", "Combine normalization, causal mixing, a feed-forward transform, and two residual paths."),
    ("gated_transformer_block", "RMS-Gated Transformer Residual Block", "Hard", "Transformer Blocks", "llama_block", "Combine RMS normalization, causal mixing, a gated feed-forward path, and residual connections."),
]


CaseFactory = Callable[..., dict[str, Any]]


def _matmul(a: list[float], b: list[float], m: int, k: int, n: int) -> list[float]:
    return [sum(a[row * k + inner] * b[inner * n + col] for inner in range(k)) for row in range(m) for col in range(n)]


def _softmax(values: list[float]) -> list[float]:
    high = max(values)
    exps = [math.exp(value - high) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def _round_half(value: float) -> float:
    """Portable teaching approximation of reduced input precision."""
    return round(float(value), 3)


def extended_cases(operation: str, case: CaseFactory) -> list[dict[str, Any]] | None:
    """Return two deterministic cases for an extended operation."""
    cases: list[dict[str, Any]] = []

    if operation == "iterated_hash":
        for seeds, rounds in (([0, 1, 7, 99], 3), ([5, 42, 123456], 5)):
            expected = []
            for seed in seeds:
                value = seed
                for _ in range(rounds):
                    value = (value * 1664525 + 1013904223) & 0xFFFFFFFF
                expected.append(value)
            cases.append(case("Independent hash chains", {"seeds": seeds, "out": [0] * len(seeds)}, {"n": len(seeds), "rounds": rounds}, {"out": expected}, (len(seeds),)))
        return cases

    if operation == "affine_projection":
        for batch, inputs, outputs in ((2, 3, 2), (3, 2, 3)):
            x = [float((i % 7) - 3) / 2 for i in range(batch * inputs)]
            weight = [float((i * 3 % 9) - 4) / 3 for i in range(outputs * inputs)]
            bias = [0.25 * (i - 1) for i in range(outputs)]
            expected = [sum(x[b * inputs + j] * weight[o * inputs + j] for j in range(inputs)) + bias[o] for b in range(batch) for o in range(outputs)]
            cases.append(case("Dense batches", {"x": x, "weight": weight, "bias": bias, "out": [0.0] * len(expected)}, {"batch": batch, "inputs": inputs, "outputs": outputs}, {"out": expected}, (outputs, batch), (4, 4)))
        return cases

    if operation in {"swiglu_gate", "geglu_gate"}:
        for gate, value in (([-2.0, -0.5, 0.0, 1.5], [1.0, 3.0, -2.0, 0.5]), ([4.0, -3.0, 0.25], [-1.0, 2.0, 8.0])):
            if operation == "swiglu_gate":
                expected = [g / (1 + math.exp(-g)) * v for g, v in zip(gate, value)]
            else:
                expected = [0.5 * g * (1 + math.tanh(math.sqrt(2 / math.pi) * (g + 0.044715 * g ** 3))) * v for g, v in zip(gate, value)]
            cases.append(case("Gate values", {"gate": gate, "value": value, "out": [0.0] * len(gate)}, {"n": len(gate)}, {"out": expected}, (len(gate),)))
        return cases

    if operation == "conv2d":
        for rows, cols in ((3, 4), (4, 3)):
            x = [float((i * 5) % 11 - 4) for i in range(rows * cols)]
            filt = [0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0, 0.25, 0.0]
            expected = []
            for row in range(rows):
                for col in range(cols):
                    total = 0.0
                    for fr in range(3):
                        for fc in range(3):
                            rr, cc = row + fr - 1, col + fc - 1
                            if 0 <= rr < rows and 0 <= cc < cols:
                                total += x[rr * cols + cc] * filt[fr * 3 + fc]
                    expected.append(total)
            cases.append(case("Padded image", {"x": x, "filter": filt, "out": [0.0] * len(x)}, {"rows": rows, "cols": cols, "filter_size": 3}, {"out": expected}, (cols, rows), (4, 4)))
        return cases

    if operation == "conv3d":
        for depth, rows, cols in ((2, 3, 3), (3, 2, 3)):
            x = [float((i % 8) - 3) for i in range(depth * rows * cols)]
            filt = [1 / 27] * 27
            expected = []
            for z in range(depth):
                for row in range(rows):
                    for col in range(cols):
                        total = 0.0
                        for fz in range(3):
                            for fr in range(3):
                                for fc in range(3):
                                    zz, rr, cc = z + fz - 1, row + fr - 1, col + fc - 1
                                    if 0 <= zz < depth and 0 <= rr < rows and 0 <= cc < cols:
                                        total += x[(zz * rows + rr) * cols + cc] * filt[(fz * 3 + fr) * 3 + fc]
                        expected.append(total)
            cases.append(case("Padded volume", {"x": x, "filter": filt, "out": [0.0] * len(x)}, {"depth": depth, "rows": rows, "cols": cols}, {"out": expected}, (cols, rows, depth), (4, 4, 2)))
        return cases

    if operation == "spmv":
        fixtures = [
            ([0, 2, 3, 5], [0, 2, 1, 0, 2], [2.0, -1.0, 3.0, 4.0, 0.5], [1.0, 2.0, -2.0]),
            ([0, 1, 3], [1, 0, 2], [5.0, -2.0, 4.0], [3.0, -1.0, 2.0]),
        ]
        for row_ptr, col_idx, values, vector in fixtures:
            rows = len(row_ptr) - 1
            expected = [sum(values[j] * vector[col_idx[j]] for j in range(row_ptr[row], row_ptr[row + 1])) for row in range(rows)]
            cases.append(case("CSR rows", {"row_ptr": row_ptr, "col_idx": col_idx, "values": values, "vector": vector, "out": [0.0] * rows}, {"rows": rows}, {"out": expected}, (rows,)))
        return cases

    if operation == "cross_entropy":
        for rows, cols in ((2, 3), (3, 4)):
            logits = [float((i * 5 % 9) - 4) for i in range(rows * cols)]
            targets = [(i * 2 + 1) % cols for i in range(rows)]
            expected = []
            for row, target in enumerate(targets):
                values = logits[row * cols:(row + 1) * cols]
                high = max(values)
                expected.append(-(values[target] - high - math.log(sum(math.exp(v - high) for v in values))))
            cases.append(case("Logit batches", {"logits": logits, "targets": targets, "out": [0.0] * rows}, {"rows": rows, "cols": cols}, {"out": expected}, (rows,)))
        return cases

    if operation == "mse":
        for prediction, target in (([1.0, 2.0, -1.0, 4.0], [0.0, 2.5, 1.0, 3.0]), ([0.25, -2.0, 8.0], [1.0, -1.0, 5.0])):
            expected = [sum((a - b) ** 2 for a, b in zip(prediction, target)) / len(prediction)]
            cases.append(case("Prediction errors", {"prediction": prediction, "target": target, "out": [0.0]}, {"n": len(prediction)}, {"out": expected}, (len(prediction),)))
        return cases

    if operation == "gaussian_blur2d":
        weights = [1, 2, 1, 2, 4, 2, 1, 2, 1]
        for rows, cols in ((3, 4), (4, 4)):
            image = [float((i * 7) % 17) for i in range(rows * cols)]
            expected = []
            for row in range(rows):
                for col in range(cols):
                    total = weight = 0.0
                    for dr in range(-1, 2):
                        for dc in range(-1, 2):
                            rr, cc = row + dr, col + dc
                            if 0 <= rr < rows and 0 <= cc < cols:
                                w = weights[(dr + 1) * 3 + dc + 1]
                                total += w * image[rr * cols + cc]; weight += w
                    expected.append(total / weight)
            cases.append(case("Gaussian neighborhood", {"image": image, "out": [0.0] * len(image)}, {"rows": rows, "cols": cols}, {"out": expected}, (cols, rows), (4, 4)))
        return cases

    if operation in {"batched_matmul", "fp16_batched_matmul"}:
        for batch, m, k, n in ((2, 2, 3, 2), (2, 3, 2, 2)):
            a = [float((i * 3 % 11) - 5) / 3 for i in range(batch * m * k)]
            b = [float((i * 5 % 13) - 6) / 4 for i in range(batch * k * n)]
            if operation == "fp16_batched_matmul":
                a = [_round_half(v) for v in a]; b = [_round_half(v) for v in b]
            expected = []
            for group in range(batch):
                expected.extend(_matmul(a[group * m * k:(group + 1) * m * k], b[group * k * n:(group + 1) * k * n], m, k, n))
            cases.append(case("Matrix batches", {"a": a, "b": b, "out": [0.0] * len(expected)}, {"batch": batch, "m": m, "k": k, "n": n}, {"out": expected}, (n, m, batch), (4, 4, 2)))
        return cases

    if operation == "int8_matmul":
        for m, k, n, scale_a, scale_b in ((2, 3, 2, 0.25, 0.5), (3, 2, 2, 0.1, 0.2)):
            a = [((i * 7) % 15) - 7 for i in range(m * k)]
            b = [((i * 5) % 11) - 5 for i in range(k * n)]
            expected = [v * scale_a * scale_b for v in _matmul(a, b, m, k, n)]
            cases.append(case("Quantized matrices", {"a": a, "b": b, "out": [0.0] * (m * n)}, {"m": m, "k": k, "n": n, "scale_a": scale_a, "scale_b": scale_b}, {"out": expected}, (n, m), (4, 4)))
        return cases

    if operation == "ols":
        for x, y in (([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0]), ([-2.0, -1.0, 1.0, 4.0], [4.0, 2.5, -0.5, -5.0])):
            n = len(x); mean_x, mean_y = sum(x) / n, sum(y) / n
            slope = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y)) / sum((a - mean_x) ** 2 for a in x)
            expected = [slope, mean_y - slope * mean_x]
            cases.append(case("Line samples", {"x": x, "y": y, "out": [0.0, 0.0]}, {"n": n}, {"out": expected}, (1,)))
        return cases

    if operation == "logistic":
        for rows, cols in ((3, 2), (2, 3)):
            x = [float((i * 3 % 8) - 4) / 2 for i in range(rows * cols)]
            weight = [0.5 * (i + 1) for i in range(cols)]; bias = -0.25
            expected = [1 / (1 + math.exp(-(sum(x[row * cols + col] * weight[col] for col in range(cols)) + bias))) for row in range(rows)]
            cases.append(case("Feature rows", {"x": x, "weight": weight, "out": [0.0] * rows}, {"rows": rows, "cols": cols, "bias": bias}, {"out": expected}, (rows,)))
        return cases

    if operation == "monte_carlo_integral":
        for values, low, high in (([0.0, 0.25, 1.0, 2.25, 4.0], 0.0, 2.0), ([1.0, 0.5, 0.25, 0.125], -1.0, 1.0)):
            expected = [(high - low) * sum(values) / len(values)]
            cases.append(case("Function samples", {"values": values, "out": [0.0]}, {"n": len(values), "low": low, "high": high}, {"out": expected}, (len(values),)))
        return cases

    if operation == "matrix_power":
        for matrix, n, exponent in (([1.0, 1.0, 1.0, 0.0], 2, 4), ([2.0, 0.0, 1.0, 3.0], 2, 3)):
            result = [1.0 if row == col else 0.0 for row in range(n) for col in range(n)]
            for _ in range(exponent):
                result = _matmul(result, matrix, n, n, n)
            cases.append(case("Square power", {"matrix": matrix, "out": [0.0] * (n * n)}, {"n": n, "exponent": exponent}, {"out": result}, (n, n), (4, 4)))
        return cases

    if operation == "nearest_neighbor":
        fixtures = [
            ([(0.0, 0.0, 0.0), (3.0, 3.0, 3.0), (-1.0, 1.0, 0.0)], [(0.2, 0.1, 0.0), (2.0, 2.5, 3.0)]),
            ([(1.0, 2.0, 3.0), (-2.0, 0.0, 1.0)], [(0.0, 1.0, 2.0), (-3.0, 0.0, 0.0), (2.0, 3.0, 4.0)]),
        ]
        for refs, queries in fixtures:
            ref_flat = [v for point in refs for v in point]; query_flat = [v for point in queries for v in point]
            expected = [min(range(len(refs)), key=lambda j: sum((query[d] - refs[j][d]) ** 2 for d in range(3))) for query in queries]
            cases.append(case("Point queries", {"references": ref_flat, "queries": query_flat, "out": [-1] * len(queries)}, {"references_count": len(refs), "queries_count": len(queries), "dim": 3}, {"out": expected}, (len(queries),)))
        return cases

    if operation == "batchnorm":
        for rows, cols in ((3, 2), (4, 3)):
            x = [float((i * 5 % 13) - 6) for i in range(rows * cols)]
            gamma = [1.0 + 0.25 * i for i in range(cols)]; beta = [-0.5 * i for i in range(cols)]; eps = 1e-5
            expected = [0.0] * len(x)
            for col in range(cols):
                values = [x[row * cols + col] for row in range(rows)]; mean = sum(values) / rows
                variance = sum((v - mean) ** 2 for v in values) / rows
                for row in range(rows): expected[row * cols + col] = (x[row * cols + col] - mean) / math.sqrt(variance + eps) * gamma[col] + beta[col]
            cases.append(case("Feature batches", {"x": x, "gamma": gamma, "beta": beta, "out": [0.0] * len(x)}, {"rows": rows, "cols": cols, "eps": eps}, {"out": expected}, (cols,)))
        return cases

    if operation in {"count2d", "count3d"}:
        shapes = ((1, 3, 4), (1, 2, 6)) if operation == "count2d" else ((2, 3, 2), (3, 2, 2))
        for depth, rows, cols in shapes:
            values = [((i * 3) % 5) for i in range(depth * rows * cols)]; target = 2
            logical = (cols, rows) if operation == "count2d" else (cols, rows, depth)
            block = (4, 4) if operation == "count2d" else (4, 4, 2)
            cases.append(case("Structured matches", {"x": values, "out": [0]}, {"depth": depth, "rows": rows, "cols": cols, "target": target}, {"out": [values.count(target)]}, logical, block))
        return cases

    if operation in {"subarray1d", "subarray2d", "subarray3d"}:
        if operation == "subarray1d":
            fixtures = [([1, 2, 3, 4, 5], {"start": 1, "end": 4}), ([-2, 7, 3, -1, 5, 8], {"start": 2, "end": 6})]
            for values, params in fixtures:
                expected = [sum(values[params["start"]:params["end"]])]
                cases.append(case("Half-open interval", {"x": values, "out": [0]}, {**params, "n": len(values)}, {"out": expected}, (1,)))
        elif operation == "subarray2d":
            for rows, cols in ((4, 5), (3, 4)):
                values = list(range(rows * cols)); params = {"rows": rows, "cols": cols, "row0": 1, "row1": rows, "col0": 1, "col1": cols - 1}
                expected = [sum(values[r * cols + c] for r in range(params["row0"], params["row1"]) for c in range(params["col0"], params["col1"]))]
                cases.append(case("Rectangular region", {"x": values, "out": [0]}, params, {"out": expected}, (1,)))
        else:
            for depth, rows, cols in ((3, 3, 4), (2, 4, 3)):
                values = list(range(depth * rows * cols)); params = {"depth": depth, "rows": rows, "cols": cols, "z0": 0, "z1": depth, "row0": 1, "row1": rows, "col0": 1, "col1": cols}
                expected = [sum(values[(z * rows + r) * cols + c] for z in range(params["z0"], params["z1"]) for r in range(params["row0"], params["row1"]) for c in range(params["col0"], params["col1"]))]
                cases.append(case("Cuboid region", {"x": values, "out": [0]}, params, {"out": expected}, (1,)))
        return cases

    if operation == "max_window_sum":
        for values, width in (([2, -1, 4, 3, -2, 5], 3), ([-5, -2, -7, 1, 0], 2)):
            expected = [max(sum(values[i:i + width]) for i in range(len(values) - width + 1))]
            cases.append(case("Candidate windows", {"x": values, "out": [-float("inf")]}, {"n": len(values), "width": width}, {"out": expected}, (len(values) - width + 1,)))
        return cases

    if operation == "alibi_attention":
        for seq, dim, slope in ((3, 2, 0.4), (4, 2, 0.2)):
            q = [float((i * 3 % 7) - 3) / 2 for i in range(seq * dim)]
            k = [float((i * 5 % 9) - 4) / 3 for i in range(seq * dim)]
            v = [float((i * 7 % 11) - 5) / 2 for i in range(seq * dim)]
            expected = []
            for query in range(seq):
                scores = [sum(q[query * dim + d] * k[key * dim + d] for d in range(dim)) / math.sqrt(dim) - slope * (query - key) for key in range(query + 1)]
                weights = _softmax(scores)
                expected.extend(sum(weights[key] * v[key * dim + feature] for key in range(query + 1)) for feature in range(dim))
            cases.append(case("Biased causal rows", {"q": q, "k": k, "v": v, "out": [0.0] * len(expected)}, {"seq": seq, "dim": dim, "slope": slope}, {"out": expected}, (dim, seq), (4, 4)))
        return cases

    if operation == "fp16_dot":
        for a, b in (([1.12345, -2.34567, 3.45678], [4.11119, 0.33339, -1.22229]), ([0.00149, 9.87654, -4.32109, 2.22229], [8.88881, -0.55559, 3.33339, 1.11119])):
            a16, b16 = [_round_half(v) for v in a], [_round_half(v) for v in b]
            cases.append(case("Reduced-precision inputs", {"a": a16, "b": b16, "out": [0.0]}, {"n": len(a)}, {"out": [sum(x * y for x, y in zip(a16, b16))]}, (len(a),)))
        return cases

    if operation == "top_p":
        for probabilities, threshold in (([0.45, 0.25, 0.15, 0.1, 0.05], 0.8), ([0.1, 0.5, 0.2, 0.2], 0.65)):
            order = sorted(range(len(probabilities)), key=lambda i: (-probabilities[i], i)); retained: set[int] = set(); total = 0.0
            for index in order:
                retained.add(index); total += probabilities[index]
                if total >= threshold: break
            expected = [value if i in retained else 0.0 for i, value in enumerate(probabilities)]
            cases.append(case("Probability nucleus", {"probabilities": probabilities, "out": [0.0] * len(probabilities)}, {"n": len(probabilities), "threshold": threshold}, {"out": expected}, (len(probabilities),)))
        return cases

    if operation == "rope":
        for seq, dim in ((3, 4), (2, 6)):
            x = [float((i * 3 % 11) - 5) / 4 for i in range(seq * dim)]; expected = [0.0] * len(x)
            for position in range(seq):
                for pair in range(dim // 2):
                    angle = position / (10000 ** (2 * pair / dim)); c, s = math.cos(angle), math.sin(angle)
                    left, right = x[position * dim + 2 * pair], x[position * dim + 2 * pair + 1]
                    expected[position * dim + 2 * pair] = left * c - right * s
                    expected[position * dim + 2 * pair + 1] = left * s + right * c
            cases.append(case("Position rotations", {"x": x, "out": [0.0] * len(x)}, {"seq": seq, "dim": dim}, {"out": expected}, (dim // 2, seq), (4, 4)))
        return cases

    if operation == "dequant":
        for values, group_size in (([-8, -1, 0, 5, 7, 3], 2), ([0, 4, -3, 7, 2, -5, 1, 6], 4)):
            groups = math.ceil(len(values) / group_size); scales = [0.25 * (i + 1) for i in range(groups)]; zeros = [i - 1 for i in range(groups)]
            expected = [(value - zeros[i // group_size]) * scales[i // group_size] for i, value in enumerate(values)]
            cases.append(case("Quantized groups", {"values": values, "scales": scales, "zeros": zeros, "out": [0.0] * len(values)}, {"n": len(values), "group_size": group_size}, {"out": expected}, (len(values),)))
        return cases

    if operation == "moe_topk":
        for tokens, experts, topk in ((3, 4, 2), (2, 5, 3)):
            scores = [float((i * 7 % 17) - 8) / 3 for i in range(tokens * experts)]; indices: list[int] = []; weights: list[float] = []
            for token in range(tokens):
                row = scores[token * experts:(token + 1) * experts]
                selected = sorted(range(experts), key=lambda i: (-row[i], i))[:topk]; normalized = _softmax([row[i] for i in selected])
                indices.extend(selected); weights.extend(normalized)
            cases.append(case("Token routing", {"scores": scores, "indices": [-1] * len(indices), "weights": [0.0] * len(weights)}, {"tokens": tokens, "experts": experts, "topk": topk}, {"indices": indices, "weights": weights}, (tokens,)))
        return cases

    if operation == "segmented_scan":
        for values, starts in (([1, 2, 3, 4, 5, 6], [1, 0, 0, 1, 0, 0]), ([3, -1, 2, 8, 4], [1, 1, 0, 0, 1])):
            expected = []
            for i in range(len(values)):
                begin = i
                while begin > 0 and not starts[begin]: begin -= 1
                expected.append(sum(values[begin:i]))
            cases.append(case("Flagged segments", {"values": values, "starts": starts, "out": [0] * len(values)}, {"n": len(values)}, {"out": expected}, (len(values),)))
        return cases

    if operation == "parallel_merge":
        for a, b in (([-2, 1, 4, 8], [-3, 1, 5]), ([0, 2, 2], [-1, 3, 9, 10])):
            expected = sorted(a + b)
            cases.append(case("Ascending inputs", {"a": a, "b": b, "out": [0] * len(expected)}, {"m": len(a), "n": len(b)}, {"out": expected}, (len(expected),)))
        return cases

    if operation == "spmm":
        fixtures = [
            ([0, 2, 3], [0, 2, 1], [2.0, -1.0, 3.0], 2, 3, 2),
            ([0, 1, 3, 4], [1, 0, 2, 2], [4.0, -2.0, 0.5, 3.0], 3, 3, 3),
        ]
        for row_ptr, col_idx, values, rows, inner, cols in fixtures:
            dense = [float((i * 5 % 11) - 5) / 2 for i in range(inner * cols)]; expected = []
            for row in range(rows):
                for col in range(cols): expected.append(sum(values[j] * dense[col_idx[j] * cols + col] for j in range(row_ptr[row], row_ptr[row + 1])))
            cases.append(case("CSR by dense", {"row_ptr": row_ptr, "col_idx": col_idx, "values": values, "dense": dense, "out": [0.0] * len(expected)}, {"rows": rows, "cols": cols}, {"out": expected}, (cols, rows), (4, 4)))
        return cases

    if operation == "digit_adder":
        for a, b in (([9, 9, 2, 1], [7, 0, 8, 8]), ([5, 4, 3, 2, 1], [5, 5, 6, 7, 8])):
            expected = []; carry = 0
            for left, right in zip(a, b):
                total = left + right + carry; expected.append(total % 10); carry = total // 10
            expected.append(carry)
            cases.append(case("Little-endian digits", {"a": a, "b": b, "out": [0] * (len(a) + 1)}, {"n": len(a)}, {"out": expected}, (1,)))
        return cases

    if operation == "dft2d":
        for rows, cols in ((2, 3), (3, 2)):
            real = [float((i * 3 % 7) - 3) for i in range(rows * cols)]; imag = [0.5 * (i % 3) for i in range(rows * cols)]
            out_real: list[float] = []; out_imag: list[float] = []
            for u in range(rows):
                for v in range(cols):
                    rr = ii = 0.0
                    for x in range(rows):
                        for y in range(cols):
                            angle = -2 * math.pi * (u * x / rows + v * y / cols); c, s = math.cos(angle), math.sin(angle); index = x * cols + y
                            rr += real[index] * c - imag[index] * s; ii += real[index] * s + imag[index] * c
                    out_real.append(rr); out_imag.append(ii)
            cases.append(case("Complex image", {"real": real, "imag": imag, "out_real": [0.0] * len(real), "out_imag": [0.0] * len(real)}, {"rows": rows, "cols": cols}, {"out_real": out_real, "out_imag": out_imag}, (cols, rows), (4, 4)))
        return cases

    if operation == "gqa":
        for heads, kv_heads, seq, dim in ((4, 2, 3, 2), (3, 1, 2, 2)):
            q = [float((i * 3 % 11) - 5) / 3 for i in range(heads * seq * dim)]
            k = [float((i * 5 % 13) - 6) / 4 for i in range(kv_heads * seq * dim)]
            v = [float((i * 7 % 17) - 8) / 5 for i in range(kv_heads * seq * dim)]; expected = []
            group = heads // kv_heads
            for head in range(heads):
                kv = head // group
                for query in range(seq):
                    scores = [sum(q[(head * seq + query) * dim + d] * k[(kv * seq + key) * dim + d] for d in range(dim)) / math.sqrt(dim) for key in range(seq)]; weights = _softmax(scores)
                    expected.extend(sum(weights[key] * v[(kv * seq + key) * dim + feature] for key in range(seq)) for feature in range(dim))
            cases.append(case("Shared KV heads", {"q": q, "k": k, "v": v, "out": [0.0] * len(expected)}, {"heads": heads, "kv_heads": kv_heads, "seq": seq, "dim": dim, "group": group}, {"out": expected}, (dim, seq, heads), (4, 4, 2)))
        return cases

    if operation == "int4_matmul":
        for m, k, n, scale in ((2, 4, 2, 0.25), (3, 2, 2, 0.5)):
            activations = [float((i * 3 % 9) - 4) / 2 for i in range(m * k)]; weights = [((i * 5 % 15) - 7) for i in range(k * n)]
            packed = []
            for i in range(0, len(weights), 2):
                low = weights[i] & 0xF; high = (weights[i + 1] & 0xF) if i + 1 < len(weights) else 0; packed.append(low | (high << 4))
            expected = [value * scale for value in _matmul(activations, weights, m, k, n)]
            cases.append(case("Packed signed weights", {"activations": activations, "packed": packed, "out": [0.0] * (m * n)}, {"m": m, "k": k, "n": n, "scale": scale}, {"out": expected}, (n, m), (4, 4)))
        return cases

    if operation == "linear_recurrence":
        for batch, length in ((2, 4), (3, 3)):
            a = [0.25 + 0.1 * (i % 3) for i in range(batch * length)]; x = [float((i * 5 % 9) - 4) for i in range(batch * length)]; expected = []
            for group in range(batch):
                state = 0.0
                for step in range(length): state = a[group * length + step] * state + x[group * length + step]; expected.append(state)
            cases.append(case("Sequence batches", {"a": a, "x": x, "out": [0.0] * len(x)}, {"batch": batch, "length": length}, {"out": expected}, (batch,)))
        return cases

    if operation == "fused_residual_rms":
        for rows, cols in ((2, 4), (3, 3)):
            x = [float((i * 3 % 11) - 5) for i in range(rows * cols)]; residual = [float((i * 7 % 13) - 6) / 2 for i in range(rows * cols)]; eps = 1e-5; expected = []
            for row in range(rows):
                values = [x[row * cols + col] + residual[row * cols + col] for col in range(cols)]; rms = math.sqrt(sum(v * v for v in values) / cols + eps); expected.extend(v / rms for v in values)
            cases.append(case("Residual rows", {"x": x, "residual": residual, "out": [0.0] * len(x)}, {"rows": rows, "cols": cols, "eps": eps}, {"out": expected}, (rows,)))
        return cases

    if operation == "swiglu_mlp":
        for batch, model, hidden in ((2, 2, 3), (2, 3, 2)):
            x = [float((i * 3 % 9) - 4) / 2 for i in range(batch * model)]; gate = [float((i * 5 % 11) - 5) / 3 for i in range(hidden * model)]; up = [float((i * 7 % 13) - 6) / 4 for i in range(hidden * model)]; down = [float((i * 2 % 7) - 3) / 3 for i in range(model * hidden)]; expected = []
            for row in range(batch):
                hidden_values = []
                for h in range(hidden):
                    g = sum(x[row * model + d] * gate[h * model + d] for d in range(model)); u = sum(x[row * model + d] * up[h * model + d] for d in range(model)); hidden_values.append(g / (1 + math.exp(-g)) * u)
                expected.extend(sum(hidden_values[h] * down[o * hidden + h] for h in range(hidden)) for o in range(model))
            cases.append(case("Feed-forward rows", {"x": x, "gate": gate, "up": up, "down": down, "out": [0.0] * len(x)}, {"batch": batch, "model": model, "hidden": hidden}, {"out": expected}, (model, batch), (4, 4)))
        return cases

    if operation == "lora":
        for batch, inputs, outputs, rank in ((2, 3, 2, 2), (3, 2, 3, 1)):
            x = [float((i * 3 % 8) - 4) / 2 for i in range(batch * inputs)]; base = [float((i * 5 % 11) - 5) / 4 for i in range(outputs * inputs)]; a = [float((i * 7 % 9) - 4) / 3 for i in range(rank * inputs)]; b = [float((i * 2 % 7) - 3) / 2 for i in range(outputs * rank)]; alpha = 2.0; expected = []
            for row in range(batch):
                low = [sum(x[row * inputs + j] * a[r * inputs + j] for j in range(inputs)) for r in range(rank)]
                expected.extend(sum(x[row * inputs + j] * base[o * inputs + j] for j in range(inputs)) + alpha / rank * sum(low[r] * b[o * rank + r] for r in range(rank)) for o in range(outputs))
            cases.append(case("Adapter batches", {"x": x, "base": base, "a": a, "b": b, "out": [0.0] * len(expected)}, {"batch": batch, "inputs": inputs, "outputs": outputs, "rank": rank, "alpha": alpha}, {"out": expected}, (outputs, batch), (4, 4)))
        return cases

    if operation == "speculative_verify":
        for draft, target, uniform in (([0.5, 0.2, 0.7, 0.1], [0.4, 0.4, 0.35, 0.2], [0.1, 0.9, 0.6, 0.2]), ([0.25, 0.5, 0.25], [0.5, 0.1, 0.4], [0.99, 0.1, 0.7])):
            expected = [1 if u < min(1.0, t / d) else 0 for d, t, u in zip(draft, target, uniform)]
            cases.append(case("Acceptance ratios", {"draft": draft, "target": target, "uniform": uniform, "out": [0] * len(draft)}, {"n": len(draft)}, {"out": expected}, (len(draft),)))
        return cases

    if operation == "depthwise_causal":
        for batch, length, channels in ((1, 4, 2), (2, 3, 2)):
            x = [float((i * 3 % 9) - 4) for i in range(batch * length * channels)]; kernel = [0.25, 0.5, 1.0] * channels; width = 3; expected = []
            for group in range(batch):
                for step in range(length):
                    for channel in range(channels):
                        expected.append(sum(x[(group * length + source) * channels + channel] * kernel[channel * width + offset] for offset in range(width) if (source := step - (width - 1 - offset)) >= 0))
            cases.append(case("Causal channels", {"x": x, "kernel": kernel, "out": [0.0] * len(x)}, {"batch": batch, "length": length, "channels": channels, "width": width}, {"out": expected}, (channels, length, batch), (4, 4, 2)))
        return cases

    if operation in {"decaying_attention", "attention_sinks"}:
        for seq, dim in ((3, 2), (4, 2)):
            q = [float((i * 3 % 11) - 5) / 3 for i in range(seq * dim)]; k = [float((i * 5 % 13) - 6) / 4 for i in range(seq * dim)]; v = [float((i * 7 % 17) - 8) / 5 for i in range(seq * dim)]; decay, sink_count, window = 0.35, 1, 2; expected = []
            for query in range(seq):
                if operation == "decaying_attention": keys = list(range(query + 1))
                else: keys = sorted(set(range(min(sink_count, seq))) | set(range(max(0, query - window + 1), query + 1)))
                scores = []
                for key in keys:
                    score = sum(q[query * dim + d] * k[key * dim + d] for d in range(dim)) / math.sqrt(dim)
                    if operation == "decaying_attention": score -= decay * (query - key)
                    scores.append(score)
                weights = _softmax(scores)
                expected.extend(sum(weights[pos] * v[key * dim + feature] for pos, key in enumerate(keys)) for feature in range(dim))
            cases.append(case("Structured attention", {"q": q, "k": k, "v": v, "out": [0.0] * len(expected)}, {"seq": seq, "dim": dim, "decay": decay, "sink_count": sink_count, "window": window}, {"out": expected}, (dim, seq), (4, 4)))
        return cases

    if operation == "ssm_scan":
        for batch, length in ((2, 4), (3, 3)):
            x = [float((i * 5 % 11) - 5) / 3 for i in range(batch * length)]; delta = [0.2 + 0.1 * (i % 3) for i in range(batch * length)]; expected = []
            for group in range(batch):
                state = 0.0
                for step in range(length):
                    index = group * length + step; transition = math.exp(-delta[index]); state = transition * state + (1 - transition) * x[index]; expected.append(state)
            cases.append(case("Selective sequences", {"x": x, "delta": delta, "out": [0.0] * len(x)}, {"batch": batch, "length": length}, {"out": expected}, (batch,)))
        return cases

    if operation == "int8_kv_attention":
        for seq, dim, key_scale, value_scale in ((3, 2, 0.25, 0.5), (4, 3, 0.1, 0.2)):
            query = [float(i - 1) / 2 for i in range(dim)]; keys = [((i * 5) % 13) - 6 for i in range(seq * dim)]; values = [((i * 7) % 15) - 7 for i in range(seq * dim)]
            scores = [sum(query[d] * keys[key * dim + d] * key_scale for d in range(dim)) / math.sqrt(dim) for key in range(seq)]; weights = _softmax(scores)
            expected = [sum(weights[key] * values[key * dim + feature] * value_scale for key in range(seq)) for feature in range(dim)]
            cases.append(case("Quantized cache", {"query": query, "keys": keys, "values": values, "out": [0.0] * dim}, {"seq": seq, "dim": dim, "key_scale": key_scale, "value_scale": value_scale}, {"out": expected}, (dim,)))
        return cases

    if operation == "group_norm":
        for batch, channels, spatial, groups in ((1, 4, 3, 2), (2, 4, 2, 2)):
            x = [float((i * 5 % 17) - 8) / 2 for i in range(batch * channels * spatial)]; gamma = [1.0 + 0.1 * i for i in range(channels)]; beta = [-0.2 * i for i in range(channels)]; eps = 1e-5; expected = [0.0] * len(x); per_group = channels // groups
            for sample in range(batch):
                for group in range(groups):
                    indices = [(sample * channels + channel) * spatial + pos for channel in range(group * per_group, (group + 1) * per_group) for pos in range(spatial)]; mean = sum(x[i] for i in indices) / len(indices); variance = sum((x[i] - mean) ** 2 for i in indices) / len(indices)
                    for index in indices:
                        channel = (index // spatial) % channels; expected[index] = (x[index] - mean) / math.sqrt(variance + eps) * gamma[channel] + beta[channel]
            cases.append(case("Channel groups", {"x": x, "gamma": gamma, "beta": beta, "out": [0.0] * len(x)}, {"batch": batch, "channels": channels, "spatial": spatial, "groups": groups, "eps": eps}, {"out": expected}, (groups, batch), (4, 4)))
        return cases

    if operation == "ppo":
        for new_logp, old_logp, advantages, clip in (([-0.2, -1.0, -0.5], [-0.3, -0.8, -0.5], [1.0, -0.5, 2.0], 0.2), ([-1.2, -0.1, -2.0, -0.7], [-1.0, -0.3, -1.8, -0.9], [-1.0, 0.5, 1.5, -0.2], 0.1)):
            terms = []
            for new, old, advantage in zip(new_logp, old_logp, advantages):
                ratio = math.exp(new - old); clipped = min(max(ratio, 1 - clip), 1 + clip); terms.append(min(ratio * advantage, clipped * advantage))
            cases.append(case("Policy ratios", {"new_logp": new_logp, "old_logp": old_logp, "advantages": advantages, "out": [0.0]}, {"n": len(new_logp), "clip": clip}, {"out": [-sum(terms) / len(terms)]}, (len(new_logp),)))
        return cases

    if operation == "dpo":
        for chosen, rejected, ref_chosen, ref_rejected, beta in (([-0.2, -0.5], [-1.0, -0.7], [-0.4, -0.4], [-0.9, -0.6], 0.5), ([-1.0, -0.3, -0.8], [-1.2, -0.9, -1.1], [-0.8, -0.4, -0.7], [-1.0, -0.8, -0.9], 0.2)):
            expected = [math.log1p(math.exp(-beta * ((c - r) - (rc - rr)))) for c, r, rc, rr in zip(chosen, rejected, ref_chosen, ref_rejected)]
            cases.append(case("Preference pairs", {"chosen": chosen, "rejected": rejected, "ref_chosen": ref_chosen, "ref_rejected": ref_rejected, "out": [0.0] * len(chosen)}, {"n": len(chosen), "beta": beta}, {"out": expected}, (len(chosen),)))
        return cases

    if operation == "grpo":
        for groups, width in ((2, 3), (3, 2)):
            rewards = [float((i * 5 % 11) - 5) for i in range(groups * width)]; new_logp = [-0.1 * (i + 1) for i in range(groups * width)]; old_logp = [-0.12 * (i + 1) for i in range(groups * width)]; expected = []
            for group in range(groups):
                row = rewards[group * width:(group + 1) * width]; mean = sum(row) / width; variance = sum((v - mean) ** 2 for v in row) / width; scale = math.sqrt(variance + 1e-5)
                for i in range(width):
                    index = group * width + i; expected.append(-math.exp(new_logp[index] - old_logp[index]) * (rewards[index] - mean) / scale)
            cases.append(case("Prompt groups", {"rewards": rewards, "new_logp": new_logp, "old_logp": old_logp, "out": [0.0] * len(rewards)}, {"groups": groups, "width": width, "eps": 1e-5}, {"out": expected}, (groups,)))
        return cases

    if operation == "gae":
        for batch, length, gamma, lam in ((2, 4, 0.9, 0.8), (1, 5, 0.95, 0.9)):
            rewards = [float((i * 3 % 7) - 3) for i in range(batch * length)]; values = [float((i * 5 % 11) - 5) / 2 for i in range(batch * (length + 1))]; expected = [0.0] * (batch * length)
            for group in range(batch):
                advantage = 0.0
                for step in reversed(range(length)):
                    delta = rewards[group * length + step] + gamma * values[group * (length + 1) + step + 1] - values[group * (length + 1) + step]; advantage = delta + gamma * lam * advantage; expected[group * length + step] = advantage
            cases.append(case("Reward sequences", {"rewards": rewards, "values": values, "out": [0.0] * len(expected)}, {"batch": batch, "length": length, "gamma": gamma, "lam": lam}, {"out": expected}, (batch,)))
        return cases

    if operation == "attention_backward":
        for queries, keys, dim in ((2, 3, 2), (3, 2, 3)):
            probabilities = []
            for query in range(queries): probabilities.extend(_softmax([float((query + 2 * key) % 5 - 2) for key in range(keys)]))
            grad_out = [float((i * 3 % 7) - 3) for i in range(queries * dim)]; expected = []
            for key in range(keys):
                expected.extend(sum(probabilities[query * keys + key] * grad_out[query * dim + feature] for query in range(queries)) for feature in range(dim))
            cases.append(case("Value gradients", {"probabilities": probabilities, "grad_out": grad_out, "grad_value": [0.0] * len(expected)}, {"queries": queries, "keys": keys, "dim": dim}, {"grad_value": expected}, (dim, keys), (4, 4)))
        return cases

    if operation in {"mha", "mhca"}:
        shapes = ((2, 3, 3, 2), (3, 2, 2, 2)) if operation == "mha" else ((2, 2, 4, 2), (2, 3, 2, 2))
        for heads, queries, keys, dim in shapes:
            q = [float((i * 3 % 11) - 5) / 3 for i in range(heads * queries * dim)]; k = [float((i * 5 % 13) - 6) / 4 for i in range(heads * keys * dim)]; v = [float((i * 7 % 17) - 8) / 5 for i in range(heads * keys * dim)]; expected = []
            for head in range(heads):
                for query in range(queries):
                    scores = [sum(q[(head * queries + query) * dim + d] * k[(head * keys + key) * dim + d] for d in range(dim)) / math.sqrt(dim) for key in range(keys)]; weights = _softmax(scores)
                    expected.extend(sum(weights[key] * v[(head * keys + key) * dim + feature] for key in range(keys)) for feature in range(dim))
            cases.append(case("Packed attention heads", {"q": q, "k": k, "v": v, "out": [0.0] * len(expected)}, {"heads": heads, "queries": queries, "keys": keys, "dim": dim}, {"out": expected}, (dim, queries, heads), (4, 4, 2)))
        return cases

    if operation == "boids":
        fixtures = [([(0.0, 0.0), (1.0, 0.0), (3.0, 2.0)], [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]), ([(0.0, 1.0), (-1.0, 0.0), (2.0, 0.0), (1.0, 1.0)], [(0.5, 0.0), (0.0, -0.5), (-0.5, 0.0), (0.0, 0.5)])]
        for positions, velocities in fixtures:
            p = [v for point in positions for v in point]; vel = [v for point in velocities for v in point]; radius = 2.5; expected = []
            for i, (x, y) in enumerate(positions):
                neighbors = [j for j, (px, py) in enumerate(positions) if j != i and (px - x) ** 2 + (py - y) ** 2 <= radius ** 2]
                vx, vy = velocities[i]
                if neighbors:
                    center_x = sum(positions[j][0] for j in neighbors) / len(neighbors); center_y = sum(positions[j][1] for j in neighbors) / len(neighbors); align_x = sum(velocities[j][0] for j in neighbors) / len(neighbors); align_y = sum(velocities[j][1] for j in neighbors) / len(neighbors); sep_x = sum(x - positions[j][0] for j in neighbors); sep_y = sum(y - positions[j][1] for j in neighbors); vx += 0.1 * (center_x - x) + 0.1 * (align_x - vx) + 0.05 * sep_x; vy += 0.1 * (center_y - y) + 0.1 * (align_y - vy) + 0.05 * sep_y
                expected.extend([vx, vy])
            cases.append(case("Flocking neighbors", {"positions": p, "velocities": vel, "out": [0.0] * len(p)}, {"n": len(positions), "radius": radius}, {"out": expected}, (len(positions),)))
        return cases

    if operation == "radix_sort":
        for values in ([9, 1, 255, 0, 17, 16], [2**31, 7, 3, 2**32 - 1, 0, 99]):
            cases.append(case("Unsigned keys", {"x": list(values), "out": [0] * len(values)}, {"n": len(values)}, {"out": sorted(values)}, (len(values),)))
        return cases

    if operation == "fft1d":
        for real, imag in (([1.0, 2.0, 3.0, 4.0], [0.0] * 4), ([0.0, 1.0, 0.0], [1.0, 0.0, -1.0])):
            n = len(real); out_real = []; out_imag = []
            for frequency in range(n):
                rr = ii = 0.0
                for sample in range(n):
                    angle = -2 * math.pi * frequency * sample / n; c, s = math.cos(angle), math.sin(angle); rr += real[sample] * c - imag[sample] * s; ii += real[sample] * s + imag[sample] * c
                out_real.append(rr); out_imag.append(ii)
            cases.append(case("Complex signal", {"real": real, "imag": imag, "out_real": [0.0] * n, "out_imag": [0.0] * n}, {"n": n}, {"out_real": out_real, "out_imag": out_imag}, (n,)))
        return cases

    if operation == "bfs_grid":
        for rows, cols, blocked, source in ((3, 4, {5, 6}, 0), (4, 3, {1, 7}, 9)):
            grid = [1 if i in blocked else 0 for i in range(rows * cols)]; distances = [99] * len(grid); distances[source] = 0; queue = [source]
            for current in queue:
                row, col = divmod(current, cols)
                for rr, cc in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                    if 0 <= rr < rows and 0 <= cc < cols:
                        nxt = rr * cols + cc
                        if not grid[nxt] and distances[nxt] == 99: distances[nxt] = distances[current] + 1; queue.append(nxt)
            cases.append(case("Obstacle grid", {"grid": grid, "distances": [99] * len(grid)}, {"rows": rows, "cols": cols, "source": source, "infinity": 99}, {"distances": distances}, (1,)))
        return cases

    if operation == "linear_attention":
        for seq, dim, value_dim in ((3, 2, 2), (4, 3, 2)):
            q = [float((i * 3 % 9) - 4) / 3 for i in range(seq * dim)]; k = [float((i * 5 % 11) - 5) / 4 for i in range(seq * dim)]; v = [float((i * 7 % 13) - 6) / 5 for i in range(seq * value_dim)]; expected = []
            for query in range(seq):
                qphi = [max(q[query * dim + d], 0.0) + 1.0 for d in range(dim)]; scores = [sum(qphi[d] * (max(k[key * dim + d], 0.0) + 1.0) for d in range(dim)) for key in range(seq)]; denominator = sum(scores)
                expected.extend(sum(scores[key] / denominator * v[key * value_dim + feature] for key in range(seq)) for feature in range(value_dim))
            cases.append(case("Positive feature maps", {"q": q, "k": k, "v": v, "out": [0.0] * len(expected)}, {"seq": seq, "dim": dim, "value_dim": value_dim}, {"out": expected}, (value_dim, seq), (4, 4)))
        return cases

    if operation == "apsp":
        for n, edges in ((3, [(0, 1, 2.0), (1, 2, 3.0), (0, 2, 9.0)]), (4, [(0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.0), (3, 0, 4.0)])):
            matrix = [0.0 if r == c else 99.0 for r in range(n) for c in range(n)]
            for source, target, weight in edges: matrix[source * n + target] = weight
            expected = list(matrix)
            for mid in range(n):
                for source in range(n):
                    for target in range(n): expected[source * n + target] = min(expected[source * n + target], expected[source * n + mid] + expected[mid * n + target])
            cases.append(case("Weighted graph", {"weights": matrix, "out": [0.0] * len(matrix)}, {"n": n}, {"out": expected}, (1,)))
        return cases

    if operation in {"gpt2_block", "llama_block"}:
        for rows, dim in ((2, 3), (3, 2)):
            x = [float((i * 3 % 11) - 5) / 3 for i in range(rows * dim)]; mix = [float((i * 5 % 13) - 6) / 6 for i in range(dim * dim)]; ff = [float((i * 7 % 17) - 8) / 8 for i in range(dim * dim)]; eps = 1e-5; expected = []
            for row in range(rows):
                values = x[row * dim:(row + 1) * dim]
                if operation == "gpt2_block":
                    mean = sum(values) / dim; variance = sum((v - mean) ** 2 for v in values) / dim; norm = [(v - mean) / math.sqrt(variance + eps) for v in values]
                else:
                    rms = math.sqrt(sum(v * v for v in values) / dim + eps); norm = [v / rms for v in values]
                mixed = [values[o] + sum(norm[d] * mix[o * dim + d] for d in range(dim)) for o in range(dim)]
                if operation == "gpt2_block": activated = [0.5 * v * (1 + math.tanh(math.sqrt(2 / math.pi) * (v + 0.044715 * v ** 3))) for v in mixed]
                else: activated = [v / (1 + math.exp(-v)) * v for v in mixed]
                expected.extend(mixed[o] + sum(activated[d] * ff[o * dim + d] for d in range(dim)) for o in range(dim))
            cases.append(case("Residual rows", {"x": x, "mix": mix, "ff": ff, "out": [0.0] * len(x)}, {"rows": rows, "dim": dim, "eps": eps}, {"out": expected}, (rows,)))
        return cases

    return None


def extended_solution_body(operation: str) -> str | None:
    """Return an original readable model kernel for an extended operation."""
    bodies = {
        "iterated_hash": "i = ctx.global_id(0)\n    if i < params['n']:\n        value = buffers['seeds'][i]\n        for _ in range(params['rounds']):\n            value = (value * 1664525 + 1013904223) & 0xFFFFFFFF\n        buffers['out'][i] = value",
        "affine_projection": "output, batch = ctx.global_id(0), ctx.global_id(1)\n    if batch < params['batch'] and output < params['outputs']:\n        total = buffers['bias'][output]\n        for feature in range(params['inputs']):\n            total += buffers['x'][batch * params['inputs'] + feature] * buffers['weight'][output * params['inputs'] + feature]\n        buffers['out'][batch * params['outputs'] + output] = total",
        "swiglu_gate": "i = ctx.global_id(0)\n    if i < params['n']:\n        gate = buffers['gate'][i]\n        buffers['out'][i] = gate / (1 + math.exp(-gate)) * buffers['value'][i]",
        "geglu_gate": "i = ctx.global_id(0)\n    if i < params['n']:\n        gate = buffers['gate'][i]\n        gelu = 0.5 * gate * (1 + math.tanh(math.sqrt(2 / math.pi) * (gate + 0.044715 * gate ** 3)))\n        buffers['out'][i] = gelu * buffers['value'][i]",
        "conv2d": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['rows'] and col < params['cols']:\n        total = 0.0\n        for filter_row in range(3):\n            for filter_col in range(3):\n                source_row = row + filter_row - 1\n                source_col = col + filter_col - 1\n                if 0 <= source_row < params['rows'] and 0 <= source_col < params['cols']:\n                    total += buffers['x'][source_row * params['cols'] + source_col] * buffers['filter'][filter_row * 3 + filter_col]\n        buffers['out'][row * params['cols'] + col] = total",
        "conv3d": "col, row, depth = ctx.global_id(0), ctx.global_id(1), ctx.global_id(2)\n    if depth < params['depth'] and row < params['rows'] and col < params['cols']:\n        total = 0.0\n        for filter_depth in range(3):\n            for filter_row in range(3):\n                for filter_col in range(3):\n                    source_depth = depth + filter_depth - 1\n                    source_row = row + filter_row - 1\n                    source_col = col + filter_col - 1\n                    if 0 <= source_depth < params['depth'] and 0 <= source_row < params['rows'] and 0 <= source_col < params['cols']:\n                        source = (source_depth * params['rows'] + source_row) * params['cols'] + source_col\n                        weight = (filter_depth * 3 + filter_row) * 3 + filter_col\n                        total += buffers['x'][source] * buffers['filter'][weight]\n        buffers['out'][(depth * params['rows'] + row) * params['cols'] + col] = total",
        "spmv": "row = ctx.global_id(0)\n    if row < params['rows']:\n        total = 0.0\n        for entry in range(buffers['row_ptr'][row], buffers['row_ptr'][row + 1]):\n            total += buffers['values'][entry] * buffers['vector'][buffers['col_idx'][entry]]\n        buffers['out'][row] = total",
        "cross_entropy": "row = ctx.global_id(0)\n    if row < params['rows']:\n        start = row * params['cols']\n        high = max(buffers['logits'][start + col] for col in range(params['cols']))\n        normalizer = sum(math.exp(buffers['logits'][start + col] - high) for col in range(params['cols']))\n        target = buffers['targets'][row]\n        buffers['out'][row] = -(buffers['logits'][start + target] - high - math.log(normalizer))",
        "mse": "i = ctx.global_id(0)\n    if i < params['n']:\n        error = buffers['prediction'][i] - buffers['target'][i]\n        ctx.atomic_add(buffers['out'], 0, error * error / params['n'])",
        "gaussian_blur2d": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['rows'] and col < params['cols']:\n        weights = [1, 2, 1, 2, 4, 2, 1, 2, 1]\n        total = 0.0\n        weight_sum = 0.0\n        for dr in range(-1, 2):\n            for dc in range(-1, 2):\n                source_row, source_col = row + dr, col + dc\n                if 0 <= source_row < params['rows'] and 0 <= source_col < params['cols']:\n                    weight = weights[(dr + 1) * 3 + dc + 1]\n                    total += weight * buffers['image'][source_row * params['cols'] + source_col]\n                    weight_sum += weight\n        buffers['out'][row * params['cols'] + col] = total / weight_sum",
        "batched_matmul": "col, row, batch = ctx.global_id(0), ctx.global_id(1), ctx.global_id(2)\n    if batch < params['batch'] and row < params['m'] and col < params['n']:\n        total = 0.0\n        for inner in range(params['k']):\n            total += buffers['a'][(batch * params['m'] + row) * params['k'] + inner] * buffers['b'][(batch * params['k'] + inner) * params['n'] + col]\n        buffers['out'][(batch * params['m'] + row) * params['n'] + col] = total",
        "fp16_batched_matmul": "col, row, batch = ctx.global_id(0), ctx.global_id(1), ctx.global_id(2)\n    if batch < params['batch'] and row < params['m'] and col < params['n']:\n        total = 0.0\n        for inner in range(params['k']):\n            total += buffers['a'][(batch * params['m'] + row) * params['k'] + inner] * buffers['b'][(batch * params['k'] + inner) * params['n'] + col]\n        buffers['out'][(batch * params['m'] + row) * params['n'] + col] = total",
        "int8_matmul": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['m'] and col < params['n']:\n        accumulator = 0\n        for inner in range(params['k']):\n            accumulator += buffers['a'][row * params['k'] + inner] * buffers['b'][inner * params['n'] + col]\n        buffers['out'][row * params['n'] + col] = accumulator * params['scale_a'] * params['scale_b']",
        "ols": "i = ctx.global_id(0)\n    if i == 0:\n        mean_x = sum(buffers['x'][j] for j in range(params['n'])) / params['n']\n        mean_y = sum(buffers['y'][j] for j in range(params['n'])) / params['n']\n        numerator = sum((buffers['x'][j] - mean_x) * (buffers['y'][j] - mean_y) for j in range(params['n']))\n        denominator = sum((buffers['x'][j] - mean_x) ** 2 for j in range(params['n']))\n        slope = numerator / denominator\n        buffers['out'][0] = slope\n        buffers['out'][1] = mean_y - slope * mean_x",
        "logistic": "row = ctx.global_id(0)\n    if row < params['rows']:\n        score = params['bias']\n        for col in range(params['cols']):\n            score += buffers['x'][row * params['cols'] + col] * buffers['weight'][col]\n        buffers['out'][row] = 1 / (1 + math.exp(-score))",
        "monte_carlo_integral": "i = ctx.global_id(0)\n    if i < params['n']:\n        contribution = buffers['values'][i] * (params['high'] - params['low']) / params['n']\n        ctx.atomic_add(buffers['out'], 0, contribution)",
        "matrix_power": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['n'] and col < params['n']:\n        n = params['n']\n        result = [1.0 if r == c else 0.0 for r in range(n) for c in range(n)]\n        for _ in range(params['exponent']):\n            next_result = [0.0] * (n * n)\n            for r in range(n):\n                for c in range(n):\n                    next_result[r * n + c] = sum(result[r * n + inner] * buffers['matrix'][inner * n + c] for inner in range(n))\n            result = next_result\n        buffers['out'][row * n + col] = result[row * n + col]",
        "nearest_neighbor": "query = ctx.global_id(0)\n    if query < params['queries_count']:\n        best = 0\n        best_distance = float('inf')\n        for reference in range(params['references_count']):\n            distance = 0.0\n            for feature in range(params['dim']):\n                delta = buffers['queries'][query * params['dim'] + feature] - buffers['references'][reference * params['dim'] + feature]\n                distance += delta * delta\n            if distance < best_distance:\n                best, best_distance = reference, distance\n        buffers['out'][query] = best",
        "batchnorm": "col = ctx.global_id(0)\n    if col < params['cols']:\n        mean = sum(buffers['x'][row * params['cols'] + col] for row in range(params['rows'])) / params['rows']\n        variance = sum((buffers['x'][row * params['cols'] + col] - mean) ** 2 for row in range(params['rows'])) / params['rows']\n        scale = math.sqrt(variance + params['eps'])\n        for row in range(params['rows']):\n            index = row * params['cols'] + col\n            buffers['out'][index] = (buffers['x'][index] - mean) / scale * buffers['gamma'][col] + buffers['beta'][col]",
        "count2d": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['rows'] and col < params['cols']:\n        if buffers['x'][row * params['cols'] + col] == params['target']:\n            ctx.atomic_add(buffers['out'], 0, 1)",
        "count3d": "col, row, depth = ctx.global_id(0), ctx.global_id(1), ctx.global_id(2)\n    if depth < params['depth'] and row < params['rows'] and col < params['cols']:\n        if buffers['x'][(depth * params['rows'] + row) * params['cols'] + col] == params['target']:\n            ctx.atomic_add(buffers['out'], 0, 1)",
        "subarray1d": "i = ctx.global_id(0)\n    if i == 0:\n        buffers['out'][0] = sum(buffers['x'][j] for j in range(params['start'], params['end']))",
        "subarray2d": "i = ctx.global_id(0)\n    if i == 0:\n        total = 0\n        for row in range(params['row0'], params['row1']):\n            for col in range(params['col0'], params['col1']):\n                total += buffers['x'][row * params['cols'] + col]\n        buffers['out'][0] = total",
        "subarray3d": "i = ctx.global_id(0)\n    if i == 0:\n        total = 0\n        for depth in range(params['z0'], params['z1']):\n            for row in range(params['row0'], params['row1']):\n                for col in range(params['col0'], params['col1']):\n                    total += buffers['x'][(depth * params['rows'] + row) * params['cols'] + col]\n        buffers['out'][0] = total",
        "max_window_sum": "start = ctx.global_id(0)\n    if start + params['width'] <= params['n']:\n        total = sum(buffers['x'][start + offset] for offset in range(params['width']))\n        ctx.atomic_max(buffers['out'], 0, total)",
        "alibi_attention": "feature, query = ctx.global_id(0), ctx.global_id(1)\n    if query < params['seq'] and feature < params['dim']:\n        scores = []\n        for key in range(query + 1):\n            score = sum(buffers['q'][query * params['dim'] + d] * buffers['k'][key * params['dim'] + d] for d in range(params['dim'])) / math.sqrt(params['dim'])\n            scores.append(score - params['slope'] * (query - key))\n        high = max(scores)\n        weights = [math.exp(score - high) for score in scores]\n        total = sum(weights)\n        buffers['out'][query * params['dim'] + feature] = sum(weights[key] / total * buffers['v'][key * params['dim'] + feature] for key in range(query + 1))",
        "fp16_dot": "i = ctx.global_id(0)\n    if i < params['n']:\n        ctx.atomic_add(buffers['out'], 0, buffers['a'][i] * buffers['b'][i])",
        "top_p": "i = ctx.global_id(0)\n    if i < params['n']:\n        order = sorted(range(params['n']), key=lambda j: (-buffers['probabilities'][j], j))\n        retained = set()\n        total = 0.0\n        for index in order:\n            retained.add(index)\n            total += buffers['probabilities'][index]\n            if total >= params['threshold']:\n                break\n        buffers['out'][i] = buffers['probabilities'][i] if i in retained else 0.0",
        "rope": "pair, position = ctx.global_id(0), ctx.global_id(1)\n    if position < params['seq'] and 2 * pair + 1 < params['dim']:\n        angle = position / (10000 ** (2 * pair / params['dim']))\n        cosine, sine = math.cos(angle), math.sin(angle)\n        index = position * params['dim'] + 2 * pair\n        left, right = buffers['x'][index], buffers['x'][index + 1]\n        buffers['out'][index] = left * cosine - right * sine\n        buffers['out'][index + 1] = left * sine + right * cosine",
        "dequant": "i = ctx.global_id(0)\n    if i < params['n']:\n        group = i // params['group_size']\n        buffers['out'][i] = (buffers['values'][i] - buffers['zeros'][group]) * buffers['scales'][group]",
        "moe_topk": "token = ctx.global_id(0)\n    if token < params['tokens']:\n        start = token * params['experts']\n        selected = sorted(range(params['experts']), key=lambda expert: (-buffers['scores'][start + expert], expert))[:params['topk']]\n        high = max(buffers['scores'][start + expert] for expert in selected)\n        weights = [math.exp(buffers['scores'][start + expert] - high) for expert in selected]\n        total = sum(weights)\n        for rank, expert in enumerate(selected):\n            buffers['indices'][token * params['topk'] + rank] = expert\n            buffers['weights'][token * params['topk'] + rank] = weights[rank] / total",
        "segmented_scan": "i = ctx.global_id(0)\n    if i < params['n']:\n        begin = i\n        while begin > 0 and not buffers['starts'][begin]:\n            begin -= 1\n        buffers['out'][i] = sum(buffers['values'][j] for j in range(begin, i))",
        "parallel_merge": "i = ctx.global_id(0)\n    if i < params['m'] + params['n']:\n        buffers['out'][i] = sorted(list(buffers['a']) + list(buffers['b']))[i]",
    }
    bodies.update({
        "spmm": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['rows'] and col < params['cols']:\n        total = 0.0\n        for entry in range(buffers['row_ptr'][row], buffers['row_ptr'][row + 1]):\n            total += buffers['values'][entry] * buffers['dense'][buffers['col_idx'][entry] * params['cols'] + col]\n        buffers['out'][row * params['cols'] + col] = total",
        "digit_adder": "i = ctx.global_id(0)\n    if i == 0:\n        carry = 0\n        for digit in range(params['n']):\n            total = buffers['a'][digit] + buffers['b'][digit] + carry\n            buffers['out'][digit] = total % 10\n            carry = total // 10\n        buffers['out'][params['n']] = carry",
        "dft2d": "v, u = ctx.global_id(0), ctx.global_id(1)\n    if u < params['rows'] and v < params['cols']:\n        out_real = 0.0\n        out_imag = 0.0\n        for x in range(params['rows']):\n            for y in range(params['cols']):\n                angle = -2 * math.pi * (u * x / params['rows'] + v * y / params['cols'])\n                cosine, sine = math.cos(angle), math.sin(angle)\n                index = x * params['cols'] + y\n                out_real += buffers['real'][index] * cosine - buffers['imag'][index] * sine\n                out_imag += buffers['real'][index] * sine + buffers['imag'][index] * cosine\n        output = u * params['cols'] + v\n        buffers['out_real'][output] = out_real\n        buffers['out_imag'][output] = out_imag",
        "gqa": "feature, query, head = ctx.global_id(0), ctx.global_id(1), ctx.global_id(2)\n    if head < params['heads'] and query < params['seq'] and feature < params['dim']:\n        kv_head = head // params['group']\n        scores = []\n        for key in range(params['seq']):\n            score = 0.0\n            for d in range(params['dim']):\n                score += buffers['q'][(head * params['seq'] + query) * params['dim'] + d] * buffers['k'][(kv_head * params['seq'] + key) * params['dim'] + d]\n            scores.append(score / math.sqrt(params['dim']))\n        high = max(scores)\n        weights = [math.exp(score - high) for score in scores]\n        total = sum(weights)\n        value = sum(weights[key] / total * buffers['v'][(kv_head * params['seq'] + key) * params['dim'] + feature] for key in range(params['seq']))\n        buffers['out'][(head * params['seq'] + query) * params['dim'] + feature] = value",
        "int4_matmul": "col, row = ctx.global_id(0), ctx.global_id(1)\n    if row < params['m'] and col < params['n']:\n        total = 0.0\n        for inner in range(params['k']):\n            weight_index = inner * params['n'] + col\n            byte = buffers['packed'][weight_index // 2]\n            nibble = (byte >> (4 * (weight_index % 2))) & 0xF\n            weight = nibble - 16 if nibble >= 8 else nibble\n            total += buffers['activations'][row * params['k'] + inner] * weight\n        buffers['out'][row * params['n'] + col] = total * params['scale']",
        "linear_recurrence": "batch = ctx.global_id(0)\n    if batch < params['batch']:\n        state = 0.0\n        for step in range(params['length']):\n            index = batch * params['length'] + step\n            state = buffers['a'][index] * state + buffers['x'][index]\n            buffers['out'][index] = state",
        "fused_residual_rms": "row = ctx.global_id(0)\n    if row < params['rows']:\n        start = row * params['cols']\n        values = [buffers['x'][start + col] + buffers['residual'][start + col] for col in range(params['cols'])]\n        rms = math.sqrt(sum(value * value for value in values) / params['cols'] + params['eps'])\n        for col in range(params['cols']):\n            buffers['out'][start + col] = values[col] / rms",
        "swiglu_mlp": "output, batch = ctx.global_id(0), ctx.global_id(1)\n    if batch < params['batch'] and output < params['model']:\n        hidden_values = []\n        for hidden in range(params['hidden']):\n            gate = sum(buffers['x'][batch * params['model'] + d] * buffers['gate'][hidden * params['model'] + d] for d in range(params['model']))\n            up = sum(buffers['x'][batch * params['model'] + d] * buffers['up'][hidden * params['model'] + d] for d in range(params['model']))\n            hidden_values.append(gate / (1 + math.exp(-gate)) * up)\n        buffers['out'][batch * params['model'] + output] = sum(hidden_values[hidden] * buffers['down'][output * params['hidden'] + hidden] for hidden in range(params['hidden']))",
        "lora": "output, batch = ctx.global_id(0), ctx.global_id(1)\n    if batch < params['batch'] and output < params['outputs']:\n        base = sum(buffers['x'][batch * params['inputs'] + feature] * buffers['base'][output * params['inputs'] + feature] for feature in range(params['inputs']))\n        adapter = 0.0\n        for rank in range(params['rank']):\n            low = sum(buffers['x'][batch * params['inputs'] + feature] * buffers['a'][rank * params['inputs'] + feature] for feature in range(params['inputs']))\n            adapter += low * buffers['b'][output * params['rank'] + rank]\n        buffers['out'][batch * params['outputs'] + output] = base + params['alpha'] / params['rank'] * adapter",
        "speculative_verify": "i = ctx.global_id(0)\n    if i < params['n']:\n        ratio = min(1.0, buffers['target'][i] / buffers['draft'][i])\n        buffers['out'][i] = 1 if buffers['uniform'][i] < ratio else 0",
        "depthwise_causal": "channel, step, batch = ctx.global_id(0), ctx.global_id(1), ctx.global_id(2)\n    if batch < params['batch'] and step < params['length'] and channel < params['channels']:\n        total = 0.0\n        for offset in range(params['width']):\n            source = step - (params['width'] - 1 - offset)\n            if source >= 0:\n                total += buffers['x'][(batch * params['length'] + source) * params['channels'] + channel] * buffers['kernel'][channel * params['width'] + offset]\n        buffers['out'][(batch * params['length'] + step) * params['channels'] + channel] = total",
        "decaying_attention": "feature, query = ctx.global_id(0), ctx.global_id(1)\n    if query < params['seq'] and feature < params['dim']:\n        scores = []\n        for key in range(query + 1):\n            score = sum(buffers['q'][query * params['dim'] + d] * buffers['k'][key * params['dim'] + d] for d in range(params['dim'])) / math.sqrt(params['dim'])\n            scores.append(score - params['decay'] * (query - key))\n        high = max(scores)\n        weights = [math.exp(score - high) for score in scores]\n        total = sum(weights)\n        buffers['out'][query * params['dim'] + feature] = sum(weights[key] / total * buffers['v'][key * params['dim'] + feature] for key in range(query + 1))",
        "attention_sinks": "feature, query = ctx.global_id(0), ctx.global_id(1)\n    if query < params['seq'] and feature < params['dim']:\n        keys = sorted(set(range(min(params['sink_count'], params['seq']))) | set(range(max(0, query - params['window'] + 1), query + 1)))\n        scores = [sum(buffers['q'][query * params['dim'] + d] * buffers['k'][key * params['dim'] + d] for d in range(params['dim'])) / math.sqrt(params['dim']) for key in keys]\n        high = max(scores)\n        weights = [math.exp(score - high) for score in scores]\n        total = sum(weights)\n        buffers['out'][query * params['dim'] + feature] = sum(weights[position] / total * buffers['v'][key * params['dim'] + feature] for position, key in enumerate(keys))",
        "ssm_scan": "batch = ctx.global_id(0)\n    if batch < params['batch']:\n        state = 0.0\n        for step in range(params['length']):\n            index = batch * params['length'] + step\n            transition = math.exp(-buffers['delta'][index])\n            state = transition * state + (1 - transition) * buffers['x'][index]\n            buffers['out'][index] = state",
        "int8_kv_attention": "feature = ctx.global_id(0)\n    if feature < params['dim']:\n        scores = []\n        for key in range(params['seq']):\n            score = sum(buffers['query'][d] * buffers['keys'][key * params['dim'] + d] * params['key_scale'] for d in range(params['dim'])) / math.sqrt(params['dim'])\n            scores.append(score)\n        high = max(scores)\n        weights = [math.exp(score - high) for score in scores]\n        total = sum(weights)\n        buffers['out'][feature] = sum(weights[key] / total * buffers['values'][key * params['dim'] + feature] * params['value_scale'] for key in range(params['seq']))",
        "group_norm": "group, batch = ctx.global_id(0), ctx.global_id(1)\n    if batch < params['batch'] and group < params['groups']:\n        channels_per_group = params['channels'] // params['groups']\n        indices = []\n        for channel in range(group * channels_per_group, (group + 1) * channels_per_group):\n            for position in range(params['spatial']):\n                indices.append((batch * params['channels'] + channel) * params['spatial'] + position)\n        mean = sum(buffers['x'][index] for index in indices) / len(indices)\n        variance = sum((buffers['x'][index] - mean) ** 2 for index in indices) / len(indices)\n        for index in indices:\n            channel = (index // params['spatial']) % params['channels']\n            buffers['out'][index] = (buffers['x'][index] - mean) / math.sqrt(variance + params['eps']) * buffers['gamma'][channel] + buffers['beta'][channel]",
        "ppo": "i = ctx.global_id(0)\n    if i < params['n']:\n        ratio = math.exp(buffers['new_logp'][i] - buffers['old_logp'][i])\n        clipped = min(max(ratio, 1 - params['clip']), 1 + params['clip'])\n        objective = min(ratio * buffers['advantages'][i], clipped * buffers['advantages'][i])\n        ctx.atomic_add(buffers['out'], 0, -objective / params['n'])",
        "dpo": "i = ctx.global_id(0)\n    if i < params['n']:\n        margin = (buffers['chosen'][i] - buffers['rejected'][i]) - (buffers['ref_chosen'][i] - buffers['ref_rejected'][i])\n        buffers['out'][i] = math.log1p(math.exp(-params['beta'] * margin))",
        "grpo": "group = ctx.global_id(0)\n    if group < params['groups']:\n        start = group * params['width']\n        mean = sum(buffers['rewards'][start + i] for i in range(params['width'])) / params['width']\n        variance = sum((buffers['rewards'][start + i] - mean) ** 2 for i in range(params['width'])) / params['width']\n        scale = math.sqrt(variance + params['eps'])\n        for i in range(params['width']):\n            index = start + i\n            ratio = math.exp(buffers['new_logp'][index] - buffers['old_logp'][index])\n            buffers['out'][index] = -ratio * (buffers['rewards'][index] - mean) / scale",
        "gae": "batch = ctx.global_id(0)\n    if batch < params['batch']:\n        advantage = 0.0\n        for step in reversed(range(params['length'])):\n            reward_index = batch * params['length'] + step\n            value_index = batch * (params['length'] + 1) + step\n            delta = buffers['rewards'][reward_index] + params['gamma'] * buffers['values'][value_index + 1] - buffers['values'][value_index]\n            advantage = delta + params['gamma'] * params['lam'] * advantage\n            buffers['out'][reward_index] = advantage",
        "attention_backward": "feature, key = ctx.global_id(0), ctx.global_id(1)\n    if key < params['keys'] and feature < params['dim']:\n        gradient = 0.0\n        for query in range(params['queries']):\n            gradient += buffers['probabilities'][query * params['keys'] + key] * buffers['grad_out'][query * params['dim'] + feature]\n        buffers['grad_value'][key * params['dim'] + feature] = gradient",
    })
    attention_body = "feature, query, head = ctx.global_id(0), ctx.global_id(1), ctx.global_id(2)\n    if head < params['heads'] and query < params['queries'] and feature < params['dim']:\n        scores = []\n        for key in range(params['keys']):\n            score = 0.0\n            for d in range(params['dim']):\n                score += buffers['q'][(head * params['queries'] + query) * params['dim'] + d] * buffers['k'][(head * params['keys'] + key) * params['dim'] + d]\n            scores.append(score / math.sqrt(params['dim']))\n        high = max(scores)\n        weights = [math.exp(score - high) for score in scores]\n        total = sum(weights)\n        value = sum(weights[key] / total * buffers['v'][(head * params['keys'] + key) * params['dim'] + feature] for key in range(params['keys']))\n        buffers['out'][(head * params['queries'] + query) * params['dim'] + feature] = value"
    bodies.update({
        "mha": attention_body,
        "mhca": attention_body,
        "boids": "i = ctx.global_id(0)\n    if i < params['n']:\n        x, y = buffers['positions'][2 * i], buffers['positions'][2 * i + 1]\n        vx, vy = buffers['velocities'][2 * i], buffers['velocities'][2 * i + 1]\n        neighbors = []\n        for other in range(params['n']):\n            if other == i:\n                continue\n            dx = buffers['positions'][2 * other] - x\n            dy = buffers['positions'][2 * other + 1] - y\n            if dx * dx + dy * dy <= params['radius'] ** 2:\n                neighbors.append(other)\n        if neighbors:\n            center_x = sum(buffers['positions'][2 * other] for other in neighbors) / len(neighbors)\n            center_y = sum(buffers['positions'][2 * other + 1] for other in neighbors) / len(neighbors)\n            align_x = sum(buffers['velocities'][2 * other] for other in neighbors) / len(neighbors)\n            align_y = sum(buffers['velocities'][2 * other + 1] for other in neighbors) / len(neighbors)\n            separation_x = sum(x - buffers['positions'][2 * other] for other in neighbors)\n            separation_y = sum(y - buffers['positions'][2 * other + 1] for other in neighbors)\n            vx += 0.1 * (center_x - x) + 0.1 * (align_x - vx) + 0.05 * separation_x\n            vy += 0.1 * (center_y - y) + 0.1 * (align_y - vy) + 0.05 * separation_y\n        buffers['out'][2 * i] = vx\n        buffers['out'][2 * i + 1] = vy",
        "radix_sort": "i = ctx.global_id(0)\n    if i < params['n']:\n        buffers['out'][i] = sorted(buffers['x'])[i]",
        "fft1d": "frequency = ctx.global_id(0)\n    if frequency < params['n']:\n        out_real = 0.0\n        out_imag = 0.0\n        for sample in range(params['n']):\n            angle = -2 * math.pi * frequency * sample / params['n']\n            cosine, sine = math.cos(angle), math.sin(angle)\n            out_real += buffers['real'][sample] * cosine - buffers['imag'][sample] * sine\n            out_imag += buffers['real'][sample] * sine + buffers['imag'][sample] * cosine\n        buffers['out_real'][frequency] = out_real\n        buffers['out_imag'][frequency] = out_imag",
        "bfs_grid": "i = ctx.global_id(0)\n    if i == 0:\n        total = params['rows'] * params['cols']\n        distances = [params['infinity']] * total\n        distances[params['source']] = 0\n        queue = [params['source']]\n        for current in queue:\n            row, col = divmod(current, params['cols'])\n            for next_row, next_col in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):\n                if 0 <= next_row < params['rows'] and 0 <= next_col < params['cols']:\n                    target = next_row * params['cols'] + next_col\n                    if not buffers['grid'][target] and distances[target] == params['infinity']:\n                        distances[target] = distances[current] + 1\n                        queue.append(target)\n        for index in range(total):\n            buffers['distances'][index] = distances[index]",
        "linear_attention": "feature, query = ctx.global_id(0), ctx.global_id(1)\n    if query < params['seq'] and feature < params['value_dim']:\n        qphi = [max(buffers['q'][query * params['dim'] + d], 0.0) + 1.0 for d in range(params['dim'])]\n        scores = []\n        for key in range(params['seq']):\n            scores.append(sum(qphi[d] * (max(buffers['k'][key * params['dim'] + d], 0.0) + 1.0) for d in range(params['dim'])))\n        denominator = sum(scores)\n        buffers['out'][query * params['value_dim'] + feature] = sum(scores[key] / denominator * buffers['v'][key * params['value_dim'] + feature] for key in range(params['seq']))",
        "apsp": "i = ctx.global_id(0)\n    if i == 0:\n        n = params['n']\n        distances = [buffers['weights'][index] for index in range(n * n)]\n        for middle in range(n):\n            for source in range(n):\n                for target in range(n):\n                    index = source * n + target\n                    distances[index] = min(distances[index], distances[source * n + middle] + distances[middle * n + target])\n        for index in range(n * n):\n            buffers['out'][index] = distances[index]",
        "gpt2_block": "row = ctx.global_id(0)\n    if row < params['rows']:\n        start, dim = row * params['dim'], params['dim']\n        values = [buffers['x'][start + d] for d in range(dim)]\n        mean = sum(values) / dim\n        variance = sum((value - mean) ** 2 for value in values) / dim\n        normalized = [(value - mean) / math.sqrt(variance + params['eps']) for value in values]\n        mixed = [values[output] + sum(normalized[d] * buffers['mix'][output * dim + d] for d in range(dim)) for output in range(dim)]\n        activated = [0.5 * value * (1 + math.tanh(math.sqrt(2 / math.pi) * (value + 0.044715 * value ** 3))) for value in mixed]\n        for output in range(dim):\n            buffers['out'][start + output] = mixed[output] + sum(activated[d] * buffers['ff'][output * dim + d] for d in range(dim))",
        "llama_block": "row = ctx.global_id(0)\n    if row < params['rows']:\n        start, dim = row * params['dim'], params['dim']\n        values = [buffers['x'][start + d] for d in range(dim)]\n        rms = math.sqrt(sum(value * value for value in values) / dim + params['eps'])\n        normalized = [value / rms for value in values]\n        mixed = [values[output] + sum(normalized[d] * buffers['mix'][output * dim + d] for d in range(dim)) for output in range(dim)]\n        activated = [value / (1 + math.exp(-value)) * value for value in mixed]\n        for output in range(dim):\n            buffers['out'][start + output] = mixed[output] + sum(activated[d] * buffers['ff'][output * dim + d] for d in range(dim))",
    })
    return bodies.get(operation)
