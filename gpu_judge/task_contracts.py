"""Exact, learner-facing computation contracts for every GPU challenge.

The short catalog summaries are useful labels, but they are not sufficient as
problem specifications.  These rules name the required indices, layouts, and
formulas so a learner can understand the expected output without opening the
model solution.
"""

from __future__ import annotations

from collections.abc import Iterable
import re


COMPUTATION_RULES: dict[str, tuple[str, ...]] = {
    # Elementwise and image kernels.
    "copy": ("For every `0 <= i < n`, write `out[i] = x[i]`.",),
    "add": ("For every `0 <= i < n`, write `out[i] = a[i] + b[i]`.",),
    "sub": ("For every `0 <= i < n`, write `out[i] = a[i] - b[i]`.",),
    "mul": ("For every `0 <= i < n`, write `out[i] = a[i] * b[i]`.",),
    "saxpy": ("For every `0 <= i < n`, write `out[i] = alpha * a[i] + b[i]`.",),
    "relu": ("For every `0 <= i < n`, write `out[i] = max(x[i], 0)`.",),
    "leaky_relu": (
        "For every `0 <= i < n`, write `out[i] = x[i]` when `x[i] >= 0`; otherwise write `out[i] = slope * x[i]`.",
    ),
    "sigmoid": ("For every `0 <= i < n`, write `out[i] = 1 / (1 + exp(-x[i]))` using a numerically stable branch.",),
    "silu": ("For every `0 <= i < n`, write `out[i] = x[i] / (1 + exp(-x[i]))`.",),
    "tanh": ("For every `0 <= i < n`, write `out[i] = tanh(x[i])`.",),
    "gelu": (
        "For every `0 <= i < n`, use the tanh approximation `out[i] = 0.5 * x[i] * (1 + tanh(sqrt(2/pi) * (x[i] + 0.044715 * x[i]^3)))`.",
    ),
    "clamp": ("For every `0 <= i < n`, write `out[i] = min(max(x[i], low), high)`.",),
    "threshold": ("For every `0 <= i < n`, write `out[i] = 1` when `x[i] >= threshold`, and `0` otherwise.",),
    "invert": ("For every `0 <= i < n`, treat `x[i]` as an 8-bit channel and write `out[i] = 255 - x[i]`.",),
    "grayscale": (
        "The flat `rgb` buffer stores `pixels` triples in `R, G, B` order.",
        "For pixel `p`, write `out[p] = 0.299 * R + 0.587 * G + 0.114 * B`.",
    ),
    # Indexing, matrices, reductions, and scans.
    "reverse": ("For every `0 <= i < n`, write `out[i] = x[n - 1 - i]`.",),
    "interleave": (
        "For every `0 <= i < n`, write `out[2*i] = a[i]` and `out[2*i + 1] = b[i]`; the output therefore has `2*n` elements.",
    ),
    "matrix_add": (
        "`a`, `b`, and `out` are $\\mathrm{rows} \\times \\mathrm{cols}$ row-major matrices.",
        "For every `(row, col)`, write `out[row, col] = a[row, col] + b[row, col]`.",
    ),
    "transpose": (
        "`x` is a $\\mathrm{rows} \\times \\mathrm{cols}$ row-major matrix and `out` is $\\mathrm{cols} \\times \\mathrm{rows}$.",
        "For every `(row, col)`, write `out[col, row] = x[row, col]`.",
    ),
    "matvec": (
        "`matrix` is $\\mathrm{rows} \\times \\mathrm{cols}$, `vector` has `cols` values, and `out` has `rows` values.",
        "For every row `r`, write `out[r] = sum(matrix[r, c] * vector[c] for c = 0..cols-1)`.",
    ),
    "matmul": (
        "`a` has logical shape $m \\times k$, `b` has logical shape $k \\times n$, and `out` has logical shape $m \\times n$; all matrices use row-major storage.",
        "For every output coordinate $(r, c)$, compute $\\mathrm{out}_{r,c} = \\sum_{t=0}^{k-1} a_{r,t} b_{t,c}$.",
    ),
    "reduce_sum": ("Write the scalar `out[0] = sum(x[i] for i = 0..n-1)` without losing concurrent updates.",),
    "reduce_max": ("Write the scalar `out[0] = max(x[i] for i = 0..n-1)` without losing concurrent updates.",),
    "dot": ("Write the scalar `out[0] = sum(a[i] * b[i] for i = 0..n-1)`.",),
    "histogram": (
        "`x` contains `n` integer bin indices in `[0, bins)` and `out` has `bins` counters.",
        "For every bin `j`, write `out[j] = count(i where x[i] == j)`.",
    ),
    "count": ("Write `out[0] = count(i where 0 <= i < n and x[i] == target)`.",),
    "inclusive_scan": ("For every `0 <= i < n`, write `out[i] = x[0] + x[1] + ... + x[i]`.",),
    "exclusive_scan": ("For every `0 <= i < n`, write `out[i] = x[0] + ... + x[i-1]`, with `out[0] = 0`.",),
    "compact": (
        "Keep only values `x[i] > 0`, preserving their original order in the front of `out`.",
        "Write the number of retained values to `count[0]`; values in `out` after that prefix are ignored.",
    ),
    "sort": ("Write all `n` values from `x` to `out` in nondecreasing order, preserving duplicates.",),
    "topk": ("Write the largest `k` values from `x` to `out[0:k]` in descending order, preserving duplicates.",),
    # Stencils and ML kernels.
    "conv1d": (
        "`filter` contains three taps. For each `i`, compute `out[i] = sum(x[i + t - 1] * filter[t] for t = 0..2)`.",
        "Treat every `x` index outside `[0, n)` as zero.",
    ),
    "blur1d": (
        "`filter` is the supplied three-tap blur kernel. For each `i`, compute `out[i] = sum(x[i + t - 1] * filter[t] for t = 0..2)`.",
        "Treat every `x` index outside `[0, n)` as zero; do not renormalize the edge taps.",
    ),
    "jacobi2d": (
        "`x` and `out` are $\\mathrm{rows} \\times \\mathrm{cols}$ row-major grids. Copy boundary cells unchanged.",
        "For each interior cell, write the average of its north, south, west, and east neighbors to `out`.",
    ),
    "maxpool2d": (
        "Map each output cell `(r, c)` to the non-overlapping input window with rows `2*r..2*r+1` and columns `2*c..2*c+1`.",
        "Write the maximum of those four values to `out[r, c]`.",
    ),
    "softmax": (
        "Treat `x` as `rows` independent rows of `cols` logits.",
        "For each row, subtract its maximum, exponentiate, and write `out[r, c] = exp(x[r, c] - row_max) / sum_j exp(x[r, j] - row_max)`.",
    ),
    "layernorm": (
        "For each row, compute the population mean and variance across its `cols` values.",
        "Write `out[r, c] = (x[r, c] - mean_r) / sqrt(variance_r + eps)`.",
    ),
    "rmsnorm": (
        "For each row, compute `rms_r = sqrt(sum_c x[r, c]^2 / cols + eps)`.",
        "Write `out[r, c] = x[r, c] / rms_r`.",
    ),
    "embedding": (
        "`table` is a $\\mathrm{vocab} \\times \\mathrm{dim}$ row-major embedding table and `tokens` contains `tokens_count` integer row indices.",
        "For every token position `t` and feature `d`, write `out[t, d] = table[tokens[t], d]`.",
    ),
    "attention": (
        "`q` and `k` contain `seq` vectors of width `dim`; `v` contains `seq` vectors of width `value_dim`.",
        "For each query, softmax all scaled scores `dot(q[query], k[key]) / sqrt(dim)`, then write the weighted sum of the corresponding `v` rows to `out`.",
    ),
    "causal_attention": (
        "For query position `q`, score only key positions `0..q` with `dot(q[q], k[key]) / sqrt(dim)`.",
        "Softmax those scores and write their weighted sum of `v` rows to `out[q]`; future keys must not contribute.",
    ),
    "sliding_attention": (
        "For query position `q`, score keys from `max(0, q-window)` through `min(seq-1, q+window)`.",
        "Softmax the scaled dot-product scores and write the weighted sum of the selected `v` rows to `out[q]`.",
    ),
    # Simulation and graphs.
    "monte_carlo": (
        "`points` stores `n` two-dimensional `(x, y)` pairs.",
        "Write `out[0]` as the number of points satisfying `x*x + y*y <= 1`.",
    ),
    "kmeans": (
        "`points` and `centers` store row-major vectors of width `dim`.",
        "For each point, write the index of the center with the smallest squared Euclidean distance to `out`; break equal distances in favor of the smaller center index.",
    ),
    "nbody": (
        "`positions` stores `(x, y)` pairs for `bodies` unit-mass bodies.",
        "For each body, sum `(dx, dy) * (dx^2 + dy^2 + softening^2)^(-3/2)` over every other body and store the resulting `(ax, ay)` pair in `out`.",
    ),
    "bfs": (
        "`edges` stores directed `(source, target)` pairs and `previous` stores distances from the preceding BFS frontier.",
        "Initialize `distances` from its supplied values, then for each reachable edge apply `distances[target] = min(distances[target], previous[source] + 1)`.",
    ),
    # Extended easy and medium kernels.
    "iterated_hash": (
        "For each seed, repeat `value = (value * 1664525 + 1013904223) mod 2^32` exactly `rounds` times and write the final unsigned value to `out`.",
    ),
    "affine_projection": (
        "`x` is $\\mathrm{batch} \\times \\mathrm{inputs}$, `weight` is $\\mathrm{outputs} \\times \\mathrm{inputs}$, and `bias` has `outputs` values.",
        "Write `out[b, o] = bias[o] + sum(x[b, i] * weight[o, i] for i = 0..inputs-1)`.",
    ),
    "swiglu_gate": ("For every `i`, write `out[i] = (gate[i] / (1 + exp(-gate[i]))) * value[i]`.",),
    "geglu_gate": (
        "Apply the tanh GELU approximation to each `gate[i]`, then write `out[i] = GELU(gate[i]) * value[i]`.",
    ),
    "conv2d": (
        "`x` is a $\\mathrm{rows} \\times \\mathrm{cols}$ image and `filter` is a $3 \\times 3$ kernel, both row-major.",
        "For each output cell, multiply the centered $3 \\times 3$ neighborhood by `filter` and sum it, treating samples outside the image as zero.",
    ),
    "conv3d": (
        "`x` is a $\\mathrm{depth} \\times \\mathrm{rows} \\times \\mathrm{cols}$ volume and `filter` is a $3 \\times 3 \\times 3$ kernel.",
        "For each output voxel, sum the centered elementwise products and treat samples outside the volume as zero.",
    ),
    "spmv": (
        "`row_ptr`, `col_idx`, and `values` encode a CSR matrix with `rows` rows.",
        "For each row `r`, write `out[r] = sum(values[e] * vector[col_idx[e]] for e = row_ptr[r]..row_ptr[r+1]-1)`.",
    ),
    "cross_entropy": (
        "`logits` is $\\mathrm{rows} \\times \\mathrm{cols}$ and `targets[r]` is the correct class for row `r`.",
        "Write `out[r] = -log(softmax(logits[r])[targets[r]])`, using a row maximum to keep the calculation stable.",
    ),
    "mse": ("Write the scalar `out[0] = sum((prediction[i] - target[i])^2 for i = 0..n-1) / n`.",),
    "gaussian_blur2d": (
        "For each image cell, use the centered weights `[[1,2,1],[2,4,2],[1,2,1]]`.",
        "Include only in-bounds neighbors and divide their weighted sum by the sum of the included weights.",
    ),
    "batched_matmul": (
        "`a` stores `batch` matrices of shape $m \\times k$, `b` stores `batch` matrices of shape $k \\times n$, and `out` stores `batch` matrices of shape $m \\times n$.",
        "For every batch `z`, compute `out[z] = a[z] @ b[z]` in row-major order.",
    ),
    "fp16_batched_matmul": (
        "Treat the supplied `a` and `b` values as already rounded half-precision inputs, but accumulate each dot product in full precision.",
        "For every batch `z`, compute the row-major matrix product `out[z] = a[z] @ b[z]`.",
    ),
    "int8_matmul": (
        "`a` is an $m \\times k$ signed INT8 matrix and `b` is a $k \\times n$ signed INT8 matrix.",
        "Accumulate each dot product as an integer, then write `out[row, col] = accumulator * scale_a * scale_b`.",
    ),
    "ols": (
        "Fit `y = slope*x + intercept` to the `n` paired samples using ordinary least squares.",
        "Write `slope` to `out[0]` and `intercept = mean(y) - slope*mean(x)` to `out[1]`.",
    ),
    "logistic": (
        "`x` is a $\\mathrm{rows} \\times \\mathrm{cols}$ feature matrix and `weight` has `cols` values.",
        "For each row, write `out[r] = 1 / (1 + exp(-(bias + sum(x[r,c] * weight[c]))))`.",
    ),
    "monte_carlo_integral": (
        "`values` contains `n` function samples over `[low, high]`.",
        "Write `out[0] = (high - low) * sum(values[i]) / n`.",
    ),
    "matrix_power": (
        "`matrix` is an $n \\times n$ row-major matrix and `exponent` is a nonnegative integer.",
        "Compute $\\mathrm{out} = \\mathrm{matrix}^{\\mathrm{exponent}}$; exponent zero must produce the identity matrix $I_n$.",
    ),
    "nearest_neighbor": (
        "`queries` and `references` store row-major points of width `dim`.",
        "For every query, write the index of the reference with minimum squared Euclidean distance; resolve ties by the smaller reference index.",
    ),
    "batchnorm": (
        "For each feature column, compute the population mean and variance across all `rows`.",
        "Write `out[r,c] = (x[r,c] - mean_c) / sqrt(variance_c + eps) * gamma[c] + beta[c]`.",
    ),
    "count2d": ("Write `out[0]` as the number of entries equal to `target` in the $\\mathrm{rows} \\times \\mathrm{cols}$ row-major grid `x`.",),
    "count3d": ("Write `out[0]` as the number of entries equal to `target` in the $\\mathrm{depth} \\times \\mathrm{rows} \\times \\mathrm{cols}$ volume `x`.",),
    "subarray1d": ("Write `out[0] = sum(x[i] for start <= i < end)`; the interval is half-open.",),
    "subarray2d": (
        "`x` is a $\\mathrm{rows} \\times \\mathrm{cols}$ row-major matrix. Write `out[0]` as the sum over rows `[row0, row1)` and columns `[col0, col1)`.",
    ),
    "subarray3d": (
        "`x` is a $\\mathrm{depth} \\times \\mathrm{rows} \\times \\mathrm{cols}$ volume. Write `out[0]` as the sum over depths `[z0, z1)`, rows `[row0, row1)`, and columns `[col0, col1)`.",
    ),
    "max_window_sum": (
        "For every valid start `s`, form the sum of `x[s:s+width]`.",
        "Write the largest of these contiguous fixed-width sums to `out[0]`.",
    ),
    "alibi_attention": (
        "For query `q`, score each causal key `k <= q` as `dot(q[q], k[k]) / sqrt(dim) - slope * (q-k)`.",
        "Softmax those scores and write the weighted sum of the corresponding `v` rows to `out[q]`.",
    ),
    "fp16_dot": (
        "Treat `a` and `b` as already rounded half-precision inputs and write `out[0] = sum(a[i] * b[i])`, accumulating in full precision.",
    ),
    "top_p": (
        "Sort indices by descending probability, breaking ties by smaller original index, and retain the shortest prefix whose sum reaches `threshold`.",
        "Write each retained probability at its original index in `out` and write zero at every unretained index.",
    ),
    "rope": (
        "For each position and adjacent feature pair `(x0, x1)`, set `angle = position / 10000^(2*pair/dim)`.",
        "Write the rotation `(x0*cos(angle) - x1*sin(angle), x0*sin(angle) + x1*cos(angle))` to the same pair in `out`.",
    ),
    "dequant": (
        "For each `i`, let `g = floor(i / group_size)` and write `out[i] = (values[i] - zeros[g]) * scales[g]`.",
    ),
    "moe_topk": (
        "For each token, select the `topk` largest expert scores, breaking ties by smaller expert index, and store those indices by descending score.",
        "Softmax only the selected scores and write the normalized values to the matching positions in `weights`.",
    ),
    "segmented_scan": (
        "`starts[i]` marks the first item of a segment. For each `i`, sum earlier `values` in the same segment but exclude `values[i]`.",
        "Write zero at every segment start.",
    ),
    "parallel_merge": ("Merge the sorted buffers `a` and `b` into nondecreasing `out`, keeping all duplicate values.",),
    "spmm": (
        "`row_ptr`, `col_idx`, and `values` encode a CSR matrix; `dense` has `cols` columns.",
        "Write `out[r,c] = sum(values[e] * dense[col_idx[e],c] for e = row_ptr[r]..row_ptr[r+1]-1)`.",
    ),
    "digit_adder": (
        "`a` and `b` each contain `n` base-10 digits in little-endian order (least significant digit first).",
        "Write their sum in the same order to the `n+1` positions of `out`, including the final carry.",
    ),
    "dft2d": (
        "`real` and `imag` store a $\\mathrm{rows} \\times \\mathrm{cols}$ complex input in row-major order.",
        "For every frequency `(u,v)`, compute the forward 2D DFT with angle `-2*pi*(u*x/rows + v*y/cols)` and write its components to `out_real` and `out_imag`.",
    ),
    "gqa": (
        "`q` has `heads` heads while `k` and `v` have `kv_heads`; query head `h` uses KV head `floor(h/group)`.",
        "For every query head and position, softmax all scaled dot-product scores and write the weighted value vector to `out`.",
    ),
    "int4_matmul": (
        "Decode each low/high nibble in `packed` as a signed two's-complement INT4 weight in `[-8, 7]`.",
        "Multiply the $m \\times k$ floating-point `activations` by the decoded $k \\times n$ weights and multiply each output by `scale`.",
    ),
    "linear_recurrence": (
        "For each batch independently, start `state = 0` and process positions from left to right.",
        "At step `t`, set `state = a[b,t] * state + x[b,t]` and write that state to `out[b,t]`.",
    ),
    "fused_residual_rms": (
        "For each row, first form `combined[c] = x[r,c] + residual[r,c]`.",
        "Compute `rms = sqrt(mean(combined^2) + eps)` and write `out[r,c] = combined[c] / rms`.",
    ),
    "swiglu_mlp": (
        "For each input row, compute `g = gate @ x`, `u = up @ x`, and `hidden = SiLU(g) * u`.",
        "Write `out = down @ hidden` using the supplied row-major projection matrices.",
    ),
    "lora": (
        "For each input row, compute the frozen projection `base @ x` and the low-rank update `b @ (a @ x)`.",
        "Write `out = base @ x + (alpha / rank) * b @ (a @ x)`.",
    ),
    "speculative_verify": (
        "For each draft token `i`, compute `acceptance = min(1, target[i] / draft[i])`.",
        "Write `out[i] = 1` when `uniform[i] < acceptance`, otherwise write `0`.",
    ),
    "depthwise_causal": (
        "Convolve each batch/channel sequence independently with its channel's `width` taps.",
        "At output step `t`, align the final tap with `t`, ignore negative source positions, and never read a future position.",
    ),
    "decaying_attention": (
        "For query `q`, score causal key `k <= q` as `dot(q[q], k[k]) / sqrt(dim) - decay * (q-k)`.",
        "Softmax the scores and write their weighted sum of `v` to `out[q]`.",
    ),
    "ssm_scan": (
        "For each batch, start `state = 0` and process steps from left to right.",
        "At each step set `transition = exp(-delta)`, then `state = transition*state + (1-transition)*x`, and write the state to `out`.",
    ),
    "int8_kv_attention": (
        "Dequantize each key with `key_scale` and each value with `value_scale`.",
        "Softmax `dot(query, dequantized_key) / sqrt(dim)` across all `seq` entries and write the weighted dequantized value vector to `out`.",
    ),
    "group_norm": (
        "For each batch and channel group, compute mean and population variance over every channel in that group and every spatial position.",
        "Normalize each value with `eps`, then apply its channel's `gamma` and `beta` before writing `out`.",
    ),
    "ppo": (
        "For sample `i`, compute `ratio = exp(new_logp[i] - old_logp[i])` and clamp a copy to `[1-clip, 1+clip]`.",
        "Write `out[0]` as the negative mean of `min(ratio*advantage, clipped_ratio*advantage)`.",
    ),
    "dpo": (
        "For each pair, compute `margin = (chosen-rejected) - (ref_chosen-ref_rejected)`.",
        "Write `out[i] = log(1 + exp(-beta * margin))`.",
    ),
    "grpo": (
        "Within each group, normalize `rewards` using the group population variance plus `eps`.",
        "For each item write `out = -exp(new_logp-old_logp) * normalized_reward`.",
    ),
    "gae": (
        "For each batch, scan time backward with `delta_t = reward_t + gamma*value_(t+1) - value_t`.",
        "Set `advantage_t = delta_t + gamma*lam*advantage_(t+1)` and write every result to `out`.",
    ),
    "attention_backward": (
        "`probabilities` has shape $\\mathrm{queries} \\times \\mathrm{keys}$ and `grad_out` has shape $\\mathrm{queries} \\times \\mathrm{dim}$.",
        "Write `grad_value[key,d] = sum(probabilities[query,key] * grad_out[query,d] for every query)`.",
    ),
    "attention_sinks": (
        "For query `q`, attend to the union of sink keys `[0, sink_count)` and local causal keys `[max(0,q-window+1), q]`.",
        "Deduplicate those keys, softmax their scaled dot-product scores, and write the weighted `v` sum to `out[q]`.",
    ),
    # Extended hard kernels.
    "mha": (
        "`q`, `k`, and `v` are packed by head, then sequence position, then feature.",
        "For each head/query, softmax all scaled query-key dot products and write the weighted value vector to the matching position in `out`.",
    ),
    "boids": (
        "For each boid, include every other boid within Euclidean distance `radius`.",
        "Update its velocity with `0.1*cohesion + 0.1*alignment + 0.05*separation`; if it has no neighbors, copy its velocity unchanged to `out`.",
    ),
    "mhca": (
        "`q` stores `queries` decoder positions while `k` and `v` store `keys` encoder positions, all packed by attention head.",
        "For each head/query, softmax all scaled query-key dot products and write the weighted encoder value vector to `out`.",
    ),
    "radix_sort": ("Interpret every value in `x` as an unsigned integer and write all `n` values to `out` in nondecreasing numeric order.",),
    "fft1d": (
        "`real` and `imag` contain `n` complex time-domain samples.",
        "For each frequency `k`, compute the forward DFT with angle `-2*pi*k*t/n` and write its real and imaginary components to `out_real[k]` and `out_imag[k]`.",
    ),
    "bfs_grid": (
        "`grid` is a $\\mathrm{rows} \\times \\mathrm{cols}$ row-major map where zero cells are traversable and nonzero cells are blocked.",
        "Write the four-neighbor shortest distance from flat index `source` to every reachable cell; write `infinity` for blocked or unreachable cells.",
    ),
    "linear_attention": (
        "Apply the positive feature map `phi(z) = max(z, 0) + 1` to every query and key component.",
        "For each query, normalize the kernel scores `dot(phi(q), phi(k))` across all keys and write the weighted sum of `v` to `out`.",
    ),
    "apsp": (
        "`weights` is an $n \\times n$ directed-distance matrix with the supplied sentinel representing a missing edge.",
        "Write the shortest distance for every ordered vertex pair to `out`, allowing every vertex as an intermediate (Floyd-Warshall semantics).",
    ),
    "gpt2_block": (
        "For each row, apply layer normalization, then form the first residual `mixed = x + mix @ normalized`.",
        "Apply the tanh GELU approximation elementwise to `mixed` and write `out = mixed + ff @ GELU(mixed)`.",
    ),
    "llama_block": (
        "For each row, apply RMS normalization, then form the first residual `mixed = x + mix @ normalized`.",
        "Apply `SiLU(mixed) * mixed` elementwise and write `out = mixed + ff @ (SiLU(mixed) * mixed)`.",
    ),
}


def _markdown_names(names: Iterable[str]) -> str:
    values = [rf"$\mathrm{{{name.replace('_', r'\_')}}}$" for name in names]
    if not values:
        return "none"
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + f" and {values[-1]}"


def _mathify_inline_code(text: str) -> str:
    """Render mathematical snippets as KaTeX instead of grey code chips."""

    def replace(match):
        expression = match.group(1)
        expression = re.sub(
            r"[A-Za-z_][A-Za-z0-9_]*",
            lambda token: token.group(0) if len(token.group(0)) == 1 else rf"\mathrm{{{token.group(0).replace('_', r'\_')}}}",
            expression,
        )
        expression = expression.replace("<=", r"\le").replace(">=", r"\ge")
        expression = expression.replace("==", "=").replace("...", r"\ldots")
        expression = expression.replace("*", r"\,")
        expression = expression.replace("..", r",\ldots,")
        return f"${expression}$"

    return re.sub(r"`([^`]+)`", replace, text)


def computation_contract_markdown(
    operation: str,
    input_names: Iterable[str],
    output_names: Iterable[str],
    parameter_names: Iterable[str],
) -> str:
    """Render the exact computation section or fail on unaudited tasks."""

    rules = COMPUTATION_RULES[operation]
    inputs = _markdown_names(input_names)
    outputs = _markdown_names(output_names)
    parameters = _markdown_names(parameter_names)
    lead = (
        f"Given input buffer{'s' if inputs != 'none' and ' and ' in inputs else ''} "
        f"{inputs} and runtime parameter{'s' if parameters != 'none' and (' and ' in parameters or ', ' in parameters) else ''} "
        f"{parameters}, compute the required values on the GPU and store them in {outputs}."
    )
    bullets = "\n".join(f"- {_mathify_inline_code(rule)}" for rule in rules)
    return f"{lead}\n\n## Required Computation\n\n{bullets}"
