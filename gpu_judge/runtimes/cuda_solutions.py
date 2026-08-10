"""Validated CUDA C++ reference kernels for the full curriculum."""

from __future__ import annotations

from textwrap import indent

from .cuda_emulator import cuda_kernel_contract, cuda_solve_code
from gpu_judge.performance import performance_spec


CUDA_SOLUTION_BODIES: dict[str, str] = {
    "copy": """
if (GX < n) {
    out[GX] = x[GX];
}
""",
    "add": """
if (GX < n) {
    out[GX] = a[GX] + b[GX];
}
""",
    "sub": """
if (GX < n) {
    out[GX] = a[GX] - b[GX];
}
""",
    "mul": """
if (GX < n) {
    out[GX] = a[GX] * b[GX];
}
""",
    "saxpy": """
if (GX < n) {
    out[GX] = alpha * a[GX] + b[GX];
}
""",
    "relu": """
if (GX < n) {
    out[GX] = max(x[GX], 0.0f);
}
""",
    "leaky_relu": """
if (GX < n) {
    const float value = x[GX];
    out[GX] = value >= 0.0f ? value : slope * value;
}
""",
    "sigmoid": """
if (GX < n) {
    const float value = x[GX];
    if (value >= 0.0f) {
        out[GX] = 1.0f / (1.0f + exp(-value));
    } else {
        const float exponential = exp(value);
        out[GX] = exponential / (1.0f + exponential);
    }
}
""",
    "silu": """
if (GX < n) {
    const float value = x[GX];
    out[GX] = value / (1.0f + exp(-value));
}
""",
    "tanh": """
if (GX < n) {
    out[GX] = tanh(x[GX]);
}
""",
    "gelu": """
if (GX < n) {
    const float value = x[GX];
    const float coefficient = sqrt(2.0f / 3.14159265358979323846f);
    out[GX] = 0.5f * value * (1.0f + tanh(coefficient * (value + 0.044715f * value * value * value)));
}
""",
    "clamp": """
if (GX < n) {
    out[GX] = min(max(x[GX], low), high);
}
""",
    "threshold": """
if (GX < n) {
    out[GX] = x[GX] >= threshold ? 1.0f : 0.0f;
}
""",
    "invert": """
if (GX < n) {
    out[GX] = 255 - x[GX];
}
""",
    "grayscale": """
if (GX < pixels) {
    const int offset = 3 * GX;
    out[GX] = 0.299f * rgb[offset] + 0.587f * rgb[offset + 1] + 0.114f * rgb[offset + 2];
}
""",
    "reverse": """
if (GX < n) {
    out[GX] = x[n - 1 - GX];
}
""",
    "interleave": """
if (GX < n) {
    out[2 * GX] = a[GX];
    out[2 * GX + 1] = b[GX];
}
""",
    "matrix_add": """
if (GY < rows && GX < cols) {
    const int index = GY * cols + GX;
    out[index] = a[index] + b[index];
}
""",
    "transpose": """
if (GY < rows && GX < cols) {
    out[GX * rows + GY] = x[GY * cols + GX];
}
""",
    "matvec": """
if (GX < rows) {
    float total = 0.0f;
    for (int col = 0; col < cols; ++col) {
        total += matrix[GX * cols + col] * vector[col];
    }
    out[GX] = total;
}
""",
    "matmul": """
__shared__ float tile_a[256];
__shared__ float tile_b[256];
const int local = int(threadIdx.y * blockDim.x + threadIdx.x);
float total = 0.0f;
for (int tile_start = 0; tile_start < k; tile_start += 16) {
    const int a_col = tile_start + int(threadIdx.x);
    const int b_row = tile_start + int(threadIdx.y);
    tile_a[local] = (GY < m && a_col < k) ? a[GY * k + a_col] : 0.0f;
    tile_b[local] = (b_row < k && GX < n) ? b[b_row * n + GX] : 0.0f;
    __syncthreads();
    for (int inner = 0; inner < 16 && tile_start + inner < k; ++inner) {
        total += tile_a[int(threadIdx.y) * 16 + inner] * tile_b[inner * 16 + int(threadIdx.x)];
    }
    __syncthreads();
}
if (GY < m && GX < n) {
    out[GY * n + GX] = total;
}
""",
    "reduce_sum": """
if (GX < n) {
    atomicAdd(out, x[GX]);
}
""",
    "reduce_max": """
if (GX < n) {
    atomicMax(out, x[GX]);
}
""",
    "dot": """
if (GX < n) {
    atomicAdd(out, a[GX] * b[GX]);
}
""",
    "histogram": """
if (GX < n) {
    atomicAdd(&out[x[GX]], 1);
}
""",
    "count": """
if (GX < n && x[GX] == target) {
    atomicAdd(out, 1);
}
""",
    "inclusive_scan": """
if (GX < n) {
    float total = 0.0f;
    for (int index = 0; index <= GX; ++index) total += x[index];
    out[GX] = total;
}
""",
    "exclusive_scan": """
if (GX < n) {
    float total = 0.0f;
    for (int index = 0; index < GX; ++index) total += x[index];
    out[GX] = total;
}
""",
    "compact": """
if (GX < n && x[GX] > 0) {
    int destination = 0;
    for (int index = 0; index < GX; ++index) {
        if (x[index] > 0) ++destination;
    }
    out[destination] = x[GX];
    atomicAdd(count, 1);
}
""",
    "topk": """
if (GX < k) {
    for (int candidate = 0; candidate < n; ++candidate) {
        int rank = 0;
        for (int other = 0; other < n; ++other) {
            if (x[other] > x[candidate] || (x[other] == x[candidate] && other < candidate)) ++rank;
        }
        if (rank == GX) { out[GX] = x[candidate]; break; }
    }
}
""",
    "conv1d": """
if (GX < n) {
    float total = 0.0f;
    for (int tap = 0; tap < 3; ++tap) {
        const int source = GX + tap - 1;
        if (source >= 0 && source < n) total += x[source] * filter[tap];
    }
    out[GX] = total;
}
""",
    "blur1d": """
if (GX < n) {
    float total = 0.0f;
    for (int tap = 0; tap < 3; ++tap) {
        const int source = GX + tap - 1;
        if (source >= 0 && source < n) total += x[source] * filter[tap];
    }
    out[GX] = total;
}
""",
    "jacobi2d": """
if (GY < rows && GX < cols) {
    const int index = GY * cols + GX;
    if (GY == 0 || GX == 0 || GY == rows - 1 || GX == cols - 1) {
        out[index] = x[index];
    } else {
        out[index] = 0.25f * (x[index - cols] + x[index + cols] + x[index - 1] + x[index + 1]);
    }
}
""",
    "maxpool2d": """
if (GY < out_rows && GX < out_cols) {
    float result = x[(2 * GY) * cols + 2 * GX];
    for (int row_offset = 0; row_offset < 2; ++row_offset) {
        for (int col_offset = 0; col_offset < 2; ++col_offset) {
            result = max(result, x[(2 * GY + row_offset) * cols + 2 * GX + col_offset]);
        }
    }
    out[GY * out_cols + GX] = result;
}
""",
    "softmax": """
if (GX < rows) {
    const int start = GX * cols;
    float highest = x[start];
    for (int col = 1; col < cols; ++col) highest = max(highest, x[start + col]);
    float total = 0.0f;
    for (int col = 0; col < cols; ++col) total += exp(x[start + col] - highest);
    for (int col = 0; col < cols; ++col) out[start + col] = exp(x[start + col] - highest) / total;
}
""",
    "layernorm": """
if (GX < rows) {
    const int start = GX * cols;
    float mean = 0.0f;
    for (int col = 0; col < cols; ++col) mean += x[start + col];
    mean /= cols;
    float variance = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const float centered = x[start + col] - mean;
        variance += centered * centered;
    }
    variance /= cols;
    const float inverse_scale = 1.0f / sqrt(variance + eps);
    for (int col = 0; col < cols; ++col) out[start + col] = (x[start + col] - mean) * inverse_scale;
}
""",
    "rmsnorm": """
if (GX < rows) {
    const int start = GX * cols;
    float mean_square = 0.0f;
    for (int col = 0; col < cols; ++col) mean_square += x[start + col] * x[start + col];
    const float inverse_rms = 1.0f / sqrt(mean_square / cols + eps);
    for (int col = 0; col < cols; ++col) out[start + col] = x[start + col] * inverse_rms;
}
""",
    "embedding": """
if (GY < tokens_count && GX < dim) {
    const int token = tokens[GY];
    out[GY * dim + GX] = table[token * dim + GX];
}
""",
    "attention": """
if (GY < seq && GX < value_dim) {
    float highest = -1.0e30f;
    for (int key = 0; key < seq; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float result = 0.0f;
    for (int key = 0; key < seq; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        result += weight * v[key * value_dim + GX];
    }
    out[GY * value_dim + GX] = result / normalizer;
}
""",
    "monte_carlo": """
if (GX < n) {
    const float point_x = points[2 * GX];
    const float point_y = points[2 * GX + 1];
    if (point_x * point_x + point_y * point_y <= 1.0f) atomicAdd(out, 1);
}
""",
    "iterated_hash": """
if (GX < n) {
    uint32_t value = static_cast<uint32_t>(seeds[GX]);
    for (int round = 0; round < rounds; ++round) value = value * 1664525u + 1013904223u;
    out[GX] = value;
}
""",
    "affine_projection": """
if (GY < batch && GX < outputs) {
    float total = bias[GX];
    for (int feature = 0; feature < inputs; ++feature) {
        total += x[GY * inputs + feature] * weight[GX * inputs + feature];
    }
    out[GY * outputs + GX] = total;
}
""",
    "swiglu_gate": """
if (GX < n) {
    const float gate_value = gate[GX];
    out[GX] = gate_value / (1.0f + exp(-gate_value)) * value[GX];
}
""",
    "geglu_gate": """
if (GX < n) {
    const float gate_value = gate[GX];
    const float coefficient = sqrt(2.0f / 3.14159265358979323846f);
    const float gelu_value = 0.5f * gate_value * (1.0f + tanh(coefficient * (gate_value + 0.044715f * gate_value * gate_value * gate_value)));
    out[GX] = gelu_value * value[GX];
}
""",
    "conv2d": """
if (GY < rows && GX < cols) {
    float total = 0.0f;
    for (int filter_row = 0; filter_row < 3; ++filter_row) {
        for (int filter_col = 0; filter_col < 3; ++filter_col) {
            const int source_row = GY + filter_row - 1;
            const int source_col = GX + filter_col - 1;
            if (source_row >= 0 && source_row < rows && source_col >= 0 && source_col < cols) {
                total += x[source_row * cols + source_col] * filter[filter_row * 3 + filter_col];
            }
        }
    }
    out[GY * cols + GX] = total;
}
""",
    "conv3d": """
if (GZ < depth && GY < rows && GX < cols) {
    float total = 0.0f;
    for (int filter_depth = 0; filter_depth < 3; ++filter_depth) {
        for (int filter_row = 0; filter_row < 3; ++filter_row) {
            for (int filter_col = 0; filter_col < 3; ++filter_col) {
                const int source_depth = GZ + filter_depth - 1;
                const int source_row = GY + filter_row - 1;
                const int source_col = GX + filter_col - 1;
                if (source_depth >= 0 && source_depth < depth && source_row >= 0 && source_row < rows && source_col >= 0 && source_col < cols) {
                    const int source = (source_depth * rows + source_row) * cols + source_col;
                    const int weight_index = (filter_depth * 3 + filter_row) * 3 + filter_col;
                    total += x[source] * filter[weight_index];
                }
            }
        }
    }
    out[(GZ * rows + GY) * cols + GX] = total;
}
""",
    "spmv": """
if (GX < rows) {
    float total = 0.0f;
    for (int entry = row_ptr[GX]; entry < row_ptr[GX + 1]; ++entry) {
        total += values[entry] * vector[col_idx[entry]];
    }
    out[GX] = total;
}
""",
    "cross_entropy": """
if (GX < rows) {
    const int start = GX * cols;
    float highest = logits[start];
    for (int col = 1; col < cols; ++col) highest = max(highest, logits[start + col]);
    float normalizer = 0.0f;
    for (int col = 0; col < cols; ++col) normalizer += exp(logits[start + col] - highest);
    out[GX] = -(logits[start + targets[GX]] - highest - log(normalizer));
}
""",
    "mse": """
if (GX < n) {
    const float error = prediction[GX] - target[GX];
    atomicAdd(out, error * error / n);
}
""",
    "gaussian_blur2d": """
if (GY < rows && GX < cols) {
    const int weights[9] = {1, 2, 1, 2, 4, 2, 1, 2, 1};
    float total = 0.0f;
    float weight_sum = 0.0f;
    for (int row_offset = -1; row_offset <= 1; ++row_offset) {
        for (int col_offset = -1; col_offset <= 1; ++col_offset) {
            const int source_row = GY + row_offset;
            const int source_col = GX + col_offset;
            if (source_row >= 0 && source_row < rows && source_col >= 0 && source_col < cols) {
                const int weight_value = weights[(row_offset + 1) * 3 + col_offset + 1];
                total += weight_value * image[source_row * cols + source_col];
                weight_sum += weight_value;
            }
        }
    }
    out[GY * cols + GX] = total / weight_sum;
}
""",
    "batched_matmul": """
if (GZ < batch && GY < m && GX < n) {
    float total = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        total += a[(GZ * m + GY) * k + inner] * b[(GZ * k + inner) * n + GX];
    }
    out[(GZ * m + GY) * n + GX] = total;
}
""",
    "int8_matmul": """
if (GY < m && GX < n) {
    int accumulator = 0;
    for (int inner = 0; inner < k; ++inner) {
        accumulator += a[GY * k + inner] * b[inner * n + GX];
    }
    out[GY * n + GX] = accumulator * scale_a * scale_b;
}
""",
    "ols": """
if (GX == 0) {
    float mean_x = 0.0f;
    float mean_y = 0.0f;
    for (int index = 0; index < n; ++index) {
        mean_x += x[index];
        mean_y += y[index];
    }
    mean_x /= n;
    mean_y /= n;
    float numerator = 0.0f;
    float denominator = 0.0f;
    for (int index = 0; index < n; ++index) {
        numerator += (x[index] - mean_x) * (y[index] - mean_y);
        denominator += (x[index] - mean_x) * (x[index] - mean_x);
    }
    const float fitted_slope = numerator / denominator;
    out[0] = fitted_slope;
    out[1] = mean_y - fitted_slope * mean_x;
}
""",
    "logistic": """
if (GX < rows) {
    float score = bias;
    for (int col = 0; col < cols; ++col) score += x[GX * cols + col] * weight[col];
    out[GX] = 1.0f / (1.0f + exp(-score));
}
""",
    "monte_carlo_integral": """
if (GX < n) {
    atomicAdd(out, values[GX] * (high - low) / n);
}
""",
    "matrix_power": """
if (GY < n && GX < n) {
    if (exponent == 0) {
        out[GY * n + GX] = GY == GX ? 1.0f : 0.0f;
    } else {
        long long path_count = 1;
        for (int step = 1; step < exponent; ++step) path_count *= n;
        float total = 0.0f;
        for (long long path = 0; path < path_count; ++path) {
            long long encoded = path;
            int current = GY;
            float product = 1.0f;
            for (int step = 1; step < exponent; ++step) {
                const int next = int(encoded % n);
                encoded /= n;
                product *= matrix[current * n + next];
                current = next;
            }
            total += product * matrix[current * n + GX];
        }
        out[GY * n + GX] = total;
    }
}
""",
    "nearest_neighbor": """
if (GX < queries_count) {
    int best = 0;
    float best_distance = 1.0e30f;
    for (int reference = 0; reference < references_count; ++reference) {
        float distance = 0.0f;
        for (int feature = 0; feature < dim; ++feature) {
            const float difference = queries[GX * dim + feature] - references[reference * dim + feature];
            distance += difference * difference;
        }
        if (distance < best_distance) {
            best = reference;
            best_distance = distance;
        }
    }
    out[GX] = best;
}
""",
    "batchnorm": """
if (GX < cols) {
    float mean = 0.0f;
    for (int row = 0; row < rows; ++row) mean += x[row * cols + GX];
    mean /= rows;
    float variance = 0.0f;
    for (int row = 0; row < rows; ++row) {
        const float centered = x[row * cols + GX] - mean;
        variance += centered * centered;
    }
    variance /= rows;
    const float inverse_scale = 1.0f / sqrt(variance + eps);
    for (int row = 0; row < rows; ++row) {
        const int index = row * cols + GX;
        out[index] = (x[index] - mean) * inverse_scale * gamma[GX] + beta[GX];
    }
}
""",
    "count2d": """
if (GY < rows && GX < cols && x[GY * cols + GX] == target) {
    atomicAdd(out, 1);
}
""",
    "count3d": """
if (GZ < depth && GY < rows && GX < cols && x[(GZ * rows + GY) * cols + GX] == target) {
    atomicAdd(out, 1);
}
""",
    "subarray1d": """
if (GX == 0) {
    int total = 0;
    for (int index = start; index < end; ++index) total += x[index];
    out[0] = total;
}
""",
    "subarray2d": """
if (GX == 0) {
    int total = 0;
    for (int row = row0; row < row1; ++row) {
        for (int col = col0; col < col1; ++col) total += x[row * cols + col];
    }
    out[0] = total;
}
""",
    "subarray3d": """
if (GX == 0) {
    int total = 0;
    for (int layer = z0; layer < z1; ++layer) {
        for (int row = row0; row < row1; ++row) {
            for (int col = col0; col < col1; ++col) total += x[(layer * rows + row) * cols + col];
        }
    }
    out[0] = total;
}
""",
    "max_window_sum": """
if (GX + width <= n) {
    float total = 0.0f;
    for (int offset = 0; offset < width; ++offset) total += x[GX + offset];
    atomicMax(out, total);
}
""",
    "alibi_attention": """
if (GY < seq && GX < dim) {
    float highest = -1.0e30f;
    for (int key = 0; key <= GY; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)) - slope * (GY - key));
    }
    float normalizer = 0.0f;
    float result = 0.0f;
    for (int key = 0; key <= GY; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - slope * (GY - key) - highest);
        normalizer += weight;
        result += weight * v[key * dim + GX];
    }
    out[GY * dim + GX] = result / normalizer;
}
""",
    "fp16_batched_matmul": """
if (GZ < batch && GY < m && GX < n) {
    float total = 0.0f;
    for (int inner = 0; inner < k; ++inner) total += a[(GZ * m + GY) * k + inner] * b[(GZ * k + inner) * n + GX];
    out[(GZ * m + GY) * n + GX] = total;
}
""",
    "fp16_dot": """
if (GX < n) {
    atomicAdd(out, a[GX] * b[GX]);
}
""",
    "top_p": """
if (GX < n) {
    float prefix = 0.0f;
    for (int other = 0; other < n; ++other) {
        if (probabilities[other] > probabilities[GX] || (probabilities[other] == probabilities[GX] && other < GX)) prefix += probabilities[other];
    }
    out[GX] = prefix < threshold ? probabilities[GX] : 0.0f;
}
""",
    "rope": """
if (GY < seq && 2 * GX + 1 < dim) {
    const float angle = GY / pow(10000.0f, 2.0f * GX / dim);
    const float cosine = cos(angle);
    const float sine = sin(angle);
    const int index = GY * dim + 2 * GX;
    const float left = x[index];
    const float right = x[index + 1];
    out[index] = left * cosine - right * sine;
    out[index + 1] = left * sine + right * cosine;
}
""",
    "dequant": """
if (GX < n) {
    const int group_index = GX / group_size;
    out[GX] = (values[GX] - zeros[group_index]) * scales[group_index];
}
""",
    "moe_topk": """
if (GX < tokens) {
    const int start = GX * experts;
    float highest = -1.0e30f;
    for (int expert = 0; expert < experts; ++expert) highest = max(highest, scores[start + expert]);
    float normalizer = 0.0f;
    for (int expert = 0; expert < experts; ++expert) {
        int rank = 0;
        for (int other = 0; other < experts; ++other) if (scores[start + other] > scores[start + expert] || (scores[start + other] == scores[start + expert] && other < expert)) ++rank;
        if (rank < topk) normalizer += exp(scores[start + expert] - highest);
    }
    for (int expert = 0; expert < experts; ++expert) {
        int rank = 0;
        for (int other = 0; other < experts; ++other) if (scores[start + other] > scores[start + expert] || (scores[start + other] == scores[start + expert] && other < expert)) ++rank;
        if (rank < topk) {
            indices[GX * topk + rank] = expert;
            weights[GX * topk + rank] = exp(scores[start + expert] - highest) / normalizer;
        }
    }
}
""",
    "segmented_scan": """
if (GX < n) {
    int begin = GX;
    while (begin > 0 && !starts[begin]) --begin;
    float total = 0.0f;
    for (int index = begin; index < GX; ++index) total += values[index];
    out[GX] = total;
}
""",
    "parallel_merge": """
if (GX < m + n) {
    int left = 0;
    int right = 0;
    int value = 0;
    for (int rank = 0; rank <= GX; ++rank) {
        if (right >= n || (left < m && a[left] <= b[right])) value = a[left++];
        else value = b[right++];
    }
    out[GX] = value;
}
""",
    "spmm": """
if (GY < rows && GX < cols) {
    float total = 0.0f;
    for (int entry = row_ptr[GY]; entry < row_ptr[GY + 1]; ++entry) {
        total += values[entry] * dense[col_idx[entry] * cols + GX];
    }
    out[GY * cols + GX] = total;
}
""",
    "digit_adder": """
if (GX == 0) {
    int carry = 0;
    for (int digit = 0; digit < n; ++digit) {
        const int total = a[digit] + b[digit] + carry;
        out[digit] = total % 10;
        carry = total / 10;
    }
    out[n] = carry;
}
""",
    "dft2d": """
if (GY < rows && GX < cols) {
    float real_sum = 0.0f;
    float imaginary_sum = 0.0f;
    for (int source_row = 0; source_row < rows; ++source_row) {
        for (int source_col = 0; source_col < cols; ++source_col) {
            const float angle = -2.0f * 3.14159265358979323846f * (static_cast<float>(GY * source_row) / rows + static_cast<float>(GX * source_col) / cols);
            const float cosine = cos(angle);
            const float sine = sin(angle);
            const int index = source_row * cols + source_col;
            real_sum += real[index] * cosine - imag[index] * sine;
            imaginary_sum += real[index] * sine + imag[index] * cosine;
        }
    }
    const int output_index = GY * cols + GX;
    out_real[output_index] = real_sum;
    out_imag[output_index] = imaginary_sum;
}
""",
    "gqa": """
if (GZ < heads && GY < seq && GX < dim) {
    const int kv_head = GZ / group;
    float highest = -1.0e30f;
    for (int key = 0; key < seq; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) {
            score += q[(GZ * seq + GY) * dim + feature] * k[(kv_head * seq + key) * dim + feature];
        }
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float result = 0.0f;
    for (int key = 0; key < seq; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[(GZ * seq + GY) * dim + feature] * k[(kv_head * seq + key) * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        result += weight * v[(kv_head * seq + key) * dim + GX];
    }
    out[(GZ * seq + GY) * dim + GX] = result / normalizer;
}
""",
    "int4_matmul": """
if (GY < m && GX < n) {
    float total = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        const int weight_index = inner * n + GX;
        const int byte = packed[weight_index / 2];
        const int nibble = (byte >> (4 * (weight_index % 2))) & 0xF;
        const int weight_value = nibble >= 8 ? nibble - 16 : nibble;
        total += activations[GY * k + inner] * weight_value;
    }
    out[GY * n + GX] = total * scale;
}
""",
    "linear_recurrence": """
if (GX < batch) {
    float state = 0.0f;
    for (int step = 0; step < length; ++step) {
        const int index = GX * length + step;
        state = a[index] * state + x[index];
        out[index] = state;
    }
}
""",
    "fused_residual_rms": """
if (GX < rows) {
    const int start = GX * cols;
    float mean_square = 0.0f;
    for (int col = 0; col < cols; ++col) {
        const float combined = x[start + col] + residual[start + col];
        mean_square += combined * combined;
    }
    const float inverse_rms = 1.0f / sqrt(mean_square / cols + eps);
    for (int col = 0; col < cols; ++col) out[start + col] = (x[start + col] + residual[start + col]) * inverse_rms;
}
""",
    "swiglu_mlp": """
if (GY < batch && GX < model) {
    float result = 0.0f;
    for (int hidden_index = 0; hidden_index < hidden; ++hidden_index) {
        float gate_value = 0.0f;
        float up_value = 0.0f;
        for (int feature = 0; feature < model; ++feature) {
            const float input = x[GY * model + feature];
            gate_value += input * gate[hidden_index * model + feature];
            up_value += input * up[hidden_index * model + feature];
        }
        const float activated = gate_value / (1.0f + exp(-gate_value)) * up_value;
        result += activated * down[GX * hidden + hidden_index];
    }
    out[GY * model + GX] = result;
}
""",
    "lora": """
if (GY < batch && GX < outputs) {
    float result = 0.0f;
    for (int feature = 0; feature < inputs; ++feature) result += x[GY * inputs + feature] * base[GX * inputs + feature];
    float adapter = 0.0f;
    for (int rank_index = 0; rank_index < rank; ++rank_index) {
        float projected = 0.0f;
        for (int feature = 0; feature < inputs; ++feature) projected += x[GY * inputs + feature] * a[rank_index * inputs + feature];
        adapter += projected * b[GX * rank + rank_index];
    }
    out[GY * outputs + GX] = result + alpha / rank * adapter;
}
""",
    "speculative_verify": """
if (GX < n) {
    const float ratio = min(1.0f, target[GX] / draft[GX]);
    out[GX] = uniform[GX] < ratio ? 1 : 0;
}
""",
    "depthwise_causal": """
if (GZ < batch && GY < length && GX < channels) {
    float total = 0.0f;
    for (int offset = 0; offset < width; ++offset) {
        const int source = GY - (width - 1 - offset);
        if (source >= 0) total += x[(GZ * length + source) * channels + GX] * kernel[GX * width + offset];
    }
    out[(GZ * length + GY) * channels + GX] = total;
}
""",
    "decaying_attention": """
if (GY < seq && GX < dim) {
    float highest = -1.0e30f;
    for (int key = 0; key <= GY; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)) - decay * (GY - key));
    }
    float normalizer = 0.0f;
    float result = 0.0f;
    for (int key = 0; key <= GY; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - decay * (GY - key) - highest);
        normalizer += weight;
        result += weight * v[key * dim + GX];
    }
    out[GY * dim + GX] = result / normalizer;
}
""",
    "ssm_scan": """
if (GX < batch) {
    float state = 0.0f;
    for (int step = 0; step < length; ++step) {
        const int index = GX * length + step;
        const float transition = exp(-delta[index]);
        state = transition * state + (1.0f - transition) * x[index];
        out[index] = state;
    }
}
""",
    "int8_kv_attention": """
if (GX < dim) {
    float highest = -1.0e30f;
    for (int key = 0; key < seq; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += query[feature] * keys[key * dim + feature] * key_scale;
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float result = 0.0f;
    for (int key = 0; key < seq; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += query[feature] * keys[key * dim + feature] * key_scale;
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        result += weight * values[key * dim + GX] * value_scale;
    }
    out[GX] = result / normalizer;
}
""",
    "group_norm": """
if (GY < batch && GX < groups) {
    const int channels_per_group = channels / groups;
    const int first_channel = GX * channels_per_group;
    const int value_count = channels_per_group * spatial;
    float mean = 0.0f;
    for (int channel_offset = 0; channel_offset < channels_per_group; ++channel_offset) {
        const int channel = first_channel + channel_offset;
        for (int position = 0; position < spatial; ++position) mean += x[(GY * channels + channel) * spatial + position];
    }
    mean /= value_count;
    float variance = 0.0f;
    for (int channel_offset = 0; channel_offset < channels_per_group; ++channel_offset) {
        const int channel = first_channel + channel_offset;
        for (int position = 0; position < spatial; ++position) {
            const int index = (GY * channels + channel) * spatial + position;
            const float centered = x[index] - mean;
            variance += centered * centered;
        }
    }
    variance /= value_count;
    const float inverse_scale = 1.0f / sqrt(variance + eps);
    for (int channel_offset = 0; channel_offset < channels_per_group; ++channel_offset) {
        const int channel = first_channel + channel_offset;
        for (int position = 0; position < spatial; ++position) {
            const int index = (GY * channels + channel) * spatial + position;
            out[index] = (x[index] - mean) * inverse_scale * gamma[channel] + beta[channel];
        }
    }
}
""",
    "ppo": """
if (GX < n) {
    const float ratio = exp(new_logp[GX] - old_logp[GX]);
    const float clipped = min(max(ratio, 1.0f - clip), 1.0f + clip);
    const float objective = min(ratio * advantages[GX], clipped * advantages[GX]);
    atomicAdd(out, -objective / n);
}
""",
    "dpo": """
if (GX < n) {
    const float margin = (chosen[GX] - rejected[GX]) - (ref_chosen[GX] - ref_rejected[GX]);
    out[GX] = log1p(exp(-beta * margin));
}
""",
    "grpo": """
if (GX < groups) {
    const int start = GX * width;
    float mean = 0.0f;
    for (int index = 0; index < width; ++index) mean += rewards[start + index];
    mean /= width;
    float variance = 0.0f;
    for (int index = 0; index < width; ++index) {
        const float centered = rewards[start + index] - mean;
        variance += centered * centered;
    }
    variance /= width;
    const float inverse_scale = 1.0f / sqrt(variance + eps);
    for (int offset = 0; offset < width; ++offset) {
        const int index = start + offset;
        const float ratio = exp(new_logp[index] - old_logp[index]);
        out[index] = -ratio * (rewards[index] - mean) * inverse_scale;
    }
}
""",
    "gae": """
if (GX < batch) {
    float advantage = 0.0f;
    for (int step = length - 1; step >= 0; --step) {
        const int reward_index = GX * length + step;
        const int value_index = GX * (length + 1) + step;
        const float temporal_difference = rewards[reward_index] + gamma * values[value_index + 1] - values[value_index];
        advantage = temporal_difference + gamma * lam * advantage;
        out[reward_index] = advantage;
    }
}
""",
    "attention_backward": """
if (GY < keys && GX < dim) {
    float gradient = 0.0f;
    for (int query_index = 0; query_index < queries; ++query_index) {
        gradient += probabilities[query_index * keys + GY] * grad_out[query_index * dim + GX];
    }
    grad_value[GY * dim + GX] = gradient;
}
""",
    "attention_sinks": """
if (GY < seq && GX < dim) {
    const int sink_end = min(sink_count, seq);
    const int window_start = max(0, GY - window + 1);
    float highest = -1.0e30f;
    for (int key = 0; key <= GY; ++key) {
        if (key >= sink_end && key < window_start) continue;
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float result = 0.0f;
    for (int key = 0; key <= GY; ++key) {
        if (key >= sink_end && key < window_start) continue;
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        result += weight * v[key * dim + GX];
    }
    out[GY * dim + GX] = result / normalizer;
}
""",
    "sort": """
if (GX < n) {
    for (int candidate = 0; candidate < n; ++candidate) {
        int rank = 0;
        for (int other = 0; other < n; ++other) {
            if (x[other] < x[candidate] || (x[other] == x[candidate] && other < candidate)) ++rank;
        }
        if (rank == GX) {
            out[GX] = x[candidate];
            break;
        }
    }
}
""",
    "causal_attention": """
if (GY < seq && GX < value_dim) {
    const int first_key = 0;
    const int last_key = GY;
    float highest = -1.0e30f;
    for (int key = first_key; key <= last_key; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float weighted = 0.0f;
    for (int key = first_key; key <= last_key; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        weighted += weight * v[key * value_dim + GX];
    }
    out[GY * value_dim + GX] = weighted / normalizer;
}
""",
    "sliding_attention": """
if (GY < seq && GX < value_dim) {
    const int first_key = max(0, GY - window);
    const int last_key = min(seq - 1, GY + window);
    float highest = -1.0e30f;
    for (int key = first_key; key <= last_key; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float weighted = 0.0f;
    for (int key = first_key; key <= last_key; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        weighted += weight * v[key * value_dim + GX];
    }
    out[GY * value_dim + GX] = weighted / normalizer;
}
""",
    "kmeans": """
if (GX < points_count) {
    int best_center = 0;
    float best_distance = 1.0e30f;
    for (int center = 0; center < centers_count; ++center) {
        float distance = 0.0f;
        for (int feature = 0; feature < dim; ++feature) {
            const float delta = points[GX * dim + feature] - centers[center * dim + feature];
            distance += delta * delta;
        }
        if (distance < best_distance) {
            best_distance = distance;
            best_center = center;
        }
    }
    out[GX] = best_center;
}
""",
    "nbody": """
if (GX < bodies) {
    const float position_x = positions[2 * GX];
    const float position_y = positions[2 * GX + 1];
    float acceleration_x = 0.0f;
    float acceleration_y = 0.0f;
    for (int other = 0; other < bodies; ++other) {
        if (other == GX) continue;
        const float dx = positions[2 * other] - position_x;
        const float dy = positions[2 * other + 1] - position_y;
        const float inverse_distance = 1.0f / sqrt(dx * dx + dy * dy + softening * softening);
        const float inverse_cube = inverse_distance * inverse_distance * inverse_distance;
        acceleration_x += dx * inverse_cube;
        acceleration_y += dy * inverse_cube;
    }
    out[2 * GX] = acceleration_x;
    out[2 * GX + 1] = acceleration_y;
}
""",
    "bfs": """
if (GX < edges_count) {
    const int source = edges[2 * GX];
    const int target = edges[2 * GX + 1];
    const int source_distance = previous[source];
    if (source_distance < infinity) atomicMin(&distances[target], source_distance + 1);
}
""",
    "mha": """
if (GZ < heads && GY < queries && GX < dim) {
    float highest = -1.0e30f;
    for (int key = 0; key < keys; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[(GZ * queries + GY) * dim + feature] * k[(GZ * keys + key) * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float weighted = 0.0f;
    for (int key = 0; key < keys; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[(GZ * queries + GY) * dim + feature] * k[(GZ * keys + key) * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        weighted += weight * v[(GZ * keys + key) * dim + GX];
    }
    out[(GZ * queries + GY) * dim + GX] = weighted / normalizer;
}
""",
    "mhca": """
if (GZ < heads && GY < queries && GX < dim) {
    float highest = -1.0e30f;
    for (int key = 0; key < keys; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[(GZ * queries + GY) * dim + feature] * k[(GZ * keys + key) * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float weighted = 0.0f;
    for (int key = 0; key < keys; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[(GZ * queries + GY) * dim + feature] * k[(GZ * keys + key) * dim + feature];
        const float weight = exp(score / sqrt(static_cast<float>(dim)) - highest);
        normalizer += weight;
        weighted += weight * v[(GZ * keys + key) * dim + GX];
    }
    out[(GZ * queries + GY) * dim + GX] = weighted / normalizer;
}
""",
    "boids": """
if (GX < n) {
    const float position_x = positions[2 * GX];
    const float position_y = positions[2 * GX + 1];
    float velocity_x = velocities[2 * GX];
    float velocity_y = velocities[2 * GX + 1];
    float center_x = 0.0f, center_y = 0.0f, align_x = 0.0f, align_y = 0.0f;
    float separation_x = 0.0f, separation_y = 0.0f;
    int neighbors = 0;
    for (int other = 0; other < n; ++other) {
        if (other == GX) continue;
        const float dx = positions[2 * other] - position_x;
        const float dy = positions[2 * other + 1] - position_y;
        if (dx * dx + dy * dy <= radius * radius) {
            ++neighbors;
            center_x += positions[2 * other]; center_y += positions[2 * other + 1];
            align_x += velocities[2 * other]; align_y += velocities[2 * other + 1];
            separation_x -= dx; separation_y -= dy;
        }
    }
    if (neighbors > 0) {
        center_x /= neighbors; center_y /= neighbors; align_x /= neighbors; align_y /= neighbors;
        velocity_x += 0.1f * (center_x - position_x) + 0.1f * (align_x - velocity_x) + 0.05f * separation_x;
        velocity_y += 0.1f * (center_y - position_y) + 0.1f * (align_y - velocity_y) + 0.05f * separation_y;
    }
    out[2 * GX] = velocity_x;
    out[2 * GX + 1] = velocity_y;
}
""",
    "radix_sort": """
if (GX < n) {
    for (int candidate = 0; candidate < n; ++candidate) {
        int rank = 0;
        for (int other = 0; other < n; ++other) {
            if (x[other] < x[candidate] || (x[other] == x[candidate] && other < candidate)) ++rank;
        }
        if (rank == GX) {
            out[GX] = x[candidate];
            break;
        }
    }
}
""",
    "fft1d": """
if (GX < n) {
    float result_real = 0.0f;
    float result_imag = 0.0f;
    for (int sample = 0; sample < n; ++sample) {
        const float angle = -2.0f * 3.14159265358979323846f * GX * sample / n;
        const float cosine = cos(angle);
        const float sine = sin(angle);
        result_real += real[sample] * cosine - imag[sample] * sine;
        result_imag += real[sample] * sine + imag[sample] * cosine;
    }
    out_real[GX] = result_real;
    out_imag[GX] = result_imag;
}
""",
    "bfs_grid": """
if (GX == 0) {
    const int total = rows * cols;
    for (int index = 0; index < total; ++index) distances[index] = infinity;
    distances[source] = 0;
    for (int iteration = 0; iteration < total; ++iteration) {
        for (int index = 0; index < total; ++index) {
            if (grid[index]) continue;
            const int row = index / cols;
            const int col = index % cols;
            int best = distances[index];
            if (row > 0 && distances[index - cols] < infinity) best = min(best, distances[index - cols] + 1);
            if (row + 1 < rows && distances[index + cols] < infinity) best = min(best, distances[index + cols] + 1);
            if (col > 0 && distances[index - 1] < infinity) best = min(best, distances[index - 1] + 1);
            if (col + 1 < cols && distances[index + 1] < infinity) best = min(best, distances[index + 1] + 1);
            distances[index] = best;
        }
    }
}
""",
    "linear_attention": """
if (GY < seq && GX < value_dim) {
    float denominator = 0.0f;
    float numerator = 0.0f;
    for (int key = 0; key < seq; ++key) {
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) {
            const float q_feature = max(q[GY * dim + feature], 0.0f) + 1.0f;
            const float k_feature = max(k[key * dim + feature], 0.0f) + 1.0f;
            score += q_feature * k_feature;
        }
        denominator += score;
        numerator += score * v[key * value_dim + GX];
    }
    out[GY * value_dim + GX] = numerator / denominator;
}
""",
    "apsp": """
if (GX == 0) {
    for (int index = 0; index < n * n; ++index) out[index] = weights[index];
    for (int middle = 0; middle < n; ++middle) {
        for (int source = 0; source < n; ++source) {
            for (int target = 0; target < n; ++target) {
                const int index = source * n + target;
                out[index] = min(out[index], out[source * n + middle] + out[middle * n + target]);
            }
        }
    }
}
""",
    "gpt2_block": """
if (GX < rows) {
    const int start = GX * dim;
    float mean = 0.0f;
    for (int feature = 0; feature < dim; ++feature) mean += x[start + feature];
    mean /= dim;
    float variance = 0.0f;
    for (int feature = 0; feature < dim; ++feature) {
        const float centered = x[start + feature] - mean;
        variance += centered * centered;
    }
    const float inverse_scale = 1.0f / sqrt(variance / dim + eps);
    for (int output = 0; output < dim; ++output) {
        float mixed_output = x[start + output];
        for (int feature = 0; feature < dim; ++feature) mixed_output += (x[start + feature] - mean) * inverse_scale * mix[output * dim + feature];
        float result = mixed_output;
        for (int hidden = 0; hidden < dim; ++hidden) {
            float mixed_hidden = x[start + hidden];
            for (int feature = 0; feature < dim; ++feature) mixed_hidden += (x[start + feature] - mean) * inverse_scale * mix[hidden * dim + feature];
            const float activated = 0.5f * mixed_hidden * (1.0f + tanh(sqrt(2.0f / 3.14159265358979323846f) * (mixed_hidden + 0.044715f * mixed_hidden * mixed_hidden * mixed_hidden)));
            result += activated * ff[output * dim + hidden];
        }
        out[start + output] = result;
    }
}
""",
    "llama_block": """
if (GX < rows) {
    const int start = GX * dim;
    float mean_square = 0.0f;
    for (int feature = 0; feature < dim; ++feature) mean_square += x[start + feature] * x[start + feature];
    const float inverse_rms = 1.0f / sqrt(mean_square / dim + eps);
    for (int output = 0; output < dim; ++output) {
        float mixed_output = x[start + output];
        for (int feature = 0; feature < dim; ++feature) mixed_output += x[start + feature] * inverse_rms * mix[output * dim + feature];
        float result = mixed_output;
        for (int hidden = 0; hidden < dim; ++hidden) {
            float mixed_hidden = x[start + hidden];
            for (int feature = 0; feature < dim; ++feature) mixed_hidden += x[start + feature] * inverse_rms * mix[hidden * dim + feature];
            const float activated = mixed_hidden / (1.0f + exp(-mixed_hidden)) * mixed_hidden;
            result += activated * ff[output * dim + hidden];
        }
        out[start + output] = result;
    }
}
""",
}


def model_cuda_code(task_id: str) -> str:
    """Return a readable CUDA reference for supported curriculum levels."""
    spec, declarations, (global_x, global_y, global_z) = cuda_kernel_contract(task_id)
    body = CUDA_SOLUTION_BODIES.get(spec.operation)
    if body is None:
        raise KeyError(f"No CUDA model solution for operation '{spec.operation}'.")
    performance = performance_spec(spec.operation)
    body = body.replace("GX", global_x).replace("GY", global_y).replace("GZ", global_z)
    kernel_source = f'''// Expected total work: {performance.complexity}
// Native limit: {performance.time_limit_ms:g} ms; five warmed-up attempts, maximum reported.
__global__ void kernel({", ".join(declarations)}) {{
    int {global_x} = int(blockIdx.x * blockDim.x + threadIdx.x);
    int {global_y} = int(blockIdx.y * blockDim.y + threadIdx.y);
    int {global_z} = int(blockIdx.z * blockDim.z + threadIdx.z);
{indent(body.strip(), "    ")}
}}
'''
    return f"{kernel_source}\n{cuda_solve_code(task_id, declarations)}"


def supported_cuda_solution_count() -> int:
    return len(CUDA_SOLUTION_BODIES)
