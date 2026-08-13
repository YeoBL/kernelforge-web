"""Validated CUDA C++ reference kernels for the full curriculum."""

from __future__ import annotations

from dataclasses import replace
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
// Padding the shared tile by one column avoids bank conflicts during the
// transposed read while keeping both global-memory directions coalesced.
__shared__ int tile[272];
if (GY < rows && GX < cols) {
    tile[threadIdx.y * 17 + threadIdx.x] = x[GY * cols + GX];
}
__syncthreads();
const int output_row = int(blockIdx.x * blockDim.x + threadIdx.y);
const int output_col = int(blockIdx.y * blockDim.y + threadIdx.x);
if (output_row < cols && output_col < rows) {
    out[output_row * rows + output_col] = tile[threadIdx.x * 17 + threadIdx.y];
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
// Reduce locally so each block performs only one global atomic update.
__shared__ float partial[1024];
const int local = int(threadIdx.x);
partial[local] = GX < n ? x[GX] : 0.0f;
__syncthreads();
for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (local < stride) partial[local] += partial[local + stride];
    __syncthreads();
}
if (local == 0) atomicAdd(out, partial[0]);
""",
    "reduce_max": """
// Reduce locally so each block performs only one global atomic update.
__shared__ float partial[1024];
const int local = int(threadIdx.x);
partial[local] = GX < n ? x[GX] : -CUDART_INF_F;
__syncthreads();
for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (local < stride) partial[local] = max(partial[local], partial[local + stride]);
    __syncthreads();
}
if (local == 0) atomicMax(out, partial[0]);
""",
    "dot": """
// Multiply in registers, reduce in shared memory, then update once per block.
__shared__ float partial[1024];
const int local = int(threadIdx.x);
partial[local] = GX < n ? a[GX] * b[GX] : 0.0f;
__syncthreads();
for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (local < stride) partial[local] += partial[local + stride];
    __syncthreads();
}
if (local == 0) atomicAdd(out, partial[0]);
""",
    "histogram": """
if (GX < n) {
    atomicAdd(&out[x[GX]], 1);
}
""",
    "count": """
// Count matches within the block before touching the shared global counter.
__shared__ int partial[1024];
const int local = int(threadIdx.x);
partial[local] = GX < n && x[GX] == target ? 1 : 0;
__syncthreads();
for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (local < stride) partial[local] += partial[local + stride];
    __syncthreads();
}
if (local == 0) atomicAdd(out, partial[0]);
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
    float highest = -CUDART_INF_F;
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
// Threads producing different outputs for the same batch row reuse one
// shared input tile instead of rereading it from global memory.
constexpr int TILE_SIZE = 16;
__shared__ float input_tile[256];
float total = GX < outputs ? bias[GX] : 0.0f;
for (int tile_start = 0; tile_start < inputs; tile_start += TILE_SIZE) {
    const int feature = tile_start + int(threadIdx.x);
    input_tile[threadIdx.y * TILE_SIZE + threadIdx.x] =
        GY < batch && feature < inputs ? x[GY * inputs + feature] : 0.0f;
    __syncthreads();
    if (GY < batch && GX < outputs) {
        for (int inner = 0; inner < TILE_SIZE && tile_start + inner < inputs; ++inner) {
            total += input_tile[threadIdx.y * TILE_SIZE + inner]
                * weight[GX * inputs + tile_start + inner];
        }
    }
    __syncthreads();
}
if (GY < batch && GX < outputs) {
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
// Reduce squared errors within each block and divide once at the block edge.
__shared__ float partial[1024];
const int local = int(threadIdx.x);
float squared_error = 0.0f;
if (GX < n) {
    const float error = prediction[GX] - target[GX];
    squared_error = error * error;
}
partial[local] = squared_error;
__syncthreads();
for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (local < stride) partial[local] += partial[local + stride];
    __syncthreads();
}
if (local == 0) atomicAdd(out, partial[0] / n);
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
// Reduce samples per block, then apply the interval scale once.
__shared__ float partial[1024];
const int local = int(threadIdx.x);
partial[local] = GX < n ? values[GX] : 0.0f;
__syncthreads();
for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (local < stride) partial[local] += partial[local + stride];
    __syncthreads();
}
if (local == 0) atomicAdd(out, partial[0] * (high - low) / n);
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
    float highest = -CUDART_INF_F;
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
// Inputs are represented as floats by the teaching contract; accumulate each
// block in shared memory and perform one global atomic update.
__shared__ float partial[1024];
const int local = int(threadIdx.x);
partial[local] = GX < n ? a[GX] * b[GX] : 0.0f;
__syncthreads();
for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
    if (local < stride) partial[local] += partial[local + stride];
    __syncthreads();
}
if (local == 0) atomicAdd(out, partial[0]);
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
    float highest = -CUDART_INF_F;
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
    // Locate this output's merge-path partition by binary search.
    const int diagonal = GX;
    int low = max(0, diagonal - n);
    int high = min(diagonal, m);
    while (low <= high) {
        const int left = (low + high) / 2;
        const int right = diagonal - left;
        if (left > 0 && right < n && a[left - 1] > b[right]) {
            high = left - 1;
        } else if (right > 0 && left < m && b[right - 1] >= a[left]) {
            low = left + 1;
        } else {
            out[diagonal] = left < m && (right >= n || a[left] <= b[right])
                ? a[left] : b[right];
            break;
        }
    }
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
    float highest = -CUDART_INF_F;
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
    float highest = -CUDART_INF_F;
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
    float highest = -CUDART_INF_F;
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
    // Stable softplus avoids overflow for large negative preference margins.
    const float z = -beta * margin;
    out[GX] = max(z, 0.0f) + log1p(exp(-abs(z)));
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
    const int last_key = max(GY, sink_end - 1);
    float highest = -CUDART_INF_F;
    // The allowed set is the union of every sink and the local causal window.
    for (int key = 0; key <= last_key; ++key) {
        if (key >= sink_end && (key < window_start || key > GY)) continue;
        float score = 0.0f;
        for (int feature = 0; feature < dim; ++feature) score += q[GY * dim + feature] * k[key * dim + feature];
        highest = max(highest, score / sqrt(static_cast<float>(dim)));
    }
    float normalizer = 0.0f;
    float result = 0.0f;
    for (int key = 0; key <= last_key; ++key) {
        if (key >= sink_end && (key < window_start || key > GY)) continue;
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
    float highest = -CUDART_INF_F;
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
    float highest = -CUDART_INF_F;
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
// Every block cooperatively stages a tile of body positions so each global
// position load is reused by all bodies owned by the block.
__shared__ float position_tile[2048];
float position_x = 0.0f;
float position_y = 0.0f;
float acceleration_x = 0.0f;
float acceleration_y = 0.0f;
if (GX < bodies) {
    position_x = positions[2 * GX];
    position_y = positions[2 * GX + 1];
}
for (int tile_start = 0; tile_start < bodies; tile_start += int(blockDim.x)) {
    const int staged_body = tile_start + int(threadIdx.x);
    if (staged_body < bodies) {
        position_tile[2 * threadIdx.x] = positions[2 * staged_body];
        position_tile[2 * threadIdx.x + 1] = positions[2 * staged_body + 1];
    }
    __syncthreads();
    if (GX < bodies) {
        const int tile_count = min(int(blockDim.x), bodies - tile_start);
        for (int local_body = 0; local_body < tile_count; ++local_body) {
            const int other = tile_start + local_body;
            if (other == GX) continue;
            const float dx = position_tile[2 * local_body] - position_x;
            const float dy = position_tile[2 * local_body + 1] - position_y;
            const float inverse_distance = 1.0f / sqrt(dx * dx + dy * dy + softening * softening);
            const float inverse_cube = inverse_distance * inverse_distance * inverse_distance;
            acceleration_x += dx * inverse_cube;
            acceleration_y += dy * inverse_cube;
        }
    }
    __syncthreads();
}
if (GX < bodies) {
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
    float highest = -CUDART_INF_F;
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
    float highest = -CUDART_INF_F;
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
constexpr int TILE_SIZE = 128;
__shared__ float position_tile[256];
__shared__ float velocity_tile[256];
float position_x = 0.0f;
float position_y = 0.0f;
float velocity_x = 0.0f;
float velocity_y = 0.0f;
if (GX < n) {
    position_x = positions[2 * GX];
    position_y = positions[2 * GX + 1];
    velocity_x = velocities[2 * GX];
    velocity_y = velocities[2 * GX + 1];
}
float center_x = 0.0f, center_y = 0.0f, align_x = 0.0f, align_y = 0.0f;
float separation_x = 0.0f, separation_y = 0.0f;
int neighbors = 0;
for (int tile_start = 0; tile_start < n; tile_start += TILE_SIZE) {
    const int staged = tile_start + int(threadIdx.x);
    if (staged < n) {
        position_tile[2 * threadIdx.x] = positions[2 * staged];
        position_tile[2 * threadIdx.x + 1] = positions[2 * staged + 1];
        velocity_tile[2 * threadIdx.x] = velocities[2 * staged];
        velocity_tile[2 * threadIdx.x + 1] = velocities[2 * staged + 1];
    }
    __syncthreads();
    const int tile_count = min(TILE_SIZE, n - tile_start);
    for (int local_other = 0; GX < n && local_other < tile_count; ++local_other) {
        const int other = tile_start + local_other;
        if (other == GX) continue;
        const float dx = position_tile[2 * local_other] - position_x;
        const float dy = position_tile[2 * local_other + 1] - position_y;
        if (dx * dx + dy * dy <= radius * radius) {
            ++neighbors;
            center_x += position_tile[2 * local_other];
            center_y += position_tile[2 * local_other + 1];
            align_x += velocity_tile[2 * local_other];
            align_y += velocity_tile[2 * local_other + 1];
            separation_x -= dx; separation_y -= dy;
        }
    }
    __syncthreads();
}
if (GX < n) {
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


NATIVE_ORCHESTRATED_OPERATIONS = frozenset(
    {
        "apsp",
        "alibi_attention",
        "attention_sinks",
        "batchnorm",
        "batched_matmul",
        "dft2d",
        "decaying_attention",
        "digit_adder",
        "fused_residual_rms",
        "gae",
        "gpt2_block",
        "gqa",
        "grpo",
        "group_norm",
        "inclusive_scan",
        "linear_attention",
        "linear_recurrence",
        "llama_block",
        "lora",
        "matrix_power",
        "monte_carlo_integral",
        "int8_kv_attention",
        "max_window_sum",
        "mha",
        "mhca",
        "moe_topk",
        "exclusive_scan",
        "fft1d",
        "fp16_batched_matmul",
        "bfs_grid",
        "compact",
        "count2d",
        "count3d",
        "ols",
        "parallel_merge",
        "ppo",
        "segmented_scan",
        "ssm_scan",
        "sort",
        "swiglu_mlp",
        "top_p",
        "topk",
        "radix_sort",
        "subarray1d",
        "subarray2d",
        "subarray3d",
    }
)
# Backward-compatible name retained for callers written before native solve
# orchestration also covered repeated launches of a single helper kernel.
NATIVE_MULTI_KERNEL_OPERATIONS = NATIVE_ORCHESTRATED_OPERATIONS

_CUDA_COMPLEXITY_OVERRIDES = {
    "digit_adder": "O(n) work via carry prefix scan",
    "max_window_sum": "O(n) via prefix sums",
    "moe_topk": "O(tokens × topk × experts) for repeated selection",
    "parallel_merge": "O(m + n)",
    "segmented_scan": "O(n × log n) work via segmented prefix scan",
    "top_p": "O(n × log n) for stable sorting",
}


def cuda_reference_complexity(operation: str) -> str:
    """Return the complexity of the current CUDA reference implementation."""

    return _CUDA_COMPLEXITY_OVERRIDES.get(
        operation, performance_spec(operation).complexity
    )


def _program_header(complexity: str, time_limit_ms: float, summary: str) -> str:
    return f'''// Expected total work: {complexity}
// Native limit: {time_limit_ms:g} ms; five warmed-up attempts, maximum reported.
// {summary}
'''


def _reduction_program(
    declarations: list[str], complexity: str, time_limit_ms: float, operation: str
) -> str:
    """Build a grid-stride, block-reduced scalar kernel."""
    signature = ", ".join(declarations)
    if operation == "reduce_max":
        value_type = "float"
        identity = "-CUDART_INF_F"
        contribution = "x[index]"
        combine = "max(partial[local], partial[local + stride])"
        publish = "atomicMax(out, partial[0]);"
    elif operation == "count":
        value_type = "int"
        identity = "0"
        contribution = "x[index] == target ? 1 : 0"
        combine = "partial[local] + partial[local + stride]"
        publish = "atomicAdd(out, partial[0]);"
    elif operation == "monte_carlo":
        value_type = "int"
        identity = "0"
        contribution = (
            "points[2 * index] * points[2 * index] + "
            "points[2 * index + 1] * points[2 * index + 1] <= 1.0f ? 1 : 0"
        )
        combine = "partial[local] + partial[local + stride]"
        publish = "atomicAdd(out, partial[0]);"
    elif operation == "mse":
        value_type = "float"
        identity = "0.0f"
        contribution = (
            "(prediction[index] - target[index]) * "
            "(prediction[index] - target[index])"
        )
        combine = "partial[local] + partial[local + stride]"
        publish = "atomicAdd(out, partial[0] / static_cast<float>(n));"
    else:
        value_type = "float"
        identity = "0.0f"
        contribution = "x[index]" if operation == "reduce_sum" else "a[index] * b[index]"
        combine = "partial[local] + partial[local + stride]"
        publish = "atomicAdd(out, partial[0]);"

    return f'''{_program_header(complexity, time_limit_ms, "Grid-stride accumulation and one global update per block avoid atomic hot spots.")}
__global__ void kernel({signature}) {{
    __shared__ {value_type} partial[256];
    const int local = int(threadIdx.x);
    const int first = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int grid_stride = int(blockDim.x * gridDim.x);
    {value_type} aggregate = {identity};
    for (int index = first; index < n; index += grid_stride) {{
        const {value_type} contribution = {contribution};
        aggregate = {combine.replace('partial[local]', 'aggregate').replace('partial[local + stride]', 'contribution')};
    }}
    partial[local] = aggregate;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (local < stride) partial[local] = {combine};
        __syncthreads();
    }}
    if (local == 0) {publish}
}}

extern "C" void solve({signature}) {{
    const int needed_blocks = (n + 255) / 256;
    const int blocks = needed_blocks < 256 ? needed_blocks : 256;
    const dim3 threads(256, 1, 1);
    const dim3 grid(blocks, 1, 1);
    kernel<<<grid, threads>>>({', '.join(item.rsplit(' ', 1)[-1].replace('*', '') for item in declarations)});
    cudaDeviceSynchronize();
}}
'''


def _histogram_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    arguments = ", ".join(item.rsplit(" ", 1)[-1].replace("*", "") for item in declarations)
    return f'''{_program_header(complexity, time_limit_ms, "Blocks privatize common small histograms and retain a correct large-bin fallback.")}
__global__ void kernel({signature}) {{
    __shared__ int local_bins[1024];
    const int local = int(threadIdx.x);
    const bool privatized = bins <= 1024;
    if (privatized) {{
        for (int bin = local; bin < bins; bin += int(blockDim.x)) local_bins[bin] = 0;
        __syncthreads();
    }}

    const int first = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = int(blockDim.x * gridDim.x);
    for (int index = first; index < n; index += stride) {{
        if (privatized) atomicAdd(&local_bins[x[index]], 1);
        else atomicAdd(&out[x[index]], 1);
    }}

    if (privatized) {{
        __syncthreads();
        for (int bin = local; bin < bins; bin += int(blockDim.x)) {{
            if (local_bins[bin] != 0) atomicAdd(&out[bin], local_bins[bin]);
        }}
    }}
}}

extern "C" void solve({signature}) {{
    const int needed_blocks = (n + 255) / 256;
    const int blocks = needed_blocks < 256 ? needed_blocks : 256;
    const dim3 threads(256, 1, 1);
    const dim3 grid(blocks, 1, 1);
    kernel<<<grid, threads>>>({arguments});
    cudaDeviceSynchronize();
}}
'''


def _scalar_reduction_program(
    declarations: list[str], complexity: str, time_limit_ms: float, operation: str
) -> str:
    """Reduce scalar-output counting, ranges, and PPO without atomics."""
    signature = ", ".join(declarations)
    arguments = ", ".join(item.rsplit(" ", 1)[-1].replace("*", "") for item in declarations)
    value_type = "float" if operation == "ppo" else "int"
    identity = "0.0f" if value_type == "float" else "0"
    if operation == "count2d":
        count = "rows * cols"
        contribution = "x[index] == target ? 1 : 0"
    elif operation == "count3d":
        count = "depth * rows * cols"
        contribution = "x[index] == target ? 1 : 0"
    elif operation == "subarray1d":
        count = "end - start"
        contribution = "x[start + index]"
    elif operation == "subarray2d":
        count = "(row1 - row0) * (col1 - col0)"
        contribution = "x[(row0 + index / (col1 - col0)) * cols + col0 + index % (col1 - col0)]"
    elif operation == "subarray3d":
        count = "(z1 - z0) * (row1 - row0) * (col1 - col0)"
        contribution = "x[((z0 + index / ((row1 - row0) * (col1 - col0))) * rows + row0 + (index / (col1 - col0)) % (row1 - row0)) * cols + col0 + index % (col1 - col0)]"
    else:
        count = "n"
        contribution = "-min(exp(new_logp[index] - old_logp[index]) * advantages[index], min(max(exp(new_logp[index] - old_logp[index]), 1.0f - clip), 1.0f + clip) * advantages[index]) / n"
    return f'''{_program_header(complexity, time_limit_ms, "Blocks reduce into scratch, then one final block publishes the scalar without a global atomic hot spot.")}
__global__ void reduce_partials({signature}, {value_type}* partials, int count) {{
    __shared__ {value_type} partial[256];
    const int local = int(threadIdx.x);
    {value_type} aggregate = {identity};
    for (int index = int(blockIdx.x * blockDim.x + threadIdx.x); index < count; index += int(blockDim.x * gridDim.x)) {{
        const {value_type} contribution = {contribution};
        aggregate += contribution;
    }}
    partial[local] = aggregate;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (local < stride) partial[local] += partial[local + stride];
        __syncthreads();
    }}
    if (local == 0) partials[blockIdx.x] = partial[0];
}}
__global__ void finish_partials(const {value_type}* values, {value_type}* out, int count) {{
    __shared__ {value_type} partial[256];
    const int local = int(threadIdx.x);
    {value_type} aggregate = {identity};
    for (int index = local; index < count; index += 256) {{
        const {value_type} contribution = values[index];
        aggregate += contribution;
    }}
    partial[local] = aggregate;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (local < stride) partial[local] += partial[local + stride];
        __syncthreads();
    }}
    if (local == 0) out[0] = partial[0];
}}
extern "C" void solve({signature}) {{
    static {value_type}* partials = nullptr;
    if (!partials && cudaMalloc(reinterpret_cast<void**>(&partials), 256 * sizeof({value_type})) != cudaSuccess) return;
    const dim3 threads(256, 1, 1);
    const int count = {count};
    const int blocks = min(256, (count + 255) / 256);
    const dim3 grid(blocks, 1, 1);
    reduce_partials<<<grid, threads>>>({arguments}, partials, count);
    const dim3 finish_grid(1, 1, 1);
    finish_partials<<<finish_grid, threads>>>(partials, out, blocks);
    cudaDeviceSynchronize();
}}
'''


def _attention_program(
    declarations: list[str], complexity: str, time_limit_ms: float, operation: str
) -> str:
    signature = ", ".join(declarations)
    arguments = ", ".join(item.rsplit(" ", 1)[-1].replace("*", "") for item in declarations)
    if operation == "causal_attention":
        bounds = "const int first_key = 0; const int last_key = query;"
    elif operation == "sliding_attention":
        bounds = (
            "const int first_key = max(0, query - window); "
            "const int last_key = min(seq - 1, query + window);"
        )
    else:
        bounds = "const int first_key = 0; const int last_key = seq - 1;"
    return f'''{_program_header(complexity, time_limit_ms, "A cooperative output tile computes each query-key score once with online softmax.")}
__global__ void kernel({signature}) {{
    __shared__ float partial[256];
    __shared__ float previous_scale;
    __shared__ float current_weight;
    __shared__ float running_maximum;
    __shared__ float normalizer;
    const int local = int(threadIdx.x);
    const int query = int(blockIdx.y);
    const int value_feature = int(blockIdx.x * blockDim.x + threadIdx.x);
    {bounds}

    if (local == 0) {{
        running_maximum = -CUDART_INF_F;
        normalizer = 0.0f;
    }}
    float weighted = 0.0f;
    const float inverse_scale = rsqrt(static_cast<float>(dim));
    __syncthreads();

    for (int key = first_key; key <= last_key; ++key) {{
        float dot = 0.0f;
        for (int feature = local; feature < dim; feature += int(blockDim.x)) {{
            dot += q[query * dim + feature] * k[key * dim + feature];
        }}
        partial[local] = dot;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {{
            if (local < stride) partial[local] += partial[local + stride];
            __syncthreads();
        }}
        if (local == 0) {{
            const float score = partial[0] * inverse_scale;
            const float next_maximum = max(running_maximum, score);
            previous_scale = exp(running_maximum - next_maximum);
            current_weight = exp(score - next_maximum);
            normalizer = normalizer * previous_scale + current_weight;
            running_maximum = next_maximum;
        }}
        __syncthreads();
        if (value_feature < value_dim) {{
            weighted = weighted * previous_scale
                + current_weight * v[key * value_dim + value_feature];
        }}
        __syncthreads();
    }}
    if (value_feature < value_dim) out[query * value_dim + value_feature] = weighted / normalizer;
}}

extern "C" void solve({signature}) {{
    const dim3 threads(256, 1, 1);
    const dim3 blocks((value_dim + 255) / 256, seq, 1);
    kernel<<<blocks, threads>>>({arguments});
    cudaDeviceSynchronize();
}}
'''


def _score_once_attention_program(
    declarations: list[str], complexity: str, time_limit_ms: float, operation: str
) -> str:
    signature = ", ".join(declarations)
    args = ", ".join(item.rsplit(" ", 1)[-1].replace("*", "") for item in declarations)
    if operation in {"mha", "mhca"}:
        heads, queries, keys = "heads", "queries", "keys"
        qv = "q[(head * queries + query_index) * dim + feature]"
        kv = "k[(head * keys + key) * dim + feature]"
        vv = "v[(head * keys + key) * dim + feature]"
        oi = "(head * queries + query_index) * dim + feature"
        allowed, bias = "true", "0.0f"
    elif operation == "gqa":
        heads, queries, keys = "heads", "seq", "seq"
        qv = "q[(head * seq + query_index) * dim + feature]"
        kv = "k[((head / group) * seq + key) * dim + feature]"
        vv = "v[((head / group) * seq + key) * dim + feature]"
        oi = "(head * seq + query_index) * dim + feature"
        allowed, bias = "true", "0.0f"
    elif operation == "int8_kv_attention":
        heads, queries, keys = "1", "1", "seq"
        qv, kv = "query[feature]", "keys[key * dim + feature] * key_scale"
        vv, oi, allowed, bias = "values[key * dim + feature] * value_scale", "feature", "true", "0.0f"
    else:
        heads, queries, keys = "1", "seq", "seq"
        qv, kv, vv, oi = "q[query_index * dim + feature]", "k[key * dim + feature]", "v[key * dim + feature]", "query_index * dim + feature"
        if operation == "attention_sinks":
            allowed, bias = "key < sink_count || (key <= query_index && key >= query_index - window + 1)", "0.0f"
        else:
            allowed = "key <= query_index"
            scalar = "slope" if operation == "alibi_attention" else "decay"
            bias = f"-{scalar} * (query_index - key)"
    return f'''{_program_header(complexity, time_limit_ms, "Each query-key score is produced once, then reused by the softmax/value stage.")}
__global__ void make_scores({signature}, float* scores) {{
    __shared__ float partial[256];
    const int local = int(threadIdx.x), key = int(blockIdx.x), query_index = int(blockIdx.y), head = int(blockIdx.z);
    const int index = (head * {queries} + query_index) * {keys} + key;
    if (!({allowed})) {{ if (local == 0) scores[index] = -CUDART_INF_F; return; }}
    float total = 0.0f;
    for (int feature = local; feature < dim; feature += 256) total += ({qv}) * ({kv});
    partial[local] = total; __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {{ if (local < stride) partial[local] += partial[local + stride]; __syncthreads(); }}
    if (local == 0) scores[index] = partial[0] * rsqrt(float(dim)) + ({bias});
}}
__global__ void apply_scores({signature}, const float* scores) {{
    __shared__ float partial[256];
    const int local = int(threadIdx.x), head = int(blockIdx.x), query_index = int(blockIdx.y);
    const int start = (head * {queries} + query_index) * {keys};
    float maximum = -CUDART_INF_F;
    for (int key = local; key < {keys}; key += 256) maximum = max(maximum, scores[start + key]);
    partial[local] = maximum; __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {{ if (local < stride) partial[local] = max(partial[local], partial[local + stride]); __syncthreads(); }}
    maximum = partial[0];
    // Every lane must capture the maximum before partial[] is reused for sums.
    __syncthreads();
    float sum = 0.0f;
    for (int key = local; key < {keys}; key += 256) sum += exp(scores[start + key] - maximum);
    partial[local] = sum; __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {{ if (local < stride) partial[local] += partial[local + stride]; __syncthreads(); }}
    const float normalizer = partial[0];
    for (int feature = local; feature < dim; feature += 256) {{
        float result = 0.0f;
        for (int key = 0; key < {keys}; ++key) result += exp(scores[start + key] - maximum) * ({vv});
        out[{oi}] = result / normalizer;
    }}
}}
extern "C" void solve({signature}) {{
    static float* scores = nullptr; static size_t capacity = 0;
    const size_t required = size_t({heads}) * {queries} * {keys};
    if (required > capacity) {{ if (scores) cudaFree(scores); if (cudaMalloc((void**)&scores, required * sizeof(float)) != cudaSuccess) return; capacity = required; }}
    const dim3 threads(256,1,1), score_grid({keys},{queries},{heads}), output_grid({heads},{queries},1);
    make_scores<<<score_grid,threads>>>({args},scores); apply_scores<<<output_grid,threads>>>({args},scores); cudaDeviceSynchronize();
}}
'''


def _cooperative_norm_program(declarations: list[str], complexity: str, time_limit_ms: float, operation: str) -> str:
    signature = ", ".join(declarations); args = ", ".join(x.rsplit(" ",1)[-1].replace("*","") for x in declarations)
    if operation == "batchnorm":
        setup, count, idx, grid = "const int feature=int(blockIdx.x);", "rows", "i*cols+feature", "cols,1,1"
        load, write = "x[index]", "(x[index]-mean)*scale*gamma[feature]+beta[feature]"
    elif operation == "fused_residual_rms":
        setup, count, idx, grid = "const int row=int(blockIdx.x);", "cols", "row*cols+i", "rows,1,1"
        load, write = "x[index]+residual[index]", "(x[index]+residual[index])*scale"
    elif operation == "grpo":
        setup, count, idx, grid = "const int group=int(blockIdx.x);", "width", "group*width+i", "groups,1,1"
        load, write = "rewards[index]", "-exp(new_logp[index]-old_logp[index])*(rewards[index]-mean)*scale"
    else:
        setup = "const int group=int(blockIdx.x), batch_index=int(blockIdx.y), cpg=channels/groups, first=group*cpg;"
        count, idx, grid = "cpg*spatial", "(batch_index*channels+first+i/spatial)*spatial+i%spatial", "groups,batch,1"
        load, write = "x[index]", "(x[index]-mean)*scale*gamma[first+i/spatial]+beta[first+i/spatial]"
    rms = operation == "fused_residual_rms"
    phase_barrier = '''
    // Preserve the completed statistic until every lane has copied it.
    __syncthreads();''' if not rms else ""
    return f'''{_program_header(complexity,time_limit_ms,"One block cooperatively normalizes each independent group.")}
__global__ void kernel({signature}) {{
    __shared__ float part[256]; const int local=int(threadIdx.x); {setup} const int count={count};
    float sum=0.0f; for(int i=local;i<count;i+=256){{const int index={idx}; const float v={load}; sum += {'v*v' if rms else 'v'};}}
    part[local]=sum; __syncthreads(); for(int s=128;s;s>>=1){{if(local<s)part[local]+=part[local+s];__syncthreads();}}
    const float mean={'0.0f' if rms else 'part[0]/count'};{phase_barrier}
    {'float variance=0.0f; for(int i=local;i<count;i+=256){const int index='+idx+';const float d=('+load+')-mean;variance+=d*d;} part[local]=variance;__syncthreads();for(int s=128;s;s>>=1){if(local<s)part[local]+=part[local+s];__syncthreads();}' if not rms else ''}
    const float scale=rsqrt(part[0]/count+eps); for(int i=local;i<count;i+=256){{const int index={idx};out[index]={write};}}
}}
extern "C" void solve({signature}){{const dim3 threads(256,1,1),grid({grid});kernel<<<grid,threads>>>({args});cudaDeviceSynchronize();}}
'''


def _factorized_program(declarations: list[str], complexity: str, time_limit_ms: float, operation: str) -> str:
    signature=", ".join(declarations)
    if operation == "lora":
        return f'''{_program_header(complexity,time_limit_ms,"The low-rank projection is computed once per row and reused across outputs.")}
__global__ void project(const float*x,const float*a,float*p,int batch,int inputs,int rank){{int r=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y*blockDim.y+threadIdx.y;if(row<batch&&r<rank){{float t=0;for(int i=0;i<inputs;++i)t+=x[row*inputs+i]*a[r*inputs+i];p[row*rank+r]=t;}}}}
__global__ void finish(const float*x,const float*base,const float*b,const float*p,float*out,int batch,int inputs,int outputs,int rank,float alpha){{int o=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y*blockDim.y+threadIdx.y;if(row<batch&&o<outputs){{float t=0,u=0;for(int i=0;i<inputs;++i)t+=x[row*inputs+i]*base[o*inputs+i];for(int r=0;r<rank;++r)u+=p[row*rank+r]*b[o*rank+r];out[row*outputs+o]=t+alpha/rank*u;}}}}
extern "C" void solve({signature}){{static float*p=nullptr;static size_t cap=0;size_t need=size_t(batch)*rank;if(need>cap){{if(p)cudaFree(p);if(cudaMalloc((void**)&p,need*sizeof(float))!=cudaSuccess)return;cap=need;}}dim3 t(16,16),g1((rank+15)/16,(batch+15)/16),g2((outputs+15)/16,(batch+15)/16);project<<<g1,t>>>(x,a,p,batch,inputs,rank);finish<<<g2,t>>>(x,base,b,p,out,batch,inputs,outputs,rank,alpha);cudaDeviceSynchronize();}}
'''
    return f'''{_program_header(complexity,time_limit_ms,"Gate/up projections are materialized once before the down projection.")}
__global__ void activate(const float*x,const float*gate,const float*up,float*h,int batch,int model,int hidden){{int j=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y*blockDim.y+threadIdx.y;if(row<batch&&j<hidden){{float g=0,u=0;for(int i=0;i<model;++i){{float v=x[row*model+i];g+=v*gate[j*model+i];u+=v*up[j*model+i];}}h[row*hidden+j]=g/(1+exp(-g))*u;}}}}
__global__ void finish(const float*h,const float*down,float*out,int batch,int model,int hidden){{int o=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y*blockDim.y+threadIdx.y;if(row<batch&&o<model){{float t=0;for(int j=0;j<hidden;++j)t+=h[row*hidden+j]*down[o*hidden+j];out[row*model+o]=t;}}}}
extern "C" void solve({signature}){{static float*h=nullptr;static size_t cap=0;size_t need=size_t(batch)*hidden;if(need>cap){{if(h)cudaFree(h);if(cudaMalloc((void**)&h,need*sizeof(float))!=cudaSuccess)return;cap=need;}}dim3 t(16,16),g1((hidden+15)/16,(batch+15)/16),g2((model+15)/16,(batch+15)/16);activate<<<g1,t>>>(x,gate,up,h,batch,model,hidden);finish<<<g2,t>>>(h,down,out,batch,model,hidden);cudaDeviceSynchronize();}}
'''


def _recurrent_scan_program(declarations:list[str],complexity:str,time_limit_ms:float,operation:str)->str:
    signature=", ".join(declarations)
    if operation=="linear_recurrence":
        init_a="a[index]"; init_b="x[index]"; reverse="false"
    elif operation=="ssm_scan":
        init_a="exp(-delta[index])"; init_b="(1.0f - local_a) * x[index]"; reverse="false"
    else:
        init_a="gamma * lam"; init_b="rewards[row * length + step] + gamma * values[row * (length + 1) + step + 1] - values[row * (length + 1) + step]"; reverse="true"
    return f'''{_program_header(complexity,time_limit_ms,"Affine recurrences use an associative parallel prefix scan within each sequence.")}
__global__ void kernel({signature}){{
    __shared__ float aa[1024],bb[1024],next_a[1024],next_b[1024],carry;int row=blockIdx.x,local=threadIdx.x;if(local==0)carry=0.0f;__syncthreads();
    for(int base=0;base<length;base+=1024){{int logical=base+local,step={'length-1-logical' if reverse=='true' else 'logical'},index=row*length+step;float local_a=logical<length?{init_a}:1.0f;float local_b=logical<length?{init_b}:0.0f;aa[local]=local_a;bb[local]=local_b;__syncthreads();
      for(int off=1;off<1024;off<<=1){{if(local>=off){{next_a[local]=aa[local]*aa[local-off];next_b[local]=bb[local]+aa[local]*bb[local-off];}}else{{next_a[local]=aa[local];next_b[local]=bb[local];}}__syncthreads();aa[local]=next_a[local];bb[local]=next_b[local];__syncthreads();}}
      if(logical<length)out[index]=bb[local]+aa[local]*carry;__syncthreads();if(local==min(1023,length-base-1))carry=bb[local]+aa[local]*carry;__syncthreads();
    }}
}}
extern "C" void solve({signature}){{const dim3 threads(1024,1,1),grid(batch,1,1);kernel<<<grid,threads>>>({', '.join(x.rsplit(' ',1)[-1].replace('*','') for x in declarations)});cudaDeviceSynchronize();}}
'''


def _thrust_collective_program(declarations:list[str],complexity:str,time_limit_ms:float,operation:str)->str:
    signature=", ".join(declarations)
    header=_program_header(complexity,time_limit_ms,"CUDA Thrust supplies the work-efficient device-wide collective; small kernels adapt the task contract.")
    if operation=="parallel_merge":
        body="merge_marker<<<1,1>>>(); thrust::merge(thrust::device, thrust::device_pointer_cast(a), thrust::device_pointer_cast(a+m), thrust::device_pointer_cast(b), thrust::device_pointer_cast(b+n), thrust::device_pointer_cast(out));"
        helpers="__global__ void merge_marker() {}"
    elif operation=="segmented_scan":
        helpers='''__global__ void segment_keys(const int* starts,int* keys,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)keys[i]=starts[i]?1:0;}'''
        body='''static int* keys=nullptr;static size_t cap=0;if(size_t(n)>cap){if(keys)cudaFree(keys);if(cudaMalloc((void**)&keys,size_t(n)*sizeof(int))!=cudaSuccess)return;cap=n;}segment_keys<<<(n+255)/256,256>>>(starts,keys,n);thrust::inclusive_scan(thrust::device,thrust::device_pointer_cast(keys),thrust::device_pointer_cast(keys+n),thrust::device_pointer_cast(keys));thrust::exclusive_scan_by_key(thrust::device,thrust::device_pointer_cast(keys),thrust::device_pointer_cast(keys+n),thrust::device_pointer_cast(values),thrust::device_pointer_cast(out));'''
    else:
        helpers='''__global__ void make_indices(int* indices,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)indices[i]=i;}__global__ void nucleus_finish(const float*sorted,const int*indices,const float*prefix,float*out,int n,float threshold){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float before=i?prefix[i-1]:0.0f;out[indices[i]]=before<threshold?sorted[i]:0.0f;}}'''
        body='''static float* sorted=nullptr;static float* prefix=nullptr;static int* indices=nullptr;static size_t cap=0;if(size_t(n)>cap){if(sorted)cudaFree(sorted);if(prefix)cudaFree(prefix);if(indices)cudaFree(indices);if(cudaMalloc((void**)&sorted,size_t(n)*sizeof(float))!=cudaSuccess)return;if(cudaMalloc((void**)&prefix,size_t(n)*sizeof(float))!=cudaSuccess)return;if(cudaMalloc((void**)&indices,size_t(n)*sizeof(int))!=cudaSuccess)return;cap=n;}cudaMemcpy(sorted,probabilities,size_t(n)*sizeof(float),cudaMemcpyDeviceToDevice);make_indices<<<(n+255)/256,256>>>(indices,n);thrust::stable_sort_by_key(thrust::device,thrust::device_pointer_cast(sorted),thrust::device_pointer_cast(sorted+n),thrust::device_pointer_cast(indices),thrust::greater<float>());thrust::inclusive_scan(thrust::device,thrust::device_pointer_cast(sorted),thrust::device_pointer_cast(sorted+n),thrust::device_pointer_cast(prefix));nucleus_finish<<<(n+255)/256,256>>>(sorted,indices,prefix,out,n,threshold);'''
    return f'''{header}
{helpers}
extern "C" void solve({signature}){{{body}cudaDeviceSynchronize();}}
'''


def _nucleus_program(declarations: list[str], complexity: str, time_limit_ms: float) -> str:
    """Stable device bitonic sort plus a parallel prefix, without template-heavy libraries."""
    signature = ", ".join(declarations)
    return f'''{_program_header(complexity, time_limit_ms, "A stable bitonic ordering and parallel prefix identify the nucleus without quadratic ranking.")}
__global__ void nucleus_initialize(
    const float* probabilities, float* sorted, int* indices, int size, int n
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < size) {{
        sorted[index] = index < n ? probabilities[index] : -CUDART_INF_F;
        indices[index] = index;
    }}
}}

__global__ void nucleus_bitonic_step(float* values, int* indices, int size, int j, int k) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int partner = index ^ j;
    if (index >= size || partner <= index) return;
    const float left_value = values[index];
    const float right_value = values[partner];
    const int left_index = indices[index];
    const int right_index = indices[partner];
    // Desired order is probability descending, then original index ascending.
    const bool left_after_right = left_value < right_value
        || (left_value == right_value && left_index > right_index);
    const bool first_half = (index & k) == 0;
    if ((first_half && left_after_right) || (!first_half && !left_after_right)) {{
        values[index] = right_value;
        values[partner] = left_value;
        indices[index] = right_index;
        indices[partner] = left_index;
    }}
}}

__global__ void nucleus_scan_step(
    const float* input, float* output, int n, int offset
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) output[index] = input[index] + (index >= offset ? input[index - offset] : 0.0f);
}}

__global__ void nucleus_finish(
    const float* sorted, const int* indices, const float* prefix,
    float* out, int n, float threshold
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) {{
        const float before = index == 0 ? 0.0f : prefix[index - 1];
        out[indices[index]] = before < threshold ? sorted[index] : 0.0f;
    }}
}}

extern "C" void solve({signature}) {{
    static float* sorted = nullptr;
    static float* prefix_a = nullptr;
    static float* prefix_b = nullptr;
    static int* indices = nullptr;
    static size_t capacity = 0;
    int size = 1;
    while (size < n) size <<= 1;
    if (size_t(size) > capacity) {{
        if (sorted) cudaFree(sorted);
        if (prefix_a) cudaFree(prefix_a);
        if (prefix_b) cudaFree(prefix_b);
        if (indices) cudaFree(indices);
        if (cudaMalloc(reinterpret_cast<void**>(&sorted), size_t(size) * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&prefix_a), size_t(n) * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&prefix_b), size_t(n) * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&indices), size_t(size) * sizeof(int)) != cudaSuccess) return;
        capacity = size_t(size);
    }}
    const dim3 threads(256, 1, 1);
    const dim3 sort_grid((size + 255) / 256, 1, 1);
    nucleus_initialize<<<sort_grid, threads>>>(probabilities, sorted, indices, size, n);
    for (int k = 2; k <= size; k <<= 1) {{
        for (int j = k >> 1; j > 0; j >>= 1) {{
            nucleus_bitonic_step<<<sort_grid, threads>>>(sorted, indices, size, j, k);
        }}
    }}
    cudaMemcpy(prefix_a, sorted, size_t(n) * sizeof(float), cudaMemcpyDeviceToDevice);
    const dim3 value_grid((n + 255) / 256, 1, 1);
    float* input = prefix_a;
    float* output = prefix_b;
    for (int offset = 1; offset < n; offset <<= 1) {{
        nucleus_scan_step<<<value_grid, threads>>>(input, output, n, offset);
        float* temporary = input;
        input = output;
        output = temporary;
    }}
    nucleus_finish<<<value_grid, threads>>>(sorted, indices, input, out, n, threshold);
    cudaDeviceSynchronize();
}}
'''


def _segmented_scan_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    return f'''{_program_header(complexity, time_limit_ms, "An associative segmented prefix propagates values and segment boundaries in parallel.")}
__global__ void segmented_initialize(
    const int* values, const int* starts, int* scan_values, int* flags, int n
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) {{
        scan_values[index] = values[index];
        flags[index] = index == 0 || starts[index];
    }}
}}

__global__ void segmented_step(
    const int* input_values, const int* input_flags,
    int* output_values, int* output_flags, int n, int offset
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) {{
        const int right_flag = input_flags[index];
        output_values[index] = index >= offset && !right_flag
            ? input_values[index - offset] + input_values[index]
            : input_values[index];
        output_flags[index] = right_flag
            || (index >= offset && input_flags[index - offset]);
    }}
}}

__global__ void segmented_finish(
    const int* inclusive, const int* starts, int* out, int n
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) out[index] = index == 0 || starts[index] ? 0 : inclusive[index - 1];
}}

extern "C" void solve({signature}) {{
    static int* values_a = nullptr;
    static int* values_b = nullptr;
    static int* flags_a = nullptr;
    static int* flags_b = nullptr;
    static size_t capacity = 0;
    if (size_t(n) > capacity) {{
        if (values_a) cudaFree(values_a);
        if (values_b) cudaFree(values_b);
        if (flags_a) cudaFree(flags_a);
        if (flags_b) cudaFree(flags_b);
        if (cudaMalloc(reinterpret_cast<void**>(&values_a), size_t(n) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&values_b), size_t(n) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&flags_a), size_t(n) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&flags_b), size_t(n) * sizeof(int)) != cudaSuccess) return;
        capacity = size_t(n);
    }}
    const dim3 threads(256, 1, 1);
    const dim3 grid((n + 255) / 256, 1, 1);
    segmented_initialize<<<grid, threads>>>(values, starts, values_a, flags_a, n);
    int* input_values = values_a;
    int* output_values = values_b;
    int* input_flags = flags_a;
    int* output_flags = flags_b;
    for (int offset = 1; offset < n; offset <<= 1) {{
        segmented_step<<<grid, threads>>>(
            input_values, input_flags, output_values, output_flags, n, offset
        );
        int* temporary = input_values;
        input_values = output_values;
        output_values = temporary;
        temporary = input_flags;
        input_flags = output_flags;
        output_flags = temporary;
    }}
    segmented_finish<<<grid, threads>>>(input_values, starts, out, n);
    cudaDeviceSynchronize();
}}
'''


def _router_program(declarations:list[str],complexity:str,time_limit_ms:float)->str:
    signature=", ".join(declarations)
    return f'''{_program_header(complexity,time_limit_ms,"Each token performs top-k repeated selection instead of ranking every expert against every other expert.")}
__global__ void kernel({signature}){{int token=blockIdx.x*blockDim.x+threadIdx.x;if(token>=tokens)return;int start=token*experts;float highest=-CUDART_INF_F;for(int e=0;e<experts;++e)highest=max(highest,scores[start+e]);float normalizer=0,previous=CUDART_INF_F;int previous_index=-1;for(int rank=0;rank<topk;++rank){{float best=-CUDART_INF_F;int chosen=-1;for(int e=0;e<experts;++e){{float s=scores[start+e];bool after=rank==0||s<previous||(s==previous&&e>previous_index);if(after&&(s>best||(s==best&&(chosen<0||e<chosen)))){{best=s;chosen=e;}}}}indices[token*topk+rank]=chosen;float w=exp(best-highest);weights[token*topk+rank]=w;normalizer+=w;previous=best;previous_index=chosen;}}for(int rank=0;rank<topk;++rank)weights[token*topk+rank]/=normalizer;}}
extern "C" void solve({signature}){{const dim3 t(128,1,1),g((tokens+127)/128,1,1);kernel<<<g,t>>>(scores,indices,weights,tokens,experts,topk);cudaDeviceSynchronize();}}
'''


def _digit_adder_program(declarations:list[str],complexity:str,time_limit_ms:float)->str:
    signature=", ".join(declarations)
    return f'''{_program_header(complexity,time_limit_ms,"Carry generate/propagate pairs form an associative parallel prefix scan.")}
__global__ void kernel({signature}){{
    __shared__ int generate[1024],propagate[1024],next_g[1024],next_p[1024],carry;int local=threadIdx.x;if(local==0)carry=0;__syncthreads();
    for(int base=0;base<n;base+=1024){{int i=base+local,s=i<n?a[i]+b[i]:0;generate[local]=i<n&&s>=10;propagate[local]=i<n&&s==9;__syncthreads();
      for(int off=1;off<1024;off<<=1){{if(local>=off){{next_g[local]=generate[local]||(propagate[local]&&generate[local-off]);next_p[local]=propagate[local]&&propagate[local-off];}}else{{next_g[local]=generate[local];next_p[local]=propagate[local];}}__syncthreads();generate[local]=next_g[local];propagate[local]=next_p[local];__syncthreads();}}
      if(i<n){{int carry_in=local==0?carry:(generate[local-1]||(propagate[local-1]&&carry));out[i]=(s+carry_in)%10;}}__syncthreads();if(local==min(1023,n-base-1))carry=generate[local]||(propagate[local]&&carry);__syncthreads();
    }}if(local==0)out[n]=carry;
}}
extern "C" void solve({signature}){{const dim3 t(1024,1,1),g(1,1,1);kernel<<<g,t>>>(a,b,out,n);cudaDeviceSynchronize();}}
'''


def _max_window_program(declarations:list[str],complexity:str,time_limit_ms:float)->str:
    signature=", ".join(declarations)
    return f'''{_program_header(complexity,time_limit_ms,"A prefix sum makes every window total O(1), followed by a parallel maximum reduction.")}
__global__ void windows(const int*prefix,float*sums,int n,int width){{int i=blockIdx.x*blockDim.x+threadIdx.x;if(i+width<=n)sums[i]=prefix[i+width-1]-(i?prefix[i-1]:0);}}
__global__ void maximum(const float*sums,float*out,int count){{__shared__ float p[256];int local=threadIdx.x;float v=-CUDART_INF_F;for(int i=local;i<count;i+=256)v=max(v,sums[i]);p[local]=v;__syncthreads();for(int s=128;s;s>>=1){{if(local<s)p[local]=max(p[local],p[local+s]);__syncthreads();}}if(local==0)out[0]=p[0];}}
extern "C" void solve({signature}){{static int*prefix=nullptr;static float*sums=nullptr;static size_t cap=0;if(size_t(n)>cap){{if(prefix)cudaFree(prefix);if(sums)cudaFree(sums);if(cudaMalloc((void**)&prefix,size_t(n)*sizeof(int))!=cudaSuccess)return;if(cudaMalloc((void**)&sums,size_t(n)*sizeof(float))!=cudaSuccess)return;cap=n;}}thrust::inclusive_scan(thrust::device,thrust::device_pointer_cast(x),thrust::device_pointer_cast(x+n),thrust::device_pointer_cast(prefix));int count=n-width+1;windows<<<(count+255)/256,256>>>(prefix,sums,n,width);maximum<<<1,256>>>(sums,out,count);cudaDeviceSynchronize();}}
'''


def _spmv_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    arguments = ", ".join(item.rsplit(" ", 1)[-1].replace("*", "") for item in declarations)
    return f'''{_program_header(complexity, time_limit_ms, "One warp cooperates on each CSR row to handle uneven row lengths.")}
__global__ void kernel({signature}) {{
    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = 4;
    __shared__ float partial[128];
    const int local = int(threadIdx.x);
    const int lane = local & (WARP_SIZE - 1);
    const int warp = local / WARP_SIZE;
    const int row = int(blockIdx.x) * WARPS_PER_BLOCK + warp;
    float total = 0.0f;
    if (row < rows) {{
        for (int entry = row_ptr[row] + lane; entry < row_ptr[row + 1]; entry += WARP_SIZE) {{
            total += values[entry] * vector[col_idx[entry]];
        }}
    }}
    partial[local] = total;
    __syncthreads();
    if (row < rows && lane == 0) {{
        float row_total = 0.0f;
        for (int offset = 0; offset < WARP_SIZE; ++offset) {{
            row_total += partial[warp * WARP_SIZE + offset];
        }}
        out[row] = row_total;
    }}
}}

extern "C" void solve({signature}) {{
    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = 4;
    const dim3 threads(WARP_SIZE * WARPS_PER_BLOCK, 1, 1);
    const dim3 grid((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, 1, 1);
    kernel<<<grid, threads>>>({arguments});
    cudaDeviceSynchronize();
}}
'''


def _batched_matmul_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    arguments = ", ".join(item.rsplit(" ", 1)[-1].replace("*", "") for item in declarations)
    return f'''{_program_header(complexity, time_limit_ms, "Shared 16x16 operand tiles amortize global reads across each output tile.")}
constexpr int TILE_SIZE = 16;

__global__ void kernel({signature}) {{
    __shared__ float tile_a[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_b[TILE_SIZE][TILE_SIZE];
    const int col = int(blockIdx.x * TILE_SIZE + threadIdx.x);
    const int row = int(blockIdx.y * TILE_SIZE + threadIdx.y);
    const int batch_index = int(blockIdx.z);
    float total = 0.0f;

    // Cooperatively stage one K tile from each operand.
    for (int tile_start = 0; tile_start < k; tile_start += TILE_SIZE) {{
        const int a_col = tile_start + int(threadIdx.x);
        const int b_row = tile_start + int(threadIdx.y);
        tile_a[threadIdx.y][threadIdx.x] = row < m && a_col < k
            ? a[(batch_index * m + row) * k + a_col] : 0.0f;
        tile_b[threadIdx.y][threadIdx.x] = b_row < k && col < n
            ? b[(batch_index * k + b_row) * n + col] : 0.0f;
        __syncthreads();

        // Reuse staged values for every output in the tile.
        for (int inner = 0; inner < TILE_SIZE; ++inner) {{
            total += tile_a[threadIdx.y][inner] * tile_b[inner][threadIdx.x];
        }}
        __syncthreads();
    }}
    if (batch_index < batch && row < m && col < n) {{
        out[(batch_index * m + row) * n + col] = total;
    }}
}}

extern "C" void solve({signature}) {{
    const dim3 threads(TILE_SIZE, TILE_SIZE, 1);
    const dim3 grid(
        (n + TILE_SIZE - 1) / TILE_SIZE,
        (m + TILE_SIZE - 1) / TILE_SIZE,
        batch
    );
    kernel<<<grid, threads>>>({arguments});
    cudaDeviceSynchronize();
}}
'''


def _cross_entropy_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    arguments = ", ".join(item.rsplit(" ", 1)[-1].replace("*", "") for item in declarations)
    return f'''{_program_header(complexity, time_limit_ms, "One block cooperatively reduces each logit row for stable log-sum-exp.")}
__global__ void kernel({signature}) {{
    __shared__ float partial[256];
    const int row = int(blockIdx.x);
    const int local = int(threadIdx.x);
    float local_maximum = -CUDART_INF_F;
    for (int col = local; col < cols; col += 256) {{
        local_maximum = max(local_maximum, logits[row * cols + col]);
    }}
    partial[local] = local_maximum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (local < stride) partial[local] = max(partial[local], partial[local + stride]);
        __syncthreads();
    }}
    const float maximum = partial[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (int col = local; col < cols; col += 256) {{
        local_sum += exp(logits[row * cols + col] - maximum);
    }}
    partial[local] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {{
        if (local < stride) partial[local] += partial[local + stride];
        __syncthreads();
    }}
    if (local == 0) {{
        out[row] = maximum + log(partial[0]) - logits[row * cols + targets[row]];
    }}
}}

extern "C" void solve({signature}) {{
    const dim3 threads(256, 1, 1);
    const dim3 grid(rows, 1, 1);
    kernel<<<grid, threads>>>({arguments});
    cudaDeviceSynchronize();
}}
'''


def _matrix_power_program(declarations: list[str], complexity: str, time_limit_ms: float) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "Binary exponentiation uses ordered, shared-memory-tiled matrix products.",
    )
    return f'''{header}
__global__ void matrix_power_initialize(const float* matrix, float* out, int n, bool identity) {{
    const int col = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (row < n && col < n) {{
        out[row * n + col] = identity ? (row == col ? 1.0f : 0.0f) : matrix[row * n + col];
    }}
}}

__global__ void matrix_power_matmul(const float* left, const float* right, float* out, int n) {{
    __shared__ float tile_left[16][16];
    __shared__ float tile_right[16][16];
    const int col = int(blockIdx.x * 16 + threadIdx.x);
    const int row = int(blockIdx.y * 16 + threadIdx.y);
    float total = 0.0f;
    for (int tile = 0; tile < n; tile += 16) {{
        const int left_col = tile + int(threadIdx.x);
        const int right_row = tile + int(threadIdx.y);
        tile_left[threadIdx.y][threadIdx.x] = row < n && left_col < n
            ? left[row * n + left_col] : 0.0f;
        tile_right[threadIdx.y][threadIdx.x] = right_row < n && col < n
            ? right[right_row * n + col] : 0.0f;
        __syncthreads();
        for (int inner = 0; inner < 16; ++inner) {{
            total += tile_left[threadIdx.y][inner] * tile_right[inner][threadIdx.x];
        }}
        __syncthreads();
    }}
    if (row < n && col < n) out[row * n + col] = total;
}}

extern "C" void solve({signature}) {{
    static float* result_storage = nullptr;
    static float* temporary_storage = nullptr;
    static size_t capacity = 0;
    const size_t count = size_t(n) * size_t(n);
    if (count > capacity) {{
        if (result_storage) cudaFree(result_storage);
        if (temporary_storage) cudaFree(temporary_storage);
        if (cudaMalloc(reinterpret_cast<void**>(&result_storage), count * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&temporary_storage), count * sizeof(float)) != cudaSuccess) return;
        capacity = count;
    }}

    const dim3 threads(16, 16, 1);
    const dim3 blocks((n + 15) / 16, (n + 15) / 16, 1);
    if (exponent == 0) {{
        matrix_power_initialize<<<blocks, threads>>>(matrix, out, n, true);
        cudaDeviceSynchronize();
        return;
    }}

    matrix_power_initialize<<<blocks, threads>>>(matrix, result_storage, n, false);
    int highest_bit = 0;
    for (int value = exponent; value > 1; value >>= 1) ++highest_bit;
    float* result = result_storage;
    float* temporary = temporary_storage;
    for (int bit = highest_bit - 1; bit >= 0; --bit) {{
        matrix_power_matmul<<<blocks, threads>>>(result, result, temporary, n);
        float* swap = result; result = temporary; temporary = swap;
        if ((exponent & (1 << bit)) != 0) {{
            matrix_power_matmul<<<blocks, threads>>>(result, matrix, temporary, n);
            swap = result; result = temporary; temporary = swap;
        }}
    }}
    cudaMemcpy(out, result, count * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
}}
'''


def _linear_attention_program(declarations: list[str], complexity: str, time_limit_ms: float) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "Two independent reductions run on separate streams before the output projection.",
    )
    return f'''{header}
// Build the feature-space value summary K_phi^T V. Each output is owned by
// one thread, avoiding atomics and making accumulation order deterministic.
__global__ void linear_attention_kv(
    const float* k, const float* v, float* summary, int seq, int dim, int value_dim
) {{
    const int value_feature = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int key_feature = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (key_feature < dim && value_feature < value_dim) {{
        float total = 0.0f;
        for (int token = 0; token < seq; ++token) {{
            const float key_value = max(k[token * dim + key_feature], 0.0f) + 1.0f;
            total += key_value * v[token * value_dim + value_feature];
        }}
        summary[key_feature * value_dim + value_feature] = total;
    }}
}}

// The denominator needs only the feature-wise sum of transformed keys. This
// reduction is independent of K_phi^T V, so it can overlap on another stream.
__global__ void linear_attention_key_sum(const float* k, float* key_sum, int seq, int dim) {{
    const int feature = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (feature < dim) {{
        float total = 0.0f;
        for (int token = 0; token < seq; ++token) {{
            total += max(k[token * dim + feature], 0.0f) + 1.0f;
        }}
        key_sum[feature] = total;
    }}
}}

// Project every transformed query through the two summaries. This replaces
// the quadratic query-key loop with linear feature-space work.
__global__ void linear_attention_output(
    const float* q, const float* summary, const float* key_sum, float* out,
    int seq, int dim, int value_dim
) {{
    const int value_feature = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int token = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (token < seq && value_feature < value_dim) {{
        float numerator = 0.0f;
        float denominator = 0.0f;
        for (int feature = 0; feature < dim; ++feature) {{
            const float query_value = max(q[token * dim + feature], 0.0f) + 1.0f;
            numerator += query_value * summary[feature * value_dim + value_feature];
            denominator += query_value * key_sum[feature];
        }}
        out[token * value_dim + value_feature] = numerator / denominator;
    }}
}}

extern "C" void solve({signature}) {{
    static float* summary = nullptr;
    static float* key_sum = nullptr;
    static size_t summary_capacity = 0;
    static size_t key_capacity = 0;
    static cudaStream_t summary_stream = nullptr;
    static cudaStream_t key_stream = nullptr;

    // Keep scratch buffers and streams alive across warmed benchmark attempts.
    const size_t summary_count = size_t(dim) * size_t(value_dim);
    if (summary_count > summary_capacity) {{
        if (summary) cudaFree(summary);
        if (cudaMalloc(reinterpret_cast<void**>(&summary), summary_count * sizeof(float)) != cudaSuccess) return;
        summary_capacity = summary_count;
    }}
    if (size_t(dim) > key_capacity) {{
        if (key_sum) cudaFree(key_sum);
        if (cudaMalloc(reinterpret_cast<void**>(&key_sum), size_t(dim) * sizeof(float)) != cudaSuccess) return;
        key_capacity = size_t(dim);
    }}
    if (!summary_stream) cudaStreamCreateWithFlags(&summary_stream, cudaStreamNonBlocking);
    if (!key_stream) cudaStreamCreateWithFlags(&key_stream, cudaStreamNonBlocking);

    // Run the independent summaries concurrently, then join before projection.
    const dim3 summary_threads(16, 16, 1);
    const dim3 summary_blocks((value_dim + 15) / 16, (dim + 15) / 16, 1);
    linear_attention_kv<<<summary_blocks, summary_threads, 0, summary_stream>>>(
        k, v, summary, seq, dim, value_dim
    );
    linear_attention_key_sum<<<(dim + 255) / 256, 256, 0, key_stream>>>(k, key_sum, seq, dim);
    cudaStreamSynchronize(summary_stream);
    cudaStreamSynchronize(key_stream);

    const dim3 output_threads(16, 16, 1);
    const dim3 output_blocks((value_dim + 15) / 16, (seq + 15) / 16, 1);
    linear_attention_output<<<output_blocks, output_threads>>>(
        q, summary, key_sum, out, seq, dim, value_dim
    );
    cudaDeviceSynchronize();
}}
'''


def _scan_program(
    declarations: list[str], complexity: str, time_limit_ms: float, *, exclusive: bool
) -> str:
    signature = ", ".join(declarations)
    mode = "exclusive" if exclusive else "inclusive"
    header = _program_header(
        complexity,
        time_limit_ms,
        f"A hierarchical shared-memory scan produces the {mode} prefix in linear total work.",
    )
    # Exclusive scan needs the completed inclusive prefix as an intermediate.
    # Store it in the first n scratch elements; the remaining scratch space is
    # reserved for the hierarchy's progressively smaller tile-sum arrays.
    destination = "scratch" if exclusive else "out"
    finalize = '''
    // Shift the completed inclusive prefix into the requested exclusive form.
    scan_make_exclusive<<<(n + 255) / 256, 256>>>(scratch, out, n);
''' if exclusive else ""
    scratch_offset = "n" if exclusive else "0"
    return f'''{header}
// Scan one 256-value tile and publish its aggregate for the next hierarchy
// level. The fixed-size in-block scan keeps total work linear in n.
__global__ void scan_tiles(
    const int* input, int* output, int* tile_sums, int count
) {{
    __shared__ int values[256];
    const int local = int(threadIdx.x);
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    values[local] = index < count ? input[index] : 0.0f;
    __syncthreads();
    for (int offset = 1; offset < int(blockDim.x); offset <<= 1) {{
        const int addend = local >= offset ? values[local - offset] : 0;
        __syncthreads();
        if (local >= offset) values[local] += addend;
        __syncthreads();
    }}
    if (index < count) output[index] = values[local];
    if (local == int(blockDim.x) - 1) tile_sums[blockIdx.x] = values[local];
}}

// Once parent tile sums have themselves been scanned, add the preceding
// parent's prefix to every value in each child tile.
__global__ void scan_add_tile_offsets(int* values, const int* tile_sums, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count && blockIdx.x > 0) values[index] += tile_sums[blockIdx.x - 1];
}}

__global__ void scan_make_exclusive(const int* inclusive, int* out, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) out[index] = index == 0 ? 0.0f : inclusive[index - 1];
}}

extern "C" void solve({signature}) {{
    static int* scratch = nullptr;
    static size_t capacity = 0;
    const size_t required = size_t(n) * 2 + 32;
    if (required > capacity) {{
        if (scratch) cudaFree(scratch);
        if (cudaMalloc(reinterpret_cast<void**>(&scratch), required * sizeof(int)) != cudaSuccess) return;
        capacity = required;
    }}

    // Build successively smaller scans. Level zero writes the user-visible
    // inclusive result; higher levels scan the preceding level's tile sums.
    int* level_values[16];
    int* level_sums[16];
    int level_counts[16];
    int level_count = 0;
    int* cursor = scratch + {scratch_offset};
    const int* input = x;
    int* output = {destination};
    int count = n;
    while (true) {{
        const int tiles = (count + 255) / 256;
        int* sums = cursor;
        cursor += tiles;
        scan_tiles<<<tiles, 256>>>(input, output, sums, count);
        level_values[level_count] = output;
        level_sums[level_count] = sums;
        level_counts[level_count] = count;
        ++level_count;
        if (tiles == 1) break;
        input = sums;
        output = sums;
        count = tiles;
    }}

    // Propagate globally scanned tile totals back down to the full array.
    for (int level = level_count - 2; level >= 0; --level) {{
        scan_add_tile_offsets<<<(level_counts[level] + 255) / 256, 256>>>(
            level_values[level], level_sums[level], level_counts[level]
        );
    }}
{finalize}
    cudaDeviceSynchronize();
}}
'''


def _sampled_integral_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "Successive shared-memory reduction kernels shrink the samples to one integral estimate.",
    )
    return f'''{header}
// Reduce one 256-sample tile to a single partial sum. Reusing this kernel for
// every hierarchy level keeps the launcher small and the data flow visible.
__global__ void integral_reduce_tiles(const float* input, float* partials, int count) {{
    __shared__ float values[256];
    const int local = int(threadIdx.x);
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    values[local] = index < count ? input[index] : 0.0f;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {{
        if (local < stride) values[local] += values[local + stride];
        __syncthreads();
    }}
    if (local == 0) partials[blockIdx.x] = values[0];
}}

// Apply the interval width only once after the reduction has completed.
__global__ void integral_scale(const float* total, float* result, float scale) {{
    if (blockIdx.x == 0 && threadIdx.x == 0) result[0] = total[0] * scale;
}}

extern "C" void solve({signature}) {{
    static float* scratch_a = nullptr;
    static float* scratch_b = nullptr;
    static size_t capacity = 0;
    const size_t first_level = size_t((n + 255) / 256);
    if (first_level > capacity) {{
        if (scratch_a) cudaFree(scratch_a);
        if (scratch_b) cudaFree(scratch_b);
        if (cudaMalloc(reinterpret_cast<void**>(&scratch_a), first_level * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&scratch_b), first_level * sizeof(float)) != cudaSuccess) return;
        capacity = first_level;
    }}

    // Launch each dependent level on the default stream. Stream ordering is
    // sufficient here; synchronizing after every launch would only add stalls.
    const float* input = values;
    float* output = scratch_a;
    int count = n;
    bool write_a = true;
    while (count > 1) {{
        const int blocks = (count + 255) / 256;
        integral_reduce_tiles<<<blocks, 256>>>(input, output, count);
        input = output;
        count = blocks;
        write_a = !write_a;
        output = write_a ? scratch_a : scratch_b;
    }}
    const float scale = (high - low) / static_cast<float>(n);
    integral_scale<<<1, 1>>>(input, out, scale);
    cudaDeviceSynchronize();
}}
'''


def _bitonic_program(
    declarations: list[str], complexity: str, time_limit_ms: float, *, topk: bool
) -> str:
    signature = ", ".join(declarations)
    mode = "descending top-k" if topk else "ascending sort"
    header = _program_header(
        complexity,
        time_limit_ms,
        f"A padded bitonic network performs the {mode} with globally ordered stages.",
    )
    descending = "true" if topk else "false"
    output_count = "k" if topk else "n"
    padding = "(-2147483647 - 1)" if topk else "2147483647"
    return f'''{header}
// Copy the input into a power-of-two work array and fill inactive lanes with
// a sentinel that naturally falls outside the requested result.
__global__ void bitonic_prepare(
    const int* input, int* values, int count, int padded_count, int padding
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < padded_count) values[index] = index < count ? input[index] : padding;
}}

// Execute one compare-exchange stage. Consecutive launches remain on the
// default stream because every stage consumes the preceding stage's ordering.
__global__ void bitonic_stage(
    int* values, int padded_count, int sequence_size, int comparison_stride, bool descending
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int partner = index ^ comparison_stride;
    if (index < padded_count && partner > index && partner < padded_count) {{
        bool ascending = (index & sequence_size) == 0;
        if (descending) ascending = !ascending;
        const int left = values[index];
        const int right = values[partner];
        if ((ascending && left > right) || (!ascending && left < right)) {{
            values[index] = right;
            values[partner] = left;
        }}
    }}
}}

__global__ void bitonic_copy(const int* values, int* out, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) out[index] = values[index];
}}

extern "C" void solve({signature}) {{
    int padded_count = 1;
    while (padded_count < n) padded_count <<= 1;
    static int* values = nullptr;
    static size_t capacity = 0;
    if (size_t(padded_count) > capacity) {{
        if (values) cudaFree(values);
        if (cudaMalloc(reinterpret_cast<void**>(&values), size_t(padded_count) * sizeof(int)) != cudaSuccess) return;
        capacity = size_t(padded_count);
    }}

    // The host launcher expresses the sorting network directly. No device-wide
    // synchronization is needed between stages because one stream preserves order.
    bitonic_prepare<<<(padded_count + 255) / 256, 256>>>(
        x, values, n, padded_count, {padding}
    );
    for (int sequence_size = 2; sequence_size <= padded_count; sequence_size <<= 1) {{
        for (int stride = sequence_size >> 1; stride > 0; stride >>= 1) {{
            bitonic_stage<<<(padded_count + 255) / 256, 256>>>(
                values, padded_count, sequence_size, stride, {descending}
            );
        }}
    }}
    bitonic_copy<<<({output_count} + 255) / 256, 256>>>(values, out, {output_count});
    cudaDeviceSynchronize();
}}
'''


def _signed_radix_program(
    declarations: list[str], complexity: str, time_limit_ms: float, *, topk: bool
) -> str:
    """Order signed integers in 32 stable linear-work radix passes."""
    signature = ", ".join(declarations)
    output_count = "k" if topk else "n"
    reverse = "true" if topk else "false"
    summary = (
        "Stable signed radix ordering emits only the requested descending prefix."
        if topk else
        "Stable signed radix ordering replaces the quadratic-stage bitonic network."
    )
    return f'''{_program_header(complexity, time_limit_ms, summary)}
constexpr int BLOCK_SIZE = 256;
constexpr int RADIX_BITS = 1;
__global__ void signed_radix_prepare(const int* input, uint32_t* values, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) values[index] = static_cast<uint32_t>(input[index]) ^ 0x80000000u;
}}

__global__ void signed_radix_mark(
    const uint32_t* values, int* zero_prefix, int count, int bit
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) zero_prefix[index] = ((values[index] >> bit) & 1u) == 0u ? 1 : 0;
}}

// Scan one flag tile and publish its aggregate for the hierarchy above it.
__global__ void signed_radix_scan(
    const int* input, int* output, int* tile_sums, int count
) {{
    __shared__ int values[BLOCK_SIZE];
    const int local = int(threadIdx.x);
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    values[local] = index < count ? input[index] : 0;
    __syncthreads();
    for (int offset = 1; offset < BLOCK_SIZE; offset <<= 1) {{
        const int addend = local >= offset ? values[local - offset] : 0;
        __syncthreads();
        if (local >= offset) values[local] += addend;
        __syncthreads();
    }}
    if (index < count) output[index] = values[local];
    if (local == BLOCK_SIZE - 1) tile_sums[blockIdx.x] = values[local];
}}

__global__ void signed_radix_add_offsets(
    int* values, const int* scanned_tile_sums, int count
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count && blockIdx.x > 0) values[index] += scanned_tile_sums[blockIdx.x - 1];
}}

__global__ void signed_radix_scatter(
    const uint32_t* input, uint32_t* output, const int* zero_prefix, int count, int bit
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {{
        const bool zero = ((input[index] >> bit) & 1u) == 0u;
        const int zero_count = zero_prefix[count - 1];
        const int destination = zero
            ? zero_prefix[index] - 1
            : zero_count + index - zero_prefix[index];
        output[destination] = input[index];
    }}
}}

__global__ void signed_radix_finish(
    const uint32_t* values, int* out, int count, int emitted, bool reverse
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < emitted) {{
        const int source = reverse ? count - 1 - index : index;
        out[index] = static_cast<int>(values[source] ^ 0x80000000u);
    }}
}}

extern "C" void solve({signature}) {{
    static uint32_t* values_a = nullptr;
    static uint32_t* values_b = nullptr;
    static int* zero_prefix = nullptr;
    static int* hierarchy = nullptr;
    static size_t capacity = 0;
    if (size_t(n) > capacity) {{
        if (values_a) cudaFree(values_a);
        if (values_b) cudaFree(values_b);
        if (zero_prefix) cudaFree(zero_prefix);
        if (hierarchy) cudaFree(hierarchy);
        if (cudaMalloc(reinterpret_cast<void**>(&values_a), size_t(n) * sizeof(uint32_t)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&values_b), size_t(n) * sizeof(uint32_t)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&zero_prefix), size_t(n) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&hierarchy), (size_t(n) + 32) * sizeof(int)) != cudaSuccess) return;
        capacity = size_t(n);
    }}

    signed_radix_prepare<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(x, values_a, n);
    uint32_t* input = values_a;
    uint32_t* output = values_b;
    for (int bit = 0; bit < 32; bit += RADIX_BITS) {{
        signed_radix_mark<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(input, zero_prefix, n, bit);
        int* level_values[16];
        int* level_sums[16];
        int level_counts[16];
        int levels = 0;
        int* cursor = hierarchy;
        const int* scan_input = zero_prefix;
        int* scan_output = zero_prefix;
        int count = n;
        while (true) {{
            const int tiles = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
            int* sums = cursor;
            cursor += tiles;
            signed_radix_scan<<<tiles, BLOCK_SIZE>>>(scan_input, scan_output, sums, count);
            level_values[levels] = scan_output;
            level_sums[levels] = sums;
            level_counts[levels] = count;
            ++levels;
            if (tiles == 1) break;
            scan_input = sums;
            scan_output = sums;
            count = tiles;
        }}
        for (int level = levels - 2; level >= 0; --level) {{
            signed_radix_add_offsets<<<
                (level_counts[level] + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE
            >>>(
                level_values[level], level_sums[level], level_counts[level]
            );
        }}
        signed_radix_scatter<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            input, output, zero_prefix, n, bit
        );
        uint32_t* swap = input; input = output; output = swap;
    }}
    signed_radix_finish<<<
        ({output_count} + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE
    >>>(
        input, out, n, {output_count}, {reverse}
    );
    cudaDeviceSynchronize();
}}
'''


def _radix_sort_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "Thirty-two stable binary partitions implement an unsigned least-significant-bit radix sort.",
    )
    return f'''{header}
constexpr int BLOCK_SIZE = 256;
constexpr int RADIX_BITS = 1;
// Mark zero bits for the current radix pass.
__global__ void radix_mark_zeros(const uint32_t* values, int* prefix, int count, int bit) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) prefix[index] = ((values[index] >> bit) & 1u) == 0u ? 1 : 0;
}}

// Hierarchically scan zero-bit flags. This is the same reusable building
// block used by production compaction and radix-partition pipelines.
__global__ void radix_scan_tiles(
    const int* input, int* output, int* tile_sums, int count
) {{
    __shared__ int values[BLOCK_SIZE];
    const int local = int(threadIdx.x);
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    values[local] = index < count ? input[index] : 0;
    __syncthreads();
    for (int offset = 1; offset < int(blockDim.x); offset <<= 1) {{
        const int addend = local >= offset ? values[local - offset] : 0;
        __syncthreads();
        if (local >= offset) values[local] += addend;
        __syncthreads();
    }}
    if (index < count) output[index] = values[local];
    if (local == int(blockDim.x) - 1) tile_sums[blockIdx.x] = values[local];
}}

__global__ void radix_add_offsets(int* values, const int* tile_sums, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count && blockIdx.x > 0) values[index] += tile_sums[blockIdx.x - 1];
}}

// Scatter zero-bit values before one-bit values while preserving the order
// within both groups, which makes all later radix passes stable.
__global__ void radix_scatter(
    const uint32_t* input, uint32_t* output, const int* zero_prefix, int count, int bit
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {{
        const bool is_zero = ((input[index] >> bit) & 1u) == 0u;
        const int zero_count = zero_prefix[count - 1];
        const int destination = is_zero
            ? zero_prefix[index] - 1
            : zero_count + index - zero_prefix[index];
        output[destination] = input[index];
    }}
}}

__global__ void radix_copy(const uint32_t* input, uint32_t* output, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) output[index] = input[index];
}}

extern "C" void solve({signature}) {{
    static uint32_t* values_a = nullptr;
    static uint32_t* values_b = nullptr;
    static int* prefix = nullptr;
    static int* hierarchy = nullptr;
    static size_t capacity = 0;
    if (size_t(n) > capacity) {{
        if (values_a) cudaFree(values_a);
        if (values_b) cudaFree(values_b);
        if (prefix) cudaFree(prefix);
        if (hierarchy) cudaFree(hierarchy);
        if (cudaMalloc(reinterpret_cast<void**>(&values_a), size_t(n) * sizeof(uint32_t)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&values_b), size_t(n) * sizeof(uint32_t)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&prefix), size_t(n) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&hierarchy), (size_t(n) + 32) * sizeof(int)) != cudaSuccess) return;
        capacity = size_t(n);
    }}
    radix_copy<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(x, values_a, n);
    uint32_t* input = values_a;
    uint32_t* output = values_b;

    // Each bit performs mark, hierarchical prefix scan, and stable scatter.
    for (int bit = 0; bit < 32; bit += RADIX_BITS) {{
        radix_mark_zeros<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(input, prefix, n, bit);
        int* level_values[16];
        int* level_sums[16];
        int level_counts[16];
        int level_count = 0;
        int* cursor = hierarchy;
        const int* scan_input = prefix;
        int* scan_output = prefix;
        int count = n;
        while (true) {{
            const int tiles = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
            int* sums = cursor;
            cursor += tiles;
            radix_scan_tiles<<<tiles, BLOCK_SIZE>>>(scan_input, scan_output, sums, count);
            level_values[level_count] = scan_output;
            level_sums[level_count] = sums;
            level_counts[level_count] = count;
            ++level_count;
            if (tiles == 1) break;
            scan_input = sums;
            scan_output = sums;
            count = tiles;
        }}
        for (int level = level_count - 2; level >= 0; --level) {{
            radix_add_offsets<<<
                (level_counts[level] + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE
            >>>(
                level_values[level], level_sums[level], level_counts[level]
            );
        }}
        radix_scatter<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            input, output, prefix, n, bit
        );
        uint32_t* swap = input; input = output; output = swap;
    }}
    radix_copy<<<(n + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(input, out, n);
    cudaDeviceSynchronize();
}}
'''


def _fft_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "Power-of-two inputs use iterative radix-2 FFT stages; other lengths use a direct fallback.",
    )
    return f'''{header}
// Reorder samples into bit-reversed positions so every later butterfly can
// operate in place without an additional global scratch buffer.
__global__ void fft_bit_reverse(
    const float* real, const float* imag, float* out_real, float* out_imag,
    int n, int bit_count
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) {{
        int value = index;
        int reversed = 0;
        for (int bit = 0; bit < bit_count; ++bit) {{
            reversed = (reversed << 1) | (value & 1);
            value >>= 1;
        }}
        out_real[reversed] = real[index];
        out_imag[reversed] = imag[index];
    }}
}}

// Execute one radix-2 butterfly stage. Stages share one ordered stream because
// each doubles the transform span produced by its predecessor.
__global__ void fft_stage(float* real, float* imag, int n, int span) {{
    const int butterfly = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (butterfly < n / 2) {{
        const int half = span / 2;
        const int group = butterfly / half;
        const int offset = butterfly % half;
        const int left = group * span + offset;
        const int right = left + half;
        const float angle = -2.0f * 3.14159265358979323846f * offset / span;
        const float cosine = cos(angle);
        const float sine = sin(angle);
        const float right_real = real[right];
        const float right_imag = imag[right];
        const float rotated_real = right_real * cosine - right_imag * sine;
        const float rotated_imag = right_real * sine + right_imag * cosine;
        const float left_real = real[left];
        const float left_imag = imag[left];
        real[left] = left_real + rotated_real;
        imag[left] = left_imag + rotated_imag;
        real[right] = left_real - rotated_real;
        imag[right] = left_imag - rotated_imag;
    }}
}}

// Arbitrary lengths are still correct. The direct transform keeps the public
// contract general while the benchmark exercises the fast radix-2 path.
__global__ void fft_direct(
    const float* real, const float* imag, float* out_real, float* out_imag, int n
) {{
    const int frequency = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (frequency < n) {{
        float real_sum = 0.0f;
        float imag_sum = 0.0f;
        for (int sample = 0; sample < n; ++sample) {{
            const float angle = -2.0f * 3.14159265358979323846f * frequency * sample / n;
            const float cosine = cos(angle);
            const float sine = sin(angle);
            real_sum += real[sample] * cosine - imag[sample] * sine;
            imag_sum += real[sample] * sine + imag[sample] * cosine;
        }}
        out_real[frequency] = real_sum;
        out_imag[frequency] = imag_sum;
    }}
}}

extern "C" void solve({signature}) {{
    const bool power_of_two = n > 0 && (n & (n - 1)) == 0;
    if (!power_of_two) {{
        fft_direct<<<(n + 255) / 256, 256>>>(real, imag, out_real, out_imag, n);
        cudaDeviceSynchronize();
        return;
    }}

    int bit_count = 0;
    for (int value = n; value > 1; value >>= 1) ++bit_count;
    fft_bit_reverse<<<(n + 255) / 256, 256>>>(
        real, imag, out_real, out_imag, n, bit_count
    );
    for (int span = 2; span <= n; span <<= 1) {{
        fft_stage<<<((n / 2) + 255) / 256, 256>>>(out_real, out_imag, n, span);
    }}
    cudaDeviceSynchronize();
}}
'''


def _grid_bfs_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "Two device frontier queues advance breadth-first search one level at a time.",
    )
    return f'''{header}
// Initialize distances and seed the first frontier. The source is always the
// sole distance-zero vertex, while every other cell begins unreached.
__global__ void bfs_initialize(
    int* distances, int* frontier, int* counts, int total, int source, int infinity
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    // Give each distance exactly one writer. A separate thread must not race
    // with thread zero while seeding a nonzero source vertex.
    if (index < total) distances[index] = index == source ? 0 : infinity;
    if (index == 0) {{
        frontier[0] = source;
        counts[0] = 1;
        counts[1] = 0;
    }}
}}

// Expand one BFS level. atomicCAS claims each newly reached cell exactly once,
// and atomicAdd reserves its position in the next frontier queue.
__global__ void bfs_expand(
    const int* grid, int* distances, const int* current_frontier, int* next_frontier,
    int* next_count, int current_count, int rows, int cols, int infinity
) {{
    const int item = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (item >= current_count) return;
    const int vertex = current_frontier[item];
    const int row = vertex / cols;
    const int col = vertex % cols;
    const int candidates[4] = {{
        row > 0 ? vertex - cols : -1,
        row + 1 < rows ? vertex + cols : -1,
        col > 0 ? vertex - 1 : -1,
        col + 1 < cols ? vertex + 1 : -1
    }};
    const int next_distance = distances[vertex] + 1;
    for (int direction = 0; direction < 4; ++direction) {{
        const int neighbor = candidates[direction];
        if (neighbor < 0 || grid[neighbor] != 0) continue;
        if (atomicCAS(&distances[neighbor], infinity, next_distance) == infinity) {{
            const int destination = atomicAdd(next_count, 1);
            next_frontier[destination] = neighbor;
        }}
    }}
}}

extern "C" void solve({signature}) {{
    static int* frontier_a = nullptr;
    static int* frontier_b = nullptr;
    static int* counts = nullptr;
    static size_t capacity = 0;
    const int total = rows * cols;
    if (size_t(total) > capacity) {{
        if (frontier_a) cudaFree(frontier_a);
        if (frontier_b) cudaFree(frontier_b);
        if (counts) cudaFree(counts);
        if (cudaMalloc(reinterpret_cast<void**>(&frontier_a), size_t(total) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&frontier_b), size_t(total) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&counts), 2 * sizeof(int)) != cudaSuccess) return;
        capacity = size_t(total);
    }}

    bfs_initialize<<<(total + 255) / 256, 256>>>(
        distances, frontier_a, counts, total, source, infinity
    );
    int* current = frontier_a;
    int* next = frontier_b;
    int current_count = 1;

    // A small device-to-host count transfer terminates each dependent level.
    // Independent levels cannot overlap, so additional streams would not help.
    while (current_count > 0) {{
        cudaMemset(counts + 1, 0, sizeof(int));
        bfs_expand<<<(current_count + 255) / 256, 256>>>(
            grid, distances, current, next, counts + 1, current_count,
            rows, cols, infinity
        );
        cudaMemcpy(&current_count, counts + 1, sizeof(int), cudaMemcpyDeviceToHost);
        int* swap = current; current = next; next = swap;
    }}
    cudaDeviceSynchronize();
}}
'''


def _compaction_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "A predicate scan computes stable output positions before a parallel scatter.",
    )
    return f'''{header}
__global__ void compact_mark(const int* input, int* prefix, int n) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n) prefix[index] = input[index] > 0 ? 1 : 0;
}}

// Scan one tile of predicate flags and expose its aggregate to the next level.
__global__ void compact_scan_tiles(
    const int* input, int* output, int* tile_sums, int count
) {{
    __shared__ int values[256];
    const int local = int(threadIdx.x);
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    values[local] = index < count ? input[index] : 0;
    __syncthreads();
    for (int offset = 1; offset < int(blockDim.x); offset <<= 1) {{
        const int addend = local >= offset ? values[local - offset] : 0;
        __syncthreads();
        if (local >= offset) values[local] += addend;
        __syncthreads();
    }}
    if (index < count) output[index] = values[local];
    if (local == int(blockDim.x) - 1) tile_sums[blockIdx.x] = values[local];
}}

__global__ void compact_add_offsets(int* values, const int* tile_sums, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count && blockIdx.x > 0) values[index] += tile_sums[blockIdx.x - 1];
}}

// Stable prefix positions let all retained values scatter concurrently.
__global__ void compact_scatter(
    const int* input, const int* prefix, int* output, int* count, int n
) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < n && input[index] > 0) output[prefix[index] - 1] = input[index];
    if (index == 0) count[0] = prefix[n - 1];
}}

extern "C" void solve({signature}) {{
    static int* prefix = nullptr;
    static int* hierarchy = nullptr;
    static size_t capacity = 0;
    if (size_t(n) > capacity) {{
        if (prefix) cudaFree(prefix);
        if (hierarchy) cudaFree(hierarchy);
        if (cudaMalloc(reinterpret_cast<void**>(&prefix), size_t(n) * sizeof(int)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&hierarchy), (size_t(n) + 32) * sizeof(int)) != cudaSuccess) return;
        capacity = size_t(n);
    }}
    cudaMemset(out, 0, size_t(n) * sizeof(int));
    compact_mark<<<(n + 255) / 256, 256>>>(x, prefix, n);

    // Build and then propagate the hierarchical predicate prefix.
    int* level_values[16];
    int* level_sums[16];
    int level_counts[16];
    int level_count = 0;
    int* cursor = hierarchy;
    const int* scan_input = prefix;
    int* scan_output = prefix;
    int value_count = n;
    while (true) {{
        const int tiles = (value_count + 255) / 256;
        int* sums = cursor;
        cursor += tiles;
        compact_scan_tiles<<<tiles, 256>>>(scan_input, scan_output, sums, value_count);
        level_values[level_count] = scan_output;
        level_sums[level_count] = sums;
        level_counts[level_count] = value_count;
        ++level_count;
        if (tiles == 1) break;
        scan_input = sums;
        scan_output = sums;
        value_count = tiles;
    }}
    for (int level = level_count - 2; level >= 0; --level) {{
        compact_add_offsets<<<(level_counts[level] + 255) / 256, 256>>>(
            level_values[level], level_sums[level], level_counts[level]
        );
    }}
    compact_scatter<<<(n + 255) / 256, 256>>>(x, prefix, out, count, n);
    cudaDeviceSynchronize();
}}
'''


def _ols_program(
    declarations: list[str], complexity: str, time_limit_ms: float
) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "A parallel Welford covariance reduction avoids cancellation in the regression fit.",
    )
    return f'''{header}
struct OlsState {{
    double count;
    double mean_x;
    double mean_y;
    double m2_x;
    double covariance;
}};

__device__ OlsState ols_merge(OlsState left, OlsState right) {{
    if (left.count == 0.0) return right;
    if (right.count == 0.0) return left;
    const double count = left.count + right.count;
    const double delta_x = right.mean_x - left.mean_x;
    const double delta_y = right.mean_y - left.mean_y;
    const double cross_weight = left.count * right.count / count;
    return OlsState{{
        count,
        left.mean_x + delta_x * right.count / count,
        left.mean_y + delta_y * right.count / count,
        left.m2_x + right.m2_x + delta_x * delta_x * cross_weight,
        left.covariance + right.covariance + delta_x * delta_y * cross_weight
    }};
}}

// Form stable partial covariance states without global atomics.
__global__ void ols_reduce(const float* x, const float* y, OlsState* partials, int n) {{
    __shared__ OlsState states[256];
    const int local = int(threadIdx.x);
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    states[local] = index < n
        ? OlsState{{1.0, double(x[index]), double(y[index]), 0.0, 0.0}}
        : OlsState{{0.0, 0.0, 0.0, 0.0, 0.0}};
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {{
        if (local < stride) states[local] = ols_merge(states[local], states[local + stride]);
        __syncthreads();
    }}
    if (local == 0) partials[blockIdx.x] = states[0];
}}

// Merge block states cooperatively, then produce the two scalar coefficients.
__global__ void ols_finalize(const OlsState* partials, int partial_count, float* out) {{
    __shared__ OlsState states[256];
    const int local = int(threadIdx.x);
    OlsState state{{0.0, 0.0, 0.0, 0.0, 0.0}};
    for (int index = local; index < partial_count; index += int(blockDim.x)) {{
        state = ols_merge(state, partials[index]);
    }}
    states[local] = state;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {{
        if (local < stride) states[local] = ols_merge(states[local], states[local + stride]);
        __syncthreads();
    }}
    if (local == 0) {{
        const double slope = states[0].covariance / states[0].m2_x;
        out[0] = float(slope);
        out[1] = float(states[0].mean_y - slope * states[0].mean_x);
    }}
}}

extern "C" void solve({signature}) {{
    const int partial_count = (n + 255) / 256;
    static OlsState* partials = nullptr;
    static size_t capacity = 0;
    if (size_t(partial_count) > capacity) {{
        if (partials) cudaFree(partials);
        if (cudaMalloc(reinterpret_cast<void**>(&partials), size_t(partial_count) * sizeof(OlsState)) != cudaSuccess) return;
        capacity = size_t(partial_count);
    }}
    ols_reduce<<<partial_count, 256>>>(x, y, partials, n);
    ols_finalize<<<1, 256>>>(partials, partial_count, out);
    cudaDeviceSynchronize();
}}
'''


def _apsp_program(declarations: list[str], complexity: str, time_limit_ms: float) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "Floyd-Warshall keeps its sequential middle-vertex phases but parallelizes every matrix phase.",
    )
    return f'''{header}
// Relax all source-target pairs for one middle vertex in parallel. Launches
// stay on one stream because phase k + 1 depends on every result from phase k.
__global__ void apsp_relax(float* distances, int n, int middle) {{
    const int target = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int source = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (source < n && target < n) {{
        const int index = source * n + target;
        const float through_middle =
            distances[source * n + middle] + distances[middle * n + target];
        distances[index] = min(distances[index], through_middle);
    }}
}}

extern "C" void solve({signature}) {{
    const size_t bytes = size_t(n) * size_t(n) * sizeof(float);
    cudaMemcpy(out, weights, bytes, cudaMemcpyDeviceToDevice);

    // Default-stream ordering is the global synchronization between phases.
    const dim3 threads(16, 16, 1);
    const dim3 blocks((n + 15) / 16, (n + 15) / 16, 1);
    for (int middle = 0; middle < n; ++middle) {{
        apsp_relax<<<blocks, threads>>>(out, n, middle);
    }}
    cudaDeviceSynchronize();
}}
'''


def _dft2d_program(declarations: list[str], complexity: str, time_limit_ms: float) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "The separable transform performs row DFTs followed by column DFTs.",
    )
    return f'''{header}
// Transform every row. Each thread owns one row-frequency pair and writes a
// temporary complex value used by the column pass.
__global__ void dft2d_rows(
    const float* real, const float* imag, float* temp_real, float* temp_imag,
    int rows, int cols
) {{
    const int frequency = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (row < rows && frequency < cols) {{
        float real_sum = 0.0f;
        float imag_sum = 0.0f;
        for (int sample = 0; sample < cols; ++sample) {{
            const float angle = -2.0f * 3.14159265358979323846f * frequency * sample / cols;
            const float cosine = cos(angle);
            const float sine = sin(angle);
            const int index = row * cols + sample;
            real_sum += real[index] * cosine - imag[index] * sine;
            imag_sum += real[index] * sine + imag[index] * cosine;
        }}
        const int index = row * cols + frequency;
        temp_real[index] = real_sum;
        temp_imag[index] = imag_sum;
    }}
}}

// Transform each temporary column to finish the 2D DFT. This pass must wait
// for the row transform, so streams would add synchronization without overlap.
__global__ void dft2d_columns(
    const float* temp_real, const float* temp_imag, float* out_real, float* out_imag,
    int rows, int cols
) {{
    const int column = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int frequency = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (frequency < rows && column < cols) {{
        float real_sum = 0.0f;
        float imag_sum = 0.0f;
        for (int sample = 0; sample < rows; ++sample) {{
            const float angle = -2.0f * 3.14159265358979323846f * frequency * sample / rows;
            const float cosine = cos(angle);
            const float sine = sin(angle);
            const int index = sample * cols + column;
            real_sum += temp_real[index] * cosine - temp_imag[index] * sine;
            imag_sum += temp_real[index] * sine + temp_imag[index] * cosine;
        }}
        const int index = frequency * cols + column;
        out_real[index] = real_sum;
        out_imag[index] = imag_sum;
    }}
}}

extern "C" void solve({signature}) {{
    static float* temp_real = nullptr;
    static float* temp_imag = nullptr;
    static size_t capacity = 0;
    const size_t count = size_t(rows) * size_t(cols);
    if (count > capacity) {{
        if (temp_real) cudaFree(temp_real);
        if (temp_imag) cudaFree(temp_imag);
        if (cudaMalloc(reinterpret_cast<void**>(&temp_real), count * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&temp_imag), count * sizeof(float)) != cudaSuccess) return;
        capacity = count;
    }}

    const dim3 threads(16, 16, 1);
    const dim3 row_blocks((cols + 15) / 16, (rows + 15) / 16, 1);
    dft2d_rows<<<row_blocks, threads>>>(real, imag, temp_real, temp_imag, rows, cols);
    const dim3 column_blocks((cols + 15) / 16, (rows + 15) / 16, 1);
    dft2d_columns<<<column_blocks, threads>>>(
        temp_real, temp_imag, out_real, out_imag, rows, cols
    );
    cudaDeviceSynchronize();
}}
'''


def _transformer_program_parts(
    declarations: list[str], complexity: str, time_limit_ms: float, *, rms: bool
) -> tuple[str, str, str, str, str]:
    signature = ", ".join(declarations)
    operation_name = "RMS normalization and SiLU gating" if rms else "layer normalization and GELU"
    header = _program_header(
        complexity,
        time_limit_ms,
        f"{operation_name} are split into ordered data-parallel stages.",
    )
    normalize_name = "transformer_rms_normalize" if rms else "transformer_layer_normalize"
    normalize_body = '''
    float total = 0.0f;
    for (int feature = int(threadIdx.x); feature < dim; feature += int(blockDim.x)) {
        const float value = x[row * dim + feature];
        total += value * value;
    }
    shared_values[threadIdx.x] = total;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (int(threadIdx.x) < stride) shared_values[threadIdx.x] += shared_values[threadIdx.x + stride];
        __syncthreads();
    }
    const float inverse_scale = 1.0f / sqrt(shared_values[0] / dim + eps);
    for (int feature = int(threadIdx.x); feature < dim; feature += int(blockDim.x)) {
        normalized[row * dim + feature] = x[row * dim + feature] * inverse_scale;
    }
''' if rms else '''
    float total = 0.0f;
    float square_total = 0.0f;
    for (int feature = int(threadIdx.x); feature < dim; feature += int(blockDim.x)) {
        const float value = x[row * dim + feature];
        total += value;
        square_total += value * value;
    }
    shared_values[threadIdx.x] = total;
    shared_squares[threadIdx.x] = square_total;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (int(threadIdx.x) < stride) {
            shared_values[threadIdx.x] += shared_values[threadIdx.x + stride];
            shared_squares[threadIdx.x] += shared_squares[threadIdx.x + stride];
        }
        __syncthreads();
    }
    const float mean = shared_values[0] / dim;
    const float variance = shared_squares[0] / dim - mean * mean;
    const float inverse_scale = 1.0f / sqrt(max(variance, 0.0f) + eps);
    for (int feature = int(threadIdx.x); feature < dim; feature += int(blockDim.x)) {
        normalized[row * dim + feature] = (x[row * dim + feature] - mean) * inverse_scale;
    }
'''
    activation = (
        "const float sigmoid = 1.0f / (1.0f + exp(-value));\n"
        "        activated[index] = value * sigmoid * value;"
        if rms
        else
        "const float coefficient = sqrt(2.0f / 3.14159265358979323846f);\n"
        "        activated[index] = 0.5f * value * (1.0f + tanh(coefficient * (value + 0.044715f * value * value * value)));"
    )
    return signature, header, normalize_name, normalize_body, activation


def _row_collective_program(
    declarations: list[str], complexity: str, time_limit_ms: float, operation: str
) -> str:
    signature = ", ".join(declarations)
    header = _program_header(
        complexity,
        time_limit_ms,
        "One block cooperates on each row using shared-memory reductions.",
    )
    if operation == "matvec":
        kernel = '''__global__ void kernel(
    const float* matrix, const float* vector, float* out, int rows, int cols
) {
    __shared__ float partial[256];
    const int row = int(blockIdx.x);
    const int local = int(threadIdx.x);

    // Each thread accumulates a strided portion of the row-vector product.
    float total = 0.0f;
    for (int col = local; col < cols; col += int(blockDim.x)) {
        total += matrix[row * cols + col] * vector[col];
    }
    partial[local] = total;
    __syncthreads();

    // Reduce partial products inside the block and publish one row result.
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (local < stride) partial[local] += partial[local + stride];
        __syncthreads();
    }
    if (local == 0) out[row] = partial[0];
}
'''
        launch = "kernel<<<blocks_per_grid, threads_per_block>>>(matrix, vector, out, rows, cols);"
    elif operation == "softmax":
        kernel = '''__global__ void kernel(
    const float* x, float* out, int rows, int cols, float eps
) {
    __shared__ float partial[256];
    const int row = int(blockIdx.x);
    const int local = int(threadIdx.x);

    // Find one stable subtraction constant for the complete row.
    float local_maximum = -CUDART_INF_F;
    for (int col = local; col < cols; col += int(blockDim.x)) {
        local_maximum = max(local_maximum, x[row * cols + col]);
    }
    partial[local] = local_maximum;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (local < stride) partial[local] = max(partial[local], partial[local + stride]);
        __syncthreads();
    }
    const float maximum = partial[0];
    __syncthreads();

    // Reduce the shifted exponentials, then normalize columns in parallel.
    float local_sum = 0.0f;
    for (int col = local; col < cols; col += int(blockDim.x)) {
        local_sum += exp(x[row * cols + col] - maximum);
    }
    partial[local] = local_sum;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (local < stride) partial[local] += partial[local + stride];
        __syncthreads();
    }
    const float normalizer = partial[0];
    for (int col = local; col < cols; col += int(blockDim.x)) {
        out[row * cols + col] = exp(x[row * cols + col] - maximum) / normalizer;
    }
}
'''
        launch = "kernel<<<blocks_per_grid, threads_per_block>>>(x, out, rows, cols, eps);"
    elif operation == "layernorm":
        kernel = '''__global__ void kernel(
    const float* x, float* out, int rows, int cols, float eps
) {
    __shared__ float sums[256];
    const int row = int(blockIdx.x);
    const int local = int(threadIdx.x);

    // Reduce the mean first, then centered squares. This two-pass form avoids
    // the catastrophic cancellation in E[x^2] - E[x]^2.
    float local_sum = 0.0f;
    for (int col = local; col < cols; col += int(blockDim.x)) {
        local_sum += x[row * cols + col];
    }
    sums[local] = local_sum;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (local < stride) sums[local] += sums[local + stride];
        __syncthreads();
    }
    const float mean = sums[0] / cols;
    __syncthreads();
    float local_variance = 0.0f;
    for (int col = local; col < cols; col += int(blockDim.x)) {
        const float centered = x[row * cols + col] - mean;
        local_variance += centered * centered;
    }
    sums[local] = local_variance;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (local < stride) sums[local] += sums[local + stride];
        __syncthreads();
    }
    const float variance = sums[0] / cols;
    const float inverse_scale = 1.0f / sqrt(variance + eps);
    for (int col = local; col < cols; col += int(blockDim.x)) {
        out[row * cols + col] = (x[row * cols + col] - mean) * inverse_scale;
    }
}
'''
        launch = "kernel<<<blocks_per_grid, threads_per_block>>>(x, out, rows, cols, eps);"
    elif operation == "rmsnorm":
        kernel = '''__global__ void kernel(
    const float* x, float* out, int rows, int cols, float eps
) {
    __shared__ float square_sums[256];
    const int row = int(blockIdx.x);
    const int local = int(threadIdx.x);

    // Reduce the row's squared magnitude cooperatively.
    float local_square_sum = 0.0f;
    for (int col = local; col < cols; col += int(blockDim.x)) {
        const float value = x[row * cols + col];
        local_square_sum += value * value;
    }
    square_sums[local] = local_square_sum;
    __syncthreads();
    for (int stride = int(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (local < stride) square_sums[local] += square_sums[local + stride];
        __syncthreads();
    }

    // Apply the shared inverse RMS to all columns in the row.
    const float inverse_rms = 1.0f / sqrt(square_sums[0] / cols + eps);
    for (int col = local; col < cols; col += int(blockDim.x)) {
        out[row * cols + col] = x[row * cols + col] * inverse_rms;
    }
}
'''
        launch = "kernel<<<blocks_per_grid, threads_per_block>>>(x, out, rows, cols, eps);"
    else:
        raise KeyError(f"No row-collective CUDA solution for '{operation}'.")
    return f'''{header}
{kernel}
extern "C" void solve({signature}) {{
    const dim3 threads_per_block(256, 1, 1);
    const dim3 blocks_per_grid(rows, 1, 1);
    {launch}
    cudaDeviceSynchronize();
}}
'''
def _transformer_block_program(
    declarations: list[str], complexity: str, time_limit_ms: float, *, rms: bool
) -> str:
    signature, header, normalize_name, normalize_body, activation = _transformer_program_parts(
        declarations, complexity, time_limit_ms, rms=rms
    )
    return f'''{header}
// Normalize one row per block. Shared-memory reductions avoid recomputing row
// statistics independently for every output feature.
__global__ void {normalize_name}(
    const float* x, float* normalized, int rows, int dim, float eps
) {{
    __shared__ float shared_values[256];
    __shared__ float shared_squares[256];
    const int row = int(blockIdx.x);
    if (row >= rows) return;
{normalize_body}
}}

// Apply the dense mixing matrix and the first residual connection.
__global__ void transformer_mix(
    const float* x, const float* normalized, const float* mix, float* mixed,
    int rows, int dim
) {{
    __shared__ float row_tile[16][16];
    __shared__ float weight_tile[16][16];
    const int output = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = int(blockIdx.y * blockDim.y + threadIdx.y);
    float total = row < rows && output < dim ? x[row * dim + output] : 0.0f;
    for (int tile = 0; tile < dim; tile += 16) {{
        const int feature = tile + int(threadIdx.x);
        const int weight_output = int(blockIdx.x * 16 + threadIdx.y);
        row_tile[threadIdx.y][threadIdx.x] = row < rows && feature < dim
            ? normalized[row * dim + feature] : 0.0f;
        weight_tile[threadIdx.y][threadIdx.x] = weight_output < dim && feature < dim
            ? mix[weight_output * dim + feature] : 0.0f;
        __syncthreads();
        for (int inner = 0; inner < 16; ++inner) {{
            total += row_tile[threadIdx.y][inner] * weight_tile[threadIdx.x][inner];
        }}
        __syncthreads();
    }}
    if (row < rows && output < dim) mixed[row * dim + output] = total;
}}

// Compute the pointwise feed-forward activation once per hidden value.
__global__ void transformer_activate(const float* mixed, float* activated, int count) {{
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {{
        const float value = mixed[index];
        {activation}
    }}
}}

// Project activated hidden values and add the second residual connection.
__global__ void transformer_output(
    const float* mixed, const float* activated, const float* ff, float* out,
    int rows, int dim
) {{
    __shared__ float activation_tile[16][16];
    __shared__ float weight_tile[16][16];
    const int output = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = int(blockIdx.y * blockDim.y + threadIdx.y);
    float total = row < rows && output < dim ? mixed[row * dim + output] : 0.0f;
    for (int tile = 0; tile < dim; tile += 16) {{
        const int hidden = tile + int(threadIdx.x);
        const int weight_output = int(blockIdx.x * 16 + threadIdx.y);
        activation_tile[threadIdx.y][threadIdx.x] = row < rows && hidden < dim
            ? activated[row * dim + hidden] : 0.0f;
        weight_tile[threadIdx.y][threadIdx.x] = weight_output < dim && hidden < dim
            ? ff[weight_output * dim + hidden] : 0.0f;
        __syncthreads();
        for (int inner = 0; inner < 16; ++inner) {{
            total += activation_tile[threadIdx.y][inner] * weight_tile[threadIdx.x][inner];
        }}
        __syncthreads();
    }}
    if (row < rows && output < dim) out[row * dim + output] = total;
}}

extern "C" void solve({signature}) {{
    static float* normalized = nullptr;
    static float* mixed = nullptr;
    static float* activated = nullptr;
    static size_t capacity = 0;
    const size_t count = size_t(rows) * size_t(dim);
    if (count > capacity) {{
        if (normalized) cudaFree(normalized);
        if (mixed) cudaFree(mixed);
        if (activated) cudaFree(activated);
        if (cudaMalloc(reinterpret_cast<void**>(&normalized), count * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&mixed), count * sizeof(float)) != cudaSuccess) return;
        if (cudaMalloc(reinterpret_cast<void**>(&activated), count * sizeof(float)) != cudaSuccess) return;
        capacity = count;
    }}

    // These stages are data-dependent, so one ordered stream is both clearer
    // and faster than creating streams that must immediately wait on events.
    {normalize_name}<<<rows, 256>>>(x, normalized, rows, dim, eps);
    const dim3 threads(16, 16, 1);
    const dim3 blocks((dim + 15) / 16, (rows + 15) / 16, 1);
    transformer_mix<<<blocks, threads>>>(x, normalized, mix, mixed, rows, dim);
    transformer_activate<<<(count + 255) / 256, 256>>>(mixed, activated, int(count));
    transformer_output<<<blocks, threads>>>(mixed, activated, ff, out, rows, dim);
    cudaDeviceSynchronize();
}}
'''


def model_cuda_code(task_id: str) -> str:
    """Return a readable CUDA reference for supported curriculum levels."""
    spec, declarations, (global_x, global_y, global_z) = cuda_kernel_contract(task_id)
    body = CUDA_SOLUTION_BODIES.get(spec.operation)
    if body is None:
        raise KeyError(f"No CUDA model solution for operation '{spec.operation}'.")
    performance = performance_spec(spec.operation)
    performance = replace(
        performance,
        complexity=cuda_reference_complexity(spec.operation),
    )
    if spec.operation in {"reduce_sum", "reduce_max", "dot", "count", "monte_carlo", "mse"}:
        return _reduction_program(
            declarations, performance.complexity, performance.time_limit_ms, spec.operation
        )
    if spec.operation == "histogram":
        return _histogram_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation in {"count2d", "count3d", "subarray1d", "subarray2d", "subarray3d", "ppo"}:
        return _scalar_reduction_program(
            declarations, performance.complexity, performance.time_limit_ms, spec.operation
        )
    if spec.operation == "max_window_sum":
        return _max_window_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation in {"attention", "causal_attention", "sliding_attention"}:
        return _attention_program(
            declarations, performance.complexity, performance.time_limit_ms, spec.operation
        )
    if spec.operation in {"alibi_attention", "attention_sinks", "decaying_attention", "gqa", "int8_kv_attention", "mha", "mhca"}:
        return _score_once_attention_program(
            declarations, performance.complexity, performance.time_limit_ms, spec.operation
        )
    if spec.operation in {"batchnorm", "fused_residual_rms", "grpo", "group_norm"}:
        return _cooperative_norm_program(
            declarations, performance.complexity, performance.time_limit_ms, spec.operation
        )
    if spec.operation in {"lora", "swiglu_mlp"}:
        return _factorized_program(declarations, performance.complexity, performance.time_limit_ms, spec.operation)
    if spec.operation in {"linear_recurrence", "ssm_scan", "gae"}:
        return _recurrent_scan_program(declarations, performance.complexity, performance.time_limit_ms, spec.operation)
    if spec.operation == "top_p":
        return _nucleus_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "segmented_scan":
        return _segmented_scan_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "parallel_merge":
        return _thrust_collective_program(declarations, performance.complexity, performance.time_limit_ms, spec.operation)
    if spec.operation == "moe_topk":
        return _router_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "digit_adder":
        return _digit_adder_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "spmv":
        return _spmv_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation in {"batched_matmul", "fp16_batched_matmul"}:
        return _batched_matmul_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "cross_entropy":
        return _cross_entropy_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "matrix_power":
        return _matrix_power_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "inclusive_scan":
        return _scan_program(
            declarations, performance.complexity, performance.time_limit_ms, exclusive=False
        )
    if spec.operation == "exclusive_scan":
        return _scan_program(
            declarations, performance.complexity, performance.time_limit_ms, exclusive=True
        )
    if spec.operation == "monte_carlo_integral":
        return _sampled_integral_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "sort":
        return _signed_radix_program(
            declarations, performance.complexity, performance.time_limit_ms, topk=False
        )
    if spec.operation == "topk":
        return _signed_radix_program(
            declarations, performance.complexity, performance.time_limit_ms, topk=True
        )
    if spec.operation == "radix_sort":
        return _radix_sort_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "fft1d":
        return _fft_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "bfs_grid":
        return _grid_bfs_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "compact":
        return _compaction_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "ols":
        return _ols_program(
            declarations, performance.complexity, performance.time_limit_ms
        )
    if spec.operation == "linear_attention":
        return _linear_attention_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "apsp":
        return _apsp_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "dft2d":
        return _dft2d_program(declarations, performance.complexity, performance.time_limit_ms)
    if spec.operation == "gpt2_block":
        return _transformer_block_program(
            declarations, performance.complexity, performance.time_limit_ms, rms=False
        )
    if spec.operation == "llama_block":
        return _transformer_block_program(
            declarations, performance.complexity, performance.time_limit_ms, rms=True
        )
    if spec.operation in {"matvec", "softmax", "layernorm", "rmsnorm"}:
        return _row_collective_program(
            declarations, performance.complexity, performance.time_limit_ms, spec.operation
        )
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
