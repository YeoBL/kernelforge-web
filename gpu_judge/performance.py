"""Shared native-CUDA performance contracts for every curriculum operation."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PerformanceSpec:
    complexity: str
    tier: str
    preferred_unit: str
    time_limit_ms: float


_COMPLEXITY: dict[str, tuple[str, str]] = {
    "copy": ("O(n)", "linear"),
    "add": ("O(n)", "linear"),
    "sub": ("O(n)", "linear"),
    "mul": ("O(n)", "linear"),
    "saxpy": ("O(n)", "linear"),
    "relu": ("O(n)", "linear"),
    "leaky_relu": ("O(n)", "linear"),
    "sigmoid": ("O(n)", "linear"),
    "silu": ("O(n)", "linear"),
    "tanh": ("O(n)", "linear"),
    "gelu": ("O(n)", "linear"),
    "clamp": ("O(n)", "linear"),
    "threshold": ("O(n)", "linear"),
    "invert": ("O(n)", "linear"),
    "grayscale": ("O(pixels)", "linear"),
    "reverse": ("O(n)", "linear"),
    "interleave": ("O(n)", "linear"),
    "matrix_add": ("O(rows × cols)", "linear"),
    "transpose": ("O(rows × cols)", "linear"),
    "matvec": ("O(rows × cols)", "structured"),
    "matmul": ("O(m × n × k)", "cubic"),
    "reduce_sum": ("O(n)", "linear"),
    "reduce_max": ("O(n)", "linear"),
    "dot": ("O(n)", "linear"),
    "histogram": ("O(n)", "linear"),
    "count": ("O(n)", "linear"),
    "inclusive_scan": ("O(n²) for the reference implementation", "quadratic"),
    "exclusive_scan": ("O(n²) for the reference implementation", "quadratic"),
    "compact": ("O(n²) for the stable reference implementation", "quadratic"),
    "sort": ("O(n²) for rank-based sorting", "quadratic"),
    "topk": ("O(k × n²) for rank-based selection", "very_high"),
    "conv1d": ("O(n × filter_width)", "linear"),
    "blur1d": ("O(n × filter_width)", "linear"),
    "jacobi2d": ("O(rows × cols)", "linear"),
    "maxpool2d": ("O(out_rows × out_cols)", "linear"),
    "softmax": ("O(rows × cols)", "structured"),
    "layernorm": ("O(rows × cols)", "structured"),
    "rmsnorm": ("O(rows × cols)", "structured"),
    "embedding": ("O(tokens × dim)", "linear"),
    "attention": ("O(seq² × (dim + value_dim))", "quadratic"),
    "monte_carlo": ("O(n)", "linear"),
    "kmeans": ("O(points × centers × dim)", "structured"),
    "nbody": ("O(bodies²)", "quadratic"),
    "bfs": ("O(edges)", "linear"),
    "causal_attention": ("O(seq² × dim)", "quadratic"),
    "sliding_attention": ("O(seq × window × dim)", "structured"),
    "iterated_hash": ("O(n × rounds)", "structured"),
    "affine_projection": ("O(batch × outputs × inputs)", "structured"),
    "swiglu_gate": ("O(n)", "linear"),
    "geglu_gate": ("O(n)", "linear"),
    "conv2d": ("O(rows × cols × kernel_rows × kernel_cols)", "structured"),
    "conv3d": ("O(depth × rows × cols × kernel_volume)", "structured"),
    "spmv": ("O(nnz)", "linear"),
    "cross_entropy": ("O(rows × cols)", "structured"),
    "mse": ("O(n)", "linear"),
    "gaussian_blur2d": ("O(rows × cols × kernel_area)", "structured"),
    "batched_matmul": ("O(batch × m × n × k)", "cubic"),
    "int8_matmul": ("O(m × n × k)", "cubic"),
    "ols": ("O(n)", "linear"),
    "logistic": ("O(rows × cols)", "structured"),
    "monte_carlo_integral": ("O(n)", "linear"),
    "matrix_power": ("O(exponent × n^(exponent + 1)) for the reference implementation", "very_high"),
    "nearest_neighbor": ("O(queries × references × dim)", "structured"),
    "batchnorm": ("O(rows × cols)", "structured"),
    "count2d": ("O(rows × cols)", "linear"),
    "count3d": ("O(depth × rows × cols)", "linear"),
    "subarray1d": ("O(end − start)", "linear"),
    "subarray2d": ("O(selected_rows × selected_cols)", "linear"),
    "subarray3d": ("O(selected_depth × selected_rows × selected_cols)", "linear"),
    "max_window_sum": ("O((n − width + 1) × width)", "quadratic"),
    "alibi_attention": ("O(seq² × dim)", "quadratic"),
    "fp16_batched_matmul": ("O(batch × m × n × k)", "cubic"),
    "fp16_dot": ("O(n)", "linear"),
    "top_p": ("O(n²) for pairwise rank computation", "quadratic"),
    "rope": ("O(seq × dim)", "linear"),
    "dequant": ("O(n)", "linear"),
    "moe_topk": ("O(tokens × topk × experts²) for rank-based routing", "very_high"),
    "segmented_scan": ("O(n²) in the worst case", "quadratic"),
    "parallel_merge": ("O((m + n)²) for rank-based merging", "quadratic"),
    "spmm": ("O(cols × nnz)", "structured"),
    "digit_adder": ("O(n²) for per-digit carry reconstruction", "quadratic"),
    "dft2d": ("O(rows² × cols²)", "very_high"),
    "gqa": ("O(heads × seq² × dim)", "quadratic"),
    "int4_matmul": ("O(m × n × k)", "cubic"),
    "linear_recurrence": ("O(batch × length)", "linear"),
    "fused_residual_rms": ("O(rows × cols)", "structured"),
    "swiglu_mlp": ("O(batch × model × hidden)", "cubic"),
    "lora": ("O(batch × (inputs × outputs + rank × (inputs + outputs)))", "structured"),
    "speculative_verify": ("O(n)", "linear"),
    "depthwise_causal": ("O(batch × length × channels × width)", "structured"),
    "decaying_attention": ("O(seq² × dim)", "quadratic"),
    "ssm_scan": ("O(batch × length)", "linear"),
    "int8_kv_attention": ("O(seq × dim)", "structured"),
    "group_norm": ("O(batch × channels × spatial)", "structured"),
    "ppo": ("O(n)", "linear"),
    "dpo": ("O(n)", "linear"),
    "grpo": ("O(groups × width)", "linear"),
    "gae": ("O(batch × length)", "linear"),
    "attention_backward": ("O(queries × keys × dim)", "quadratic"),
    "attention_sinks": ("O(seq² × dim)", "quadratic"),
    "mha": ("O(heads × seq² × dim)", "quadratic"),
    "boids": ("O(n²)", "quadratic"),
    "mhca": ("O(heads × queries × keys × dim)", "quadratic"),
    "radix_sort": ("O(bits × n²) for the stable teaching reference", "very_high"),
    "fft1d": ("O(n²) for the direct reference transform", "quadratic"),
    "bfs_grid": ("O(vertices × edges) for repeated relaxation", "very_high"),
    "linear_attention": ("O(seq² × dim) for the teaching reference", "quadratic"),
    "apsp": ("O(n³)", "cubic"),
    "gpt2_block": ("O(rows × dim³) for the unfused teaching reference", "very_high"),
    "llama_block": ("O(rows × dim³) for the unfused teaching reference", "very_high"),
}

# Slowest model-solution maximum-of-five timing observed across two independent
# Modal T4 containers using the dedicated workload for each operation.  The
# limits below are derived from this slower baseline, not from the complexity
# label: absolute GPU time differs too much between operations for tier-wide
# limits to be meaningful.
_CALIBRATED_MODEL_WORST_MS: dict[str, float] = {
    "copy": 0.044960,
    "add": 0.024960,
    "sub": 0.019712,
    "mul": 0.019904,
    "saxpy": 0.020448,
    "relu": 0.024544,
    "leaky_relu": 0.018208,
    "sigmoid": 0.016800,
    "silu": 0.016768,
    "tanh": 0.018432,
    "gelu": 0.017696,
    "clamp": 0.016480,
    "threshold": 0.018112,
    "invert": 0.016224,
    "grayscale": 0.024576,
    "reverse": 0.016416,
    "interleave": 0.021856,
    "matrix_add": 0.029760,
    "transpose": 0.028096,
    "matvec": 0.116320,
    "matmul": 0.056960,
    "reduce_sum": 0.475136,
    "reduce_max": 0.073600,
    "dot": 0.440352,
    "histogram": 0.205216,
    "count": 0.024512,
    "inclusive_scan": 0.104320,
    "exclusive_scan": 0.098080,
    "compact": 0.093600,
    "sort": 137.733414,
    "topk": 1.235040,
    "conv1d": 0.019968,
    "blur1d": 0.025024,
    "jacobi2d": 0.025856,
    "maxpool2d": 0.027648,
    "softmax": 0.266240,
    "layernorm": 0.268544,
    "rmsnorm": 0.168384,
    "embedding": 0.028576,
    "attention": 0.501632,
    "causal_attention": 0.409696,
    "sliding_attention": 4.575808,
    "monte_carlo": 0.124928,
    "kmeans": 0.065600,
    "nbody": 0.792704,
    "bfs": 0.205952,
    "iterated_hash": 0.014624,
    "affine_projection": 0.139296,
    "swiglu_gate": 0.022816,
    "geglu_gate": 0.019680,
    "conv2d": 0.020896,
    "conv3d": 0.064896,
    "spmv": 0.031872,
    "cross_entropy": 0.143840,
    "mse": 0.474336,
    "gaussian_blur2d": 0.026624,
    "batched_matmul": 0.155648,
    "int8_matmul": 0.034880,
    "ols": 10.896896,
    "logistic": 0.137184,
    "monte_carlo_integral": 0.473056,
    "matrix_power": 3.955776,
    "nearest_neighbor": 0.167872,
    "batchnorm": 2.586944,
    "count2d": 0.018432,
    "count3d": 0.077408,
    "subarray1d": 4.233152,
    "subarray2d": 8.921216,
    "subarray3d": 9.359328,
    "max_window_sum": 0.030848,
    "alibi_attention": 1.185248,
    "fp16_batched_matmul": 0.111008,
    "fp16_dot": 0.472416,
    "top_p": 0.100608,
    "rope": 0.026752,
    "dequant": 0.025152,
    "moe_topk": 1.497120,
    "segmented_scan": 0.442624,
    "parallel_merge": 0.763904,
    "spmm": 0.064096,
    "digit_adder": 0.308800,
    "dft2d": 0.979328,
    "gqa": 0.462976,
    "int4_matmul": 0.041568,
    "linear_recurrence": 0.287296,
    "fused_residual_rms": 0.361984,
    "swiglu_mlp": 0.765504,
    "lora": 1.227776,
    "speculative_verify": 0.023680,
    "depthwise_causal": 0.021696,
    "decaying_attention": 0.717920,
    "ssm_scan": 0.626688,
    "int8_kv_attention": 3.423232,
    "group_norm": 0.069632,
    "ppo": 0.466144,
    "dpo": 0.033120,
    "grpo": 0.226912,
    "gae": 0.179904,
    "attention_backward": 0.022624,
    "attention_sinks": 0.400800,
    "mha": 0.451200,
    "boids": 0.614656,
    "mhca": 0.948224,
    "radix_sort": 8.009728,
    "fft1d": 1.501824,
    "bfs_grid": 424.933289,
    "linear_attention": 0.354304,
    "apsp": 185.489410,
    "gpt2_block": 2.118112,
    "llama_block": 3.170240,
}

_MODEL_CLEARANCE_MULTIPLIER = 4.0
_MINIMUM_LIMIT_MS = 0.25


def _nice_limit_ms(model_worst_ms: float) -> float:
    """Round a conservative model-safe limit to a readable boundary."""

    value = max(_MINIMUM_LIMIT_MS, model_worst_ms * _MODEL_CLEARANCE_MULTIPLIER)
    if value < 1.0:
        return math.ceil(value * 20.0 - 1e-12) / 20.0
    if value < 10.0:
        return math.ceil(value * 10.0 - 1e-12) / 10.0
    if value < 100.0:
        return math.ceil(value * 2.0 - 1e-12) / 2.0
    if value < 1_000.0:
        return math.ceil(value / 5.0 - 1e-12) * 5.0
    return math.ceil(value / 25.0 - 1e-12) * 25.0


def performance_spec(operation: str) -> PerformanceSpec:
    try:
        complexity, tier = _COMPLEXITY[operation]
        calibrated_model_ms = _CALIBRATED_MODEL_WORST_MS[operation]
    except KeyError as error:
        raise KeyError(f"No performance contract for operation '{operation}'.") from error
    limit = _nice_limit_ms(calibrated_model_ms)
    unit = "µs" if calibrated_model_ms < 1.0 else "ms"
    return PerformanceSpec(complexity, tier, unit, limit)


def covered_operations() -> frozenset[str]:
    if set(_COMPLEXITY) != set(_CALIBRATED_MODEL_WORST_MS):
        raise RuntimeError("complexity and CUDA calibration maps cover different operations")
    return frozenset(_COMPLEXITY)


__all__ = ["PerformanceSpec", "covered_operations", "performance_spec"]
