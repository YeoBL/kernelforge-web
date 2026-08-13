"""Cooperative CuTe programs for routing and associative scan tasks."""

from __future__ import annotations


SCRATCH_CONTRACTS: dict[str, dict[str, str]] = {
    "moe_topk": {
        "scratch_ranks": "Int64[tokens * experts]",
        "scratch_totals": "Float32[tokens]",
    },
    "digit_adder": {
        "scratch_carry_left": "Int64[n]",
        "scratch_carry_right": "Int64[n]",
    },
    "ssm_scan": {
        "scratch_left_a": "Float32[batch * length]",
        "scratch_left_b": "Float32[batch * length]",
        "scratch_right_a": "Float32[batch * length]",
        "scratch_right_b": "Float32[batch * length]",
    },
    "gae": {
        "scratch_left_a": "Float32[batch * length]",
        "scratch_left_b": "Float32[batch * length]",
        "scratch_right_a": "Float32[batch * length]",
        "scratch_right_b": "Float32[batch * length]",
    },
}


_EXPERT_ROUTER = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def rank_experts(
    scores: cute.Tensor,
    indices: cute.Tensor,
    scratch_ranks: cute.Tensor,
    tokens: cutlass.Int32,
    experts: cutlass.Int32,
    topk: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    item = block_x * block_dim_x + thread_x
    count = tokens * experts
    if item < count:
        token = item // experts
        expert = item - token * experts
        row = token * experts
        score = scores[item]
        rank = cutlass.Int64(0)
        for other in range(experts):
            other_score = scores[row + other]
            if other_score > score or (other_score == score and other < expert):
                rank += cutlass.Int64(1)
        scratch_ranks[item] = rank
        if rank < topk:
            indices[token * topk + rank] = expert


@cute.kernel
def prepare_selected_weights(
    scores: cute.Tensor,
    indices: cute.Tensor,
    weights: cute.Tensor,
    scratch_totals: cute.Tensor,
    tokens: cutlass.Int32,
    experts: cutlass.Int32,
    topk: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    token = block_x * block_dim_x + thread_x
    if token < tokens:
        selected = token * topk
        row = token * experts
        highest = cutlass.Float32(-1.0e30)
        for rank in range(topk):
            expert = indices[selected + rank]
            highest = max(highest, scores[row + expert])
        total = cutlass.Float32(0.0)
        for rank in range(topk):
            expert = indices[selected + rank]
            value = cute.exp(scores[row + expert] - highest)
            weights[selected + rank] = value
            total += value
        scratch_totals[token] = total


@cute.kernel
def normalize_selected_weights(
    weights: cute.Tensor,
    scratch_totals: cute.Tensor,
    tokens: cutlass.Int32,
    topk: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    item = block_x * block_dim_x + thread_x
    count = tokens * topk
    if item < count:
        weights[item] = weights[item] / scratch_totals[item // topk]


@cute.jit
def solve(
    scores: cute.Tensor,
    indices: cute.Tensor,
    weights: cute.Tensor,
    tokens: cutlass.Int32,
    experts: cutlass.Int32,
    topk: cutlass.Int32,
    scratch_ranks: cute.Tensor,
    scratch_totals: cute.Tensor,
):
    block = (128, 1, 1)
    expert_count = tokens * experts
    selected_count = tokens * topk
    rank_experts(
        scores, indices, scratch_ranks, tokens, experts, topk,
    ).launch(grid=((expert_count + 127) // 128, 1, 1), block=block)
    prepare_selected_weights(
        scores, indices, weights, scratch_totals, tokens, experts, topk,
    ).launch(grid=((tokens + 127) // 128, 1, 1), block=block)
    normalize_selected_weights(
        weights, scratch_totals, tokens, topk,
    ).launch(grid=((selected_count + 127) // 128, 1, 1), block=block)
'''


_DIGIT_ADDER = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def initialize_carry_pairs(
    a: cute.Tensor,
    b: cute.Tensor,
    pairs: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    digit = block_x * block_dim_x + thread_x
    if digit < n:
        total = a[digit] + b[digit]
        propagate = cutlass.Int64(1) if total == 9 else cutlass.Int64(0)
        generate = cutlass.Int64(1) if total >= 10 else cutlass.Int64(0)
        pairs[digit] = propagate + cutlass.Int64(2) * generate


@cute.kernel
def compose_carry_stage(
    source: cute.Tensor,
    destination: cute.Tensor,
    n: cutlass.Int32,
    offset: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    digit = block_x * block_dim_x + thread_x
    if digit < n:
        right = source[digit]
        if digit < offset:
            destination[digit] = right
        else:
            left = source[digit - offset]
            right_propagate = right & cutlass.Int64(1)
            right_generate = right >> 1
            left_propagate = left & cutlass.Int64(1)
            left_generate = left >> 1
            combined_propagate = right_propagate * left_propagate
            combined_generate = right_generate + right_propagate * left_generate
            destination[digit] = combined_propagate + cutlass.Int64(2) * combined_generate


@cute.kernel
def finish_digits(
    a: cute.Tensor,
    b: cute.Tensor,
    prefix_pairs: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    digit = block_x * block_dim_x + thread_x
    if digit < n:
        carry_in = cutlass.Int64(0) if digit == 0 else prefix_pairs[digit - 1] >> 1
        out[digit] = (a[digit] + b[digit] + carry_in) % cutlass.Int64(10)
    if digit == n:
        out[n] = cutlass.Int64(0) if n == 0 else prefix_pairs[n - 1] >> 1


@cute.jit
def solve(
    a: cute.Tensor,
    b: cute.Tensor,
    out: cute.Tensor,
    n: cutlass.Constexpr[int],
    scratch_carry_left: cute.Tensor,
    scratch_carry_right: cute.Tensor,
):
    block = (128, 1, 1)
    grid = ((n + 127) // 128, 1, 1)
    initialize_carry_pairs(a, b, scratch_carry_left, n).launch(grid=grid, block=block)
    offset = 1
    read_left = True
    while cutlass.const_expr(offset < n):
        if cutlass.const_expr(read_left):
            compose_carry_stage(
                scratch_carry_left, scratch_carry_right, n, offset,
            ).launch(grid=grid, block=block)
        else:
            compose_carry_stage(
                scratch_carry_right, scratch_carry_left, n, offset,
            ).launch(grid=grid, block=block)
        read_left = not read_left
        offset = offset * 2
    finish_grid = ((n + 128) // 128, 1, 1)
    if cutlass.const_expr(read_left):
        finish_digits(a, b, scratch_carry_left, out, n).launch(
            grid=finish_grid, block=block
        )
    else:
        finish_digits(a, b, scratch_carry_right, out, n).launch(
            grid=finish_grid, block=block
        )
'''


_AFFINE_KERNELS = '''import cutlass
import cutlass.cute as cute


@cute.kernel
def compose_affine_stage(
    source_a: cute.Tensor,
    source_b: cute.Tensor,
    destination_a: cute.Tensor,
    destination_b: cute.Tensor,
    count: cutlass.Int32,
    length: cutlass.Int32,
    offset: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    item = block_x * block_dim_x + thread_x
    if item < count:
        right_a = source_a[item]
        right_b = source_b[item]
        position = item % length
        if position < offset:
            destination_a[item] = right_a
            destination_b[item] = right_b
        else:
            left_a = source_a[item - offset]
            left_b = source_b[item - offset]
            destination_a[item] = right_a * left_a
            destination_b[item] = right_a * left_b + right_b
'''


_AFFINE_SOLVE = '''

@cute.jit
def solve({signature}):
    count = batch * length
    block = (128, 1, 1)
    grid = ((count + 127) // 128, 1, 1)
    initialize_affine({initialize_args}).launch(grid=grid, block=block)
    offset = 1
    read_left = True
    while cutlass.const_expr(offset < length):
        if cutlass.const_expr(read_left):
            compose_affine_stage(
                scratch_left_a, scratch_left_b,
                scratch_right_a, scratch_right_b,
                count, length, offset,
            ).launch(grid=grid, block=block)
        else:
            compose_affine_stage(
                scratch_right_a, scratch_right_b,
                scratch_left_a, scratch_left_b,
                count, length, offset,
            ).launch(grid=grid, block=block)
        read_left = not read_left
        offset = offset * 2
    if cutlass.const_expr(read_left):
        write_affine_output(scratch_left_b, out, batch, length).launch(
            grid=grid, block=block
        )
    else:
        write_affine_output(scratch_right_b, out, batch, length).launch(
            grid=grid, block=block
        )
'''


_SSM_INITIALIZE = '''

@cute.kernel
def initialize_affine(
    x: cute.Tensor,
    delta: cute.Tensor,
    scratch_a: cute.Tensor,
    scratch_b: cute.Tensor,
    count: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    item = block_x * block_dim_x + thread_x
    if item < count:
        transition = cute.exp(-delta[item])
        scratch_a[item] = transition
        scratch_b[item] = (cutlass.Float32(1.0) - transition) * x[item]


@cute.kernel
def write_affine_output(
    prefix_b: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    length: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    item = block_x * block_dim_x + thread_x
    if item < batch * length:
        out[item] = prefix_b[item]
'''


_GAE_INITIALIZE = '''

@cute.kernel
def initialize_affine(
    rewards: cute.Tensor,
    values: cute.Tensor,
    scratch_a: cute.Tensor,
    scratch_b: cute.Tensor,
    batch: cutlass.Int32,
    length: cutlass.Int32,
    gamma: cutlass.Float32,
    lam: cutlass.Float32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    item = block_x * block_dim_x + thread_x
    count = batch * length
    if item < count:
        group = item // length
        reverse_step = item - group * length
        step = length - reverse_step - 1
        reward_index = group * length + step
        value_index = group * (length + 1) + step
        scratch_a[item] = gamma * lam
        scratch_b[item] = (
            rewards[reward_index] + gamma * values[value_index + 1] - values[value_index]
        )


@cute.kernel
def write_affine_output(
    prefix_b: cute.Tensor,
    out: cute.Tensor,
    batch: cutlass.Int32,
    length: cutlass.Int32,
):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    item = block_x * block_dim_x + thread_x
    if item < batch * length:
        group = item // length
        reverse_step = item - group * length
        step = length - reverse_step - 1
        out[group * length + step] = prefix_b[item]
'''


def _affine_program(kind: str) -> str:
    scratch = (
        "scratch_left_a: cute.Tensor, scratch_left_b: cute.Tensor, "
        "scratch_right_a: cute.Tensor, scratch_right_b: cute.Tensor"
    )
    if kind == "ssm":
        signature = (
            "x: cute.Tensor, delta: cute.Tensor, out: cute.Tensor, "
            "batch: cutlass.Int32, length: cutlass.Constexpr[int], " + scratch
        )
        initialize = _SSM_INITIALIZE
        initialize_args = "x, delta, scratch_left_a, scratch_left_b, count"
    else:
        signature = (
            "rewards: cute.Tensor, values: cute.Tensor, out: cute.Tensor, "
            "batch: cutlass.Int32, length: cutlass.Constexpr[int], "
            "gamma: cutlass.Float32, lam: cutlass.Float32, " + scratch
        )
        initialize = _GAE_INITIALIZE
        initialize_args = (
            "rewards, values, scratch_left_a, scratch_left_b, "
            "batch, length, gamma, lam"
        )
    return _AFFINE_KERNELS + initialize + _AFFINE_SOLVE.format(
        signature=signature, initialize_args=initialize_args
    )


_PROGRAMS = {
    "moe_topk": _EXPERT_ROUTER,
    "digit_adder": _DIGIT_ADDER,
    "ssm_scan": _affine_program("ssm"),
    "gae": _affine_program("gae"),
}


def authored_program(operation: str) -> str | None:
    """Return the complete CuTe program for one operation owned here."""

    return _PROGRAMS.get(operation)


__all__ = ["SCRATCH_CONTRACTS", "authored_program"]
