"""Scalable authored Triton solutions for scan and selection challenges.

The sources in this catalog deliberately use multiple CTAs and explicit host
orchestration.  In particular, no source grows a single Triton program to the
full benchmark input size.
"""

from __future__ import annotations


_IMPORTS = """import triton
import triton.language as tl

# KF_REDUCTION_BLOCK: fixed-size CTA tiles with hierarchical orchestration.

"""


_SCAN_KERNELS = r"""@triton.jit
def local_scan_kernel(source, destination, totals, n, EXCLUSIVE: tl.constexpr, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(source + offsets, mask=mask, other=0)
    inclusive = tl.cumsum(values, axis=0)
    result = inclusive - values if EXCLUSIVE else inclusive
    tl.store(destination + offsets, result, mask=mask)
    valid_count = tl.minimum(BLOCK, n - block * BLOCK)
    total = tl.sum(tl.where(tl.arange(0, BLOCK) == valid_count - 1, inclusive, 0), axis=0)
    tl.store(totals + block, total)

@triton.jit
def add_scan_offsets_kernel(values, block_prefix, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    carry = tl.load(block_prefix + (block - 1), mask=block > 0, other=0)
    values_here = tl.load(values + offsets, mask=mask, other=0)
    tl.store(values + offsets, values_here + carry, mask=mask)

def hierarchical_scan(buffers, source, destination, n, like, exclusive):
    block = 1024
    groups = triton.cdiv(n, block)
    totals = buffers.scratch(groups, like=like)
    local_scan_kernel[(groups,)](source, destination, totals, n, EXCLUSIVE=exclusive, BLOCK=block)
    if groups > 1:
        block_prefix = buffers.scratch(groups, like=like)
        hierarchical_scan(buffers, totals, block_prefix, groups, like, False)
        add_scan_offsets_kernel[(groups,)](destination, block_prefix, n, BLOCK=block)

"""


def _plain_scan(exclusive: bool) -> str:
    return _IMPORTS + _SCAN_KERNELS + f"""def solve(buffers, params):
    hierarchical_scan(buffers, buffers["x"], buffers["out"], params["n"], "out", {exclusive})
"""


def _compaction() -> str:
    return _IMPORTS + _SCAN_KERNELS + r"""@triton.jit
def compact_flags_kernel(x, flags, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(x + offsets, mask=mask, other=0)
    tl.store(flags + offsets, (values > 0).to(tl.int32), mask=mask)

@triton.jit
def clear_kernel(out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offsets, 0, mask=offsets < n)

@triton.jit
def compact_scatter_kernel(x, flags, ranks, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    keep = tl.load(flags + offsets, mask=mask, other=0) != 0
    rank = tl.load(ranks + offsets, mask=mask, other=0)
    values = tl.load(x + offsets, mask=mask, other=0)
    tl.store(out + (rank - 1), values, mask=mask & keep)

@triton.jit
def compact_count_kernel(ranks, count, n):
    tl.store(count, tl.load(ranks + (n - 1)))

def solve(buffers, params):
    block = 256
    grid = (triton.cdiv(params["n"], block),)
    flags = buffers.scratch(params["n"], like="out")
    ranks = buffers.scratch(params["n"], like="out")
    compact_flags_kernel[grid](buffers["x"], flags, params["n"], BLOCK=block)
    hierarchical_scan(buffers, flags, ranks, params["n"], "out", False)
    clear_kernel[grid](buffers["out"], params["n"], BLOCK=block)
    compact_scatter_kernel[grid](buffers["x"], flags, ranks, buffers["out"], params["n"], BLOCK=block)
    compact_count_kernel[(1,)](ranks, buffers["count"], params["n"])
"""


_PAIR_SCAN_KERNELS = r"""@triton.jit
def segment_combine(left_value, left_flag, right_value, right_flag):
    return tl.where(right_flag, right_value, left_value + right_value), left_flag | right_flag

@triton.jit
def local_pair_scan_kernel(values, flags, out_values, out_flags, total_values, total_flags, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    offsets = block * BLOCK + lanes
    mask = offsets < n
    items = tl.load(values + offsets, mask=mask, other=0)
    starts = tl.load(flags + offsets, mask=mask, other=0) != 0
    inclusive, seen = tl.associative_scan((items, starts), axis=0, combine_fn=segment_combine)
    tl.store(out_values + offsets, inclusive, mask=mask)
    tl.store(out_flags + offsets, seen.to(tl.int32), mask=mask)
    valid_count = tl.minimum(BLOCK, n - block * BLOCK)
    last = lanes == valid_count - 1
    tl.store(total_values + block, tl.sum(tl.where(last, inclusive, 0), axis=0))
    tl.store(total_flags + block, tl.sum(tl.where(last, seen.to(tl.int32), 0), axis=0))

@triton.jit
def add_pair_offsets_kernel(values, flags, block_values, block_flags, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    local_value = tl.load(values + offsets, mask=mask, other=0)
    local_flag = tl.load(flags + offsets, mask=mask, other=0) != 0
    prefix_value = tl.load(block_values + (block - 1), mask=block > 0, other=0)
    prefix_flag = tl.load(block_flags + (block - 1), mask=block > 0, other=0) != 0
    tl.store(values + offsets, tl.where(local_flag, local_value, prefix_value + local_value), mask=mask)
    tl.store(flags + offsets, (prefix_flag | local_flag).to(tl.int32), mask=mask)

def hierarchical_pair_scan(buffers, values, flags, out_values, out_flags, n):
    block = 1024
    groups = triton.cdiv(n, block)
    total_values = buffers.scratch(groups, like="out")
    total_flags = buffers.scratch(groups, like="out")
    local_pair_scan_kernel[(groups,)](values, flags, out_values, out_flags, total_values, total_flags, n, BLOCK=block)
    if groups > 1:
        prefix_values = buffers.scratch(groups, like="out")
        prefix_flags = buffers.scratch(groups, like="out")
        hierarchical_pair_scan(buffers, total_values, total_flags, prefix_values, prefix_flags, groups)
        add_pair_offsets_kernel[(groups,)](out_values, out_flags, prefix_values, prefix_flags, n, BLOCK=block)

"""


def _segmented_scan() -> str:
    return _IMPORTS + _PAIR_SCAN_KERNELS + r"""@triton.jit
def segmented_finalize_kernel(values, starts, inclusive, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    item = tl.load(values + offsets, mask=mask, other=0)
    flag = tl.load(starts + offsets, mask=mask, other=0) != 0
    prefix = tl.load(inclusive + offsets, mask=mask, other=0)
    tl.store(out + offsets, tl.where(flag, 0, prefix - item), mask=mask)

def solve(buffers, params):
    inclusive = buffers.scratch(params["n"], like="out")
    seen = buffers.scratch(params["n"], like="out")
    hierarchical_pair_scan(buffers, buffers["values"], buffers["starts"], inclusive, seen, params["n"])
    block = 256
    segmented_finalize_kernel[(triton.cdiv(params["n"], block),)](buffers["values"], buffers["starts"], inclusive, buffers["out"], params["n"], BLOCK=block)
"""


_REDUCE_MAX_KERNELS = r"""@triton.jit
def local_max_kernel(source, destination, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(source + offsets, mask=offsets < n, other=-0x7FFFFFFFFFFFFFFF)
    tl.store(destination + block, tl.max(values, axis=0))

def hierarchical_max(buffers, source, destination, n):
    block = 1024
    groups = triton.cdiv(n, block)
    if groups == 1:
        local_max_kernel[(1,)](source, destination, n, BLOCK=block)
    else:
        partial = buffers.scratch(groups, like="out")
        local_max_kernel[(groups,)](source, partial, n, BLOCK=block)
        hierarchical_max(buffers, partial, destination, groups)

"""


def _max_window_sum() -> str:
    return _IMPORTS + _SCAN_KERNELS + _REDUCE_MAX_KERNELS + r"""@triton.jit
def window_sums_kernel(prefix, candidates, n, width, BLOCK: tl.constexpr):
    starts = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    count = n - width + 1
    mask = starts < count
    ends = starts + width - 1
    right = tl.load(prefix + ends, mask=mask, other=0)
    left = tl.load(prefix + (starts - 1), mask=mask & (starts > 0), other=0)
    tl.store(candidates + starts, right - left, mask=mask)

def solve(buffers, params):
    prefix = buffers.scratch(params["n"], like="x")
    hierarchical_scan(buffers, buffers["x"], prefix, params["n"], "x", False)
    count = params["n"] - params["width"] + 1
    candidates = buffers.scratch(count, like="x")
    block = 256
    window_sums_kernel[(triton.cdiv(count, block),)](prefix, candidates, params["n"], params["width"], BLOCK=block)
    hierarchical_max(buffers, candidates, buffers["out"], count)
"""


_BITONIC_KERNELS = r"""@triton.jit
def initialize_sort_kernel(x, values, indices, n, padded, sentinel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < padded
    valid = offsets < n
    tl.store(values + offsets, tl.load(x + offsets, mask=valid, other=sentinel), mask=mask)
    tl.store(indices + offsets, tl.where(valid, offsets, -1), mask=mask)

@triton.jit
def bitonic_stage_kernel(source_values, source_indices, destination_values, destination_indices, padded, span, stride, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < padded
    partners = offsets ^ stride
    left_value = tl.load(source_values + offsets, mask=mask)
    right_value = tl.load(source_values + partners, mask=mask)
    left_index = tl.load(source_indices + offsets, mask=mask)
    right_index = tl.load(source_indices + partners, mask=mask)
    left_is_greater = (left_value > right_value) | ((left_value == right_value) & (left_index < right_index))
    ascending = (offsets & span) == 0
    want_lower = ascending == (offsets < partners)
    take_partner = left_is_greater == want_lower
    tl.store(destination_values + offsets, tl.where(take_partner, right_value, left_value), mask=mask)
    tl.store(destination_indices + offsets, tl.where(take_partner, right_index, left_index), mask=mask)

def bitonic_sort(buffers, source, n, like, sentinel):
    padded = triton.next_power_of_2(n)
    values_a = buffers.scratch(padded, like=like)
    values_b = buffers.scratch(padded, like=like)
    indices_a = buffers.scratch(padded, like="out")
    indices_b = buffers.scratch(padded, like="out")
    block = 256
    grid = (triton.cdiv(padded, block),)
    initialize_sort_kernel[grid](source, values_a, indices_a, n, padded, sentinel, BLOCK=block)
    span = 2
    while span <= padded:
        stride = span // 2
        while stride > 0:
            bitonic_stage_kernel[grid](values_a, indices_a, values_b, indices_b, padded, span, stride, BLOCK=block)
            values_a, values_b = values_b, values_a
            indices_a, indices_b = indices_b, indices_a
            stride //= 2
        span *= 2
    return values_a, indices_a

"""


def _sort_or_topk(topk: bool) -> str:
    copy_body = "source_index = n - 1 - offsets\n    mask = offsets < k" if topk else "source_index = offsets\n    mask = offsets < n"
    solve_args = 'params["k"]' if topk else 'params["n"]'
    return _IMPORTS + _BITONIC_KERNELS + f"""@triton.jit
def copy_selection_kernel(sorted_values, out, n, k, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    {copy_body}
    tl.store(out + offsets, tl.load(sorted_values + source_index, mask=mask), mask=mask)

def solve(buffers, params):
    sorted_values, ignored = bitonic_sort(buffers, buffers["x"], params["n"], "x", 0x7FFFFFFFFFFFFFFF)
    block = 256
    count = {solve_args}
    copy_selection_kernel[(triton.cdiv(count, block),)](sorted_values, buffers["out"], params["n"], count, BLOCK=block)
"""


def _merge() -> str:
    return _IMPORTS + r"""@triton.jit
def merge_rank_kernel(source, other, out, count, other_count,
                      UPPER_BOUND: tl.constexpr, STEPS: tl.constexpr,
                      BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < count
    value = tl.load(source + offsets, mask=mask, other=0)
    low = tl.zeros((BLOCK,), tl.int32)
    high = other_count + tl.zeros((BLOCK,), tl.int32)
    for iteration in tl.static_range(0, STEPS):
        searching = low < high
        middle = (low + high) // 2
        candidate = tl.load(other + middle, mask=mask & searching, other=0)
        if UPPER_BOUND:
            move_right = candidate <= value
        else:
            move_right = candidate < value
        low = tl.where(searching & move_right, middle + 1, low)
        high = tl.where(searching & ~move_right, middle, high)
    tl.store(out + offsets + low, value, mask=mask)

def solve(buffers, params):
    block = 256
    steps = (max(params["m"], params["n"]) + 1).bit_length()
    if params["m"]:
        # A precedes B for equal keys: rank A by lower_bound(B, value).
        merge_rank_kernel[(triton.cdiv(params["m"], block),)](
            buffers["a"], buffers["b"], buffers["out"], params["m"], params["n"],
            UPPER_BOUND=False, STEPS=steps, BLOCK=block,
        )
    if params["n"]:
        # B follows A for equal keys: rank B by upper_bound(A, value).
        merge_rank_kernel[(triton.cdiv(params["n"], block),)](
            buffers["b"], buffers["a"], buffers["out"], params["n"], params["m"],
            UPPER_BOUND=True, STEPS=steps, BLOCK=block,
        )
"""


def _nucleus() -> str:
    return _IMPORTS + _SCAN_KERNELS + _BITONIC_KERNELS + r"""@triton.jit
def reverse_pairs_kernel(values, indices, sorted_values, sorted_indices, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    source = n - 1 - offsets
    tl.store(sorted_values + offsets, tl.load(values + source, mask=mask), mask=mask)
    tl.store(sorted_indices + offsets, tl.load(indices + source, mask=mask), mask=mask)

@triton.jit
def clear_and_scatter_nucleus_kernel(values, indices, prefix, out, n, threshold, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, 0.0, mask=mask)

@triton.jit
def scatter_nucleus_kernel(values, indices, prefix, out, n, threshold, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    mass_before = tl.load(prefix + (offsets - 1), mask=mask & (offsets > 0), other=0.0)
    value = tl.load(values + offsets, mask=mask, other=0.0)
    index = tl.load(indices + offsets, mask=mask, other=0).to(tl.int32)
    tl.store(out + index, value, mask=mask & (mass_before < threshold))

def solve(buffers, params):
    ascending, ascending_indices = bitonic_sort(buffers, buffers["probabilities"], params["n"], "probabilities", float("inf"))
    sorted_values = buffers.scratch(params["n"], like="probabilities")
    sorted_indices = buffers.scratch(params["n"], like="out")
    prefix = buffers.scratch(params["n"], like="probabilities")
    block = 256
    grid = (triton.cdiv(params["n"], block),)
    reverse_pairs_kernel[grid](ascending, ascending_indices, sorted_values, sorted_indices, params["n"], BLOCK=block)
    hierarchical_scan(buffers, sorted_values, prefix, params["n"], "probabilities", False)
    clear_and_scatter_nucleus_kernel[grid](sorted_values, sorted_indices, prefix, buffers["out"], params["n"], params["threshold"], BLOCK=block)
    scatter_nucleus_kernel[grid](sorted_values, sorted_indices, prefix, buffers["out"], params["n"], params["threshold"], BLOCK=block)
"""


_GP_SCAN_KERNELS = r"""@triton.jit
def carry_combine(left_generate, left_propagate, right_generate, right_propagate):
    return right_generate | (right_propagate & left_generate), right_propagate & left_propagate

@triton.jit
def local_carry_scan_kernel(generates, propagates, out_generates, out_propagates, total_generates, total_propagates, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    offsets = block * BLOCK + lanes
    mask = offsets < n
    generate = tl.load(generates + offsets, mask=mask, other=0) != 0
    propagate = tl.load(propagates + offsets, mask=mask, other=1) != 0
    scanned_g, scanned_p = tl.associative_scan((generate, propagate), axis=0, combine_fn=carry_combine)
    tl.store(out_generates + offsets, scanned_g.to(tl.int32), mask=mask)
    tl.store(out_propagates + offsets, scanned_p.to(tl.int32), mask=mask)
    valid_count = tl.minimum(BLOCK, n - block * BLOCK)
    last = lanes == valid_count - 1
    tl.store(total_generates + block, tl.sum(tl.where(last, scanned_g.to(tl.int32), 0), axis=0))
    tl.store(total_propagates + block, tl.sum(tl.where(last, scanned_p.to(tl.int32), 0), axis=0))

@triton.jit
def add_carry_offsets_kernel(generates, propagates, prefix_g, prefix_p, n, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    local_g = tl.load(generates + offsets, mask=mask, other=0) != 0
    local_p = tl.load(propagates + offsets, mask=mask, other=1) != 0
    left_g = tl.load(prefix_g + (block - 1), mask=block > 0, other=0) != 0
    left_p = tl.load(prefix_p + (block - 1), mask=block > 0, other=1) != 0
    tl.store(generates + offsets, (local_g | (local_p & left_g)).to(tl.int32), mask=mask)
    tl.store(propagates + offsets, (local_p & left_p).to(tl.int32), mask=mask)

def hierarchical_carry_scan(buffers, generates, propagates, out_generates, out_propagates, n):
    block = 1024
    groups = triton.cdiv(n, block)
    total_g = buffers.scratch(groups, like="out")
    total_p = buffers.scratch(groups, like="out")
    local_carry_scan_kernel[(groups,)](generates, propagates, out_generates, out_propagates, total_g, total_p, n, BLOCK=block)
    if groups > 1:
        prefix_g = buffers.scratch(groups, like="out")
        prefix_p = buffers.scratch(groups, like="out")
        hierarchical_carry_scan(buffers, total_g, total_p, prefix_g, prefix_p, groups)
        add_carry_offsets_kernel[(groups,)](out_generates, out_propagates, prefix_g, prefix_p, n, BLOCK=block)

"""


def _digit_adder() -> str:
    return _IMPORTS + _GP_SCAN_KERNELS + r"""@triton.jit
def digit_flags_kernel(a, b, raw, generates, propagates, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    total = tl.load(a + offsets, mask=mask, other=0) + tl.load(b + offsets, mask=mask, other=0)
    tl.store(raw + offsets, total, mask=mask)
    tl.store(generates + offsets, (total >= 10).to(tl.int32), mask=mask)
    tl.store(propagates + offsets, (total == 9).to(tl.int32), mask=mask)

@triton.jit
def digit_finalize_kernel(raw, prefix_generate, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    carry_in = tl.load(prefix_generate + (offsets - 1), mask=mask & (offsets > 0), other=0)
    total = tl.load(raw + offsets, mask=mask, other=0) + carry_in
    tl.store(out + offsets, total % 10, mask=mask)

@triton.jit
def digit_final_carry_kernel(prefix_generate, out, n):
    final_carry = tl.load(prefix_generate + (n - 1), mask=n > 0, other=0)
    tl.store(out + n, final_carry)

def solve(buffers, params):
    raw = buffers.scratch(params["n"], like="out")
    generates = buffers.scratch(params["n"], like="out")
    propagates = buffers.scratch(params["n"], like="out")
    prefix_g = buffers.scratch(params["n"], like="out")
    prefix_p = buffers.scratch(params["n"], like="out")
    block = 256
    grid = (triton.cdiv(params["n"], block),)
    digit_flags_kernel[grid](buffers["a"], buffers["b"], raw, generates, propagates, params["n"], BLOCK=block)
    hierarchical_carry_scan(buffers, generates, propagates, prefix_g, prefix_p, params["n"])
    digit_finalize_kernel[grid](raw, prefix_g, buffers["out"], params["n"], BLOCK=block)
    digit_final_carry_kernel[(1,)](prefix_g, buffers["out"], params["n"])
"""


def _radix_sort() -> str:
    return _IMPORTS + _SCAN_KERNELS + r"""@triton.jit
def copy_kernel(source, destination, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(destination + offsets, tl.load(source + offsets, mask=mask), mask=mask)

@triton.jit
def radix_flags_kernel(values, zero_flags, n, scale, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    value = tl.load(values + offsets, mask=mask, other=0)
    tl.store(zero_flags + offsets, (((value // scale) % 2) == 0).to(tl.int32), mask=mask)

@triton.jit
def radix_scatter_kernel(values, zero_flags, zero_prefix, destination, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    is_zero = tl.load(zero_flags + offsets, mask=mask, other=0) != 0
    zero_rank = tl.load(zero_prefix + offsets, mask=mask, other=0)
    zero_count = tl.load(zero_prefix + (n - 1))
    destination_index = tl.where(is_zero, zero_rank - 1, zero_count + offsets - zero_rank)
    value = tl.load(values + offsets, mask=mask, other=0)
    tl.store(destination + destination_index, value, mask=mask)

def solve(buffers, params):
    values_a = buffers.scratch(params["n"], like="x")
    values_b = buffers.scratch(params["n"], like="x")
    zero_flags = buffers.scratch(params["n"], like="out")
    zero_prefix = buffers.scratch(params["n"], like="out")
    block = 256
    grid = (triton.cdiv(params["n"], block),)
    copy_kernel[grid](buffers["x"], values_a, params["n"], BLOCK=block)
    for bit in range(32):
        scale = 1 << bit
        radix_flags_kernel[grid](values_a, zero_flags, params["n"], scale, BLOCK=block)
        hierarchical_scan(buffers, zero_flags, zero_prefix, params["n"], "out", False)
        radix_scatter_kernel[grid](values_a, zero_flags, zero_prefix, values_b, params["n"], BLOCK=block)
        values_a, values_b = values_b, values_a
    copy_kernel[grid](values_a, buffers["out"], params["n"], BLOCK=block)
"""


def triton_must_scan_selection_solution(task_id: str) -> str | None:
    """Return a scalable authored source for this catalog's exact task set."""
    builders = {
        "inclusive_scan": lambda: _plain_scan(False),
        "exclusive_scan": lambda: _plain_scan(True),
        "stream_compaction": _compaction,
        "parallel_sort": lambda: _sort_or_topk(False),
        "top_k": lambda: _sort_or_topk(True),
        "fixed_window_max_sum": _max_window_sum,
        "nucleus_filter": _nucleus,
        "segmented_exclusive_scan": _segmented_scan,
        "merge_sorted_buffers": _merge,
        "decimal_digit_adder": _digit_adder,
        "unsigned_radix_sort": _radix_sort,
    }
    builder = builders.get(task_id)
    return None if builder is None else builder()


__all__ = ["triton_must_scan_selection_solution"]
