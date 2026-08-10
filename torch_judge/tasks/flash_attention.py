"""Flash Attention (Tiled) task."""

TASK = {
    "title": "Flash Attention (Tiled)",
    "difficulty": "Hard",
    "function_name": "flash_attention",
    "explanation": r"""
This exercise implements the numerical core of FlashAttention: exact scaled
dot-product attention evaluated in tiles with an online softmax. Tiling avoids
keeping the full `(S, S)` attention matrix in memory. The result should match
ordinary softmax attention; this Python version teaches the algorithm but does
not reproduce the fused GPU kernel's speed.

**Function contract**

- `Q`, `K`, and `V`: floating-point tensors with shape `(B, S, D)` and matching
  dtype/device. `B` is batch size, `S` sequence length, and `D` head width.
- `block_size`: positive integer giving the maximum number of query or key/value
  positions processed at once. `S` does not need to be divisible by it.
- Return: tensor `(B, S, D)` with the same dtype/device.
- Compute non-causal attention `softmax(Q @ K^T / sqrt(D)) @ V` without storing
  the full score or probability matrix.

For each query tile `(B, B_q, D)`, visit every key/value tile. Keep one running
maximum `m`, normalization sum `l`, and weighted-value accumulator `acc` per
query row, shaped `(B, B_q, 1)`, `(B, B_q, 1)`, and `(B, B_q, D)`. When a new
tile raises the maximum, rescale the old sum and accumulator by
`exp(old_m - new_m)` before adding the new tile. The final tile may be shorter.

Example: with `S=10` and `block_size=4`, the tile lengths are `4, 4, 2`.
All three block sizes must give the same result as standard attention, including
when scores have large magnitude.
""",
    "hint": "For every Q block, scan K/V blocks while maintaining a running row maximum, exponential sum, and weighted-value accumulator.",
    "hints": [
        "Process one query block at a time. Its output depends on every key/value block, so the inner loop must visit the whole sequence.",
        "For each query row track `row_max`, `row_sum`, and `acc`. Initialize them to `-inf`, `0`, and `0` with shapes that broadcast over the current query tile.",
        "For new scores, set `new_max = maximum(row_max, scores.max(...))`. The correction for everything already accumulated is `exp(row_max - new_max)`; new exponentials use `exp(scores - new_max)`.",
        "Update `acc = acc*correction + exp_scores @ V_block` and update `row_sum` the same way, then return `acc/row_sum`. Allocate tensors from Q/V so dtype and device are preserved, and use slices so non-aligned final blocks work.",
    ],
    "examples": [
        {
            "title": "Tiled attention preserves the tensor shape",
            "input": "Q = torch.randn(2, 8, 4)\nK = torch.randn(2, 8, 4)\nV = torch.randn(2, 8, 4)\nout = flash_attention(Q, K, V, block_size=4)",
            "output": "out.shape == torch.Size([2, 8, 4])",
            "explanation": "Two query tiles and two key/value tiles are processed, but the returned tensor has exactly the same batch, sequence, and feature dimensions as Q and V.",
        },
        {
            "title": "The last tile may be shorter",
            "input": "Q = torch.randn(1, 10, 8)\nK = torch.randn(1, 10, 8)\nV = torch.randn(1, 10, 8)\nout = flash_attention(Q, K, V, block_size=4)",
            "output": "Query tile lengths: 4, 4, 2\nKey/value tile lengths: 4, 4, 2\nout.shape == torch.Size([1, 10, 8])",
            "explanation": "Python slices naturally produce the shorter final tile. Running statistics must be allocated using the current query tile length, not always `block_size`.",
        },
        {
            "title": "Normalized attention preserves identical values",
            "input": "Q = torch.randn(1, 6, 3)\nK = torch.randn(1, 6, 3)\none_value = torch.tensor([[[2., -1., 5.]]])\nV = one_value.expand(1, 6, 3)\nout = flash_attention(Q, K, V, block_size=2)",
            "output": "Every row of out is approximately [2., -1., 5.]",
            "explanation": "Attention weights always sum to one. Therefore, any weighted average of identical value vectors is that same vector, regardless of the scores or tiling.",
        },
    ],
    "tests": [
        {
            "name": "Matches standard attention for varied tilings",
            "code": """
import torch, math
for seed, B, S, D, block in [(0, 1, 1, 3, 1), (4, 2, 7, 4, 3), (12, 1, 13, 8, 5)]:
    torch.manual_seed(seed)
    Q, K, V = torch.randn(B, S, D), torch.randn(B, S, D), torch.randn(B, S, D)
    ref = torch.bmm(torch.softmax(torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(D), dim=-1), V)
    out = {fn}(Q, K, V, block_size=block)
    assert out.shape == (B, S, D), f'Expected {(B, S, D)}, got {tuple(out.shape)}'
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), f'Max error {(out-ref).abs().max().item():.3g}'
""",
        },
        {
            "name": "Result is invariant to block size",
            "code": """
import torch
torch.manual_seed(18)
Q, K, V = torch.randn(2, 11, 6), torch.randn(2, 11, 6), torch.randn(2, 11, 6)
outputs = [{fn}(Q, K, V, block_size=b) for b in (1, 2, 4, 11, 32)]
for b, out in zip((2, 4, 11, 32), outputs[1:]):
    assert torch.allclose(out, outputs[0], atol=1e-5, rtol=1e-5), f'block_size={b} changed the result'
""",
        },
        {
            "name": "Online softmax remains stable for large scores",
            "code": """
import torch, math
torch.manual_seed(25)
B, S, D = 1, 9, 5
Q, K, V = 80 * torch.randn(B, S, D), 80 * torch.randn(B, S, D), torch.randn(B, S, D)
out = {fn}(Q, K, V, block_size=4)
ref = torch.bmm(torch.softmax(torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(D), dim=-1), V)
assert torch.isfinite(out).all(), 'Output contains NaN or Inf'
assert torch.allclose(out, ref, atol=2e-5, rtol=1e-5), f'Large-score max error {(out-ref).abs().max().item():.3g}'
""",
        },
        {
            "name": "Output and gradients match standard attention",
            "code": """
import torch, math
torch.manual_seed(33)
Q = torch.randn(1, 5, 3, dtype=torch.float64, requires_grad=True)
K = torch.randn(1, 5, 3, dtype=torch.float64, requires_grad=True)
V = torch.randn(1, 5, 3, dtype=torch.float64, requires_grad=True)
weights = torch.randn(1, 5, 3, dtype=torch.float64)
out = {fn}(Q, K, V, block_size=2)
grads = torch.autograd.grad((out * weights).sum(), (Q, K, V))
Q2, K2, V2 = (t.detach().clone().requires_grad_() for t in (Q, K, V))
ref = torch.bmm(torch.softmax(torch.bmm(Q2, K2.transpose(1, 2)) / math.sqrt(3), dim=-1), V2)
ref_grads = torch.autograd.grad((ref * weights).sum(), (Q2, K2, V2))
assert torch.allclose(out, ref, atol=1e-9, rtol=1e-7), 'Double-precision output mismatch'
for name, actual, expected in zip(('Q', 'K', 'V'), grads, ref_grads):
    assert torch.allclose(actual, expected, atol=1e-8, rtol=1e-6), f'{name} gradient mismatch'
""",
        },
        {
            "name": "Identical values survive attention unchanged",
            "code": """
import torch
torch.manual_seed(41)
B, S, D = 2, 10, 4
Q, K = 20 * torch.randn(B, S, D), 20 * torch.randn(B, S, D)
one_value = torch.randn(B, 1, D)
V = one_value.expand(B, S, D).clone()
for block_size in (1, 3, 6, 20):
    out = {fn}(Q, K, V, block_size=block_size)
    assert torch.allclose(out, V, atol=1e-5, rtol=1e-5), f'Normalized attention changed identical values for block_size={block_size}'
""",
        },
        {
            "name": "Joint token permutation is equivariant",
            "code": """
import torch
torch.manual_seed(47)
Q, K, V = torch.randn(1, 8, 5), torch.randn(1, 8, 5), torch.randn(1, 8, 5)
permutation = torch.tensor([6, 0, 3, 7, 2, 5, 1, 4])
base = {fn}(Q, K, V, block_size=3)
permuted = {fn}(Q[:, permutation], K[:, permutation], V[:, permutation], block_size=3)
assert torch.allclose(permuted, base[:, permutation], atol=1e-5, rtol=1e-5), 'Non-causal attention should follow a joint token permutation'
""",
        },
    ],
}
