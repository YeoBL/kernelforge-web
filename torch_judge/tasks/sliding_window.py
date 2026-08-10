"""Sliding Window Attention task."""

TASK = {
    "title": "Sliding Window Attention",
    "difficulty": "Hard",
    "function_name": "sliding_window_attention",
    "explanation": r"""
Sliding-window attention is scaled dot-product attention where each query can
only see nearby key/value positions. It saves work in optimized implementations
and prevents distant tokens from influencing one another.

**Function contract**

- `Q`: floating-point tensor `(B, S, D_k)` containing one query vector per token.
- `K`: floating-point tensor `(B, S, D_k)` containing keys. It must share batch,
  sequence, feature dtype, and device with `Q`.
- `V`: floating-point tensor `(B, S, D_v)` containing values. `D_v` may differ
  from `D_k`, but batch and sequence dimensions must match.
- `window_size`: non-negative integer `w`. Query position `i` may attend only to
  positions `j` satisfying `|i - j| <= w`.
- Return: tensor `(B, S, D_v)` with the same floating dtype/device as the inputs.

First compute scores `Q @ K^T / sqrt(D_k)`, giving `(B, S, S)`. Set every score
outside the window to negative infinity *before* applying softmax across key
positions, then multiply the weights by `V`. This task uses a symmetric window,
not a causal one: a token can see nearby tokens on both its left and right.

Example: for `S=5` and `window_size=1`, query position 2 can attend to key
positions `[1, 2, 3]`. Position 0 can only attend to `[0, 1]` because the
sequence boundary clips the window. When `window_size=0`, the output is exactly
`V`; when the window covers the sequence, this is ordinary full attention.
""",
    "hint": "Build an S-by-S boolean mask from token indices, mask scores outside the window, then apply softmax.",
    "hints": [
        "Start from ordinary scaled dot-product attention. The only new ingredient is deciding which `(query_position, key_position)` pairs are allowed.",
        "Create `positions = torch.arange(S, device=Q.device)`. Broadcasting two views of it gives an `(S, S)` matrix of pairwise position differences.",
        "Positions are outside the window where `abs(i - j) > window_size`. Broadcast that mask across the batch and fill those score entries with `-inf` before softmax.",
        "Apply softmax over the last dimension, then batch-multiply by `V`. Common mistakes are masking after softmax, using `<` instead of `>`, and accidentally implementing a one-sided causal window.",
    ],
    "examples": [
        {
            "title": "A zero-width window returns each token's own value",
            "input": "Q = torch.randn(1, 4, 3)\nK = torch.randn(1, 4, 3)\nV = torch.tensor([[[1.], [2.], [3.], [4.]]])\nout = sliding_window_attention(Q, K, V, window_size=0)",
            "output": "tensor([[[1.], [2.], [3.], [4.]]])",
            "explanation": "Each query can attend only to the key at the same sequence position. Its one allowed softmax weight is 1, so the output equals V regardless of Q and K.",
        },
        {
            "title": "A symmetric one-token window",
            "input": "Q = torch.zeros(1, 5, 1)\nK = torch.zeros(1, 5, 1)\nV = torch.arange(5, dtype=torch.float32).reshape(1, 5, 1)\nout = sliding_window_attention(Q, K, V, window_size=1)",
            "output": "tensor([[[0.5], [1.0], [2.0], [3.0], [3.5]]])",
            "explanation": "All allowed scores are equal, so each output is the local mean. Middle positions average three values; boundary positions average only the two values that exist.",
        },
        {
            "title": "A window covering the whole sequence",
            "input": "Q = torch.randn(2, 6, 8)\nK = torch.randn(2, 6, 8)\nV = torch.randn(2, 6, 4)\nout = sliding_window_attention(Q, K, V, window_size=6)",
            "output": "out.shape == torch.Size([2, 6, 4])\n# out equals full scaled dot-product attention",
            "explanation": "The farthest two positions are only 5 steps apart, so a window of 6 masks nothing. The value width controls the output's final dimension.",
        },
    ],
    "tests": [
        {
            "name": "Matches reference across shapes and window widths",
            "code": """
import torch, math
for seed, B, S, Dk, Dv, w in [(0, 2, 5, 4, 3, 1), (7, 1, 7, 6, 2, 2), (13, 3, 4, 3, 5, 8)]:
    torch.manual_seed(seed)
    Q, K = torch.randn(B, S, Dk), torch.randn(B, S, Dk)
    V = torch.randn(B, S, Dv)
    scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(Dk)
    pos = torch.arange(S)
    outside = (pos[:, None] - pos[None, :]).abs() > w
    ref = torch.bmm(torch.softmax(scores.masked_fill(outside, float('-inf')), dim=-1), V)
    out = {fn}(Q, K, V, window_size=w)
    assert out.shape == (B, S, Dv), f'Expected {(B, S, Dv)}, got {tuple(out.shape)}'
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), f'Max error {(out-ref).abs().max().item():.3g}'
""",
        },
        {
            "name": "Zero window selects only the matching value",
            "code": """
import torch
for seed, shape in [(1, (1, 1, 4)), (2, (2, 6, 5)), (3, (1, 9, 2))]:
    torch.manual_seed(seed)
    B, S, D = shape
    Q, K, V = torch.randn(B, S, D), torch.randn(B, S, D), torch.randn(B, S, D + 1)
    out = {fn}(Q, K, V, window_size=0)
    assert torch.allclose(out, V, atol=1e-6, rtol=1e-6), 'window_size=0 must return V position-for-position'
""",
        },
        {
            "name": "Tokens outside the window have no influence",
            "code": """
import torch
torch.manual_seed(21)
B, S, D = 1, 8, 4
Q, K, V = torch.randn(B, S, D), torch.randn(B, S, D), torch.randn(B, S, D)
base = {fn}(Q, K, V, window_size=1)
K_changed, V_changed = K.clone(), V.clone()
K_changed[:, 4:] = 1000 * torch.randn_like(K_changed[:, 4:])
V_changed[:, 4:] = 1000 * torch.randn_like(V_changed[:, 4:])
changed = {fn}(Q, K_changed, V_changed, window_size=1)
assert torch.allclose(base[:, :3], changed[:, :3], atol=1e-6), 'Changes at positions 4+ must not affect queries 0, 1, or 2'
""",
        },
        {
            "name": "Double-precision gradients are finite",
            "code": """
import torch
torch.manual_seed(31)
Q = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
K = torch.randn(2, 5, 3, dtype=torch.float64, requires_grad=True)
V = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
out = {fn}(Q, K, V, window_size=2)
out.square().mean().backward()
for name, tensor in [('Q', Q), ('K', K), ('V', V)]:
    assert tensor.grad is not None, f'{name}.grad is missing'
    assert torch.isfinite(tensor.grad).all(), f'{name}.grad contains NaN or Inf'
""",
        },
        {
            "name": "Large windows equal full attention",
            "code": """
import torch, math
torch.manual_seed(37)
B, S, Dk, Dv = 2, 9, 5, 7
Q, K, V = torch.randn(B, S, Dk), torch.randn(B, S, Dk), torch.randn(B, S, Dv)
ref = torch.bmm(torch.softmax(torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(Dk), dim=-1), V)
for window_size in (S - 1, S, S + 10):
    out = {fn}(Q, K, V, window_size=window_size)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), f'window_size={window_size} should cover the full sequence'
""",
        },
        {
            "name": "Symmetric windows clip correctly at sequence boundaries",
            "code": """
import torch
Q = torch.zeros(1, 5, 1)
K = torch.zeros(1, 5, 1)
V = torch.arange(5, dtype=torch.float32).reshape(1, 5, 1)
out = {fn}(Q, K, V, window_size=1).flatten()
expected = torch.tensor([0.5, 1.0, 2.0, 3.0, 3.5])
assert torch.allclose(out, expected, atol=1e-6), f'Expected local means {expected.tolist()}, got {out.tolist()}'
""",
        },
    ],
}
