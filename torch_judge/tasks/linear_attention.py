"""Linear Self-Attention task."""

TASK = {
    "title": "Linear Self-Attention",
    "difficulty": "Hard",
    "function_name": "linear_attention",
    "explanation": r"""
Standard attention constructs an `(S, S)` score matrix, so its sequence cost is
quadratic. This linear-attention variant replaces softmax with the non-negative
feature map `phi(x) = elu(x) + 1` and changes the multiplication order. It first
summarizes all keys and values, so it never needs to materialize an `(S, S)`
matrix.

**Function contract**

- `Q`: floating-point tensor `(B, S, D_k)` containing query features.
- `K`: floating-point tensor `(B, S, D_k)` containing key features.
- `V`: floating-point tensor `(B, S, D_v)` containing values; `D_v` may differ
  from `D_k`.
- All inputs share batch size, sequence length, floating dtype, and device.
- Return: tensor `(B, S, D_v)` with the same dtype/device.

Apply `phi` to Q and K. Compute `K_phi.transpose(1, 2) @ V`, whose shape is
`(B, D_k, D_v)`, before multiplying by `Q_phi`. Normalize every output row by
`Q_phi @ K_phi.sum(dim=1)`. Add a small epsilon such as `1e-6` to the
denominator to avoid division by zero.

For example, `Q,K: (2, 100, 16)` and `V: (2, 100, 32)` produce the key/value
summary `(2, 16, 32)` and final output `(2, 100, 32)`. The sequence dimension
never appears twice in an intermediate tensor. This is the non-causal form: all
positions contribute to the shared summary.
""",
    "hint": "Apply phi(x)=elu(x)+1 to Q and K, summarize K and V first, and normalize each query by its total kernel weight.",
    "hints": [
        "The speedup comes from associativity: compute `phi(K)^T @ V` before multiplying by `phi(Q)`, so no `(S, S)` tensor is created.",
        "After `Qp = F.elu(Q)+1` and `Kp = F.elu(K)+1`, `Kp.transpose(1, 2) @ V` has shape `(B, D_k, D_v)`.",
        "The numerator is `Qp @ (Kp^T @ V)`. For the denominator, sum `Kp` over sequence positions and take the dot product of every query feature with that sum.",
        "Keep the denominator shaped `(B, S, 1)` so it broadcasts over `D_v`, and add a small epsilon. A solution that computes `Q @ K^T` first is still quadratic and defeats the purpose.",
    ],
    "examples": [
        {
            "title": "Different key and value widths",
            "input": "Q = torch.randn(2, 100, 16)\nK = torch.randn(2, 100, 16)\nV = torch.randn(2, 100, 32)\nout = linear_attention(Q, K, V)",
            "output": "out.shape == torch.Size([2, 100, 32])",
            "explanation": "Q and K share feature width D_k=16 so their kernel features can be compared. V has width D_v=32, which becomes the output width.",
        },
        {
            "title": "The sequence is summarized before queries are applied",
            "input": "Qp = F.elu(Q) + 1\nKp = F.elu(K) + 1\nsummary = Kp.transpose(1, 2) @ V",
            "output": "summary.shape == torch.Size([2, 16, 32])",
            "explanation": "The summary has no sequence dimension. Multiplying Qp by this `(B, D_k, D_v)` tensor produces all sequence outputs without constructing an `(S, S)` attention matrix.",
        },
        {
            "title": "Equal kernel weights average the values",
            "input": "Q = torch.zeros(1, 3, 2)\nK = torch.zeros(1, 3, 2)\nV = torch.tensor([[[1.], [4.], [7.]]])\nout = linear_attention(Q, K, V)",
            "output": "out is approximately tensor([[[4.], [4.], [4.]]])",
            "explanation": "Here `phi(Q)` and `phi(K)` are all ones, so every query gives every value the same normalized weight. The tiny denominator epsilon can create an insignificant rounding difference from exactly 4.",
        },
    ],
    "tests": [
        {
            "name": "Matches the kernel-attention formula",
            "code": """
import torch, torch.nn.functional as F
for seed, B, S, Dk, Dv in [(0, 2, 5, 3, 4), (7, 1, 9, 6, 2), (17, 3, 2, 4, 7)]:
    torch.manual_seed(seed)
    Q, K, V = torch.randn(B, S, Dk), torch.randn(B, S, Dk), torch.randn(B, S, Dv)
    Qp, Kp = F.elu(Q) + 1, F.elu(K) + 1
    summary = torch.bmm(Kp.transpose(1, 2), V)
    numerator = torch.bmm(Qp, summary)
    denominator = torch.bmm(Qp, Kp.sum(dim=1, keepdim=True).transpose(1, 2))
    ref = numerator / (denominator + 1e-6)
    out = {fn}(Q, K, V)
    assert out.shape == (B, S, Dv), f'Expected {(B, S, Dv)}, got {tuple(out.shape)}'
    assert torch.allclose(out, ref, atol=2e-6, rtol=1e-5), f'Max error {(out-ref).abs().max().item():.3g}'
""",
        },
        {
            "name": "Uniform keys produce the normalized value mean",
            "code": """
import torch
torch.manual_seed(9)
B, S, Dk, Dv = 2, 6, 4, 3
Q = torch.zeros(B, S, Dk)
K = torch.zeros(B, S, Dk)
V = torch.randn(B, S, Dv)
out = {fn}(Q, K, V)
ref = V.mean(dim=1, keepdim=True).expand_as(out)
assert torch.allclose(out, ref, atol=2e-6, rtol=1e-5), 'Equal kernel weights should average the values at every query'
""",
        },
        {
            "name": "Stable on extreme inputs and long sequences",
            "code": """
import torch
torch.manual_seed(15)
Q = torch.empty(1, 2048, 16).uniform_(-20, 20)
K = torch.empty(1, 2048, 16).uniform_(-20, 20)
V = torch.randn(1, 2048, 12)
out = {fn}(Q, K, V)
assert out.shape == (1, 2048, 12)
assert torch.isfinite(out).all(), 'Output contains NaN or Inf on large-magnitude inputs'
""",
        },
        {
            "name": "Double-precision gradients are finite",
            "code": """
import torch
torch.manual_seed(29)
Q = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
K = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
V = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)
out = {fn}(Q, K, V)
out.square().mean().backward()
for name, tensor in [('Q', Q), ('K', K), ('V', V)]:
    assert tensor.grad is not None, f'{name}.grad is missing'
    assert torch.isfinite(tensor.grad).all(), f'{name}.grad contains NaN or Inf'
""",
        },
        {
            "name": "Joint key/value permutation leaves output unchanged",
            "code": """
import torch
torch.manual_seed(37)
B, S, Dk, Dv = 2, 8, 5, 3
Q, K, V = torch.randn(B, S, Dk), torch.randn(B, S, Dk), torch.randn(B, S, Dv)
permutation = torch.tensor([5, 1, 7, 0, 3, 6, 2, 4])
base = {fn}(Q, K, V)
permuted = {fn}(Q, K[:, permutation], V[:, permutation])
assert torch.allclose(base, permuted, atol=2e-6, rtol=1e-5), 'Reordering paired keys and values changed the global summary'
""",
        },
        {
            "name": "Attention is linear in the values",
            "code": """
import torch
torch.manual_seed(43)
Q, K = torch.randn(1, 7, 4), torch.randn(1, 7, 4)
V1, V2 = torch.randn(1, 7, 6), torch.randn(1, 7, 6)
combined = {fn}(Q, K, V1 + V2)
separate = {fn}(Q, K, V1) + {fn}(Q, K, V2)
assert torch.allclose(combined, separate, atol=3e-6, rtol=1e-5), 'For fixed Q/K, attention must be linear in V'
""",
        },
    ],
}
