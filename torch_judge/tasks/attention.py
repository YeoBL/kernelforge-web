"""Scaled dot-product attention task."""

TASK = {
    "title": "Scaled Dot-Product Attention",
    "difficulty": "Hard",
    "function_name": "scaled_dot_product_attention",
    "explanation": r"""
Implement the core attention operation used by Transformers.

### Method contract

```python
def scaled_dot_product_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> torch.Tensor:
    ...
```

- `Q` (**queries**) has shape `(batch, query_length, key_dim)`.
- `K` (**keys**) has shape `(batch, key_value_length, key_dim)`. Its last
  dimension must match `Q`, because each query is dotted with every key.
- `V` (**values**) has shape `(batch, key_value_length, value_dim)`. Its sequence
  length must match `K`; `value_dim` may differ from `key_dim`.
- Inputs are floating-point tensors. Return a floating-point tensor on the same
  device with shape `(batch, query_length, value_dim)`.

For every item in the batch, compute

$$\operatorname{Attention}(Q,K,V) =
  \operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V.$$

`Q @ K.transpose(-2, -1)` produces one score for every query/key pair, with
shape `(batch, query_length, key_value_length)`. Softmax is taken over the last
dimension so each query's weights across all keys sum to one. The final weighted
sum of `V` has one output vector per query.

Example: `Q=(2, 3, 8)`, `K=(2, 5, 8)`, and `V=(2, 5, 12)` must produce
`(2, 3, 12)`. Do not use `torch.nn.functional.scaled_dot_product_attention`.
""",
    "hint": "First form Q @ K.transpose(-2, -1), divide by sqrt(key_dim), apply softmax over keys, then multiply by V.",
    "hints": [
        "Track shapes first: `(B, S_q, D_k) @ (B, D_k, S_k)` gives `(B, S_q, S_k)`.",
        "Scale the scores by `sqrt(Q.size(-1))`; scaling prevents dot products from becoming too large as `D_k` grows.",
        "Apply `torch.softmax(scores, dim=-1)`. The last axis represents the keys available to each query.",
        "Finish with `weights @ V`. `torch.bmm` or `torch.matmul` both support these batched 3-D products without Python loops.",
    ],
    "examples": [
        {
            "title": "A zero query averages the values",
            "input": "Q = torch.tensor([[[0., 0.]]])\nK = torch.tensor([[[1., 0.], [0., 1.]]])\nV = torch.tensor([[[2., 4.], [6., 8.]]])\nout = scaled_dot_product_attention(Q, K, V)",
            "output": "tensor([[[4., 6.]]])  # shape (1, 1, 2)",
            "explanation": "The query has dot product zero with both keys, so softmax assigns weights `[0.5, 0.5]`. The output is the average of the two value vectors.",
        },
        {
            "title": "Queries choose their own weighted mixtures",
            "input": "Q = torch.tensor([[[10., 0.], [0., 10.]]])\nK = torch.tensor([[[1., 0.], [0., 1.]]])\nV = torch.tensor([[[3., 0.], [0., 7.]]])\nout = scaled_dot_product_attention(Q, K, V)",
            "output": "out.shape == torch.Size([1, 2, 2])\n# out[0, 0] is very close to [3, 0]\n# out[0, 1] is very close to [0, 7]",
            "explanation": "The first query strongly matches the first key and the second query strongly matches the second key. Softmax produces a separate distribution for every query row.",
        },
        {
            "title": "Batched cross-attention can change value width",
            "input": "Q = torch.randn(2, 3, 8)   # 2 batches, 3 queries\nK = torch.randn(2, 5, 8)   # 5 context keys\nV = torch.randn(2, 5, 12)  # each value has width 12\nout = scaled_dot_product_attention(Q, K, V)",
            "output": "out.shape == torch.Size([2, 3, 12])",
            "explanation": "Each of the three queries attends over five keys independently in each batch. The output width comes from `V`, not from `Q` or `K`.",
        },
    ],
    "tests": [
        {
            "name": "Cross-attention shape and dtype",
            "code": """
import torch
Q = torch.randn(2, 3, 8, dtype=torch.float64)
K = torch.randn(2, 5, 8, dtype=torch.float64)
V = torch.randn(2, 5, 12, dtype=torch.float64)
out = {fn}(Q, K, V)
assert out.shape == (2, 3, 12), f'Expected (2, 3, 12), got {out.shape}'
assert out.dtype == torch.float64, f'Expected float64 output, got {out.dtype}'
""",
        },
        {
            "name": "Zero queries give uniform weights",
            "code": """
import torch
Q = torch.zeros(1, 2, 3)
K = torch.tensor([[[2., -1., 0.], [0., 4., 1.], [-3., 2., 5.]]])
V = torch.tensor([[[1., 2.], [4., 8.], [10., -1.]]])
out = {fn}(Q, K, V)
expected = V.mean(dim=1, keepdim=True).expand(1, 2, 2)
assert torch.allclose(out, expected, atol=1e-6), f'Expected uniform average {expected}, got {out}'
""",
        },
        {
            "name": "Numerical correctness across shapes",
            "code": """
import math, torch
for seed, shape in enumerate([(1, 1, 1, 4, 3), (2, 4, 6, 8, 5), (3, 2, 7, 3, 9)]):
    torch.manual_seed(seed)
    B, S_q, S_k, D_k, D_v = shape
    Q = torch.randn(B, S_q, D_k)
    K = torch.randn(B, S_k, D_k)
    V = torch.randn(B, S_k, D_v)
    out = {fn}(Q, K, V)
    ref = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(D_k), dim=-1) @ V
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), f'Mismatch for shape {shape}'
""",
        },
        {
            "name": "Large scores remain finite",
            "code": """
import torch
Q = torch.tensor([[[1000., 0.]]])
K = torch.tensor([[[1000., 0.], [-1000., 0.]]])
V = torch.tensor([[[3., 5.], [17., 19.]]])
out = {fn}(Q, K, V)
assert torch.isfinite(out).all(), f'Large scores produced non-finite values: {out}'
assert torch.allclose(out, V[:, :1], atol=1e-6), f'Expected attention on first value, got {out}'
""",
        },
        {
            "name": "Gradients match the reference",
            "code": """
import math, torch
torch.manual_seed(7)
Q = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
K = torch.randn(2, 5, 4, dtype=torch.float64, requires_grad=True)
V = torch.randn(2, 5, 6, dtype=torch.float64, requires_grad=True)
Q_ref = Q.detach().clone().requires_grad_()
K_ref = K.detach().clone().requires_grad_()
V_ref = V.detach().clone().requires_grad_()
loss = {fn}(Q, K, V).square().sum()
ref_loss = (torch.softmax(Q_ref @ K_ref.transpose(-2, -1) / math.sqrt(4), dim=-1) @ V_ref).square().sum()
loss.backward(); ref_loss.backward()
for name, grad, ref_grad in [('Q', Q.grad, Q_ref.grad), ('K', K.grad, K_ref.grad), ('V', V.grad, V_ref.grad)]:
    assert grad is not None and torch.isfinite(grad).all(), f'{name} gradient is missing or non-finite'
    assert torch.allclose(grad, ref_grad, atol=1e-8, rtol=1e-6), f'{name} gradient mismatch'
""",
        },
        {
            "name": "Batch items are independent",
            "code": """
import torch
torch.manual_seed(11)
Q = torch.randn(2, 3, 4)
K = torch.randn(2, 5, 4)
V = torch.randn(2, 5, 6)
out1 = {fn}(Q, K, V)
Q2, K2, V2 = Q.clone(), K.clone(), V.clone()
Q2[1].add_(100); K2[1].mul_(-30); V2[1].add_(50)
out2 = {fn}(Q2, K2, V2)
assert torch.allclose(out1[0], out2[0], atol=1e-6), 'One batch item affected another'
""",
        },
    ],
}
