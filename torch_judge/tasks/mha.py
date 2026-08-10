"""Multi-head attention task."""

TASK = {
    "title": "Multi-Head Attention",
    "difficulty": "Hard",
    "function_name": "MultiHeadAttention",
    "explanation": r"""
Implement a reusable multi-head attention layer. Multiple heads let the model
form several different attention patterns in parallel.

### Class and method contract

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int): ...
    def forward(self, Q: Tensor, K: Tensor, V: Tensor) -> Tensor: ...
```

- `d_model` is the feature width of every input and output vector.
- `num_heads` is the number of parallel heads. Require
  `d_model % num_heads == 0`; each head has width `d_k = d_model // num_heads`.
- `Q` has shape `(batch, query_length, d_model)`.
- `K` and `V` have shape `(batch, key_value_length, d_model)` and share the
  same batch size and sequence length. `query_length` may be different.
- Return shape `(batch, query_length, d_model)`, preserving dtype and device.

Create four trainable `nn.Linear(d_model, d_model)` layers named `W_q`, `W_k`,
`W_v`, and `W_o`. Project the inputs, split each projection from
`(B, S, d_model)` into `(B, num_heads, S, d_k)`, and apply scaled dot-product
attention independently in each head. Then transpose/reshape the heads back to
`(B, query_length, d_model)` and apply `W_o`.

Example: with `d_model=32`, `num_heads=4`, `Q=(2, 3, 32)` and
`K=V=(2, 7, 32)`, the output is `(2, 3, 32)`. Do not use `nn.MultiheadAttention`
or `F.scaled_dot_product_attention`.
""",
    "hint": "Project Q/K/V, reshape each to (B, heads, sequence, head_dim), do scaled attention per head, concatenate, and apply W_o.",
    "hints": [
        "Start by checking `d_model % num_heads == 0`, storing `num_heads` and `d_k`, and constructing four `nn.Linear` layers.",
        "After a projection, `.view(B, S, num_heads, d_k).transpose(1, 2)` moves the head axis before the sequence axis.",
        "Per-head scores have shape `(B, heads, S_q, S_k)`: compute `q @ k.transpose(-2, -1) / sqrt(d_k)` and softmax over `dim=-1`.",
        "After `weights @ v`, transpose heads and sequence back, call `.contiguous()` before `.view(B, S_q, d_model)`, then pass the result through `W_o`.",
    ],
    "examples": [
        {
            "title": "Self-attention keeps the model width",
            "input": "mha = MultiHeadAttention(d_model=8, num_heads=2)\nx = torch.randn(1, 3, 8)\nout = mha(x, x, x)",
            "output": "out.shape == torch.Size([1, 3, 8])",
            "explanation": "The layer splits each width-8 vector into two width-4 heads, lets each token attend to all three tokens, joins the heads, and projects back to width 8.",
        },
        {
            "title": "Query and key lengths may differ",
            "input": "mha = MultiHeadAttention(d_model=16, num_heads=4)\nQ = torch.randn(1, 2, 16)\nK = torch.randn(1, 5, 16)\nV = torch.randn(1, 5, 16)\nout = mha(Q, K, V)",
            "output": "out.shape == torch.Size([1, 2, 16])",
            "explanation": "Each of the two queries gets a weighted mixture of five values. Sequence length follows `Q`, while feature width remains `d_model`.",
        },
        {
            "title": "Batches are processed independently",
            "input": "mha = MultiHeadAttention(d_model=12, num_heads=3)\nQ = torch.randn(4, 6, 12)\nK = torch.randn(4, 7, 12)\nV = torch.randn(4, 7, 12)\nout = mha(Q, K, V)",
            "output": "out.shape == torch.Size([4, 6, 12])",
            "explanation": "There are four independent examples. Internally, the attention score shape is `(4, 3, 6, 7)`: batch, heads, queries, then keys.",
        },
    ],
    "tests": [
        {
            "name": "Module structure and registered parameters",
            "code": """
import torch, torch.nn as nn
mha = {fn}(d_model=32, num_heads=4)
assert isinstance(mha, nn.Module), 'MultiHeadAttention must inherit from nn.Module'
for name in ['W_q', 'W_k', 'W_v', 'W_o']:
    layer = getattr(mha, name, None)
    assert isinstance(layer, nn.Linear), f'{name} must be nn.Linear'
    assert layer.weight.shape == (32, 32), f'{name}.weight has shape {layer.weight.shape}'
registered = dict(mha.named_parameters())
for name in ['W_q.weight', 'W_k.weight', 'W_v.weight', 'W_o.weight']:
    assert name in registered, f'{name} is not registered; did you call super().__init__()?'
""",
        },
        {
            "name": "Rejects incompatible head count",
            "code": """
try:
    {fn}(d_model=10, num_heads=3)
except (ValueError, AssertionError):
    pass
else:
    raise AssertionError('d_model not divisible by num_heads should raise ValueError or AssertionError')
""",
        },
        {
            "name": "Batched self- and cross-attention shapes",
            "code": """
import torch
torch.manual_seed(0)
mha = {fn}(d_model=24, num_heads=3)
self_out = mha(torch.randn(2, 6, 24), torch.randn(2, 6, 24), torch.randn(2, 6, 24))
cross_out = mha(torch.randn(2, 3, 24), torch.randn(2, 7, 24), torch.randn(2, 7, 24))
assert self_out.shape == (2, 6, 24), f'Self-attention shape: {self_out.shape}'
assert cross_out.shape == (2, 3, 24), f'Cross-attention shape: {cross_out.shape}'
""",
        },
        {
            "name": "Numerical correctness vs per-head reference",
            "code": """
import math, torch
torch.manual_seed(4)
B, S_q, S_k, D, H = 2, 3, 5, 16, 4
d_k = D // H
mha = {fn}(d_model=D, num_heads=H)
Q = torch.randn(B, S_q, D)
K = torch.randn(B, S_k, D)
V = torch.randn(B, S_k, D)
out = mha(Q, K, V)
q = mha.W_q(Q).view(B, S_q, H, d_k).transpose(1, 2)
k = mha.W_k(K).view(B, S_k, H, d_k).transpose(1, 2)
v = mha.W_v(V).view(B, S_k, H, d_k).transpose(1, 2)
weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d_k), dim=-1)
joined = (weights @ v).transpose(1, 2).contiguous().view(B, S_q, D)
ref = mha.W_o(joined)
assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), 'Output does not match per-head reference'
""",
        },
        {
            "name": "Batch items are independent",
            "code": """
import torch
torch.manual_seed(12)
mha = {fn}(d_model=12, num_heads=3)
Q = torch.randn(2, 2, 12); K = torch.randn(2, 4, 12); V = torch.randn(2, 4, 12)
out1 = mha(Q, K, V)
Q2, K2, V2 = Q.clone(), K.clone(), V.clone()
Q2[1].add_(20); K2[1].sub_(30); V2[1].mul_(10)
out2 = mha(Q2, K2, V2)
assert torch.allclose(out1[0], out2[0], atol=1e-6), 'One batch item affected another'
""",
        },
        {
            "name": "Inputs and every projection receive gradients",
            "code": """
import torch
torch.manual_seed(8)
mha = {fn}(d_model=16, num_heads=4)
Q = torch.randn(2, 3, 16, requires_grad=True)
K = torch.randn(2, 5, 16, requires_grad=True)
V = torch.randn(2, 5, 16, requires_grad=True)
mha(Q, K, V).square().mean().backward()
for name, tensor in [('Q', Q), ('K', K), ('V', V)]:
    assert tensor.grad is not None and torch.isfinite(tensor.grad).all(), f'{name} gradient is missing or non-finite'
for name in ['W_q', 'W_k', 'W_v', 'W_o']:
    grad = getattr(mha, name).weight.grad
    assert grad is not None and torch.isfinite(grad).all(), f'{name}.weight gradient is missing or non-finite'
""",
        },
    ],
}
