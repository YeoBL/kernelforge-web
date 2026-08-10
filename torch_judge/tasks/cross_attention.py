"""Multi-head cross-attention task."""

TASK = {
    "title": "Multi-Head Cross-Attention",
    "difficulty": "Medium",
    "function_name": "MultiHeadCrossAttention",
    "explanation": r"""
Implement multi-head **cross-attention**, where queries come from one sequence
and keys/values come from another. Decoder-to-encoder attention is the classic
example: each decoder position searches the encoder output for useful context.

### Class and method contract

```python
class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int): ...
    def forward(self, x_q: Tensor, x_kv: Tensor) -> Tensor: ...
```

- `d_model` is the feature width; require `d_model % num_heads == 0`.
- `x_q` has shape `(batch, query_length, d_model)` and supplies queries.
- `x_kv` has shape `(batch, context_length, d_model)` and supplies both keys
  and values. `context_length` does not need to equal `query_length`.
- Return `(batch, query_length, d_model)` on the same device/dtype.

Define trainable `nn.Linear(d_model, d_model)` layers named `W_q`, `W_k`,
`W_v`, and `W_o`. Project `x_q` only through `W_q`; project `x_kv` through both
`W_k` and `W_v`. Split projected features into
`(B, num_heads, sequence, head_dim)`, apply scaled dot-product attention over
all context positions, join the heads, and apply `W_o`.

There is **no causal mask** here: every query may attend to every context token.
For `x_q=(2, 4, 32)` and `x_kv=(2, 10, 32)`, the score tensor is
`(2, num_heads, 4, 10)` and the output is `(2, 4, 32)`.
""",
    "hint": "Create Q from x_q and K/V from x_kv, split into heads, attend over every context position, join the heads, and project with W_o.",
    "hints": [
        "In `__init__`, validate divisibility and create four registered `nn.Linear` projections. Each head width is `d_model // num_heads`.",
        "Use the query length when reshaping `W_q(x_q)` and the context length when reshaping `W_k(x_kv)` and `W_v(x_kv)`.",
        "Scores are `(B, H, S_q, S_kv)`: `q @ k.transpose(-2, -1) / sqrt(head_dim)`, followed by softmax over the last dimension. Do not add a causal mask.",
        "Compute `weights @ v`, transpose back to `(B, S_q, H, head_dim)`, use `.contiguous().view(B, S_q, d_model)`, then apply `W_o`.",
    ],
    "examples": [
        {
            "title": "One sequence reads from another",
            "input": "attn = MultiHeadCrossAttention(d_model=8, num_heads=2)\nx_q = torch.randn(1, 2, 8)   # two decoder queries\nx_kv = torch.randn(1, 4, 8)  # four encoder context tokens\nout = attn(x_q, x_kv)",
            "output": "out.shape == torch.Size([1, 2, 8])",
            "explanation": "The two query positions each form a weighted mixture of all four context values. The returned sequence length therefore follows `x_q`.",
        },
        {
            "title": "Cross-attention is not causally masked",
            "input": "attn = MultiHeadCrossAttention(d_model=16, num_heads=4)\nx_q = torch.randn(1, 3, 16)\nx_kv = torch.randn(1, 6, 16)\nout = attn(x_q, x_kv)",
            "output": "out.shape == torch.Size([1, 3, 16])\n# every one of the 3 queries can attend to all 6 context tokens",
            "explanation": "Unlike causal self-attention, there is no future-token concept between these two sequences. Even the first query may use the final context token.",
        },
        {
            "title": "Batched score tensor shape",
            "input": "attn = MultiHeadCrossAttention(d_model=24, num_heads=3)\nx_q = torch.randn(5, 7, 24)\nx_kv = torch.randn(5, 10, 24)\nout = attn(x_q, x_kv)",
            "output": "out.shape == torch.Size([5, 7, 24])",
            "explanation": "Internally the score tensor is `(5, 3, 7, 10)`: five independent batches, three heads, seven queries, and ten context keys.",
        },
    ],
    "tests": [
        {
            "name": "Module structure and registered projections",
            "code": """
import torch.nn as nn
attn = {fn}(d_model=32, num_heads=4)
assert isinstance(attn, nn.Module), 'Must inherit from nn.Module'
for name in ['W_q', 'W_k', 'W_v', 'W_o']:
    layer = getattr(attn, name, None)
    assert isinstance(layer, nn.Linear), f'{name} must be nn.Linear'
    assert layer.weight.shape == (32, 32), f'{name}.weight shape: {layer.weight.shape}'
    assert f'{name}.weight' in dict(attn.named_parameters()), f'{name}.weight is not registered'
""",
        },
        {
            "name": "Rejects incompatible head count",
            "code": """
try:
    {fn}(d_model=14, num_heads=4)
except (ValueError, AssertionError):
    pass
else:
    raise AssertionError('d_model not divisible by num_heads should raise ValueError or AssertionError')
""",
        },
        {
            "name": "Different query and context lengths",
            "code": """
import torch
attn = {fn}(d_model=24, num_heads=3)
out = attn(torch.randn(2, 3, 24), torch.randn(2, 11, 24))
assert out.shape == (2, 3, 24), f'Expected (2, 3, 24), got {out.shape}'
""",
        },
        {
            "name": "Numerical correctness vs reference",
            "code": """
import math, torch
torch.manual_seed(6)
B, S_q, S_kv, D, H = 2, 4, 7, 12, 3
d_k = D // H
attn = {fn}(D, H)
x_q = torch.randn(B, S_q, D)
x_kv = torch.randn(B, S_kv, D)
out = attn(x_q, x_kv)
q = attn.W_q(x_q).view(B, S_q, H, d_k).transpose(1, 2)
k = attn.W_k(x_kv).view(B, S_kv, H, d_k).transpose(1, 2)
v = attn.W_v(x_kv).view(B, S_kv, H, d_k).transpose(1, 2)
weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d_k), dim=-1)
joined = (weights @ v).transpose(1, 2).contiguous().view(B, S_q, D)
ref = attn.W_o(joined)
assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), 'Output does not match cross-attention reference'
""",
        },
        {
            "name": "Every context token is visible",
            "code": """
import torch
attn = {fn}(d_model=4, num_heads=2)
with torch.no_grad():
    eye = torch.eye(4)
    for layer in [attn.W_q, attn.W_k, attn.W_v, attn.W_o]:
        layer.weight.copy_(eye)
        if layer.bias is not None: layer.bias.zero_()
x_q = torch.zeros(1, 3, 4)
x_kv = torch.tensor([[[1., 0., 0., 0.], [0., 2., 0., 0.], [0., 0., 3., 0.], [0., 0., 0., 4.]]])
out = attn(x_q, x_kv)
expected = x_kv.mean(dim=1, keepdim=True).expand(1, 3, 4)
assert torch.allclose(out, expected, atol=1e-6), 'Zero queries should average all unmasked context values'
""",
        },
        {
            "name": "Batch independence and gradient flow",
            "code": """
import torch
torch.manual_seed(14)
attn = {fn}(d_model=16, num_heads=4)
x_q = torch.randn(2, 3, 16, requires_grad=True)
x_kv = torch.randn(2, 5, 16, requires_grad=True)
out1 = attn(x_q, x_kv)
x_q2 = x_q.detach().clone(); x_kv2 = x_kv.detach().clone()
x_q2[1].add_(100); x_kv2[1].mul_(-50)
out2 = attn(x_q2, x_kv2)
assert torch.allclose(out1.detach()[0], out2[0], atol=1e-6), 'One batch item affected another'
out1.square().mean().backward()
assert x_q.grad is not None and torch.isfinite(x_q.grad).all(), 'Bad x_q gradient'
assert x_kv.grad is not None and torch.isfinite(x_kv.grad).all(), 'Bad x_kv gradient'
for name in ['W_q', 'W_k', 'W_v', 'W_o']:
    grad = getattr(attn, name).weight.grad
    assert grad is not None and torch.isfinite(grad).all(), f'Bad {name}.weight gradient'
""",
        },
    ],
}
