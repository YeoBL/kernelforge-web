"""Grouped Query Attention task."""

TASK = {
    "title": "Grouped Query Attention",
    "difficulty": "Hard",
    "function_name": "GroupQueryAttention",
    "explanation": r"""
Grouped Query Attention (GQA) is multi-head self-attention with fewer key/value
heads than query heads. Query heads are divided into equal-sized groups, and all
query heads in one group share the same key and value head. This reduces the
amount of key/value data that a model must store during generation.

**Constructor contract**

- `d_model` (`int`): token embedding width. It must be divisible by `num_heads`.
- `num_heads` (`int`): number of query heads, written `H_q`.
- `num_kv_heads` (`int`): number of key/value heads, written `H_kv`.
  `num_heads` must be divisible by `num_kv_heads`.
- The per-head width is `d_k = d_model // num_heads`.
- Create `W_q: d_model -> d_model`, `W_k` and `W_v: d_model -> H_kv*d_k`,
  and `W_o: d_model -> d_model`, all as `nn.Linear` layers.

**`forward(x)` contract**

- `x`: floating-point tensor with shape `(B, S, d_model)`, where `B` is batch
  size and `S` is sequence length. Its dtype and device must match the layers.
- Return: floating-point tensor with shape `(B, S, d_model)`.
- Reshape queries to `(B, H_q, S, d_k)` and keys/values initially to
  `(B, H_kv, S, d_k)`. Repeat each key/value head `H_q // H_kv` times, compute
  scaled dot-product attention, join the query heads, and apply `W_o`.
- This task is non-causal: every position may attend to every position.

For example, with `d_model=32`, `H_q=8`, and `H_kv=2`, `d_k=4`.
An input of shape `(2, 6, 32)` produces queries shaped `(2, 8, 6, 4)`,
keys/values shaped `(2, 2, 6, 4)` before sharing, and output `(2, 6, 32)`.
""",
    "hint": "Start by computing d_k and the four projection sizes; the key/value projections are smaller than the query projection.",
    "hints": [
        "Think of GQA as ordinary multi-head attention except that several neighboring query heads read from one shared key/value head.",
        "After projection and reshape, use `(B, heads, S, d_k)`. Queries have `num_heads`; keys and values initially have only `num_kv_heads`.",
        "Let `repeats = num_heads // num_kv_heads`. `repeat_interleave(repeats, dim=1)` expands K and V so their head dimension matches Q.",
        "Compute `Q @ K.transpose(-2, -1) / sqrt(d_k)`, softmax over the key-position dimension, multiply by V, then transpose/reshape the heads before `W_o`. A common bug is reshaping without making the transposed result contiguous.",
    ],
    "examples": [
        {
            "title": "Basic input and output shapes",
            "input": "gqa = GroupQueryAttention(d_model=32, num_heads=8, num_kv_heads=2)\nx = torch.randn(2, 6, 32)\ngqa.forward(x).shape",
            "output": "torch.Size([2, 6, 32])",
            "explanation": "Attention preserves the batch size, sequence length, and model width. Internally, each of the 8 query heads has width 32 // 8 = 4.",
        },
        {
            "title": "Four query heads share two KV heads",
            "input": "gqa = GroupQueryAttention(d_model=16, num_heads=4, num_kv_heads=2)\nx = torch.randn(1, 5, 16)\n# Q shape after reshape: (1, 4, 5, 4)\n# K/V shape before sharing: (1, 2, 5, 4)",
            "output": "K and V head 0 are used by query heads 0 and 1; K and V head 1 are used by query heads 2 and 3.",
            "explanation": "The repeat factor is num_heads // num_kv_heads = 2. `repeat_interleave(2, dim=1)` creates the required neighboring head groups.",
        },
        {
            "title": "GQA becomes ordinary multi-head attention",
            "input": "gqa = GroupQueryAttention(d_model=16, num_heads=4, num_kv_heads=4)\nx = torch.randn(1, 3, 16)\ny = gqa.forward(x)",
            "output": "y.shape == torch.Size([1, 3, 16])\ngqa.W_k.out_features == 16\ngqa.W_v.out_features == 16",
            "explanation": "When the KV-head count equals the query-head count, every query head has its own key and value head, so no sharing is needed.",
        },
    ],
    "tests": [
        {
            "name": "Projection and tensor-shape contract",
            "code": """
import torch, torch.nn as nn
for D, H, KV, B, S in [(16, 4, 1, 1, 3), (24, 6, 2, 2, 5), (32, 8, 4, 1, 2)]:
    torch.manual_seed(D + S)
    gqa = {fn}(d_model=D, num_heads=H, num_kv_heads=KV)
    d_k = D // H
    assert isinstance(gqa.W_q, nn.Linear) and gqa.W_q.weight.shape == (D, D)
    assert isinstance(gqa.W_k, nn.Linear) and gqa.W_k.weight.shape == (KV * d_k, D)
    assert isinstance(gqa.W_v, nn.Linear) and gqa.W_v.weight.shape == (KV * d_k, D)
    assert isinstance(gqa.W_o, nn.Linear) and gqa.W_o.weight.shape == (D, D)
    out = gqa.forward(torch.randn(B, S, D))
    assert out.shape == (B, S, D), f'Expected {(B, S, D)}, got {tuple(out.shape)}'
""",
        },
        {
            "name": "Matches grouped-attention reference",
            "code": """
import torch, math
for seed, D, H, KV, B, S in [(3, 12, 3, 1, 2, 4), (11, 16, 4, 2, 1, 6)]:
    torch.manual_seed(seed)
    gqa = {fn}(d_model=D, num_heads=H, num_kv_heads=KV)
    x = torch.randn(B, S, D)
    d_k = D // H
    q = gqa.W_q(x).reshape(B, S, H, d_k).transpose(1, 2)
    k = gqa.W_k(x).reshape(B, S, KV, d_k).transpose(1, 2)
    v = gqa.W_v(x).reshape(B, S, KV, d_k).transpose(1, 2)
    k = k.repeat_interleave(H // KV, dim=1)
    v = v.repeat_interleave(H // KV, dim=1)
    weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d_k), dim=-1)
    ref = gqa.W_o((weights @ v).transpose(1, 2).reshape(B, S, D))
    out = gqa.forward(x)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), f'Max error {(out-ref).abs().max().item():.3g}'
""",
        },
        {
            "name": "KV heads are shared by the correct query groups",
            "code": """
import torch
torch.manual_seed(19)
D, H, KV, B, S = 16, 4, 2, 1, 5
gqa = {fn}(d_model=D, num_heads=H, num_kv_heads=KV)
x = torch.randn(B, S, D)
d_k = D // H
k_small = gqa.W_k(x).reshape(B, S, KV, d_k).transpose(1, 2)
k = k_small.repeat_interleave(H // KV, dim=1)
assert torch.equal(k[:, 0], k[:, 1]), 'Query heads 0 and 1 must share KV head 0'
assert torch.equal(k[:, 2], k[:, 3]), 'Query heads 2 and 3 must share KV head 1'
assert not torch.equal(k[:, 0], k[:, 2]), 'Different query groups must use different KV heads'
""",
        },
        {
            "name": "Finite gradients reach input and every projection",
            "code": """
import torch
torch.manual_seed(23)
gqa = {fn}(d_model=16, num_heads=4, num_kv_heads=2)
x = torch.randn(2, 5, 16, requires_grad=True)
loss = gqa.forward(x).square().mean()
loss.backward()
assert x.grad is not None and torch.isfinite(x.grad).all(), 'Input gradient is missing or non-finite'
for name, layer in [('W_q', gqa.W_q), ('W_k', gqa.W_k), ('W_v', gqa.W_v), ('W_o', gqa.W_o)]:
    assert layer.weight.grad is not None, f'{name}.weight did not receive a gradient'
    assert torch.isfinite(layer.weight.grad).all(), f'{name}.weight gradient is non-finite'
""",
        },
        {
            "name": "Equal KV and query head counts reduce to standard MHA",
            "code": """
import torch, math
torch.manual_seed(37)
B, S, D, H = 2, 4, 12, 3
gqa = {fn}(d_model=D, num_heads=H, num_kv_heads=H)
x = torch.randn(B, S, D)
d_k = D // H
q = gqa.W_q(x).reshape(B, S, H, d_k).transpose(1, 2)
k = gqa.W_k(x).reshape(B, S, H, d_k).transpose(1, 2)
v = gqa.W_v(x).reshape(B, S, H, d_k).transpose(1, 2)
ref_heads = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d_k), dim=-1) @ v
ref = gqa.W_o(ref_heads.transpose(1, 2).reshape(B, S, D))
out = gqa.forward(x)
assert gqa.W_k.out_features == D and gqa.W_v.out_features == D, 'All-head GQA needs full-size K/V projections'
assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), 'GQA with num_kv_heads == num_heads must equal standard MHA'
""",
        },
        {
            "name": "Batch examples remain independent",
            "code": """
import torch
torch.manual_seed(41)
gqa = {fn}(d_model=16, num_heads=4, num_kv_heads=1)
x1, x2 = torch.randn(1, 5, 16), torch.randn(1, 5, 16)
together = gqa.forward(torch.cat([x1, x2], dim=0))
separate = torch.cat([gqa.forward(x1), gqa.forward(x2)], dim=0)
assert torch.allclose(together, separate, atol=1e-6, rtol=1e-5), 'Attention mixed information across batch examples'
""",
        },
    ],
}
