"""Causal self-attention task."""

TASK = {
    "title": "Causal Self-Attention",
    "difficulty": "Hard",
    "function_name": "causal_attention",
    "explanation": r"""
Implement scaled dot-product self-attention that prevents a token from looking
at tokens later in the sequence. This is the masking rule used by autoregressive
language models while predicting the next token.

### Method contract

```python
def causal_attention(Q: Tensor, K: Tensor, V: Tensor) -> Tensor:
    ...
```

- `Q` and `K` have shape `(batch, sequence_length, key_dim)`.
- `V` has shape `(batch, sequence_length, value_dim)`; `value_dim` may differ
  from `key_dim`.
- All inputs are floating-point tensors with the same batch and sequence sizes.
- Return shape `(batch, sequence_length, value_dim)` on the same device/dtype.

First calculate scaled scores `Q @ K.transpose(-2, -1) / sqrt(key_dim)`, giving
shape `(B, S, S)`. In score row `i`, columns greater than `i` refer to future
tokens. Fill those entries with negative infinity *before* softmax. Their
softmax probabilities then become exactly zero. Position `0` can attend only to
itself; position `i` can attend to positions `0..i`.

Build the mask with tensor operations on the same device as the inputs. Do not
use `F.scaled_dot_product_attention`.
""",
    "hint": "Compute scaled scores, mask the strict upper triangle with -inf before softmax, then multiply the probabilities by V.",
    "hints": [
        "The unmasked score matrix is `(B, S, S)`. Row `i` contains query `i`'s score for each key position.",
        "`torch.triu(torch.ones(S, S, dtype=torch.bool, device=...), diagonal=1)` is `True` exactly above the main diagonal.",
        "Use `scores.masked_fill(mask, float('-inf'))` before `softmax(dim=-1)`. Softmax turns those forbidden entries into zero probability.",
        "The final operation is `weights @ V`, producing `(B, S, value_dim)`. Avoid Python loops over tokens or batches.",
    ],
    "examples": [
        {
            "title": "A one-token sequence returns its value",
            "input": "Q = torch.tensor([[[2., 1.]]])\nK = torch.tensor([[[4., -3.]]])\nV = torch.tensor([[[7., 9., 11.]]])\nout = causal_attention(Q, K, V)",
            "output": "tensor([[[7., 9., 11.]]])",
            "explanation": "With only one token there is exactly one allowed key. Its softmax weight is 1, so the result equals the sole value vector.",
        },
        {
            "title": "The first position cannot see the future",
            "input": "Q = torch.randn(1, 3, 4)\nK = torch.randn(1, 3, 4)\nV = torch.tensor([[[1., 2.], [100., 200.], [1000., 2000.]]])\nout = causal_attention(Q, K, V)",
            "output": "out[0, 0] == tensor([1., 2.])\nout.shape == torch.Size([1, 3, 2])",
            "explanation": "Masking forces position 0 to attend only to key 0, regardless of its scores for later keys. Position 1 may use values 0 and 1, and position 2 may use all three.",
        },
        {
            "title": "Causal masking applies inside every batch",
            "input": "Q = torch.randn(2, 5, 8)\nK = torch.randn(2, 5, 8)\nV = torch.randn(2, 5, 12)\nout = causal_attention(Q, K, V)",
            "output": "out.shape == torch.Size([2, 5, 12])",
            "explanation": "Each of the two sequences gets its own 5-by-5 lower-triangular attention pattern. The result has one width-12 value mixture for every position.",
        },
    ],
    "tests": [
        {
            "name": "Output shape with a different value width",
            "code": """
import torch
Q = torch.randn(2, 6, 8)
K = torch.randn(2, 6, 8)
V = torch.randn(2, 6, 13)
out = {fn}(Q, K, V)
assert out.shape == (2, 6, 13), f'Expected (2, 6, 13), got {out.shape}'
""",
        },
        {
            "name": "Matches an explicit causal reference",
            "code": """
import math, torch
torch.manual_seed(3)
Q = torch.randn(2, 5, 4, dtype=torch.float64)
K = torch.randn(2, 5, 4, dtype=torch.float64)
V = torch.randn(2, 5, 7, dtype=torch.float64)
out = {fn}(Q, K, V)
scores = Q @ K.transpose(-2, -1) / math.sqrt(4)
mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
ref = torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1) @ V
assert out.dtype == torch.float64, f'Expected float64, got {out.dtype}'
assert torch.allclose(out, ref, atol=1e-8, rtol=1e-6), 'Output does not match causal reference'
""",
        },
        {
            "name": "Future tokens cannot affect the past",
            "code": """
import torch
torch.manual_seed(0)
B, S, D = 2, 8, 6
Q = torch.randn(B, S, D); K = torch.randn(B, S, D); V = torch.randn(B, S, 9)
out1 = {fn}(Q, K, V)
K2, V2 = K.clone(), V.clone()
K2[:, 4:].add_(1000)
V2[:, 4:].mul_(-500)
out2 = {fn}(Q, K2, V2)
assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-6), 'Changing future K/V affected past outputs'
""",
        },
        {
            "name": "First position sees only its own value",
            "code": """
import torch
torch.manual_seed(9)
Q = torch.randn(3, 5, 4)
K = torch.randn(3, 5, 4)
V = torch.randn(3, 5, 7)
out = {fn}(Q, K, V)
assert torch.allclose(out[:, 0], V[:, 0], atol=1e-6), 'Position 0 must equal V[:, 0]'
""",
        },
        {
            "name": "Single token and large scores stay finite",
            "code": """
import torch
Q = torch.tensor([[[1e4, -1e4]]])
K = torch.tensor([[[1e4, 1e4]]])
V = torch.tensor([[[2., -3., 5.]]])
out = {fn}(Q, K, V)
assert torch.isfinite(out).all(), f'Non-finite output: {out}'
assert torch.equal(out, V), f'A one-token sequence must return V, got {out}'
""",
        },
        {
            "name": "Batch items are independent",
            "code": """
import torch
torch.manual_seed(13)
Q = torch.randn(2, 4, 3); K = torch.randn(2, 4, 3); V = torch.randn(2, 4, 5)
out1 = {fn}(Q, K, V)
Q2, K2, V2 = Q.clone(), K.clone(), V.clone()
Q2[1].add_(100); K2[1].sub_(100); V2[1].mul_(20)
out2 = {fn}(Q2, K2, V2)
assert torch.allclose(out1[0], out2[0], atol=1e-6), 'One batch item affected another'
""",
        },
        {
            "name": "Finite gradient flow",
            "code": """
import torch
torch.manual_seed(5)
Q = torch.randn(2, 5, 4, requires_grad=True)
K = torch.randn(2, 5, 4, requires_grad=True)
V = torch.randn(2, 5, 6, requires_grad=True)
{fn}(Q, K, V).square().mean().backward()
for name, tensor in [('Q', Q), ('K', K), ('V', V)]:
    assert tensor.grad is not None, f'{name}.grad is missing'
    assert torch.isfinite(tensor.grad).all(), f'{name}.grad contains non-finite values'
""",
        },
    ],
}
