"""Rotary position embedding (RoPE) task."""

TASK = {
    "title": "Rotary Position Embedding (RoPE)",
    "difficulty": "Hard",
    "function_name": "apply_rope",
    "explanation": r"""
Implement Rotary Position Embeddings (RoPE), which encode token positions by
rotating pairs of query and key features. Unlike a learned position vector,
RoPE directly changes the geometry of attention dot products so they depend on
the relative distance between tokens.

### Method contract

```python
def apply_rope(q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
    ...
```

- `q` and `k` are floating-point tensors with identical shape
  `(batch, sequence_length, head_dim)`.
- `head_dim` must be even because adjacent features are rotated as 2-D pairs.
- Return `(q_rotated, k_rotated)`, each with the same shape, dtype, and device as
  its input. Do not modify `q` or `k` in place.

For pair index `i`, use angular frequency
`freq_i = 1 / 10000 ** (2*i / head_dim)`. At sequence position `pos`, the angle
is `pos * freq_i`. Split a tensor into even and odd features and rotate each
pair:

$$x'_{even}=x_{even}\cos(\theta)-x_{odd}\sin(\theta)$$
$$x'_{odd}=x_{even}\sin(\theta)+x_{odd}\cos(\theta).$$

Position zero has angle zero and is unchanged. Every rotation preserves vector
norms. Compute all positions and feature pairs with broadcasting; no Python loop
over tokens is needed.
""",
    "hint": "Build position-by-frequency angles, split even/odd features, apply a 2-D rotation to each pair, then interleave the pairs again.",
    "hints": [
        "Validate that `q.shape == k.shape` and the last dimension is even. There are `head_dim // 2` rotation pairs.",
        "Create `positions` with shape `(S, 1)` and inverse frequencies with shape `(D/2,)`; multiplication broadcasts to angles `(S, D/2)`.",
        "For any `x`, `x[..., 0::2]` selects even features and `x[..., 1::2]` selects odd features. The angle table broadcasts across the batch.",
        "Stack each rotated even/odd pair along a new last axis, then `.flatten(-2)` to restore interleaved shape `(B, S, D)`. Apply the same angles to q and k.",
    ],
    "examples": [
        {
            "title": "Position zero is unchanged",
            "input": "q = torch.tensor([[[2., 3.]]])\nk = torch.tensor([[[5., 7.]]])\nq_rot, k_rot = apply_rope(q, k)",
            "output": "q_rot == tensor([[[2., 3.]]])\nk_rot == tensor([[[5., 7.]]])",
            "explanation": "At position zero every angle is zero. Since `cos(0)=1` and `sin(0)=0`, the rotation is the identity.",
        },
        {
            "title": "A feature pair rotates at position one",
            "input": "q = torch.tensor([[[0., 0.], [1., 0.]]])\nk = torch.tensor([[[0., 0.], [0., 1.]]])\nq_rot, k_rot = apply_rope(q, k)",
            "output": "q_rot[0, 1] is approximately tensor([0.5403, 0.8415])\nk_rot[0, 1] is approximately tensor([-0.8415, 0.5403])",
            "explanation": "For `head_dim=2`, the only pair uses frequency 1, so position one rotates both vectors by one radian. RoPE applies the same rotation to q and k.",
        },
        {
            "title": "Batched RoPE preserves shape and norms",
            "input": "q = torch.randn(3, 12, 64)\nk = torch.randn(3, 12, 64)\nq_rot, k_rot = apply_rope(q, k)",
            "output": "q_rot.shape == k_rot.shape == torch.Size([3, 12, 64])\ntorch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1)) == True",
            "explanation": "The angle table broadcasts across all three batches. A rotation changes direction but not length, and its relative-position effect appears when queries and keys from different token positions are dotted together.",
        },
    ],
    "tests": [
        {
            "name": "Shape, dtype, and position zero",
            "code": """
import torch
torch.manual_seed(0)
q = torch.randn(2, 8, 6, dtype=torch.float64)
k = torch.randn(2, 8, 6, dtype=torch.float64)
q_rot, k_rot = {fn}(q, k)
assert q_rot.shape == q.shape and k_rot.shape == k.shape, 'RoPE changed a shape'
assert q_rot.dtype == q.dtype and k_rot.dtype == k.dtype, 'RoPE changed dtype'
assert torch.equal(q_rot[:, 0], q[:, 0]), 'Position zero of q must be unchanged'
assert torch.equal(k_rot[:, 0], k[:, 0]), 'Position zero of k must be unchanged'
""",
        },
        {
            "name": "Rejects an odd feature dimension",
            "code": """
import torch
q = torch.randn(1, 3, 5); k = torch.randn(1, 3, 5)
try:
    {fn}(q, k)
except (ValueError, AssertionError):
    pass
else:
    raise AssertionError('Odd head_dim should raise ValueError or AssertionError')
""",
        },
        {
            "name": "Matches the rotation formula",
            "code": """
import torch
torch.manual_seed(4)
q = torch.randn(2, 5, 8, dtype=torch.float64)
k = torch.randn(2, 5, 8, dtype=torch.float64)
q_rot, k_rot = {fn}(q, k)
positions = torch.arange(5, dtype=torch.float64).unsqueeze(1)
pair_dims = torch.arange(0, 8, 2, dtype=torch.float64)
angles = positions * (10000.0 ** (-pair_dims / 8))
cos, sin = angles.cos(), angles.sin()
def reference(x):
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
assert torch.allclose(q_rot, reference(q), atol=1e-10, rtol=1e-8), 'q rotation formula mismatch'
assert torch.allclose(k_rot, reference(k), atol=1e-10, rtol=1e-8), 'k rotation formula mismatch'
""",
        },
        {
            "name": "Preserves norms and same-position dot products",
            "code": """
import torch
torch.manual_seed(2)
q = torch.randn(3, 9, 16)
k = torch.randn(3, 9, 16)
q_rot, k_rot = {fn}(q, k)
assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5), 'q norms changed'
assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5), 'k norms changed'
before = (q * k).sum(dim=-1)
after = (q_rot * k_rot).sum(dim=-1)
assert torch.allclose(after, before, atol=1e-5), 'Applying the same rotation should preserve same-position dot products'
""",
        },
        {
            "name": "Dot products depend only on relative position",
            "code": """
import torch
torch.manual_seed(7)
q = torch.randn(1, 6, 12)
k = torch.randn(1, 6, 12)
q_rot, k_rot = {fn}(q, k)
q_shifted = torch.cat((torch.zeros(1, 2, 12), q), dim=1)
k_shifted = torch.cat((torch.zeros(1, 2, 12), k), dim=1)
qs_rot, ks_rot = {fn}(q_shifted, k_shifted)
original_dot = (q_rot[:, 1] * k_rot[:, 4]).sum(dim=-1)
shifted_dot = (qs_rot[:, 3] * ks_rot[:, 6]).sum(dim=-1)
assert torch.allclose(original_dot, shifted_dot, atol=1e-5), 'A shared position shift changed a relative-position dot product'
""",
        },
        {
            "name": "Orthogonal rotation has correct gradients",
            "code": """
import torch
torch.manual_seed(10)
q = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
k = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
q_original = q.detach().clone(); k_original = k.detach().clone()
q_rot, k_rot = {fn}(q, k)
(q_rot.square().sum() + k_rot.square().sum()).backward()
assert q.grad is not None and k.grad is not None, 'Missing gradients'
assert torch.allclose(q.grad, 2 * q_original, atol=1e-8), 'Incorrect q gradient'
assert torch.allclose(k.grad, 2 * k_original, atol=1e-8), 'Incorrect k gradient'
""",
        },
    ],
}
