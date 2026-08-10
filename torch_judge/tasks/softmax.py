"""Softmax implementation task."""

TASK = {
    "title": "Implement Softmax",
    "difficulty": "Easy",
    "function_name": "my_softmax",
    "hint": "softmax(x)_i = exp(x_i) / sum(exp(x_j)). Subtract max(x) first for numerical stability.",
    "explanation": r"""
**What softmax does.** Softmax turns a group of real-valued scores (often called
logits) into non-negative probabilities whose sum is one. Larger scores receive
larger probabilities, while every output remains differentiable.

**Contract:** `my_softmax(x, dim=-1)` accepts a floating-point tensor `x` of any
rank and an integer dimension `dim`. It returns a tensor with the same shape,
dtype, and device. Each independent slice along `dim` is exponentiated and
normalized so that it sums to `1`. Reductions must happen only along `dim`, and
the function must not modify `x`. Subtract each slice's maximum before applying
`exp` so large logits do not overflow. Autograd must work through the result.

Example: for `x = tensor([[1., 2.], [3., 3.]])` and `dim=1`, the output is
approximately `tensor([[0.2689, 0.7311], [0.5000, 0.5000]])`; each row has shape
`(2,)` and sums to one.
""",
    "hints": [
        "Softmax normalizes independent slices. First identify which axis `dim` refers to; for a `(batch, classes)` tensor, `dim=-1` means each row is normalized separately.",
        "Compute the maximum along `dim` and retain that reduced axis with `keepdim=True`. Keeping it makes subtraction broadcast correctly back over `x`.",
        "Exponentiate the shifted values `x - max_per_slice`, not the original logits. This leaves the mathematical result unchanged but prevents overflow.",
        "Sum those exponentials along the same `dim`, again with `keepdim=True`, then divide element-wise. Reduction methods such as `amax`/`max` and `sum` return different objects, so inspect their APIs carefully.",
    ],
    "examples": [
        {
            "title": "Equal scores become equal probabilities",
            "input": "x = torch.tensor([0.0, 0.0])\nmy_softmax(x, dim=0)",
            "output": "tensor([0.5000, 0.5000])",
            "explanation": "Equal logits have equal exponentials, so each of the two entries receives half of the total probability.",
        },
        {
            "title": "Normalize each row of a batch",
            "input": "x = torch.tensor([[1.0, 2.0], [0.0, 0.0]])\nmy_softmax(x, dim=1)",
            "output": "tensor([[0.2689, 0.7311], [0.5000, 0.5000]])  # each row sums to 1",
            "explanation": "With `dim=1`, the rows are separate groups: the first row favors its larger score, while the second row splits probability evenly.",
        },
        {
            "title": "Large logits remain finite",
            "input": "x = torch.tensor([1000.0, 1001.0])\nmy_softmax(x, dim=-1)",
            "output": "tensor([0.2689, 0.7311])",
            "explanation": "Subtracting the slice maximum before exponentiating avoids overflow. Adding the same constant to every logit does not change the probabilities.",
        },
    ],
    "tests": [
        {
            "name": "Basic 1-D",
            "code": """
import torch
x = torch.tensor([1.0, 2.0, 3.0])
out = {fn}(x, dim=-1)
expected = torch.softmax(x, dim=-1)
assert torch.allclose(out, expected, atol=1e-5), f'{out} vs {expected}'
""",
        },
        {
            "name": "2-D along dim=-1",
            "code": """
import torch
x = torch.randn(4, 8)
out = {fn}(x, dim=-1)
expected = torch.softmax(x, dim=-1)
assert out.shape == expected.shape, f'Shape mismatch'
assert torch.allclose(out, expected, atol=1e-5), 'Values differ'
assert torch.allclose(out.sum(dim=-1), torch.ones(4), atol=1e-5), 'Rows must sum to 1'
""",
        },
        {
            "name": "Numerical stability",
            "code": """
import torch
x = torch.tensor([1000., 1001., 1002.])
out = {fn}(x, dim=-1)
assert not torch.isnan(out).any(), 'NaN in output — not numerically stable'
assert not torch.isinf(out).any(), 'Inf in output — not numerically stable'
expected = torch.softmax(x, dim=-1)
assert torch.allclose(out, expected, atol=1e-5), 'Values differ on large input'
""",
        },
        {
            "name": "Normalizes a non-last dimension",
            "code": """
import torch
torch.manual_seed(11)
x = torch.randn(3, 4, 5)
out = {fn}(x, dim=1)
expected = torch.softmax(x, dim=1)
assert out.shape == x.shape, f'Expected shape {x.shape}, got {out.shape}'
assert torch.allclose(out, expected, atol=1e-6), 'Values differ when dim is not the last dimension'
assert torch.allclose(out.sum(dim=1), torch.ones(3, 5), atol=1e-6), 'Each dim=1 slice must sum to 1'
""",
        },
        {
            "name": "Preserves float64 dtype and input values",
            "code": """
import torch
x = torch.tensor([[2.0, -1.0, 0.5], [8.0, 9.0, 7.0]], dtype=torch.float64)
before = x.clone()
out = {fn}(x, dim=-1)
assert torch.equal(x, before), 'my_softmax must not modify its input in place'
assert out.dtype == torch.float64, f'Expected float64 output, got {out.dtype}'
assert out.device == x.device, f'Expected device {x.device}, got {out.device}'
assert torch.allclose(out, torch.softmax(before, dim=-1), atol=1e-12, rtol=1e-12), 'float64 values differ'
""",
        },
        {
            "name": "Gradient matches reference",
            "code": """
import torch
torch.manual_seed(12)
x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
x_ref = x.detach().clone().requires_grad_(True)
weights = torch.randn_like(x)
out = {fn}(x, dim=-1)
ref = torch.softmax(x_ref, dim=-1)
(out * weights).sum().backward()
(ref * weights).sum().backward()
assert x.grad is not None, 'Input gradient was not computed'
assert torch.all(torch.isfinite(x.grad)), 'Input gradient contains NaN or Inf'
assert torch.allclose(x.grad, x_ref.grad, atol=1e-10, rtol=1e-8), 'Gradient differs from softmax reference'
""",
        },
    ],
}
