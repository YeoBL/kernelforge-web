"""RMSNorm implementation task."""

TASK = {
    "title": "Implement RMSNorm",
    "difficulty": "Medium",
    "function_name": "rms_norm",
    "hint": "$\\text{RMS}(x) = \\sqrt{\\text{mean}(x^2) + \\epsilon}$. $\\text{RMSNorm}(x) = \\frac{x}{\\text{RMS}(x)} \\cdot \\text{weight}$. Simpler than LayerNorm — no mean subtraction.",
    "explanation": r"""
**What RMSNorm does.** RMSNorm controls the scale of each feature vector using its
root mean square (RMS). It is similar to LayerNorm but does not subtract the mean
and has no bias term, making it simpler and common in modern language models.

**Contract:** `rms_norm(x, weight, eps=1e-6)` accepts a floating tensor `x` of
shape `(..., D)` and a learned floating tensor `weight` of shape `(D,)`, on a
compatible dtype/device. Compute `sqrt(mean(x ** 2, dim=-1) + eps)` independently
for every last-dimension slice, divide `x` by that value, and multiply by `weight`.
Return the same shape, dtype, and device as `x`. Do not subtract a mean, do not
mutate either input, and preserve autograd for both `x` and `weight`.

Example: `x = tensor([[3., 4.]])` has RMS `sqrt((9 + 16) / 2) ≈ 3.5355`.
With `weight = tensor([1., 2.])` and tiny `eps`, the output is approximately
`tensor([[0.8485, 2.2627]])`, still with shape `(1, 2)`.
""",
    "hints": [
        "Work on the last dimension only: square each value, then average with `mean(dim=-1, keepdim=True)`.",
        "Keeping the reduced dimension gives an RMS tensor of shape `(..., 1)`, which broadcasts across every feature in `x`.",
        "Add `eps` before the square root so an all-zero feature vector has a finite denominator.",
        "Divide `x` by the RMS and multiply by `weight`. The `(D,)` weight broadcasts across all leading dimensions; unlike LayerNorm, there is no mean subtraction or beta term.",
    ],
    "examples": [
        {
            "title": "Normalize by root mean square",
            "input": "x = torch.tensor([[3.0, 4.0]])\nweight = torch.ones(2)\nrms_norm(x, weight, eps=0.0)",
            "output": "tensor([[0.8485, 1.1314]])",
            "explanation": "The RMS is `sqrt((3² + 4²) / 2) = sqrt(12.5) ≈ 3.5355`, so each input is divided by 3.5355.",
        },
        {
            "title": "Batched rows and learned feature scales",
            "input": "x = torch.tensor([[1., 1.], [-2., 2.]])\nweight = torch.tensor([1., 2.])\nrms_norm(x, weight, eps=0.0)",
            "output": "tensor([[1.0, 2.0], [-1.0, 2.0]])  # shape (2, 2)",
            "explanation": "Each row gets its own RMS, while the same learned weight scales feature 0 by 1 and feature 1 by 2 across the whole batch.",
        },
        {
            "title": "Epsilon makes zero vectors safe",
            "input": "x = torch.zeros(1, 3)\nweight = torch.tensor([1., 2., 3.])\nrms_norm(x, weight)",
            "output": "tensor([[0.0, 0.0, 0.0]])",
            "explanation": "The RMS of a zero vector would be zero, but adding `eps` makes the denominator positive and finite. Zero divided by that denominator remains zero.",
        },
    ],
    "tests": [
        {
            "name": "Basic behavior",
            "code": """
import torch
x = torch.randn(2, 8)
weight = torch.ones(8)
out = {fn}(x, weight)
assert out.shape == x.shape, f'Shape mismatch: {out.shape}'
rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
ref = x / rms * weight
assert torch.allclose(out, ref, atol=1e-5), 'Value mismatch'
""",
        },
        {
            "name": "With learned weight",
            "code": """
import torch
x = torch.randn(4, 16)
weight = torch.randn(16)
out = {fn}(x, weight)
rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
ref = x / rms * weight
assert torch.allclose(out, ref, atol=1e-5), 'Value mismatch with non-trivial weight'
""",
        },
        {
            "name": "3-D input",
            "code": """
import torch
x = torch.randn(2, 4, 32)
weight = torch.ones(32)
out = {fn}(x, weight)
assert out.shape == x.shape, f'Shape mismatch on 3-D: {out.shape}'
rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
ref = x / rms * weight
assert torch.allclose(out, ref, atol=1e-5), 'Value mismatch on 3-D'
""",
        },
        {
            "name": "Gradient flow",
            "code": """
import torch
x = torch.randn(2, 8, requires_grad=True)
weight = torch.ones(8, requires_grad=True)
out = {fn}(x, weight)
out.sum().backward()
assert x.grad is not None, 'x.grad is None'
assert weight.grad is not None, 'weight.grad is None'
""",
        },
        {
            "name": "Zero vectors and custom epsilon",
            "code": """
import torch
x = torch.zeros(3, 5)
weight = torch.tensor([1.0, -2.0, 0.5, 4.0, 3.0])
out = {fn}(x, weight, eps=1e-3)
assert out.shape == x.shape, f'Expected shape {x.shape}, got {out.shape}'
assert torch.all(torch.isfinite(out)), 'Zero vectors must not produce NaN or Inf'
assert torch.equal(out, torch.zeros_like(x)), 'RMSNorm of an all-zero vector should be zero'
""",
        },
        {
            "name": "Preserves float64 and does not mutate inputs",
            "code": """
import torch
x = torch.tensor([[[3., 4.], [-1., 2.]]], dtype=torch.float64)
weight = torch.tensor([1.5, -0.25], dtype=torch.float64)
x_before, weight_before = x.clone(), weight.clone()
eps = 2e-4
out = {fn}(x, weight, eps=eps)
rms = torch.sqrt(x_before.pow(2).mean(dim=-1, keepdim=True) + eps)
expected = x_before / rms * weight_before
assert torch.equal(x, x_before), 'rms_norm must not mutate x'
assert torch.equal(weight, weight_before), 'rms_norm must not mutate weight'
assert out.dtype == torch.float64, f'Expected float64 output, got {out.dtype}'
assert out.device == x.device, f'Expected device {x.device}, got {out.device}'
assert torch.allclose(out, expected, atol=1e-12, rtol=1e-10), 'Incorrect float64/custom-eps result'
""",
        },
        {
            "name": "Gradients match the formula",
            "code": """
import torch
torch.manual_seed(51)
x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
weight = torch.randn(4, dtype=torch.float64, requires_grad=True)
x_ref = x.detach().clone().requires_grad_(True)
weight_ref = weight.detach().clone().requires_grad_(True)
upstream = torch.randn_like(x)
out = {fn}(x, weight)
rms = torch.sqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
ref = x_ref / rms * weight_ref
(out * upstream).sum().backward()
(ref * upstream).sum().backward()
assert torch.allclose(x.grad, x_ref.grad, atol=1e-9, rtol=1e-7), 'x gradient differs from the RMSNorm formula'
assert torch.allclose(weight.grad, weight_ref.grad, atol=1e-9, rtol=1e-7), 'weight gradient differs from the RMSNorm formula'
""",
        },
    ],
}
