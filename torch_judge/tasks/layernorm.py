"""LayerNorm implementation task."""

TASK = {
    "title": "Implement LayerNorm",
    "difficulty": "Medium",
    "function_name": "my_layer_norm",
    "hint": "Normalize over the last dim: $(x - \\mu) / \\sqrt{\\sigma^2 + \\epsilon}$, then scale by $\\gamma$ and shift by $\\beta$.",
    "explanation": r"""
**What LayerNorm does.** Layer normalization rescales each individual example's
feature vector to have approximately zero mean and unit variance, then applies a
learnable per-feature scale (`gamma`) and shift (`beta`). Unlike BatchNorm, one
example does not depend on other examples in the batch.

**Contract:** `my_layer_norm(x, gamma, beta, eps=1e-5)` accepts a floating tensor
`x` of shape `(..., D)` plus compatible floating tensors `gamma` and `beta` of
shape `(D,)`. Compute the population mean and variance (`unbiased=False`) over only
the last dimension. Return a tensor with the same shape, dtype, and device as `x`:
`gamma * (x - mean) / sqrt(variance + eps) + beta`. `eps` prevents division by
zero. Do not mutate any input, and preserve autograd for all three tensor inputs.

Example: with `x = tensor([[1., 3.]])`, `gamma = tensor([1., 1.])`, and
`beta = tensor([0., 0.])`, the mean is `2`, the variance is `1`, and the output is
approximately `tensor([[-1., 1.]])` (the exact values are slightly smaller in
magnitude because of `eps`).
""",
    "hints": [
        "LayerNorm treats each last-dimension feature vector independently. Compute its mean over `dim=-1`.",
        "Use `keepdim=True` for both the mean and variance so tensors of shape `(..., 1)` broadcast back across the features.",
        "PyTorch's matching variance convention here is the population variance: call `var(..., unbiased=False)` or compute the mean of squared deviations yourself.",
        "Normalize with `(x - mean) / sqrt(var + eps)`, then apply the affine transform `gamma * normalized + beta`; `(D,)` parameters broadcast over all leading dimensions.",
    ],
    "examples": [
        {
            "title": "Normalize one feature vector",
            "input": "x = torch.tensor([1.0, 3.0])\ngamma = torch.ones(2)\nbeta = torch.zeros(2)\nmy_layer_norm(x, gamma, beta, eps=0.0)",
            "output": "tensor([-1.0, 1.0])",
            "explanation": "The vector has mean 2 and population variance 1, so subtracting the mean and dividing by the standard deviation gives `[-1, 1]`.",
        },
        {
            "title": "Each batch row is normalized independently",
            "input": "x = torch.tensor([[1., 3.], [-2., 2.]])\ngamma = torch.ones(2)\nbeta = torch.zeros(2)\nmy_layer_norm(x, gamma, beta, eps=0.0)",
            "output": "tensor([[-1.0, 1.0], [-1.0, 1.0]])  # shape (2, 2)",
            "explanation": "LayerNorm reduces only the last dimension. The two rows have different means and scales, but each is normalized using its own statistics.",
        },
        {
            "title": "A constant row falls back to beta",
            "input": "x = torch.tensor([[7.0, 7.0]])\ngamma = torch.tensor([2.0, 3.0])\nbeta = torch.tensor([-1.0, 4.0])\nmy_layer_norm(x, gamma, beta)",
            "output": "tensor([[-1.0, 4.0]])",
            "explanation": "A constant row has zero centered values. `eps` keeps division finite, the normalized part remains zero, and the affine shift leaves exactly `beta`.",
        },
    ],
    "tests": [
        {
            "name": "Shape and basic behavior",
            "code": """
import torch
x = torch.randn(2, 3, 8)
gamma = torch.ones(8)
beta = torch.zeros(8)
out = {fn}(x, gamma, beta)
assert out.shape == x.shape, f'Shape mismatch: {out.shape}'
ref = torch.nn.functional.layer_norm(x, [8], gamma, beta)
assert torch.allclose(out, ref, atol=1e-4), 'Value mismatch vs F.layer_norm'
""",
        },
        {
            "name": "With learned parameters",
            "code": """
import torch
x = torch.randn(4, 16)
gamma = torch.randn(16)
beta = torch.randn(16)
out = {fn}(x, gamma, beta)
ref = torch.nn.functional.layer_norm(x, [16], gamma, beta)
assert torch.allclose(out, ref, atol=1e-4), 'Value mismatch with non-trivial gamma/beta'
""",
        },
        {
            "name": "Gradient flow",
            "code": """
import torch
x = torch.randn(2, 8, requires_grad=True)
gamma = torch.ones(8, requires_grad=True)
beta = torch.zeros(8, requires_grad=True)
out = {fn}(x, gamma, beta)
out.sum().backward()
assert x.grad is not None, 'x.grad is None'
assert gamma.grad is not None, 'gamma.grad is None'
""",
        },
        {
            "name": "Constant input and custom epsilon",
            "code": """
import torch
x = torch.full((2, 3, 4), 7.0)
gamma = torch.tensor([0.5, 1.0, 1.5, 2.0])
beta = torch.tensor([-2.0, -1.0, 1.0, 2.0])
out = {fn}(x, gamma, beta, eps=1e-3)
expected = beta.expand_as(x)
assert torch.all(torch.isfinite(out)), 'Constant inputs must not produce NaN or Inf'
assert torch.allclose(out, expected, atol=1e-6), 'A constant slice should normalize to zero, leaving beta'
""",
        },
        {
            "name": "One-dimensional float64 input is not mutated",
            "code": """
import torch
x = torch.tensor([1.0, -3.0, 2.0, 8.0], dtype=torch.float64)
gamma = torch.tensor([1.5, 0.5, -2.0, 3.0], dtype=torch.float64)
beta = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
before = x.clone()
out = {fn}(x, gamma, beta)
ref = torch.nn.functional.layer_norm(before, [4], gamma, beta)
assert torch.equal(x, before), 'my_layer_norm must not mutate x'
assert out.shape == x.shape, f'Expected shape {x.shape}, got {out.shape}'
assert out.dtype == torch.float64, f'Expected float64 output, got {out.dtype}'
assert out.device == x.device, f'Expected device {x.device}, got {out.device}'
assert torch.allclose(out, ref, atol=1e-12, rtol=1e-10), 'float64 values differ from LayerNorm'
""",
        },
        {
            "name": "Gradients match LayerNorm reference",
            "code": """
import torch
torch.manual_seed(31)
x = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
gamma = torch.randn(5, dtype=torch.float64, requires_grad=True)
beta = torch.randn(5, dtype=torch.float64, requires_grad=True)
x_ref = x.detach().clone().requires_grad_(True)
gamma_ref = gamma.detach().clone().requires_grad_(True)
beta_ref = beta.detach().clone().requires_grad_(True)
upstream = torch.randn_like(x)
out = {fn}(x, gamma, beta)
ref = torch.nn.functional.layer_norm(x_ref, [5], gamma_ref, beta_ref)
(out * upstream).sum().backward()
(ref * upstream).sum().backward()
assert torch.allclose(x.grad, x_ref.grad, atol=1e-9, rtol=1e-7), 'x gradient differs from reference'
assert torch.allclose(gamma.grad, gamma_ref.grad, atol=1e-9, rtol=1e-7), 'gamma gradient differs from reference'
assert torch.allclose(beta.grad, beta_ref.grad, atol=1e-9, rtol=1e-7), 'beta gradient differs from reference'
""",
        },
    ],
}
