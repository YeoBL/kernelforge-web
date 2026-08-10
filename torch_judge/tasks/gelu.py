"""GELU Activation task."""

TASK = {
    "title": "GELU Activation",
    "difficulty": "Easy",
    "function_name": "my_gelu",
    "hint": "GELU smoothly weights each value by the standard normal CDF instead of hard-clipping it like ReLU.",
    "hints": [
        "The exact definition is `GELU(x) = x * Phi(x)`, where `Phi` is the standard normal cumulative distribution function.",
        "You can express that CDF as `Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))`.",
        "Use tensor operations such as `torch.erf`; Python loops or converting tensor values to Python numbers would break batching and gradients.",
        "Combine the two formulas directly: multiply `x` by `0.5 * (1 + torch.erf(...))`. Constants from `math` broadcast without changing the tensor's shape or device.",
    ],
    "explanation": """
### What GELU does

GELU (Gaussian Error Linear Unit) is a smooth activation used by many Transformer models. ReLU makes every negative input exactly zero; GELU instead scales each input by `Phi(x)`, the probability that a standard normal random value is at most `x`. Very negative values are nearly removed, positive values mostly pass through, and the transition near zero is smooth.

Implement `my_gelu(x: torch.Tensor) -> torch.Tensor` using the exact formula `x * 0.5 * (1 + erf(x / sqrt(2)))`.

- Input: a floating-point tensor of any shape and floating dtype.
- Output: one GELU value per input element, with the same shape, dtype, and device.
- The operation must remain differentiable so `.backward()` computes gradients with respect to `x`.

For `x = [-1.0, 0.0, 1.0]`, the output is approximately `[-0.1587, 0.0, 0.8413]`. GELU is not a probability: its output may be negative because the probability factor multiplies `x`.
""",
    "examples": [
        {
            "title": "Basic negative, zero, and positive values",
            "input": "x = torch.tensor([-1., 0., 1.])\nmy_gelu(x)",
            "output": "tensor([-0.1587, 0.0000, 0.8413])",
            "explanation": "GELU smoothly suppresses the negative value, maps zero to zero, and passes most of the positive value through.",
        },
        {
            "title": "GELU is element-wise on batches",
            "input": "x = torch.tensor([[-2., -1., 0.], [0., 1., 2.]])\nout = my_gelu(x)\n(out, out.shape)",
            "output": "(tensor([[-0.0455, -0.1587, 0.0000],\n         [ 0.0000,  0.8413, 1.9545]]), torch.Size([2, 3]))",
            "explanation": "The same scalar formula is applied independently to every item. Batch and feature dimensions are preserved.",
        },
        {
            "title": "The slope at zero is one half",
            "input": "x = torch.tensor([0.], requires_grad=True)\nmy_gelu(x).backward()\nx.grad",
            "output": "tensor([0.5000])",
            "explanation": "GELU is smooth at zero. A small positive change in x changes the output by about half as much, so autograd reports a derivative of 0.5.",
        },
    ],
    "tests": [
        {
            "name": "Matches F.gelu",
            "code": "\nimport torch\ntorch.manual_seed(0)\nx = torch.randn(4, 8)\nout = {fn}(x)\nref = torch.nn.functional.gelu(x)\nassert torch.allclose(out, ref, atol=1e-4), 'Does not match F.gelu'\n"
        },
        {
            "name": "gelu(0) = 0",
            "code": "\nimport torch\nout = {fn}(torch.tensor([0.0]))\nassert torch.allclose(out, torch.tensor([0.0]), atol=1e-7), f'gelu(0) = {out.item()}'\n"
        },
        {
            "name": "Shape preservation",
            "code": "\nimport torch\nx = torch.randn(2, 3, 4)\nassert {fn}(x).shape == x.shape, 'Shape mismatch'\n"
        },
        {
            "name": "Gradient flow",
            "code": "\nimport torch\nx = torch.randn(4, 8, requires_grad=True)\n{fn}(x).sum().backward()\nassert x.grad is not None and x.grad.shape == x.shape, 'Gradient issue'\n"
        },
        {
            "name": "Known values and tails",
            "code": """
import torch
x = torch.tensor([-10.0, -1.0, 0.0, 1.0, 10.0], dtype=torch.float64)
out = {fn}(x)
ref = torch.nn.functional.gelu(x, approximate='none')
assert torch.isfinite(out).all(), 'Output must stay finite on ordinary tail values'
assert torch.allclose(out, ref, atol=1e-10, rtol=1e-10), f'{out} vs {ref}'
""",
        },
        {
            "name": "Preserves floating dtype and noncontiguous shape",
            "code": """
import torch
x = torch.randn(3, 4, dtype=torch.float64).T
assert not x.is_contiguous(), 'Test setup expected a noncontiguous tensor'
out = {fn}(x)
assert out.shape == x.shape, f'Shape changed: {x.shape} -> {out.shape}'
assert out.dtype == torch.float64, f'Expected float64, got {out.dtype}'
assert torch.allclose(out, torch.nn.functional.gelu(x), atol=1e-10, rtol=1e-10)
""",
        },
        {
            "name": "Gradient matches exact GELU",
            "code": """
import torch
x = torch.tensor([-2.0, -0.3, 0.0, 0.7, 2.0], dtype=torch.float64, requires_grad=True)
out = {fn}(x)
grad, = torch.autograd.grad(out.sum(), x)
x_ref = x.detach().clone().requires_grad_(True)
ref = torch.nn.functional.gelu(x_ref, approximate='none')
ref_grad, = torch.autograd.grad(ref.sum(), x_ref)
assert torch.allclose(grad, ref_grad, atol=1e-9, rtol=1e-9), f'{grad} vs {ref_grad}'
""",
        }
    ]
}
