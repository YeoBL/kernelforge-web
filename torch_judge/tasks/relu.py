"""ReLU implementation task."""

TASK = {
    "title": "Implement ReLU",
    "difficulty": "Easy",
    "function_name": "relu",
    "hint": "Build an element-wise positive mask and use it to choose between each input value and a matching zero tensor.",
    "explanation": r"""
**What ReLU does.** ReLU (Rectified Linear Unit) is an activation function that
keeps positive values and replaces non-positive values with zero. Neural networks
use it to introduce non-linearity while remaining inexpensive to compute.

**Contract:** `relu(x)` accepts a PyTorch tensor `x` of any shape and floating
dtype and returns a new tensor with the same shape, dtype, and device. Each output
element is `x[i]` when `x[i] > 0`, otherwise `0`. Do not modify `x` in place. The
operation must remain connected to autograd: gradients are `1` for positive inputs
and `0` for negative inputs (at exactly zero, either common subgradient convention
is accepted).

Example: `relu(tensor([[-2., 0.], [1.5, 3.]]))` returns
`tensor([[0., 0.], [1.5, 3.]])` with shape `(2, 2)`.
""",
    "hints": [
        "Start by building an element-wise Boolean mask that is `True` exactly where `x` is positive.",
        "Use the mask to select the original value for positive elements and zero for every other element; avoid Python's scalar `max`, which is not tensor-wise.",
        "Create the zero branch with `torch.zeros_like(x)` so it automatically matches `x`'s shape, dtype, and device.",
        "One concise solution is an element-wise `torch.where(condition, value_if_true, value_if_false)` expression. Avoid an in-place assignment so autograd and the caller's input remain safe.",
    ],
    "examples": [
        {
            "title": "Positive and negative values",
            "input": "x = torch.tensor([-2.0, 0.0, 1.5])\nrelu(x)",
            "output": "tensor([0.0, 0.0, 1.5])",
            "explanation": "Negative values become zero, zero stays zero, and positive values pass through unchanged.",
        },
        {
            "title": "A batched matrix keeps its shape",
            "input": "x = torch.tensor([[-1.0, 2.0], [3.0, -4.0]])\nrelu(x)",
            "output": "tensor([[0.0, 2.0], [3.0, 0.0]])  # shape (2, 2)",
            "explanation": "ReLU operates independently on every element, so it works the same way for vectors, batches, and higher-rank tensors without changing their shape.",
        },
        {
            "title": "Gradients pass only through positive values",
            "input": "x = torch.tensor([-1.0, 2.0], requires_grad=True)\ny = relu(x)\ny.sum().backward()\nx.grad",
            "output": "tensor([0.0, 1.0])",
            "explanation": "The negative input is on ReLU's flat branch, so its gradient is zero. The positive branch is the identity, so its gradient is one.",
        },
    ],
    "tests": [
        {
            "name": "Basic values",
            "code": """
import torch
x = torch.tensor([-2., -1., 0., 1., 2.])
out = {fn}(x)
expected = torch.tensor([0., 0., 0., 1., 2.])
assert out.shape == expected.shape, f'Shape mismatch: {out.shape} vs {expected.shape}'
assert torch.allclose(out, expected), f'Wrong Answer: {out} vs {expected}'
""",
        },
        {
            "name": "2-D tensor",
            "code": """
import torch
x = torch.randn(4, 8)
out = {fn}(x)
assert out.shape == x.shape, f'Shape mismatch on 2-D input'
assert (out >= 0).all(), 'ReLU output must be non-negative'
assert torch.allclose(out, x.clamp(min=0)), 'Value mismatch on random input'
""",
        },
        {
            "name": "Gradient check",
            "code": """
import torch
x = torch.tensor([-1., 0., 1., 2.], requires_grad=True)
out = {fn}(x)
out.sum().backward()
assert x.grad is not None, 'Gradient not computed'
assert x.grad[0] == 0., f'grad at x=-1 should be 0, got {x.grad[0]}'
assert x.grad[2] == 1., f'grad at x=1 should be 1, got {x.grad[2]}'
assert x.grad[3] == 1., f'grad at x=2 should be 1, got {x.grad[3]}'
assert x.grad[1] in (0., 1.), f'grad at x=0 should be 0 or 1, got {x.grad[1]}'
""",
        },
        {
            "name": "Performance",
            "code": """
import torch, time
big = torch.randn(1024, 1024)
t0 = time.perf_counter()
for _ in range(100):
    {fn}(big)
elapsed = time.perf_counter() - t0
assert elapsed < 5.0, f'Too slow: {elapsed:.2f}s for 100 iterations'
""",
        },
        {
            "name": "Higher-rank tensor preserves dtype and device",
            "code": """
import torch
torch.manual_seed(7)
x = torch.randn(2, 3, 4, dtype=torch.float64)
out = {fn}(x)
expected = torch.where(x > 0, x, torch.zeros_like(x))
assert out.shape == x.shape, f'Expected shape {x.shape}, got {out.shape}'
assert out.dtype == x.dtype, f'Expected dtype {x.dtype}, got {out.dtype}'
assert out.device == x.device, f'Expected device {x.device}, got {out.device}'
assert torch.equal(out, expected), 'Incorrect values on a higher-rank float64 tensor'
""",
        },
        {
            "name": "Does not mutate its input",
            "code": """
import torch
x = torch.tensor([-3.0, -0.25, 0.0, 2.5])
before = x.clone()
out = {fn}(x)
assert torch.equal(x, before), 'relu must not modify the input tensor in place'
assert out.data_ptr() != x.data_ptr(), 'Return a result tensor rather than the original input object'
""",
        },
        {
            "name": "Non-contiguous input",
            "code": """
import torch
base = torch.tensor([[-3., 1., -2.], [4., -5., 6.]])
x = base.T
assert not x.is_contiguous(), 'Test setup expected a non-contiguous view'
out = {fn}(x)
expected = torch.where(x > 0, x, torch.zeros_like(x))
assert out.shape == x.shape, 'Shape changed for a non-contiguous input'
assert torch.equal(out, expected), 'Incorrect values for a non-contiguous input'
""",
        },
    ],
}
