"""Implement Dropout task."""

TASK = {
    "title": "Implement Dropout",
    "difficulty": "Easy",
    "function_name": "MyDropout",
    "hint": "Use `self.training` to choose between stochastic training behavior and an identity eval path.",
    "hints": [
        "`nn.Module` already owns a Boolean `self.training` flag. `module.train()` sets it to `True`; `module.eval()` sets it to `False`.",
        "In training mode, create one uniform random number per input element with `torch.rand_like(x)`. Compare those numbers with `p` to make a keep/drop mask.",
        "Multiplying by a Boolean mask zeros dropped entries while preserving the input's shape, dtype, and device. Avoid constructing a CPU-only `torch.zeros(x.size())` tensor.",
        "This is *inverted dropout*: divide kept values by `1 - p`, so the expected training output stays equal to the input. Handle `p == 0` before doing that division.",
    ],
    "explanation": """
### What dropout does

Dropout is a regularizer used only while a model is training. It independently removes each activation with probability `p`. Kept activations are divided by `1 - p`; this makes their average value unchanged. Evaluation must be deterministic, so dropout becomes the identity function there.

Implement `MyDropout(nn.Module)` with:

- `__init__(p: float = 0.5)`: save a probability in the range `0 <= p < 1`. Invalid probabilities should raise `ValueError`.
- `forward(x: torch.Tensor) -> torch.Tensor`: accept a floating-point tensor of any shape. Return a tensor with exactly the same shape, dtype, and device.
- When `self.training` is `True`, each element is zero with probability `p`; every kept element equals `x / (1 - p)`.
- When `self.training` is `False`, return `x` unchanged. Calling `.train()` and `.eval()` on the module controls this flag; `forward` needs no extra mode argument.

Example with `p=0.5`: a possible training result for `[2, 4, 6, 8]` is `[4, 0, 12, 0]`. In eval mode the result is always `[2, 4, 6, 8]`.
""",
    "examples": [
        {
            "title": "Training drops and rescales values",
            "input": "d = MyDropout(p=0.5)\nd.train()\nx = torch.tensor([2., 4., 6., 8.])\nd(x)  # suppose this call keeps positions 0 and 2",
            "output": "tensor([4., 0., 12., 0.])  # one possible random result",
            "explanation": "With p=0.5, kept values are multiplied by 1/(1-0.5)=2. The exact mask changes randomly on every training call.",
        },
        {
            "title": "Batched tensors keep their shape",
            "input": "d = MyDropout(p=0.25)\nd.train()\nx = torch.ones(2, 3)\nout = d(x)\n(out.shape, torch.unique(out))",
            "output": "(torch.Size([2, 3]), tensor([0.0000, 1.3333]))  # if this mask contains both dropped and kept values",
            "explanation": "Dropout acts independently on all six elements without changing the (2, 3) batch shape. Every element is either 0 or 1/(1-0.25)=1.3333.",
        },
        {
            "title": "Evaluation mode is an identity",
            "input": "d = MyDropout(p=0.9)\nd.eval()\nx = torch.tensor([[1., 2.], [3., 4.]])\nd(x)",
            "output": "tensor([[1., 2.],\n        [3., 4.]])",
            "explanation": "Calling eval() sets self.training to False. No values are dropped or scaled, even when p is large.",
        },
    ],
    "tests": [
        {
            "name": "Eval mode is identity",
            "code": "\nimport torch, torch.nn as nn\nd = {fn}(p=0.5)\nassert isinstance(d, nn.Module), 'Must inherit from nn.Module'\nd.eval()\nx = torch.randn(4, 8)\nassert torch.equal(d(x), x), 'eval mode should return input unchanged'\n"
        },
        {
            "name": "Training: zeros and scaling",
            "code": "\nimport torch\ntorch.manual_seed(42)\nd = {fn}(p=0.5)\nd.train()\nx = torch.ones(1000)\nout = d(x)\nassert (out == 0).any(), 'No zeros found during training'\nnon_zero = out[out != 0]\nassert torch.allclose(non_zero, torch.full_like(non_zero, 2.0), atol=1e-5), 'Non-zeros should be scaled by 1/(1-p)=2.0'\n"
        },
        {
            "name": "Drop rate is approximately p",
            "code": "\nimport torch\ntorch.manual_seed(0)\nd = {fn}(p=0.3)\nd.train()\nout = d(torch.ones(10000))\nfrac = (out == 0).float().mean().item()\nassert 0.25 < frac < 0.35, f'Expected ~30%% zeros, got {frac*100:.1f}%%'\n"
        },
        {
            "name": "Gradient flow",
            "code": "\nimport torch\nd = {fn}(p=0.5)\nd.train()\nx = torch.randn(4, 8, requires_grad=True)\nd(x).sum().backward()\nassert x.grad is not None, 'x.grad is None'\n"
        },
        {
            "name": "p=0 is an exact training identity",
            "code": """
import torch
d = {fn}(p=0.0)
d.train()
x = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
out = d(x)
assert torch.equal(out, x), 'p=0 must not change any value'
assert out.dtype == x.dtype and out.shape == x.shape, 'Must preserve dtype and shape'
out.sum().backward()
assert torch.equal(x.grad, torch.ones_like(x)), 'Identity path should have gradient 1'
""",
        },
        {
            "name": "Preserves shape and dtype while training",
            "code": """
import torch
torch.manual_seed(7)
d = {fn}(p=0.25)
d.train()
x = torch.ones(4, 3, 2, dtype=torch.float64)
out = d(x)
assert out.shape == x.shape, f'Shape changed from {x.shape} to {out.shape}'
assert out.dtype == x.dtype, f'Dtype changed from {x.dtype} to {out.dtype}'
allowed = (out == 0) | torch.isclose(out, torch.full_like(out, 4 / 3))
assert allowed.all(), 'Every output must be either 0 or x/(1-p)'
""",
        },
        {
            "name": "Probability validation",
            "code": """
for bad_p in (-0.01, 1.0, 1.2):
    try:
        {fn}(p=bad_p)
    except ValueError:
        pass
    else:
        raise AssertionError(f'p={bad_p} should raise ValueError; require 0 <= p < 1')
""",
        }
    ]
}
