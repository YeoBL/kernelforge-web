"""Simple Linear Layer task."""

TASK = {
    "title": "Simple Linear Layer",
    "difficulty": "Medium",
    "function_name": "SimpleLinear",
    "hint": "y = x @ W^T + b. Initialize weight with Kaiming scaling: randn * (1/sqrt(in_features)).",
    "explanation": r"""
**What a linear layer does.** A fully connected layer learns a weighted mixture of
all input features, then adds one learned bias per output feature. Although the
mapping itself is linear/affine, stacking it with activations lets a network learn
complex functions.

**Constructor contract:** `SimpleLinear(in_features, out_features)` creates
`weight` with shape `(out_features, in_features)` from a zero-mean normal
distribution scaled by `1 / sqrt(in_features)`, and `bias` with shape
`(out_features,)` initialized to zero. Both tensors must have
`requires_grad=True` so an optimizer can learn them.

**Forward contract:** `forward(x)` accepts a floating tensor whose final dimension
is `in_features`; leading dimensions may represent batches or other structure. It
returns the same leading dimensions followed by `out_features`, with the same
dtype/device as the compatible parameters. Compute `x @ weight.T + bias` and keep
autograd connected to `x`, `weight`, and `bias`.

Example: a layer `(in_features=3, out_features=2)` maps `x` of shape `(5, 3)` to
`y` of shape `(5, 2)`. The first output is the dot product between each input row
and `weight[0]`, plus `bias[0]`.
""",
    "hints": [
        "Write down the required parameter shapes first: one weight row and one bias value for each output feature.",
        "Create the weights with `torch.randn(out_features, in_features)` and multiply by `1 / sqrt(in_features)`; create a zero bias of length `out_features`.",
        "Make both parameter tensors leaf tensors with `requires_grad=True`. A convenient pattern is to finish initialization before calling `requires_grad_(True)` on the weight.",
        "In `forward`, matrix-multiply `x` by the transpose of `weight`, then add `bias`. PyTorch broadcasting will apply the bias over every leading input dimension.",
    ],
    "examples": [
        {
            "title": "One output from two input features",
            "input": "layer = SimpleLinear(2, 1)\nwith torch.no_grad():\n    layer.weight.copy_(torch.tensor([[2.0, -1.0]]))\n    layer.bias.copy_(torch.tensor([0.5]))\nx = torch.tensor([[3.0, 4.0]])\nlayer.forward(x)",
            "output": "tensor([[2.5]])  # 3*2 + 4*(-1) + 0.5",
            "explanation": "Each output is a dot product between the input and one row of `weight`, followed by that output feature's bias.",
        },
        {
            "title": "A batch maps only the final dimension",
            "input": "layer = SimpleLinear(3, 2)\nwith torch.no_grad():\n    layer.weight.copy_(torch.tensor([[1., 0., -1.], [0.5, 0.5, 0.5]]))\n    layer.bias.copy_(torch.tensor([0., 1.]))\nx = torch.tensor([[1., 2., 3.], [4., 5., 6.]])\nlayer.forward(x)",
            "output": "tensor([[-2.0, 4.0], [-2.0, 8.5]])  # shape (2, 2)",
            "explanation": "The same two learned output formulas are applied to every row in the batch, changing the final size from 3 input features to 2 output features.",
        },
        {
            "title": "Parameter shapes and trainable state",
            "input": "layer = SimpleLinear(in_features=3, out_features=2)\ny = layer.forward(torch.zeros(4, 3))\n(layer.weight.shape, layer.bias.shape, y.shape, layer.weight.requires_grad, layer.bias.requires_grad)",
            "output": "(torch.Size([2, 3]), torch.Size([2]), torch.Size([4, 2]), True, True)",
            "explanation": "There is one length-3 weight row and one bias for each of the two outputs. `requires_grad=True` lets training compute updates for both tensors.",
        },
    ],
    "tests": [
        {
            "name": "Weight & bias shape",
            "code": """
import torch
layer = {fn}(8, 4)
assert layer.weight.shape == (4, 8), f'Weight shape: {layer.weight.shape}'
assert layer.bias.shape == (4,), f'Bias shape: {layer.bias.shape}'
assert layer.weight.requires_grad, 'weight must require grad'
assert layer.bias.requires_grad, 'bias must require grad'
""",
        },
        {
            "name": "Forward pass",
            "code": """
import torch
layer = {fn}(8, 4)
x = torch.randn(2, 8)
y = layer.forward(x)
assert y.shape == (2, 4), f'Output shape: {y.shape}'
expected = x @ layer.weight.T + layer.bias
assert torch.allclose(y, expected, atol=1e-5), 'Forward != x @ W^T + b'
""",
        },
        {
            "name": "Gradient flow",
            "code": """
import torch
layer = {fn}(8, 4)
x = torch.randn(2, 8)
y = layer.forward(x)
y.sum().backward()
assert layer.weight.grad is not None, 'weight.grad is None'
assert layer.bias.grad is not None, 'bias.grad is None'
""",
        },
        {
            "name": "Known parameters and arbitrary leading dimensions",
            "code": """
import torch
layer = {fn}(3, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[1., 2., 3.], [-1., 0.5, 2.]]))
    layer.bias.copy_(torch.tensor([0.25, -0.75]))

x_vector = torch.tensor([2., -1., 4.])
y_vector = layer.forward(x_vector)
expected_vector = x_vector @ layer.weight.T + layer.bias
assert y_vector.shape == (2,), f'Expected vector output shape (2,), got {y_vector.shape}'
assert torch.allclose(y_vector, expected_vector), 'Incorrect result for a single input vector'

x_rank3 = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
y_rank3 = layer.forward(x_rank3)
expected_rank3 = x_rank3 @ layer.weight.T + layer.bias
assert y_rank3.shape == (2, 4, 2), f'Expected shape (2, 4, 2), got {y_rank3.shape}'
assert torch.allclose(y_rank3, expected_rank3), 'Incorrect result with multiple leading dimensions'
""",
        },
        {
            "name": "Input and parameter gradients are correct",
            "code": """
import torch
torch.manual_seed(21)
layer = {fn}(5, 3)
x = torch.randn(4, 5, requires_grad=True)
upstream = torch.randn(4, 3)
y = layer.forward(x)
(y * upstream).sum().backward()
assert x.grad is not None, 'x.grad is None'
assert layer.weight.grad is not None, 'weight.grad is None'
assert layer.bias.grad is not None, 'bias.grad is None'
assert torch.allclose(x.grad, upstream @ layer.weight, atol=1e-6), 'Incorrect gradient with respect to x'
assert torch.allclose(layer.weight.grad, upstream.T @ x.detach(), atol=1e-6), 'Incorrect weight gradient'
assert torch.allclose(layer.bias.grad, upstream.sum(dim=0), atol=1e-6), 'Incorrect bias gradient'
""",
        },
        {
            "name": "Initialization scale and zero bias",
            "code": """
import math
import torch
torch.manual_seed(22)
in_features, out_features = 512, 256
layer = {fn}(in_features, out_features)
expected_std = 1 / math.sqrt(in_features)
actual_mean = layer.weight.detach().mean().item()
actual_std = layer.weight.detach().std(unbiased=False).item()
assert abs(actual_mean) < expected_std * 0.08, f'Weight mean is too far from zero: {actual_mean}'
assert abs(actual_std - expected_std) < expected_std * 0.08, f'Expected weight std about {expected_std}, got {actual_std}'
assert torch.equal(layer.bias.detach(), torch.zeros(out_features)), 'Bias must be initialized to zeros'
assert layer.weight.is_leaf and layer.bias.is_leaf, 'Parameters should be leaf tensors for optimization'
""",
        },
    ],
}
