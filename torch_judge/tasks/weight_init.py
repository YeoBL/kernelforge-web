"""Kaiming Initialization task."""

TASK = {
    "title": "Kaiming Initialization",
    "difficulty": "Easy",
    "function_name": "kaiming_init",
    "hint": "Compute how many input values feed one output (`fan_in`), then sample weights from a zero-mean normal distribution with standard deviation `sqrt(2 / fan_in)`.",
    "hints": [
        "A linear weight has shape `(fan_out, fan_in)`, so its `fan_in` is `weight.shape[1]`.",
        "A convolution weight has shape `(out_channels, in_channels, *kernel_size)`. Its `fan_in` is `in_channels` multiplied by every kernel dimension.",
        "For ReLU Kaiming-normal initialization, compute `std = sqrt(2.0 / fan_in)` and fill the existing tensor with samples from `Normal(0, std)`.",
        "Initialization mutates a parameter leaf, so put the in-place `normal_` operation inside `torch.no_grad()`. Return the original tensor object.",
    ],
    "explanation": """
### Why initialize weights this way

If network weights start too large, activations can explode; if they start too small, signals can vanish. Kaiming (He) initialization chooses a variance based on how many inputs feed each output, which helps preserve signal size through ReLU layers.

Implement `kaiming_init(weight: torch.Tensor) -> torch.Tensor` for dense and convolution weights:

- Input: an uninitialized floating-point weight tensor with at least two dimensions. Dense weights have shape `(out_features, in_features)`. Convolution weights have shape `(out_channels, in_channels, *kernel_size)`.
- Compute `fan_in = weight.shape[1] * product(weight.shape[2:])` and `std = sqrt(2 / fan_in)`.
- Fill `weight` **in place** from a normal distribution with mean `0` and standard deviation `std`, without recording the initialization in autograd.
- Output: return the exact same tensor object, retaining its shape, dtype, device, and `requires_grad` setting.

For a dense weight of shape `(64, 128)`, `fan_in` is `128` and the target standard deviation is `sqrt(2/128) = 0.125`. For a convolution weight of shape `(32, 3, 3, 3)`, `fan_in` is `3*3*3 = 27`.
""",
    "examples": [
        {
            "title": "Initializing a dense layer weight",
            "input": "w = torch.empty(64, 8)\nout = kaiming_init(w)\n(out is w, out.shape, math.sqrt(2 / 8))",
            "output": "(True, torch.Size([64, 8]), 0.5)  # sampled values target mean 0 and std 0.5",
            "explanation": "A dense weight has fan_in=8. The function fills the existing tensor from Normal(0, 0.5) and returns that same object.",
        },
        {
            "title": "Convolution kernels include spatial inputs",
            "input": "w = torch.empty(32, 3, 3, 3)\nkaiming_init(w)\nfan_in = 3 * 3 * 3\nmath.sqrt(2 / fan_in)",
            "output": "0.2721655269759087  # target standard deviation; output shape remains (32, 3, 3, 3)",
            "explanation": "Each output receives 3 input channels through a 3x3 kernel, so fan_in is 27 rather than just 3.",
        },
        {
            "title": "A trainable parameter stays trainable",
            "input": "w = nn.Parameter(torch.empty(4, 2))\nout = kaiming_init(w)\n(out is w, out.requires_grad, out.grad_fn)",
            "output": "(True, True, None)",
            "explanation": "Initialization runs under torch.no_grad(), so it safely mutates a leaf parameter without building an autograd graph or disabling future training.",
        },
    ],
    "tests": [
        {
            "name": "Mean approximately 0",
            "code": "\nimport torch\ntorch.manual_seed(0)\nw = torch.empty(256, 512)\n{fn}(w)\nassert abs(w.mean().item()) < 0.02, f'Mean too far from 0: {w.mean().item():.4f}'\n"
        },
        {
            "name": "Std matches sqrt(2/fan_in)",
            "code": "\nimport torch, math\ntorch.manual_seed(0)\nfan_in = 1024\nw = torch.empty(256, fan_in)\n{fn}(w)\nexpected = math.sqrt(2.0 / fan_in)\nassert abs(w.std().item() - expected) < 0.005, f'Std {w.std().item():.4f} vs expected {expected:.4f}'\n"
        },
        {
            "name": "Returns same tensor (in-place)",
            "code": "\nimport torch\nw = torch.empty(64, 32)\nout = {fn}(w)\nassert out is w, 'Should return the same tensor'\nassert out.shape == (64, 32), 'Shape should be unchanged'\n"
        },
        {
            "name": "Smaller fan_in gives larger std",
            "code": "\nimport torch\nw1 = torch.empty(64, 16)\nw2 = torch.empty(64, 256)\n{fn}(w1)\n{fn}(w2)\nassert w1.std().item() > w2.std().item(), 'Smaller fan_in should give larger std'\n"
        },
        {
            "name": "Convolution fan_in includes kernel area",
            "code": """
import math, torch
torch.manual_seed(11)
w = torch.empty(256, 8, 3, 5)
{fn}(w)
expected = math.sqrt(2.0 / (8 * 3 * 5))
assert abs(w.std().item() - expected) < 0.004, f'Std {w.std().item():.5f} vs {expected:.5f}'
""",
        },
        {
            "name": "Safe for a trainable parameter",
            "code": """
import torch
w = torch.nn.Parameter(torch.empty(32, 16, dtype=torch.float64))
before_ptr = w.data_ptr()
out = {fn}(w)
assert out is w and out.data_ptr() == before_ptr, 'Must initialize the original tensor in place'
assert out.requires_grad, 'Must preserve requires_grad'
assert out.dtype == torch.float64 and out.shape == (32, 16), 'Must preserve dtype and shape'
assert torch.isfinite(out).all(), 'Initialized values must be finite'
""",
        },
        {
            "name": "Rejects tensors without a fan_in dimension",
            "code": """
import torch
try:
    {fn}(torch.empty(8))
except ValueError:
    pass
else:
    raise AssertionError('A 1-D tensor has no input dimension and should raise ValueError')
""",
        }
    ]
}
