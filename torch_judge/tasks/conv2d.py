"""2D Convolution task."""

TASK = {
    "title": "2D Convolution",
    "difficulty": "Medium",
    "function_name": "my_conv2d",
    "explanation": """Implement the cross-correlation operation used by `torch.nn.Conv2d`, without calling `F.conv2d` or `nn.Conv2d`.

**Method contract**
- `x`: floating-point tensor of shape `(B, C_in, H, W)` containing a batch of images.
- `weight`: floating-point tensor of shape `(C_out, C_in, kH, kW)`, on the same device and with the same dtype as `x`.
- `bias`: optional tensor of shape `(C_out,)`; add one value to every spatial location of each output channel.
- `stride`: positive integer controlling how far the kernel moves between output positions.
- `padding`: non-negative integer giving the number of zero-valued pixels added to every image edge.
- Return a differentiable tensor of shape `(B, C_out, H_out, W_out)`, where `H_out = floor((H + 2*padding - kH) / stride) + 1` and similarly for `W_out`. Preserve the input dtype and device.

At output location `(b, o, i, j)`, multiply the corresponding input patch by `weight[o]`, sum every input-channel and kernel position, then add `bias[o]` if supplied. As in PyTorch, this is cross-correlation: do not flip the kernel. For example, `(2, 3, 8, 10)` input and `(5, 3, 3, 3)` weights with `stride=2, padding=1` produce `(2, 5, 4, 5)`.""",
    "hints": [
        "First compute the output height and width from the padded input size, kernel size, and stride. Pad `x` before extracting any patches.",
        "`x.unfold(2, kH, stride).unfold(3, kW, stride)` creates a view containing every spatial patch, with shape `(B, C_in, H_out, W_out, kH, kW)`.",
        "Each output channel uses one kernel. Sum `patch * weight` over `C_in`, `kH`, and `kW`, while retaining batch, output-channel, and output-position axes.",
        "A compact implementation can use `torch.einsum('bihwjk,oijk->bohw', patches, weight)`. Add bias as `bias.view(1, -1, 1, 1)` so broadcasting only affects the channel axis.",
    ],
    "examples": [
        {
            "title": "One channel with a sum kernel",
            "input": "x = torch.tensor([[[[1., 2., 3.],\n                    [4., 5., 6.],\n                    [7., 8., 9.]]]])\nweight = torch.ones(1, 1, 2, 2)\nmy_conv2d(x, weight)",
            "output": "tensor([[[[12., 16.],\n          [24., 28.]]]])",
            "explanation": "Every output is the sum of one 2x2 input patch. With no padding and stride 1, a 3x3 image has four such patches.",
        },
        {
            "title": "Batch and channel shape",
            "input": "x = torch.randn(2, 3, 5, 4)\nweight = torch.randn(4, 3, 1, 1)\nout = my_conv2d(x, weight)\nout.shape",
            "output": "torch.Size([2, 4, 5, 4])",
            "explanation": "A 1x1 kernel does not change the spatial size. The batch remains 2, while four kernels turn the three input channels into four output channels.",
        },
        {
            "title": "Padding, stride, and bias",
            "input": "x = torch.ones(1, 1, 3, 3)\nweight = torch.ones(1, 1, 3, 3)\nbias = torch.tensor([1.])\nmy_conv2d(x, weight, bias, stride=2, padding=1)",
            "output": "tensor([[[[5., 5.],\n          [5., 5.]]]])",
            "explanation": "Padding makes four output positions possible. Each corner patch contains four ones and five padded zeros, then the channel bias adds one: 4 + 1 = 5.",
        },
    ],
    "hint": "Extract patches using unfold or nested loops. For each output position, sum(patch * kernel). Support stride and padding (zero-pad with F.pad).",
    "tests": [
        {
            "name": "Output shape",
            "code": "\nimport torch\nx = torch.randn(1, 3, 8, 8)\nw = torch.randn(16, 3, 3, 3)\nout = {fn}(x, w)\nassert out.shape == (1, 16, 6, 6), f'Shape: {out.shape}'\n"
        },
        {
            "name": "Matches F.conv2d",
            "code": "\nimport torch\ntorch.manual_seed(0)\nx = torch.randn(2, 3, 8, 8)\nw = torch.randn(4, 3, 3, 3)\nb = torch.randn(4)\nout = {fn}(x, w, b)\nref = torch.nn.functional.conv2d(x, w, b)\nassert torch.allclose(out, ref, atol=1e-4), f'Max diff: {(out-ref).abs().max():.6f}'\n"
        },
        {
            "name": "With padding",
            "code": "\nimport torch\ntorch.manual_seed(0)\nx = torch.randn(1, 1, 5, 5)\nw = torch.randn(1, 1, 3, 3)\nout = {fn}(x, w, padding=1)\nref = torch.nn.functional.conv2d(x, w, padding=1)\nassert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-4), 'Padding mismatch'\n"
        },
        {
            "name": "With stride",
            "code": "\nimport torch\ntorch.manual_seed(0)\nx = torch.randn(1, 1, 8, 8)\nw = torch.randn(1, 1, 3, 3)\nout = {fn}(x, w, stride=2)\nref = torch.nn.functional.conv2d(x, w, stride=2)\nassert out.shape == ref.shape and torch.allclose(out, ref, atol=1e-4), 'Stride mismatch'\n"
        },
        {
            "name": "Gradient flow",
            "code": "\nimport torch\nx = torch.randn(1, 1, 4, 4, requires_grad=True)\nw = torch.randn(2, 1, 3, 3, requires_grad=True)\n{fn}(x, w).sum().backward()\nassert x.grad is not None and w.grad is not None, 'Missing gradients'\n"
        },
        {
            "name": "Rectangular kernel and input",
            "code": "\nimport torch\ntorch.manual_seed(11)\nx = torch.randn(2, 2, 5, 8)\nw = torch.randn(3, 2, 2, 3)\nout = {fn}(x, w, stride=2, padding=1)\nref = torch.nn.functional.conv2d(x, w, stride=2, padding=1)\nassert out.shape == (2, 3, 3, 4), f'Unexpected shape: {out.shape}'\nassert torch.allclose(out, ref, atol=1e-5), f'Max diff: {(out-ref).abs().max():.6g}'\n"
        },
        {
            "name": "Bias broadcasting and float64 dtype",
            "code": "\nimport torch\ntorch.manual_seed(12)\nx = torch.randn(2, 2, 4, 5, dtype=torch.float64)\nw = torch.randn(3, 2, 1, 1, dtype=torch.float64)\nb = torch.tensor([1.5, -2.0, 0.25], dtype=torch.float64)\nout = {fn}(x, w, b)\nref = torch.nn.functional.conv2d(x, w, b)\nassert out.dtype == torch.float64, f'Expected float64, got {out.dtype}'\nassert torch.allclose(out, ref, atol=1e-10, rtol=1e-10), f'Max diff: {(out-ref).abs().max():.3g}'\n"
        },
        {
            "name": "Gradient values match PyTorch",
            "code": "\nimport torch\ntorch.manual_seed(13)\nx = torch.randn(1, 2, 5, 5, dtype=torch.float64, requires_grad=True)\nw = torch.randn(2, 2, 3, 3, dtype=torch.float64, requires_grad=True)\nb = torch.randn(2, dtype=torch.float64, requires_grad=True)\nx_ref = x.detach().clone().requires_grad_(True)\nw_ref = w.detach().clone().requires_grad_(True)\nb_ref = b.detach().clone().requires_grad_(True)\n{fn}(x, w, b, padding=1).square().sum().backward()\ntorch.nn.functional.conv2d(x_ref, w_ref, b_ref, padding=1).square().sum().backward()\nassert torch.allclose(x.grad, x_ref.grad, atol=1e-9, rtol=1e-9), 'Input gradients differ'\nassert torch.allclose(w.grad, w_ref.grad, atol=1e-9, rtol=1e-9), 'Weight gradients differ'\nassert torch.allclose(b.grad, b_ref.grad, atol=1e-9, rtol=1e-9), 'Bias gradients differ'\n"
        }
    ]
}
