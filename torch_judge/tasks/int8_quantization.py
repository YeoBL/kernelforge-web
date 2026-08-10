"""INT8 Quantized Linear task."""

TASK = {
    "title": "INT8 Quantized Linear",
    "difficulty": "Hard",
    "function_name": "Int8Linear",
    "explanation": """
Quantization stores neural-network weights with fewer bits. Here, each output
channel (each row of a linear layer's weight matrix) gets its own scale, and its
floating-point values are approximated by signed 8-bit integers. Forward passes
dequantize those values before using PyTorch's floating-point matrix multiply.

Implement `Int8Linear(nn.Module)`.

**Constructor inputs**
- `weight`: floating-point `torch.Tensor` with shape `(out_features, in_features)`.
  Row `j` contains the weights for output feature `j`.
- `bias`: optional floating-point tensor with shape `(out_features,)`.

**Stored state**
- `weight_int8`: `torch.int8` buffer with shape `(out_features, in_features)`.
- `scale`: floating-point buffer broadcastable as `(out_features, 1)`. Use one
  symmetric scale per row: `max(abs(weight[row])) / 127`. Handle an all-zero row
  without producing NaN or infinity.
- Optional bias may stay floating point. Quantized weights and scales must be
  buffers, not trainable parameters.

**`forward(x)` input and output**
- `x`: floating-point tensor of shape `(..., in_features)`.
- Return a floating-point tensor of shape `(..., out_features)`, equivalent to
  `x @ dequantized_weight.T + bias` up to quantization error.

Quantize with rounding and clamping to the int8 range before conversion. A useful
error bound is half a scale step per weight: `abs(weight - reconstructed) <=
scale / 2` (apart from tiny floating-point tolerance).
""".strip(),
    "hint": "Compute a separate max-absolute scale for each weight row, store rounded/clamped int8 weights and scales as buffers, then dequantize for x @ weight.T.",
    "hints": [
        "A linear weight has shape `(out_features, in_features)`. Reducing `abs(weight)` across `dim=1` gives one maximum for each output row; keep that dimension for broadcasting.",
        "Compute `scale = row_max / 127`. Protect all-zero rows with a safe nonzero divisor while quantizing, so `0 / 0` never creates NaNs; their quantized values should remain zero.",
        "Use `round(weight / safe_scale).clamp(-128, 127).to(torch.int8)`, then `register_buffer` for both the integer weight and stored scale. Buffers move with the module and appear in its state dict without receiving gradients.",
        "In `forward`, reconstruct with `self.weight_int8` converted to the scale's floating dtype, multiply by `self.scale`, then compute `x @ weight.T` and add the optional bias. Broadcasting should support any leading input dimensions.",
    ],
    "examples": [
        {
            "title": "One row with an exact scale",
            "input": "`weight = tensor([[127.0, -127.0, 0.0]])`",
            "output": "`scale = tensor([[1.0]])` and `weight_int8 = tensor([[127, -127, 0]], dtype=torch.int8)`",
            "explanation": "The row maximum is 127, so dividing by 127 gives a scale of 1 and these values are represented exactly.",
        },
        {
            "title": "Different rows get different precision",
            "input": "`weight = tensor([[127.0, 0.0], [1.0, 0.0]])`",
            "output": "`scale = tensor([[1.0], [1/127]])`; both first-column values quantize to integer 127.",
            "explanation": "Per-channel scaling lets a small-magnitude row use the full int8 range instead of sharing the large row's coarse scale.",
        },
        {
            "title": "Leading batch dimensions are preserved",
            "input": "A layer with weight shape `(6, 4)` receives `x` with shape `(2, 3, 4)` and bias shape `(6,)`.",
            "output": "A floating-point tensor with shape `(2, 3, 6)`.",
            "explanation": "Only the final input dimension participates in the matrix multiply; the leading `(2, 3)` dimensions pass through unchanged and bias broadcasts over them.",
        },
    ],
    "tests": [
        {
            "name": "Uses per-output-channel int8 quantization",
            "code": """
import torch
weight = torch.tensor([[127.0, -127.0, 63.5], [1.0, -0.5, 0.0]])
layer = {fn}(weight)
assert layer.weight_int8.dtype == torch.int8, f'Expected int8 storage, got {layer.weight_int8.dtype}'
assert layer.weight_int8.shape == weight.shape
assert layer.scale.shape == (2, 1), f'Scale should have shape (out_features, 1), got {layer.scale.shape}'
assert torch.allclose(layer.scale, torch.tensor([[1.0], [1.0 / 127.0]])), f'Incorrect per-row scales: {layer.scale}'
assert torch.equal(layer.weight_int8[0], torch.tensor([127, -127, 64], dtype=torch.int8))
""",
        },
        {
            "name": "All-zero rows stay finite and exactly zero",
            "code": """
import torch
weight = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 3.0]])
layer = {fn}(weight)
reconstructed = layer.weight_int8.to(layer.scale.dtype) * layer.scale
assert torch.isfinite(layer.scale).all(), f'Scales must be finite, got {layer.scale}'
assert torch.equal(layer.weight_int8[0], torch.zeros(3, dtype=torch.int8)), 'A zero row must quantize to zeros'
assert torch.equal(reconstructed[0], torch.zeros(3)), 'A zero row must reconstruct exactly'
""",
        },
        {
            "name": "Reconstruction respects half-step error bound",
            "code": """
import torch
torch.manual_seed(42)
weight = torch.randn(24, 17) * torch.linspace(0.1, 5.0, 24).unsqueeze(1)
layer = {fn}(weight)
reconstructed = layer.weight_int8.to(layer.scale.dtype) * layer.scale
error = (weight - reconstructed).abs()
bound = layer.scale / 2 + 1e-6
assert torch.all(error <= bound), f'Max error {error.max().item()} exceeded its row scale bound'
""",
        },
        {
            "name": "Forward matches dequantized linear with bias",
            "code": """
import torch
torch.manual_seed(7)
weight = torch.randn(6, 4)
bias = torch.randn(6)
layer = {fn}(weight, bias)
x = torch.randn(2, 3, 4)
dequantized = layer.weight_int8.to(layer.scale.dtype) * layer.scale
expected = x @ dequantized.T + bias
actual = layer(x)
assert actual.shape == (2, 3, 6), f'Expected (2, 3, 6), got {actual.shape}'
assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6), 'Forward must use the stored dequantized weights and bias'
""",
        },
        {
            "name": "Quantized state is stored as buffers",
            "code": """
import torch, torch.nn as nn
layer = {fn}(torch.randn(4, 3))
assert isinstance(layer, nn.Module), 'Int8Linear must inherit nn.Module'
buffers = dict(layer.named_buffers())
parameters = dict(layer.named_parameters())
assert 'weight_int8' in buffers and 'scale' in buffers, f'Missing buffers: {buffers.keys()}'
assert 'weight_int8' not in parameters and 'scale' not in parameters, 'Quantized state must not be trainable parameters'
state = layer.state_dict()
assert 'weight_int8' in state and 'scale' in state, 'Quantized buffers must be saved in state_dict'
""",
        },
        {
            "name": "Layer owns its quantized copy",
            "code": """
import torch
torch.manual_seed(11)
weight = torch.randn(5, 3)
layer = {fn}(weight)
x = torch.randn(2, 3)
before = layer(x).clone()
weight.add_(1000)
after = layer(x)
assert torch.equal(before, after), 'Changing the constructor input later must not change the quantized layer'
""",
        },
    ],
}
