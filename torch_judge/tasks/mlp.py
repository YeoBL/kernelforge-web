"""SwiGLU MLP task."""

TASK = {
    "title": "SwiGLU MLP",
    "difficulty": "Medium",
    "function_name": "SwiGLUMLP",
    "explanation": """
`SwiGLUMLP` is the feed-forward sublayer used in many modern language models. It
creates two different views of each token: a **gate** that decides what
information should pass, and an **up projection** that carries the content.

**Constructor contract**

- `d_model: int` — size of each input and output token vector.
- `d_ff: int` — larger hidden size used inside the MLP.
- Create `gate_proj: Linear(d_model, d_ff)`, `up_proj: Linear(d_model, d_ff)`,
  and `down_proj: Linear(d_ff, d_model)`.

**Forward contract**

- Input `x`: floating-point tensor with shape `(..., d_model)`. The leading
  dimensions may be a batch, a sequence, or both.
- Output: floating-point tensor with shape `(..., d_model)`, on the same device
  and with the same dtype as the module/input.
- Compute `down_proj(silu(gate_proj(x)) * up_proj(x))`. The `*` is elementwise.

For example, with `d_model=8`, `d_ff=24`, an input shaped `(2, 5, 8)` becomes
two `(2, 5, 24)` hidden tensors, then returns an output shaped `(2, 5, 8)`.
""",
    "hint": "Three nn.Linear layers: gate_proj(d, d_ff), up_proj(d, d_ff), down_proj(d_ff, d). forward(x) = down_proj(silu(gate_proj(x)) * up_proj(x)). SiLU(x) = x * sigmoid(x).",
    "hints": [
        "Think of the final dimension as one token vector. `nn.Linear` automatically applies to that last dimension while preserving every leading dimension.",
        "Build two parallel projections from `d_model` to `d_ff`: one named `gate_proj` and one named `up_proj`. Build `down_proj` in the opposite direction.",
        "In `forward`, apply SiLU only to the gate branch. Multiply the activated gate and the up branch element by element; both have shape `(..., d_ff)`.",
        "Return `self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))`. Avoid reshaping or modifying `x` in place.",
    ],
    "examples": [
        {
            "title": "Batch and sequence shapes",
            "input": "mlp = SwiGLUMLP(d_model=8, d_ff=24)\nx = torch.randn(2, 5, 8)\ny = mlp(x)",
            "output": "x.shape == (2, 5, 8)\ny.shape == (2, 5, 8)",
            "explanation": "Each of the 10 token vectors is expanded from 8 to 24 hidden features and projected back to 8. The batch and sequence dimensions are preserved.",
        },
        {
            "title": "Gate and content branches",
            "input": "gate = F.silu(mlp.gate_proj(x))\ncontent = mlp.up_proj(x)\nhidden = gate * content",
            "output": "gate.shape == content.shape == hidden.shape == (2, 5, 24)",
            "explanation": "The SiLU-activated gate and up-projected content have identical shapes, so their elementwise product can decide how much of each hidden feature passes through.",
        },
        {
            "title": "Linear layers preserve any leading dimensions",
            "input": "x = torch.randn(3, 4, 2, 8)\ny = mlp(x)",
            "output": "y.shape == (3, 4, 2, 8)",
            "explanation": "No manual flattening is needed: PyTorch linear layers transform only the final dimension, so SwiGLU also works with additional leading dimensions.",
        },
    ],
    "tests": [
        {
            "name": "Parameter shapes",
            "code": """
import torch, torch.nn as nn
torch.manual_seed(0)
mlp = {fn}(d_model=64, d_ff=128)
assert isinstance(mlp, nn.Module), 'Must inherit from nn.Module'
assert hasattr(mlp, 'gate_proj'), 'Need self.gate_proj'
assert hasattr(mlp, 'up_proj'), 'Need self.up_proj'
assert hasattr(mlp, 'down_proj'), 'Need self.down_proj'
assert mlp.gate_proj.weight.shape == (128, 64), f'gate_proj shape: {mlp.gate_proj.weight.shape}'
assert mlp.up_proj.weight.shape == (128, 64), f'up_proj shape: {mlp.up_proj.weight.shape}'
assert mlp.down_proj.weight.shape == (64, 128), f'down_proj shape: {mlp.down_proj.weight.shape}'
""",
        },
        {
            "name": "Forward output shape",
            "code": """
import torch
torch.manual_seed(1)
mlp = {fn}(d_model=32, d_ff=64)
x = torch.randn(2, 8, 32)
out = mlp(x)
assert out.shape == (2, 8, 32), f'Output shape: {out.shape}'
""",
        },
        {
            "name": "Numerical correctness",
            "code": """
import torch, torch.nn.functional as F
torch.manual_seed(0)
mlp = {fn}(d_model=16, d_ff=32)
x = torch.randn(1, 4, 16)
out = mlp(x)
gate = mlp.gate_proj(x)
up = mlp.up_proj(x)
ref = mlp.down_proj(F.silu(gate) * up)
assert torch.allclose(out, ref, atol=1e-5), 'Output != down(silu(gate(x)) * up(x))'
""",
        },
        {
            "name": "2-D input",
            "code": """
import torch
torch.manual_seed(2)
mlp = {fn}(d_model=32, d_ff=64)
x = torch.randn(4, 32)
out = mlp(x)
assert out.shape == (4, 32), f'2-D output shape: {out.shape}'

x_many_dims = torch.randn(2, 3, 4, 32)
out_many_dims = mlp(x_many_dims)
assert out_many_dims.shape == x_many_dims.shape, f'Leading dimensions changed: {out_many_dims.shape}'
""",
        },
        {
            "name": "Gradient flow",
            "code": """
import torch
torch.manual_seed(3)
mlp = {fn}(d_model=32, d_ff=64)
x = torch.randn(2, 4, 32, requires_grad=True)
mlp(x).sum().backward()
assert x.grad is not None, 'x.grad is None'
n_total = sum(1 for p in mlp.parameters())
n_grad = sum(1 for p in mlp.parameters() if p.grad is not None)
assert n_grad == n_total, f'Only {n_grad}/{n_total} params got gradients'
""",
        },
        {
            "name": "Preserves dtype and does not modify input",
            "code": """
import torch
torch.manual_seed(4)
mlp = {fn}(d_model=8, d_ff=12).double()
x = torch.randn(2, 5, 8, dtype=torch.float64)
x_before = x.clone()
out = mlp(x)
assert out.dtype == torch.float64, f'Expected float64 output, got {out.dtype}'
assert torch.equal(x, x_before), 'forward modified its input tensor in place'
""",
        },
    ],
}
