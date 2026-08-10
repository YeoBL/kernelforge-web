"""GPT-2 Transformer Block task."""

TASK = {
    "title": "GPT-2 Transformer Block",
    "difficulty": "Hard",
    "function_name": "GPT2Block",
    "explanation": """
A GPT-2 block lets every token combine information from earlier tokens, then
processes each token with an MLP. **Causal** attention is essential: position
`i` may use positions `0..i`, but never positions after `i`. GPT-2 uses
**pre-normalization**, meaning LayerNorm runs before each sublayer, and a
residual connection adds each sublayer's result back to its input.

**Constructor contract**

- `d_model: int` — token-vector width. It must be divisible by `num_heads`.
- `num_heads: int` — number of attention heads; each head has width
  `d_model // num_heads`.
- Create `ln1`, `ln2`, attention projections `W_q`, `W_k`, `W_v`, `W_o`, and
  `mlp = Linear(d_model, 4*d_model) -> GELU -> Linear(4*d_model, d_model)`.

**Forward contract**

- Input `x`: floating-point tensor `(batch, sequence, d_model)`.
- Output: tensor of exactly the same shape, dtype, and device.
- Apply `x = x + causal_attention(ln1(x))`, followed by
  `x = x + mlp(ln2(x))`.

Example: with `d_model=32` and `num_heads=4`, input `(2, 10, 32)` is viewed as
four attention heads of width 8 and returns `(2, 10, 32)`. Changing token 9
must not change outputs for tokens 0 through 8.
""",
    "hint": "Pre-norm: x = x + attn(ln1(x)), x = x + mlp(ln2(x)). MLP: Linear(d, 4d) -> GELU -> Linear(4d, d). Attention must be causal. Inherit from nn.Module.",
    "hints": [
        "Implement this as two pre-norm residual sublayers: normalize before attention, add the attention result, normalize that result before the MLP, then add again.",
        "Project Q, K, and V to `d_model`, reshape `(B, S, D)` to `(B, heads, S, D/heads)`, and use scaled dot-product attention inside each head.",
        "Before softmax, fill scores above the main diagonal with `-inf`. A boolean mask from `torch.triu(..., diagonal=1)` marks exactly those future positions.",
        "After attention, transpose/reshape the heads back to `(B, S, D)` and apply `W_o`. The MLP is `Linear(D, 4D) -> GELU -> Linear(4D, D)`.",
        "Reference structure: `x = x + self._attn(self.ln1(x)); x = x + self.mlp(self.ln2(x)); return x`. Remember to create masks on `x.device`.",
    ],
    "examples": [
        {
            "title": "Token sequence shape",
            "input": "block = GPT2Block(d_model=32, num_heads=4)\nx = torch.randn(2, 10, 32)\ny = block(x)",
            "output": "y.shape == (2, 10, 32)\nhead_width == 32 // 4 == 8",
            "explanation": "The block splits each 32-feature token across four 8-feature attention heads, then combines the heads and returns the original token width.",
        },
        {
            "title": "Causal attention protects the past",
            "input": "y1 = block(x)\nx_changed = x.clone()\nx_changed[:, 7:] = 1000\ny2 = block(x_changed)",
            "output": "torch.allclose(y1[:, :7], y2[:, :7]) == True",
            "explanation": "Changing future tokens cannot affect outputs at earlier positions because the causal mask blocks every attention score above the diagonal.",
        },
        {
            "title": "Residual connections preserve information",
            "input": "attention_update = block._attn(block.ln1(x))\nafter_attention = x + attention_update\ny = after_attention + block.mlp(block.ln2(after_attention))",
            "output": "y.shape == x.shape",
            "explanation": "Each sublayer contributes an update rather than replacing its input. If both updates were zero, the block would return `x` exactly.",
        },
    ],
    "tests": [
        {
            "name": "Output shape",
            "code": """
import torch, torch.nn as nn
torch.manual_seed(0)
block = {fn}(d_model=64, num_heads=4)
assert isinstance(block, nn.Module), 'GPT2Block should inherit from nn.Module'
out = block(torch.randn(2, 8, 64))
assert out.shape == (2, 8, 64), f'Shape mismatch: {out.shape}'
""",
        },
        {
            "name": "Has LayerNorm (pre-norm architecture)",
            "code": """
import torch, torch.nn as nn
block = {fn}(d_model=32, num_heads=4)
assert hasattr(block, 'ln1') and isinstance(block.ln1, nn.LayerNorm), 'Need self.ln1 = nn.LayerNorm'
assert hasattr(block, 'ln2') and isinstance(block.ln2, nn.LayerNorm), 'Need self.ln2 = nn.LayerNorm'
""",
        },
        {
            "name": "MLP has 4x expansion with GELU",
            "code": """
import torch, torch.nn as nn
block = {fn}(d_model=32, num_heads=4)
assert hasattr(block, 'mlp'), 'Need self.mlp'
linears = [m for m in block.mlp.modules() if isinstance(m, nn.Linear)]
assert len(linears) >= 2, f'MLP needs >= 2 Linear layers, got {len(linears)}'
assert linears[0].weight.shape == (128, 32), f'MLP first layer: {linears[0].weight.shape}, expected (128, 32)'
assert linears[-1].weight.shape == (32, 128), f'MLP last layer: {linears[-1].weight.shape}, expected (32, 128)'
assert any(isinstance(m, nn.GELU) for m in block.mlp.modules()), 'MLP must contain nn.GELU'
""",
        },
        {
            "name": "Causal masking — future doesn't affect past",
            "code": """
import torch
torch.manual_seed(0)
block = {fn}(d_model=32, num_heads=4)
block.eval()
x = torch.randn(1, 8, 32)
out1 = block(x)
x2 = x.clone()
x2[:, 4:] = torch.randn(1, 4, 32)
out2 = block(x2)
assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-5), 'Future tokens affected past — not causal'
""",
        },
        {
            "name": "Gradient flow to all parameters",
            "code": """
import torch
torch.manual_seed(0)
block = {fn}(d_model=32, num_heads=4)
x = torch.randn(1, 4, 32, requires_grad=True)
block(x).sum().backward()
assert x.grad is not None, 'x.grad is None'
n_total = sum(1 for p in block.parameters())
n_grad = sum(1 for p in block.parameters() if p.grad is not None)
assert n_grad == n_total, f'Only {n_grad}/{n_total} params got gradients'
""",
        },
        {
            "name": "Attention projection contract",
            "code": """
import torch, torch.nn as nn
block = {fn}(d_model=24, num_heads=3)
for name in ('W_q', 'W_k', 'W_v', 'W_o'):
    assert hasattr(block, name), f'Need self.{name}'
    layer = getattr(block, name)
    assert isinstance(layer, nn.Linear), f'{name} must be nn.Linear'
    assert layer.weight.shape == (24, 24), f'{name} weight shape: {layer.weight.shape}'
""",
        },
        {
            "name": "Residual paths preserve identity when sublayers are zero",
            "code": """
import torch, torch.nn as nn
torch.manual_seed(2)
block = {fn}(d_model=16, num_heads=4)
with torch.no_grad():
    for module in block.modules():
        if isinstance(module, nn.Linear):
            module.weight.zero_()
            if module.bias is not None:
                module.bias.zero_()
x = torch.randn(2, 5, 16)
out = block(x)
assert torch.equal(out, x), 'With all sublayer Linear outputs zero, both residual connections should return x exactly'
""",
        },
    ],
}
