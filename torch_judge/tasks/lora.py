"""LoRA (Low-Rank Adaptation) task."""

TASK = {
    "title": "LoRA (Low-Rank Adaptation)",
    "difficulty": "Medium",
    "function_name": "LoRALinear",
    "explanation": """
LoRA adapts a large frozen linear layer by learning a much smaller low-rank
update. Instead of changing the base matrix `W`, it learns matrices `A` and
`B`, whose product has rank at most `rank`. Zero-initializing `B` makes the
layer start with exactly the same behavior as the base layer.

**Constructor contract**

- `in_features: int`, `out_features: int` — input and output widths.
- `rank: int` — inner LoRA width, usually much smaller than either feature size.
- `alpha: float = 1.0` — update strength; use scaling `alpha / rank`.
- `linear` is `nn.Linear(in_features, out_features)` with frozen weight and bias.
- `lora_A` is a trainable parameter `(rank, in_features)`, randomly initialized.
- `lora_B` is a trainable all-zero parameter `(out_features, rank)`.

**Forward contract**

- Input `x`: floating tensor `(..., in_features)`.
- Output: floating tensor `(..., out_features)` on the same device/dtype.
- Return `linear(x) + (x @ A.T @ B.T) * (alpha / rank)`.

For `in_features=16`, `out_features=8`, `rank=4`, an input `(2, 5, 16)`
produces `(2, 5, 8)`. The LoRA branch passes through only four intermediate
features, so it trains far fewer parameters than a full 16-by-8 update.
""",
    "hint": "Freeze base linear. Add `lora_A` (rank, in) and `lora_B` (out, rank) as Parameters. B init to zeros. $\\text{output} = \\text{linear}(x) + (x A^T B^T) \\cdot (\\alpha/r)$.",
    "hints": [
        "Keep the ordinary `nn.Linear` as the base path. LoRA adds a second path; it does not replace or edit the base weight during training.",
        "Freeze the base parameters with `requires_grad_(False)`. Register `lora_A` and `lora_B` with `nn.Parameter` so optimizers can discover them.",
        "The shape flow is `(..., in) @ (in, rank) -> (..., rank) @ (rank, out) -> (..., out)`. That is why the stored matrices need shapes `(rank, in)` and `(out, rank)`.",
        "Initialize `A` to small random values and `B` to zeros, store `self.scaling = alpha / rank`, then add `(x @ A.T @ B.T) * scaling` to `self.linear(x)`.",
    ],
    "examples": [
        {
            "title": "Low-rank shape flow",
            "input": "layer = LoRALinear(16, 8, rank=4, alpha=8)\nx = torch.randn(2, 5, 16)\ny = layer(x)",
            "output": "layer.lora_A.shape == (4, 16)\nlayer.lora_B.shape == (8, 4)\ny.shape == (2, 5, 8)",
            "explanation": "The adapter compresses each 16-feature token to rank 4, expands it to 8 output features, and adds that update to the frozen base output.",
        },
        {
            "title": "Zero initialization preserves the base layer",
            "input": "base = layer.linear(x)\ncombined = layer(x)  # lora_B starts at zero",
            "output": "torch.allclose(combined, base) == True",
            "explanation": "Because `lora_B` is initially all zeros, the adapter update is zero on the first forward pass. Fine-tuning therefore starts from the original layer's exact behavior.",
        },
        {
            "title": "Only adapter parameters train",
            "input": "loss = layer(x).sum()\nloss.backward()",
            "output": "layer.linear.weight.grad is None\nlayer.lora_A.grad is not None\nlayer.lora_B.grad is not None",
            "explanation": "The base weight and bias are frozen. Gradients are tracked only for the small A and B matrices, which is the parameter-efficiency benefit of LoRA.",
        },
    ],
    "tests": [
        {
            "name": "Base weights frozen",
            "code": "\nimport torch, torch.nn as nn\ntorch.manual_seed(0)\nlayer = {fn}(in_features=16, out_features=8, rank=4)\nassert isinstance(layer, nn.Module)\nassert not layer.linear.weight.requires_grad, 'Base weight must be frozen'\nassert layer.linear.bias is not None and not layer.linear.bias.requires_grad, 'Base bias must exist and be frozen'\n"
        },
        {
            "name": "LoRA parameter shapes",
            "code": "\nimport torch\ntorch.manual_seed(1)\nlayer = {fn}(in_features=16, out_features=8, rank=4)\nassert layer.lora_A.shape == (4, 16), f'lora_A: {layer.lora_A.shape}'\nassert layer.lora_B.shape == (8, 4), f'lora_B: {layer.lora_B.shape}'\nassert layer.lora_A.requires_grad and layer.lora_B.requires_grad, 'LoRA parameters must be trainable'\nassert torch.count_nonzero(layer.lora_A) > 0, 'lora_A should use a non-zero random initialization'\nassert torch.count_nonzero(layer.lora_B) == 0, 'lora_B must start at zero'\n"
        },
        {
            "name": "B=0 means output equals base",
            "code": "\nimport torch\ntorch.manual_seed(0)\nlayer = {fn}(in_features=8, out_features=4, rank=2)\nx = torch.randn(2, 8)\nassert torch.allclose(layer(x), layer.linear(x), atol=1e-5), 'With B=0, should equal base'\n"
        },
        {
            "name": "Only LoRA params get gradients",
            "code": "\nimport torch\ntorch.manual_seed(2)\nlayer = {fn}(in_features=8, out_features=4, rank=2)\nlayer(torch.randn(2, 8)).sum().backward()\nassert layer.lora_A.grad is not None, 'lora_A.grad is None'\nassert layer.lora_B.grad is not None, 'lora_B.grad is None'\nassert layer.linear.weight.grad is None, 'Base weight should not have grad'\nassert layer.linear.bias.grad is None, 'Base bias should not have grad'\n"
        },
        {
            "name": "Forward computation",
            "code": "\nimport torch\ntorch.manual_seed(3)\nlayer = {fn}(in_features=8, out_features=4, rank=2, alpha=2.0)\nwith torch.no_grad():\n    layer.lora_B.normal_()\nx = torch.randn(3, 8)\nref = layer.linear(x) + (x @ layer.lora_A.T @ layer.lora_B.T) * (2.0 / 2)\nassert torch.allclose(layer(x), ref, atol=1e-5), 'Forward mismatch'\n"
        },
        {
            "name": "Arbitrary leading dimensions and dtype",
            "code": "\nimport torch\ntorch.manual_seed(4)\nlayer = {fn}(in_features=6, out_features=5, rank=3, alpha=6.0).double()\nx = torch.randn(2, 3, 4, 6, dtype=torch.float64)\nout = layer(x)\nassert out.shape == (2, 3, 4, 5), f'Output shape: {out.shape}'\nassert out.dtype == torch.float64, f'Output dtype: {out.dtype}'\n"
        },
        {
            "name": "Optimizer updates adapter but not frozen base",
            "code": "\nimport torch\ntorch.manual_seed(5)\nlayer = {fn}(in_features=5, out_features=3, rank=2, alpha=2.0)\nbase_weight = layer.linear.weight.detach().clone()\nbase_bias = layer.linear.bias.detach().clone()\nold_B = layer.lora_B.detach().clone()\noptimizer = torch.optim.SGD(layer.parameters(), lr=0.1)\nx = torch.randn(4, 5)\nloss = layer(x).square().mean()\nloss.backward()\noptimizer.step()\nassert torch.equal(layer.linear.weight, base_weight), 'Optimizer changed the frozen base weight'\nassert torch.equal(layer.linear.bias, base_bias), 'Optimizer changed the frozen base bias'\nassert not torch.equal(layer.lora_B, old_B), 'lora_B did not update after an optimizer step'\n"
        }
    ]
}
