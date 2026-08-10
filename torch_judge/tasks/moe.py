"""Mixture of Experts (MoE) task."""

TASK = {
    "title": "Mixture of Experts (MoE)",
    "difficulty": "Hard",
    "function_name": "MixtureOfExperts",
    "explanation": """
A Mixture of Experts layer contains several independent MLPs but sends each
token to only a small number of them. A learned **router** scores the experts
for every token. The top `k` scores are normalized into mixing weights, and the
selected expert outputs are combined with those weights. Sparse routing gives
a model more parameters without running every expert for every token.

**Constructor contract**

- `d_model: int` — input and output token width.
- `d_ff: int` — hidden width inside every expert.
- `num_experts: int` — number of expert MLPs.
- `top_k: int = 2` — experts selected per token (`1 <= top_k <= num_experts`).
- `router` is `nn.Linear(d_model, num_experts)`.
- `experts` is an `nn.ModuleList` of `num_experts` MLPs, each
  `Linear(d_model, d_ff) -> ReLU -> Linear(d_ff, d_model)`.

**Forward contract**

- Input `x`: floating tensor `(batch, sequence, d_model)`.
- Output: tensor with the same shape, dtype, and device.
- Flatten only the batch/sequence axes for routing. For each token, take the
  `top_k` router logits, apply softmax **over those selected logits**, run the
  corresponding experts, and return their weighted sum in the original shape.

Example: for router logits `[3.0, 1.0, -2.0]` and `top_k=2`, experts 0 and 1
are selected and weighted by `softmax([3.0, 1.0])`; expert 2 contributes
nothing for that token.
""",
    "hint": "Router: Linear(d, num_experts) -> topk -> softmax. Each expert: Linear->ReLU->Linear. Weighted sum of top-k expert outputs per token.",
    "hints": [
        "Treat every `(batch, sequence)` position as an independent token. Flatten to `(B*S, d_model)` and remember the original shape for the return value.",
        "Apply `router` to get `(number_of_tokens, num_experts)`, then call `topk(self.top_k, dim=-1)`. Keep both the selected logits and their expert indices.",
        "Apply softmax only to the selected logits, producing `top_k` weights that sum to one for each token. Softmaxing all experts before selection gives the wrong scale.",
        "Create an all-zero output. For each selected expert, find the tokens routed to it, run that expert only on those token rows, multiply by the matching router weight, and accumulate into those output rows.",
        "Each expert is `nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))`. Finally reshape the mixed token rows back to the input shape.",
    ],
    "examples": [
        {
            "title": "Shape is preserved across sparse experts",
            "input": "moe = MixtureOfExperts(d_model=32, d_ff=64, num_experts=4, top_k=2)\nx = torch.randn(2, 8, 32)\ny = moe(x)",
            "output": "moe.router(x).shape == (2, 8, 4)\ny.shape == (2, 8, 32)",
            "explanation": "The router produces four expert scores for each of the 16 tokens. Each token uses two experts, but the mixed result keeps the original 32-feature width.",
        },
        {
            "title": "Top-k weights are renormalized",
            "input": "router_logits = torch.tensor([3.0, 1.0, -2.0])\ntop_logits, top_experts = router_logits.topk(2)\nweights = torch.softmax(top_logits, dim=0)",
            "output": "top_experts.tolist() == [0, 1]\nweights.sum() == 1\nweights approximately [0.881, 0.119]",
            "explanation": "Expert 2 is skipped. Softmax is applied only to the selected logits, so the two active expert contributions still form a complete weighted mixture.",
        },
        {
            "title": "Equal scores average all experts",
            "input": "# num_experts=3, top_k=3\nrouter_logits = torch.tensor([0.0, 0.0, 0.0])\nexpert_outputs = torch.tensor([1.0, 2.0, 3.0])",
            "output": "weights == [1/3, 1/3, 1/3]\nweighted_output == 2.0",
            "explanation": "When every expert is selected and all router scores tie, softmax assigns equal weight. The output is therefore the arithmetic mean of the expert outputs.",
        },
    ],
    "tests": [
        {
            "name": "Output shape",
            "code": "\nimport torch, torch.nn as nn\ntorch.manual_seed(0)\nmoe = {fn}(d_model=32, d_ff=64, num_experts=4, top_k=2)\nassert isinstance(moe, nn.Module)\nout = moe(torch.randn(2, 8, 32))\nassert out.shape == (2, 8, 32), f'Shape: {out.shape}'\n"
        },
        {
            "name": "Has router and experts",
            "code": "\nimport torch, torch.nn as nn\nmoe = {fn}(d_model=32, d_ff=64, num_experts=4, top_k=2)\nassert hasattr(moe, 'router'), 'Need self.router'\nassert hasattr(moe, 'experts'), 'Need self.experts'\nassert len(moe.experts) == 4, f'Expected 4 experts, got {len(moe.experts)}'\n"
        },
        {
            "name": "Router logits shape",
            "code": "\nimport torch\nmoe = {fn}(d_model=16, d_ff=32, num_experts=8, top_k=2)\nlogits = moe.router(torch.randn(4, 16))\nassert logits.shape == (4, 8), f'Router output: {logits.shape}'\n"
        },
        {
            "name": "Gradient flow",
            "code": "\nimport torch\ntorch.manual_seed(1)\nmoe = {fn}(d_model=16, d_ff=32, num_experts=4, top_k=2)\nx = torch.randn(1, 4, 16, requires_grad=True)\nmoe(x).sum().backward()\nassert x.grad is not None, 'x.grad is None'\nassert moe.router.weight.grad is not None, 'Router did not receive a gradient'\nassert any(any(p.grad is not None for p in expert.parameters()) for expert in moe.experts), 'No expert received a gradient'\n"
        },
        {
            "name": "Expert architecture",
            "code": "\nimport torch, torch.nn as nn\nmoe = {fn}(d_model=6, d_ff=10, num_experts=3, top_k=2)\nassert isinstance(moe.experts, nn.ModuleList), 'experts must be an nn.ModuleList'\nfor i, expert in enumerate(moe.experts):\n    linears = [m for m in expert.modules() if isinstance(m, nn.Linear)]\n    assert len(linears) == 2, f'Expert {i} needs exactly two Linear layers'\n    assert linears[0].weight.shape == (10, 6), f'Expert {i} first Linear shape: {linears[0].weight.shape}'\n    assert linears[1].weight.shape == (6, 10), f'Expert {i} second Linear shape: {linears[1].weight.shape}'\n    assert any(isinstance(m, nn.ReLU) for m in expert.modules()), f'Expert {i} needs nn.ReLU'\n"
        },
        {
            "name": "Top-k routing and renormalized mixing",
            "code": "\nimport torch, torch.nn as nn\nmoe = {fn}(d_model=4, d_ff=3, num_experts=3, top_k=2)\nwith torch.no_grad():\n    moe.router.weight.zero_()\n    moe.router.bias.copy_(torch.tensor([2.0, 1.0, -5.0]))\n    for expert_index, expert in enumerate(moe.experts):\n        linears = [m for m in expert.modules() if isinstance(m, nn.Linear)]\n        for linear in linears:\n            linear.weight.zero_()\n            linear.bias.zero_()\n        linears[-1].bias.fill_(float(expert_index + 1))\nx = torch.zeros(1, 2, 4)\nout = moe(x)\nweights = torch.softmax(torch.tensor([2.0, 1.0]), dim=0)\nexpected_value = weights[0] * 1.0 + weights[1] * 2.0\nexpected = torch.full_like(x, expected_value)\nassert torch.allclose(out, expected, atol=1e-6), f'Expected top-2 weighted output {expected_value.item():.4f}, got {out[0, 0, 0].item():.4f}'\n"
        },
        {
            "name": "Tokens and batch items route independently",
            "code": "\nimport torch\ntorch.manual_seed(2)\nmoe = {fn}(d_model=8, d_ff=12, num_experts=4, top_k=2)\nx = torch.randn(2, 3, 8)\nout_together = moe(x)\nout_separately = torch.cat([moe(x[0:1]), moe(x[1:2])], dim=0)\nassert torch.allclose(out_together, out_separately, atol=1e-6), 'One batch item affected routing or expert output for another'\n"
        },
        {
            "name": "top_k equal to number of experts",
            "code": "\nimport torch, torch.nn as nn\nmoe = {fn}(d_model=2, d_ff=2, num_experts=3, top_k=3)\nwith torch.no_grad():\n    moe.router.weight.zero_()\n    moe.router.bias.zero_()\n    for expert_index, expert in enumerate(moe.experts):\n        linears = [m for m in expert.modules() if isinstance(m, nn.Linear)]\n        for linear in linears:\n            linear.weight.zero_()\n            linear.bias.zero_()\n        linears[-1].bias.fill_(float(expert_index + 1))\nout = moe(torch.zeros(1, 1, 2))\nassert torch.allclose(out, torch.full_like(out, 2.0), atol=1e-6), f'Equal logits over all experts should average outputs, got {out}'\n"
        }
    ]
}
