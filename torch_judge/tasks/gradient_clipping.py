"""Gradient Norm Clipping task."""

TASK = {
    "title": "Gradient Norm Clipping",
    "difficulty": "Easy",
    "function_name": "clip_grad_norm",
    "hint": "Treat all parameter gradients as one long vector, measure its L2 norm, and multiply every gradient by one shared coefficient only when that norm is too large.",
    "hints": [
        "Materialize `parameters` as a list first: callers may pass the one-use generator returned by `model.parameters()`. Ignore parameters whose `.grad` is `None`.",
        "The combined L2 norm is `sqrt(sum(grad.norm(2) ** 2 for every grad))`, not the sum of the individual norms.",
        "If `total_norm > max_norm`, every gradient must use the same scale `max_norm / total_norm`; a shared scale preserves the direction of the full gradient vector.",
        "Perform the scaling in place under `torch.no_grad()`, guard the zero/no-gradient case, and return the norm measured *before* clipping as a Python float.",
    ],
    "explanation": """
### What gradient clipping does

Backpropagation can occasionally produce a very large gradient update. Norm clipping limits its magnitude while preserving its direction, which can stabilize training. Imagine flattening every existing parameter gradient and concatenating them into one vector: this task clips that vector's L2 norm.

Implement `clip_grad_norm(parameters, max_norm: float) -> float`:

- `parameters` is any iterable of tensors/`nn.Parameter` objects, including a one-use generator. Some parameters may have `grad is None`; skip those.
- `max_norm` is a non-negative number.
- Compute `total_norm = sqrt(sum(abs(grad)^2))` across **all elements of all gradients**.
- If `total_norm > max_norm`, multiply every existing gradient in place by the same factor `max_norm / total_norm`. Otherwise leave every gradient exactly unchanged.
- Return the original, pre-clipping norm as a Python `float`. If there are no gradients, return `0.0`.

For gradients `[3, 4]` and `[0, 12]`, the combined norm is `sqrt(9+16+144) = 13`. With `max_norm=6.5`, all four values are multiplied by `0.5`, and the function still returns `13.0`.
""",
    "examples": [
        {
            "title": "Clipping one gradient vector",
            "input": "p = nn.Parameter(torch.zeros(2))\np.grad = torch.tensor([3., 4.])\noriginal_norm = clip_grad_norm([p], max_norm=2.5)\n(original_norm, p.grad)",
            "output": "(5.0, tensor([1.5000, 2.0000]))",
            "explanation": "The original norm is 5. Since the limit is 2.5, both entries are multiplied by 2.5/5=0.5; the function returns the norm from before clipping.",
        },
        {
            "title": "Several parameter gradients share one scale",
            "input": "p1 = nn.Parameter(torch.zeros(2)); p1.grad = torch.tensor([3., 4.])\np2 = nn.Parameter(torch.zeros(2)); p2.grad = torch.tensor([0., 12.])\nclip_grad_norm([p1, p2], max_norm=6.5)\n(p1.grad, p2.grad)",
            "output": "(tensor([1.5000, 2.0000]), tensor([0.0000, 6.0000]))  # original combined norm was 13.0",
            "explanation": "The two tensors form one conceptual gradient vector with norm 13. A shared factor of 0.5 preserves its overall direction.",
        },
        {
            "title": "Parameters without gradients are skipped",
            "input": "p = nn.Parameter(torch.ones(3))  # p.grad is None\nclip_grad_norm([p], max_norm=1.0)",
            "output": "0.0",
            "explanation": "No backward pass produced a gradient, so there is nothing to measure or modify. The function returns the empty gradient set's norm, 0.0.",
        },
    ],
    "tests": [
        {
            "name": "Clips to max_norm",
            "code": "\nimport torch\np1 = torch.randn(10, requires_grad=True)\np2 = torch.randn(10, requires_grad=True)\n(p1 * 10).sum().backward()\n(p2 * 10).sum().backward()\n{fn}([p1, p2], max_norm=1.0)\nnew_norm = torch.sqrt(p1.grad.norm()**2 + p2.grad.norm()**2).item()\nassert new_norm <= 1.0 + 1e-5, f'Clipped norm {new_norm:.4f} > 1.0'\n"
        },
        {
            "name": "Returns original norm",
            "code": "\nimport torch\np = torch.randn(10, requires_grad=True)\n(p * 3).sum().backward()\nexpected = p.grad.norm().item()\nreturned = {fn}([p], max_norm=100.0)\nassert abs(returned - expected) < 1e-4, f'Returned {returned:.4f}, expected {expected:.4f}'\n"
        },
        {
            "name": "No change when norm < max_norm",
            "code": "\nimport torch\np = torch.randn(4, requires_grad=True)\n(p * 0.001).sum().backward()\ngrad_before = p.grad.clone()\n{fn}([p], max_norm=100.0)\nassert torch.equal(p.grad, grad_before), 'Should not change when norm < max_norm'\n"
        },
        {
            "name": "Preserves direction",
            "code": "\nimport torch\ntorch.manual_seed(0)\np = torch.randn(100, requires_grad=True)\n(p * 10).sum().backward()\ndir_before = p.grad / p.grad.norm()\n{fn}([p], max_norm=1.0)\ndir_after = p.grad / p.grad.norm()\nassert torch.allclose(dir_before, dir_after, atol=1e-5), 'Should preserve direction'\n"
        },
        {
            "name": "Known combined norm and shared scale",
            "code": """
import torch
p1 = torch.nn.Parameter(torch.zeros(2))
p2 = torch.nn.Parameter(torch.zeros(2))
p1.grad = torch.tensor([3.0, 4.0])
p2.grad = torch.tensor([0.0, 12.0])
returned = {fn}([p1, p2], max_norm=6.5)
assert isinstance(returned, float), f'Expected a Python float, got {type(returned)}'
assert abs(returned - 13.0) < 1e-6, f'Expected original norm 13, got {returned}'
assert torch.allclose(p1.grad, torch.tensor([1.5, 2.0]), atol=1e-6)
assert torch.allclose(p2.grad, torch.tensor([0.0, 6.0]), atol=1e-6)
""",
        },
        {
            "name": "Generator input and missing gradients",
            "code": """
import torch
p1 = torch.nn.Parameter(torch.zeros(1))
p2 = torch.nn.Parameter(torch.zeros(1))
p3 = torch.nn.Parameter(torch.zeros(1))
p1.grad = torch.tensor([6.0])
p3.grad = torch.tensor([8.0])
returned = {fn}((p for p in [p1, p2, p3]), max_norm=5.0)
assert abs(returned - 10.0) < 1e-6
assert p2.grad is None, 'A missing gradient must stay None'
assert torch.allclose(p1.grad, torch.tensor([3.0]), atol=1e-6)
assert torch.allclose(p3.grad, torch.tensor([4.0]), atol=1e-6)
""",
        },
        {
            "name": "No gradients and zero norm",
            "code": """
import torch
p1 = torch.nn.Parameter(torch.ones(3))
p2 = torch.nn.Parameter(torch.ones(2))
p2.grad = torch.zeros_like(p2)
returned = {fn}([p1, p2], max_norm=0.0)
assert returned == 0.0, f'Expected 0.0, got {returned}'
assert p1.grad is None and torch.equal(p2.grad, torch.zeros_like(p2)), 'Zero/missing grads must remain unchanged'
""",
        }
    ]
}
