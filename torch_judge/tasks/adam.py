"""Adam Optimizer task."""

TASK = {
    "title": "Adam Optimizer",
    "difficulty": "Medium",
    "function_name": "MyAdam",
    "explanation": """Implement the core Adam optimizer for a flat iterable of PyTorch parameters.

**Class contract**
- `MyAdam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)`: consume `params` into a list. Each item is a floating-point leaf tensor/`nn.Parameter`. Create first-moment `m`, second-moment `v`, and step-count state for every parameter, preserving its shape, dtype, and device.
- `step() -> None`: for each parameter whose `.grad` is not `None`, update that parameter and its own state under `torch.no_grad()`. A parameter with no gradient must remain unchanged and must not advance its personal step count.
- `zero_grad() -> None`: replace every existing gradient's values with zeros; leave `None` gradients alone.

For a gradient `g` at that parameter's step `t`, update `m = beta1*m + (1-beta1)*g` and `v = beta2*v + (1-beta2)*g^2`. Correct their startup bias with `m_hat = m/(1-beta1^t)` and `v_hat = v/(1-beta2^t)`, then apply `parameter -= lr * m_hat/(sqrt(v_hat)+eps)`. The moments smooth noisy gradients, while dividing by the root second moment adapts the effective step per coordinate.""",
    "hints": [
        "Turn `params` into a list immediately—model parameter iterators are one-use. Create `zeros_like` first- and second-moment tensors and a step count for each parameter.",
        "In `step`, use `with torch.no_grad():` and skip any parameter whose `.grad is None`. Increment that parameter's own step count only when it has a gradient.",
        "Update the moving averages with `m = beta1*m + (1-beta1)*grad` and `v = beta2*v + (1-beta2)*grad.square()`.",
        "Bias-correct each moment using that parameter's step count, then update in place with `p -= lr * m_hat / (v_hat.sqrt() + eps)`. `zero_grad` should call `p.grad.zero_()` only when a gradient exists.",
    ],
    "examples": [
        {
            "title": "First Adam step",
            "input": "p = torch.tensor([1., -1.], requires_grad=True)\np.grad = torch.tensor([0.5, -0.5])\noptimizer = MyAdam([p], lr=0.1)\noptimizer.step()\np",
            "output": "tensor([ 0.9000, -0.9000], requires_grad=True)  # approximately",
            "explanation": "On the first step, bias correction makes the moment estimates match the gradient and its square. Adam therefore moves each coordinate by almost lr in the opposite direction of its gradient.",
        },
        {
            "title": "zero_grad clears existing values",
            "input": "p = torch.tensor([1.], requires_grad=True)\n(p ** 2).sum().backward()\noptimizer = MyAdam([p])\noptimizer.zero_grad()\np.grad",
            "output": "tensor([0.])",
            "explanation": "Backward produced gradient 2, and zero_grad resets that tensor to zero so it cannot leak into the next training step.",
        },
        {
            "title": "A parameter with no gradient is skipped",
            "input": "used = torch.tensor([1.], requires_grad=True)\nunused = torch.tensor([2.], requires_grad=True)\nused.grad = torch.tensor([2.])\noptimizer = MyAdam([used, unused], lr=0.1)\noptimizer.step()\n(used, unused, unused.grad)",
            "output": "(tensor([0.9000], requires_grad=True), tensor([2.], requires_grad=True), None)  # approximately",
            "explanation": "Only `used` has a gradient, so it takes its first Adam step. `unused` remains exactly 2 and its personal optimizer step count must not advance.",
        },
    ],
    "hint": "Track $m$ (1st moment) and $v$ (2nd moment). $m = \\beta_1 m + (1-\\beta_1)\\nabla$, $v = \\beta_2 v + (1-\\beta_2)\\nabla^2$. Bias correct: $\\hat{m} = m/(1-\\beta_1^t)$, $\\hat{v} = v/(1-\\beta_2^t)$. Update: $p \\leftarrow p - \\text{lr} \\cdot \\hat{m} / (\\sqrt{\\hat{v}} + \\epsilon)$.",
    "tests": [
        {
            "name": "Parameters change after step",
            "code": "\nimport torch\ntorch.manual_seed(0)\nw = torch.randn(4, 3, requires_grad=True)\nopt = {fn}([w], lr=0.01)\n(w ** 2).sum().backward()\nw_before = w.data.clone()\nopt.step()\nassert not torch.equal(w.data, w_before), 'Should change after step'\n"
        },
        {
            "name": "Matches torch.optim.Adam",
            "code": "\nimport torch\ntorch.manual_seed(0)\nw1 = torch.randn(8, 4, requires_grad=True)\nw2 = w1.data.clone().requires_grad_(True)\nopt1 = {fn}([w1], lr=0.001, betas=(0.9, 0.999), eps=1e-8)\nopt2 = torch.optim.Adam([w2], lr=0.001, betas=(0.9, 0.999), eps=1e-8)\nfor _ in range(5):\n    (w1 ** 2).sum().backward()\n    opt1.step(); opt1.zero_grad()\n    (w2 ** 2).sum().backward()\n    opt2.step(); opt2.zero_grad()\nassert torch.allclose(w1.data, w2.data, atol=1e-5), f'Max diff: {(w1.data-w2.data).abs().max():.6f}'\n"
        },
        {
            "name": "zero_grad works",
            "code": "\nimport torch\nw = torch.randn(4, requires_grad=True)\nopt = {fn}([w], lr=0.01)\n(w ** 2).sum().backward()\nassert w.grad.abs().sum() > 0\nopt.zero_grad()\nassert w.grad.abs().sum() == 0, 'zero_grad should zero all gradients'\n"
        },
        {
            "name": "Parameters without gradients are unchanged",
            "code": "\nimport torch\np = torch.tensor([1., -2.], requires_grad=True)\nunused = torch.tensor([3., 4.], requires_grad=True)\nopt = {fn}([p, unused], lr=0.1)\np.square().sum().backward()\nbefore = unused.detach().clone()\nopt.step()\nassert torch.equal(unused, before), 'A parameter with grad=None must not change'\n"
        },
        {
            "name": "Per-parameter step counts",
            "code": "\nimport torch\np1 = torch.tensor([1., -2.], requires_grad=True)\nq1 = torch.tensor([0.5, 3.], requires_grad=True)\np2 = p1.detach().clone().requires_grad_(True)\nq2 = q1.detach().clone().requires_grad_(True)\nopt1 = {fn}([p1, q1], lr=0.03, betas=(0.8, 0.95))\nopt2 = torch.optim.Adam([p2, q2], lr=0.03, betas=(0.8, 0.95))\nfor step in range(3):\n    p1.grad = torch.tensor([0.2, -0.4]); p2.grad = p1.grad.clone()\n    q1.grad = None if step == 0 else torch.tensor([-0.3, 0.1])\n    q2.grad = None if step == 0 else torch.tensor([-0.3, 0.1])\n    opt1.step(); opt2.step()\nassert torch.allclose(p1, p2, atol=1e-7), 'First parameter differs from Adam'\nassert torch.allclose(q1, q2, atol=1e-7), 'A delayed gradient must start at that parameter step 1'\n"
        },
        {
            "name": "Float64 and custom hyperparameters",
            "code": "\nimport torch\ntorch.manual_seed(24)\nw1 = torch.randn(5, dtype=torch.float64, requires_grad=True)\nw2 = w1.detach().clone().requires_grad_(True)\nopt1 = {fn}([w1], lr=0.02, betas=(0.5, 0.8), eps=1e-6)\nopt2 = torch.optim.Adam([w2], lr=0.02, betas=(0.5, 0.8), eps=1e-6)\nfor i in range(4):\n    ((w1 - i / 10) ** 2).sum().backward(); opt1.step(); opt1.zero_grad()\n    ((w2 - i / 10) ** 2).sum().backward(); opt2.step(); opt2.zero_grad(set_to_none=False)\nassert w1.dtype == torch.float64, f'Expected float64, got {w1.dtype}'\nassert torch.allclose(w1, w2, atol=1e-10, rtol=1e-10), f'Max diff: {(w1-w2).abs().max():.3g}'\n"
        }
    ]
}
