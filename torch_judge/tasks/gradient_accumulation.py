"""Gradient Accumulation task."""

TASK = {
    "title": "Gradient Accumulation",
    "difficulty": "Easy",
    "function_name": "accumulated_step",
    "explanation": """Implement one optimizer update from several smaller, equally sized micro-batches. Gradient accumulation is useful when the full batch would not fit in memory.

**Function contract**
- `model`: an `nn.Module`. Calling `model(x)` must produce predictions accepted by `loss_fn`.
- `optimizer`: an initialized PyTorch-style optimizer for `model.parameters()` with `zero_grad()` and `step()` methods.
- `loss_fn`: a callable `(prediction, target) -> scalar Tensor`, using mean reduction for each micro-batch.
- `micro_batches`: a non-empty list of equally sized `(x, y)` tensor pairs. Each pair represents part of one logical large batch.
- Return a Python `float`: the average of the unscaled, pre-update micro-batch losses.

Clear old gradients once at the beginning. For every micro-batch, run forward, divide its scalar loss by the number of micro-batches, and call `backward()`. Because `.backward()` adds into existing `.grad` tensors, the final gradients equal those of the concatenated batch. Call `optimizer.step()` exactly once after all backward passes. For example, four micro-batches of size 2 simulate one batch of size 8 while only storing one micro-batch's activations at a time.""",
    "hints": [
        "Gradients accumulate by default in PyTorch. Call `optimizer.zero_grad()` once before the loop, not inside it.",
        "Let `n = len(micro_batches)`. For each `(x, y)`, compute `raw_loss = loss_fn(model(x), y)` and backpropagate `raw_loss / n`.",
        "Keep a detached Python total for reporting, such as `total_loss += raw_loss.item()`. Do not call `.item()` before `backward()`, because Python floats have no computation graph.",
        "After every scaled loss has called `.backward()`, call `optimizer.step()` once and return `total_loss / n`.",
    ],
    "examples": [
        {
            "title": "Two micro-batches make one update",
            "input": "model = nn.Linear(1, 1, bias=False)\nmodel.weight.data.fill_(1.0)\noptimizer = torch.optim.SGD(model.parameters(), lr=0.1)\nbatches = [(torch.tensor([[1.]]), torch.tensor([[0.]])),\n           (torch.tensor([[2.]]), torch.tensor([[0.]]))]\nloss = accumulated_step(model, optimizer, nn.MSELoss(), batches)\n(loss, model.weight)",
            "output": "(2.5, Parameter containing: tensor([[0.5000]], requires_grad=True))",
            "explanation": "The two unscaled losses are 1 and 4, so the returned average is 2.5. Their averaged weight gradient is 5, and one SGD step changes the weight from 1 to 1 - 0.1*5 = 0.5.",
        },
        {
            "title": "Batched tensors and Python float result",
            "input": "model = nn.Linear(2, 1, bias=False)\nmodel.weight.data.zero_()\noptimizer = torch.optim.SGD(model.parameters(), lr=0.0)\nbatches = [(torch.zeros(2, 2), torch.tensor([[1.], [-1.]])),\n           (torch.zeros(2, 2), torch.tensor([[2.], [0.]]))]\nloss = accumulated_step(model, optimizer, nn.MSELoss(), batches)\n(loss, type(loss))",
            "output": "(1.5, float)",
            "explanation": "Each micro-batch contains two examples and produces predictions of shape (2, 1). Their mean losses are 1 and 2, so the function returns their average as a Python float.",
        },
        {
            "title": "Old gradients are cleared",
            "input": "model = nn.Linear(1, 1, bias=False)\nmodel.weight.data.fill_(1.0)\nmodel.weight.grad = torch.tensor([[999.]])\noptimizer = torch.optim.SGD(model.parameters(), lr=0.1)\nloss = accumulated_step(model, optimizer, nn.MSELoss(),\n    [(torch.tensor([[1.]]), torch.tensor([[0.]]))])\n(loss, model.weight)",
            "output": "(1.0, Parameter containing: tensor([[0.8000]], requires_grad=True))",
            "explanation": "The function zeroes the stale gradient before backward. The real gradient is 2, so the weight becomes 1 - 0.1*2 = 0.8 rather than being corrupted by 999.",
        },
    ],
    "hint": "Zero grads once. For each micro-batch: forward, loss/n_batches, backward. Then optimizer.step(). The loss scaling ensures accumulated grads match a single large batch.",
    "tests": [
        {
            "name": "Matches full batch update",
            "code": "\nimport torch, torch.nn as nn\ntorch.manual_seed(0)\nmodel = nn.Linear(4, 2, bias=False)\nmodel_ref = nn.Linear(4, 2, bias=False)\nmodel_ref.load_state_dict(model.state_dict())\nloss_fn = nn.MSELoss()\nopt = torch.optim.SGD(model.parameters(), lr=0.1)\nopt_ref = torch.optim.SGD(model_ref.parameters(), lr=0.1)\nx1, y1 = torch.randn(2, 4), torch.randn(2, 2)\nx2, y2 = torch.randn(2, 4), torch.randn(2, 2)\n{fn}(model, opt, loss_fn, [(x1, y1), (x2, y2)])\nopt_ref.zero_grad()\nloss_ref = loss_fn(model_ref(torch.cat([x1, x2])), torch.cat([y1, y2]))\nloss_ref.backward()\nopt_ref.step()\nassert torch.allclose(model.weight.data, model_ref.weight.data, atol=1e-5), 'Must match full batch'\n"
        },
        {
            "name": "Returns loss value",
            "code": "\nimport torch, torch.nn as nn\nmodel = nn.Linear(4, 2)\nopt = torch.optim.SGD(model.parameters(), lr=0.01)\nloss = {fn}(model, opt, nn.MSELoss(), [(torch.randn(2, 4), torch.randn(2, 2))])\nassert isinstance(loss, float), f'Should return float, got {type(loss)}'\nassert loss > 0, 'Loss should be positive'\n"
        },
        {
            "name": "Parameters actually update",
            "code": "\nimport torch, torch.nn as nn\nmodel = nn.Linear(4, 2)\nopt = torch.optim.SGD(model.parameters(), lr=0.1)\nw_before = model.weight.data.clone()\n{fn}(model, opt, nn.MSELoss(), [(torch.randn(2, 4), torch.randn(2, 2))])\nassert not torch.equal(model.weight.data, w_before), 'Should change'\n"
        },
        {
            "name": "Clears stale gradients before accumulating",
            "code": "\nimport torch, torch.nn as nn\ntorch.manual_seed(21)\nmodel = nn.Linear(3, 1, bias=False)\nref = nn.Linear(3, 1, bias=False)\nref.load_state_dict(model.state_dict())\nmodel.weight.grad = torch.full_like(model.weight, 1000.0)\nbatches = [(torch.randn(2, 3), torch.randn(2, 1)) for _ in range(3)]\nopt = torch.optim.SGD(model.parameters(), lr=0.05)\nopt_ref = torch.optim.SGD(ref.parameters(), lr=0.05)\n{fn}(model, opt, nn.MSELoss(), batches)\nopt_ref.zero_grad()\nloss_ref = sum(nn.functional.mse_loss(ref(x), y) for x, y in batches) / len(batches)\nloss_ref.backward(); opt_ref.step()\nassert torch.allclose(model.weight, ref.weight, atol=1e-6), 'Old gradients were not cleared before accumulation'\n"
        },
        {
            "name": "Steps optimizer exactly once",
            "code": "\nimport torch, torch.nn as nn\nclass CountingSGD(torch.optim.SGD):\n    def __init__(self, params, **kwargs):\n        super().__init__(params, **kwargs)\n        self.step_calls = 0\n    def step(self, closure=None):\n        self.step_calls += 1\n        return super().step(closure)\ntorch.manual_seed(22)\nmodel = nn.Linear(2, 1)\nopt = CountingSGD(model.parameters(), lr=0.01)\nbatches = [(torch.randn(1, 2), torch.randn(1, 1)) for _ in range(4)]\n{fn}(model, opt, nn.MSELoss(), batches)\nassert opt.step_calls == 1, f'Expected one optimizer step, got {opt.step_calls}'\n"
        },
        {
            "name": "Returns average pre-update loss",
            "code": "\nimport torch, torch.nn as nn\ntorch.manual_seed(23)\nmodel = nn.Linear(2, 1)\nbatches = [(torch.tensor([[1., 2.]]), torch.tensor([[0.5]])), (torch.tensor([[-1., 3.]]), torch.tensor([[2.]]))]\nloss_fn = nn.MSELoss()\nexpected = sum(loss_fn(model(x), y).item() for x, y in batches) / len(batches)\nopt = torch.optim.SGD(model.parameters(), lr=0.0)\nactual = {fn}(model, opt, loss_fn, batches)\nassert isinstance(actual, float), f'Expected Python float, got {type(actual)}'\nassert abs(actual - expected) < 1e-7, f'Expected {expected}, got {actual}'\n"
        }
    ]
}
