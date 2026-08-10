"""DPO (Direct Preference Optimization) Loss task."""

TASK = {
    "title": "DPO (Direct Preference Optimization) Loss",
    "difficulty": "Hard",
    "function_name": "dpo_loss",
    "explanation": r"""
Direct Preference Optimization (DPO) teaches a policy to prefer one response over
another without training a separate reward model. Each input is already a
**sequence log-probability**: the sum of the token log-probabilities for one whole
response. Larger (less negative) values mean that a model considers the response
more likely.

### Signature

```python
def dpo_loss(
    policy_chosen_logps: Tensor,
    policy_rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    beta: float = 0.1,
) -> Tensor:
```

### Inputs

- All four log-probability tensors are floating-point tensors with the same
  batch shape, normally `(B,)`. Position `i` in every tensor describes the same
  preference pair.
- `policy_chosen_logps` and `policy_rejected_logps` come from the policy being
  trained. Gradients must flow to these two tensors.
- `ref_chosen_logps` and `ref_rejected_logps` come from a frozen reference
  policy. Treat them as constants: gradients must not flow to them.
- `beta` is a non-negative Python float controlling how strongly differences
  from the reference policy affect the loss.

### Output and required behavior

Return one scalar floating-point tensor: the mean loss over every pair. Define

`margin = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)`.

The per-pair loss is `-log(sigmoid(beta * margin))`. A large positive margin
therefore gives a small loss; a negative margin gives a large loss. Use a stable
log-sigmoid formulation so extreme logits do not overflow or produce infinity.

Example: if the policy and reference have identical relative preferences, the
margin is zero and the loss is `-log(0.5) = log(2)`, about `0.6931`.
""",
    "examples": [
        {
            "title": "Neutral preference",
            "input": "policy_chosen = tensor([-1.0])\npolicy_rejected = tensor([-2.0])\nref_chosen = tensor([-1.0])\nref_rejected = tensor([-2.0])\nbeta = 0.1",
            "output": "tensor(0.6931)",
            "explanation": "The policy and reference have the same chosen-versus-rejected margin, so the DPO logit is zero and the loss is log(2).",
        },
        {
            "title": "Policy strongly favors the chosen response",
            "input": "policy_chosen = tensor([-0.2])\npolicy_rejected = tensor([-2.2])\nref_chosen = tensor([-1.0])\nref_rejected = tensor([-1.0])\nbeta = 0.5",
            "output": "tensor(0.3133)",
            "explanation": "The policy margin is 2 while the reference margin is 0. After multiplying by beta the preference logit is 1, so -log(sigmoid(1)) is about 0.3133.",
        },
    ],
    "hint": "First compare each policy log-probability with its matching reference log-probability, then train on the chosen-minus-rejected difference.",
    "hints": [
        "Think in terms of a preference margin: how much more did the trainable policy improve the chosen response than the rejected response, relative to the reference?",
        "Compute `policy_chosen - ref_chosen` and `policy_rejected - ref_rejected`, then subtract the second quantity from the first. Detach the reference tensors because the reference policy is frozen.",
        "Apply `beta` to the margin, convert it to a logistic preference loss, and average over the batch. The returned tensor must be scalar.",
        "For numerical stability, prefer `torch.nn.functional.logsigmoid(z)` (or the equivalent `softplus(-z)`) over explicitly computing `log(sigmoid(z))`.",
    ],
    "tests": [
        {
            "name": "Neutral preference equals log(2)",
            "code": r"""
import math
import torch
chosen = torch.tensor([-2.0, 0.5, 3.0], dtype=torch.float64)
rejected = torch.tensor([-4.0, -1.0, 2.0], dtype=torch.float64)
loss = {fn}(chosen, rejected, chosen.clone(), rejected.clone(), beta=0.7)
assert loss.shape == (), f'loss must be scalar, got shape {tuple(loss.shape)}'
assert loss.dtype == torch.float64, f'expected float64 output, got {loss.dtype}'
assert torch.allclose(loss, torch.tensor(math.log(2), dtype=torch.float64), atol=1e-12)
""",
        },
        {
            "name": "Matches the DPO equation",
            "code": r"""
import torch
import torch.nn.functional as F
pc = torch.tensor([-0.2, -1.4, -0.7, -2.2])
pr = torch.tensor([-1.1, -0.9, -1.8, -2.0])
rc = torch.tensor([-0.8, -1.0, -1.3, -1.7])
rr = torch.tensor([-0.9, -0.7, -1.1, -1.9])
beta = 0.35
actual = {fn}(pc, pr, rc, rr, beta=beta)
margin = (pc - rc) - (pr - rr)
expected = -F.logsigmoid(beta * margin).mean()
assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-6), f'{actual.item()} vs {expected.item()}'
""",
        },
        {
            "name": "Better preferences have lower loss",
            "code": r"""
import torch
ref = torch.zeros(4)
good = {fn}(torch.full((4,), 3.0), torch.full((4,), -3.0), ref, ref, beta=1.0)
bad = {fn}(torch.full((4,), -3.0), torch.full((4,), 3.0), ref, ref, beta=1.0)
assert good < 0.01, f'clearly preferred pairs should have tiny loss, got {good.item()}'
assert bad > 5.0, f'reversed preferences should have large loss, got {bad.item()}'
""",
        },
        {
            "name": "Gradients train only the policy",
            "code": r"""
import torch
pc = torch.tensor([0.1, -0.2], requires_grad=True)
pr = torch.tensor([-0.1, 0.3], requires_grad=True)
rc = torch.tensor([0.0, 0.0], requires_grad=True)
rr = torch.tensor([0.0, 0.0], requires_grad=True)
{fn}(pc, pr, rc, rr, beta=0.5).backward()
assert pc.grad is not None and torch.all(pc.grad < 0), 'chosen log-probs should be pushed upward'
assert pr.grad is not None and torch.all(pr.grad > 0), 'rejected log-probs should be pushed downward'
assert rc.grad is None and rr.grad is None, 'reference log-probs must be treated as constants'
""",
        },
        {
            "name": "Extreme margins remain finite",
            "code": r"""
import torch
zero = torch.zeros(2, dtype=torch.float64)
loss = {fn}(torch.tensor([-1000.0, 1000.0], dtype=torch.float64), zero, zero, zero, beta=1.0)
assert torch.isfinite(loss), f'loss must remain finite for extreme log-probabilities, got {loss}'
assert torch.allclose(loss, torch.tensor(500.0, dtype=torch.float64), atol=1e-10), loss
""",
        },
        {
            "name": "Beta zero gives a constant neutral loss",
            "code": r"""
import math
import torch
pc = torch.tensor([100.0, -100.0], requires_grad=True)
pr = torch.tensor([-50.0, 50.0], requires_grad=True)
loss = {fn}(pc, pr, torch.zeros(2), torch.zeros(2), beta=0.0)
loss.backward()
assert abs(loss.item() - math.log(2)) < 1e-6
assert torch.equal(pc.grad, torch.zeros_like(pc)) and torch.equal(pr.grad, torch.zeros_like(pr))
""",
        },
    ],
}
