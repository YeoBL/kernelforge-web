"""GRPO (Group Relative Policy Optimization) Loss task."""

TASK = {
    "title": "GRPO (Group Relative Policy Optimization) Loss",
    "difficulty": "Hard",
    "function_name": "grpo_loss",
    "explanation": r"""
Group Relative Policy Optimization (GRPO) compares several responses sampled for
the same prompt. Rather than learning a separate value model, it turns each
response's reward into an advantage by comparing that reward with the other
rewards in its group.

### Signature

```python
def grpo_loss(
    logps: Tensor,
    rewards: Tensor,
    group_ids: Tensor,
    eps: float = 1e-5,
) -> Tensor:
```

### Inputs

- `logps`: floating-point tensor of shape `(B,)`. `logps[i]` is the current
  policy's sequence log-probability for sampled response `i`. This is the only
  input that should receive gradients.
- `rewards`: floating-point tensor of shape `(B,)`, on the same device as
  `logps`. `rewards[i]` is the scalar reward for response `i`.
- `group_ids`: integer tensor of shape `(B,)`. Equal IDs mean the responses came
  from the same prompt. IDs need not be sorted or consecutive.
- `eps`: small positive float added to each standard deviation to avoid division
  by zero.

### Output and required behavior

For each group `g`, compute its population mean and population standard deviation
(`unbiased=False`), then set

`advantage[i] = (rewards[i] - mean_g) / (std_g + eps)`.

Detach the advantages and return the scalar
`-(advantage * logps).mean()`. Normalization must happen independently for every
group. A one-element group or a group whose rewards are all equal has zero
advantage and therefore contributes zero. The output is a scalar floating-point
tensor with the same dtype/device family as `logps`.

Example: rewards `[1, 3]` in one group have mean `2` and population standard
deviation `1`, so their advantages are approximately `[-1, 1]`.
""",
    "examples": [
        {
            "title": "Two responses from one prompt",
            "input": "logps = tensor([-0.2, -1.0])\nrewards = tensor([1.0, 3.0])\ngroup_ids = tensor([0, 0])",
            "output": "tensor(0.4000)  # approximately",
            "explanation": "The group advantages are approximately [-1, 1]. The loss is the negative mean of advantage times log-probability: -mean([0.2, -1.0]) = 0.4.",
        },
        {
            "title": "Independent groups, including equal rewards",
            "input": "logps = tensor([-0.1, -0.2, -0.3, -1.1])\nrewards = tensor([2.0, 2.0, 10.0, 12.0])\ngroup_ids = tensor([7, 7, 9, 9])",
            "output": "tensor(0.2000)  # approximately",
            "explanation": "Group 7 has equal rewards and therefore zero advantages. Group 9 normalizes to approximately [-1, 1], and only those two samples contribute to the batch mean.",
        },
    ],
    "hint": "Normalize rewards within each group, detach the resulting advantages, then take the negative mean of advantage times log-probability.",
    "hints": [
        "Responses should only be compared with other responses that have the same `group_id`; never compute one global reward mean.",
        "For each group, calculate its reward mean and population standard deviation (`std(unbiased=False)`), then z-score that group's rewards with `eps` in the denominator.",
        "Build an advantage tensor aligned with the original sample order. A clear loop over `group_ids.unique()` is valid; `unique(..., return_inverse=True)` plus scatter reductions is a faster vectorized option.",
        "Detach the completed advantage tensor before multiplying it by `logps`, then return the negative mean. Check that gradients reach `logps` but not `rewards`.",
    ],
    "tests": [
        {
            "name": "Returns a scalar with the input dtype",
            "code": r"""
import torch
logps = torch.tensor([-0.2, -0.7, -1.1, -0.4], dtype=torch.float64, requires_grad=True)
rewards = torch.tensor([1.0, 2.0, 4.0, 0.0], dtype=torch.float64)
group_ids = torch.tensor([7, 7, 3, 3])
loss = {fn}(logps, rewards, group_ids)
assert loss.shape == (), f'loss must be scalar, got {tuple(loss.shape)}'
assert loss.dtype == torch.float64, f'expected float64, got {loss.dtype}'
assert torch.isfinite(loss)
""",
        },
        {
            "name": "Matches group-wise population normalization",
            "code": r"""
import torch
logps = torch.tensor([0.0, -0.5, -1.0, -1.5, -0.25])
rewards = torch.tensor([1.0, 3.0, 2.0, 10.0, 14.0])
group_ids = torch.tensor([10, 10, 10, -2, -2])
eps = 1e-5
advantages = torch.empty_like(rewards)
for gid in group_ids.unique():
    mask = group_ids == gid
    values = rewards[mask]
    advantages[mask] = (values - values.mean()) / (values.std(unbiased=False) + eps)
expected = -(advantages * logps).mean()
actual = {fn}(logps, rewards, group_ids, eps=eps)
assert torch.allclose(actual, expected, atol=1e-6), f'{actual.item()} vs {expected.item()}'
""",
        },
        {
            "name": "Non-consecutive groups are normalized independently",
            "code": r"""
import torch
logps = torch.zeros(4, requires_grad=True)
rewards = torch.tensor([1.0, 100.0, 3.0, 104.0])
group_ids = torch.tensor([9, -4, 9, -4])
loss = {fn}(logps, rewards, group_ids)
loss.backward()
# Each group contains a low then high reward, despite being interleaved and using arbitrary IDs.
assert torch.allclose(logps.grad[[0, 2]], logps.grad[[1, 3]], atol=1e-6), logps.grad
assert logps.grad[0] > 0 and logps.grad[2] < 0, 'low reward should decrease probability; high reward should increase it'
""",
        },
        {
            "name": "Singleton and constant-reward groups are safe",
            "code": r"""
import torch
logps = torch.tensor([-0.2, -0.3, -0.4, -0.5], requires_grad=True)
rewards = torch.tensor([7.0, 2.0, 2.0, 2.0])
group_ids = torch.tensor([0, 1, 1, 1])
loss = {fn}(logps, rewards, group_ids)
loss.backward()
assert torch.isfinite(loss) and torch.allclose(loss, torch.tensor(0.0), atol=1e-7)
assert torch.allclose(logps.grad, torch.zeros_like(logps)), logps.grad
""",
        },
        {
            "name": "Gradients flow only through log-probabilities",
            "code": r"""
import torch
logps = torch.tensor([-0.1, -0.3, -0.5, -0.7], requires_grad=True)
rewards = torch.tensor([0.0, 1.0, 3.0, 5.0], requires_grad=True)
group_ids = torch.tensor([0, 0, 1, 1])
{fn}(logps, rewards, group_ids).backward()
assert logps.grad is not None and torch.isfinite(logps.grad).all()
assert rewards.grad is None, 'advantages/rewards must be treated as fixed targets'
""",
        },
        {
            "name": "Per-group reward offsets do not change the loss",
            "code": r"""
import torch
logps = torch.tensor([-0.1, -0.5, -0.2, -0.9], dtype=torch.float64)
rewards = torch.tensor([1.0, 3.0, -2.0, 4.0], dtype=torch.float64)
group_ids = torch.tensor([5, 5, 8, 8])
shifted = rewards + torch.tensor([1000.0, 1000.0, -300.0, -300.0], dtype=torch.float64)
base_loss = {fn}(logps, rewards, group_ids)
shifted_loss = {fn}(logps, shifted, group_ids)
assert torch.allclose(base_loss, shifted_loss, atol=1e-12), f'{base_loss} vs {shifted_loss}'
""",
        },
    ],
}
