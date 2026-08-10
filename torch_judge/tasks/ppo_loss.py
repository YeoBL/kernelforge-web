"""PPO (Proximal Policy Optimization) clipped loss task."""

TASK = {
    "title": "PPO (Proximal Policy Optimization) Clipped Loss",
    "difficulty": "Hard",
    "function_name": "ppo_loss",
    "explanation": r"""
Proximal Policy Optimization (PPO) updates a policy using samples collected by an
older version of that policy. The probability ratio tells us how much the new
policy changed the probability of each sampled action. Clipping makes the
objective conservative when that change would improve the sampled objective too
aggressively.

### Signature

```python
def ppo_loss(
    new_logps: Tensor,
    old_logps: Tensor,
    advantages: Tensor,
    clip_ratio: float = 0.2,
) -> Tensor:
```

### Inputs

- `new_logps`: floating-point tensor of shape `(B,)` containing log-probabilities
  from the policy being trained. Gradients must flow through this tensor.
- `old_logps`: same shape, dtype, and device, containing the log-probabilities
  recorded when the actions were sampled. Treat it as a constant.
- `advantages`: same shape, containing fixed advantage estimates. A positive
  value says “make this action more likely”; a negative value says “make it less
  likely.” Treat it as a constant.
- `clip_ratio`: non-negative Python float, commonly `0.2`. It defines the allowed
  ratio interval `[1 - clip_ratio, 1 + clip_ratio]`.

### Output and required behavior

Compute `ratio = exp(new_logps - old_logps)`, which is equivalent to
`prob_new / prob_old`. For every sample form both `ratio * advantage` and
`clamp(ratio, 1-c, 1+c) * advantage`. Take the elementwise minimum, average all
samples, and negate the result because optimizers minimize losses. Return one
scalar tensor.

The minimum is important: clipping only prevents an update from receiving extra
credit for moving too far in a helpful direction. It does not hide a move that
makes the policy worse. If `new_logps == old_logps`, every ratio is `1` and the
loss is simply `-advantages.mean()`.
""",
    "examples": [
        {
            "title": "No policy change",
            "input": "new_logps = tensor([-0.2, -1.0])\nold_logps = tensor([-0.2, -1.0])\nadvantages = tensor([1.0, -0.5])\nclip_ratio = 0.2",
            "output": "tensor(-0.2500)",
            "explanation": "Both probability ratios are 1, so clipping changes nothing. The loss is -mean([1.0, -0.5]) = -0.25.",
        },
        {
            "title": "Clipping depends on advantage sign",
            "input": "new_logps = tensor([log(2.0), log(0.5)])\nold_logps = tensor([0.0, 0.0])\nadvantages = tensor([1.0, -1.0])\nclip_ratio = 0.2",
            "output": "tensor(-0.2000)",
            "explanation": "The ratios are [2.0, 0.5]. The conservative per-sample objectives are [1.2, -0.8], whose negative mean is -0.2.",
        },
    ],
    "hint": "Compare the new and old policies in log-space, exponentiate to obtain the probability ratio, then use PPO's elementwise minimum of clipped and unclipped objectives.",
    "hints": [
        "A ratio of probabilities can be computed from log-probabilities as `exp(new_logp - old_logp)`. A ratio of 1 means no policy change.",
        "Detach `old_logps` and `advantages`; only `new_logps` belongs to the policy currently being optimized.",
        "Build two per-sample objectives: `ratio * advantage` and `ratio.clamp(1-c, 1+c) * advantage`.",
        "Take the elementwise minimum of the two objectives, then return its negative mean. Do not choose one global minimum for the entire batch.",
    ],
    "tests": [
        {
            "name": "Unchanged policy reduces to negative mean advantage",
            "code": r"""
import torch
logps = torch.tensor([-0.2, -1.3, -0.7, -2.1], dtype=torch.float64)
advantages = torch.tensor([1.0, -2.0, 0.5, 3.0], dtype=torch.float64)
loss = {fn}(logps, logps.clone(), advantages, clip_ratio=0.2)
expected = -advantages.mean()
assert loss.shape == (), f'loss must be scalar, got {tuple(loss.shape)}'
assert loss.dtype == torch.float64
assert torch.allclose(loss, expected, atol=1e-12), f'{loss} vs {expected}'
""",
        },
        {
            "name": "Matches the clipped surrogate equation",
            "code": r"""
import torch
new = torch.tensor([0.0, -0.2, -0.4, -0.6])
old = torch.tensor([0.0, -0.1, -0.5, -0.5])
adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
ratio = torch.exp(new - old)
expected = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
actual = {fn}(new, old, adv, clip_ratio=0.2)
assert torch.allclose(actual, expected, atol=1e-7), f'{actual.item()} vs {expected.item()}'
""",
        },
        {
            "name": "Clipping respects the sign of the advantage",
            "code": r"""
import math
import torch
ratios = torch.tensor([2.0, 0.5, 2.0, 0.5], dtype=torch.float64)
new = ratios.log()
old = torch.zeros(4, dtype=torch.float64)
adv = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
loss = {fn}(new, old, adv, clip_ratio=0.2)
# Conservative per-item objectives: [1.2, 0.5, -2.0, -0.8].
expected = torch.tensor(0.275, dtype=torch.float64)
assert torch.allclose(loss, expected, atol=1e-12), f'{loss.item()} vs {expected.item()}'
""",
        },
        {
            "name": "Gradients flow only through the new policy",
            "code": r"""
import torch
new = torch.tensor([-0.1, -0.3, -0.8], requires_grad=True)
old = torch.tensor([-0.2, -0.4, -0.5], requires_grad=True)
adv = torch.tensor([1.0, -0.5, 2.0], requires_grad=True)
{fn}(new, old, adv).backward()
assert new.grad is not None and torch.isfinite(new.grad).all()
assert old.grad is None, 'old log-probabilities are recorded constants'
assert adv.grad is None, 'advantages are fixed targets'
""",
        },
        {
            "name": "Helpful overlarge update is clipped",
            "code": r"""
import torch
new = torch.tensor([torch.log(torch.tensor(2.0))], requires_grad=True)
old = torch.zeros(1)
adv = torch.ones(1)
loss = {fn}(new, old, adv, clip_ratio=0.2)
loss.backward()
assert torch.allclose(loss, torch.tensor(-1.2), atol=1e-6)
assert torch.allclose(new.grad, torch.zeros_like(new)), f'clipped branch should be flat here, got {new.grad}'
""",
        },
        {
            "name": "Moderate extreme log-ratios stay finite",
            "code": r"""
import torch
new = torch.tensor([80.0, -80.0], dtype=torch.float64)
old = torch.zeros(2, dtype=torch.float64)
adv = torch.tensor([1.0, -1.0], dtype=torch.float64)
loss = {fn}(new, old, adv, clip_ratio=0.2)
assert torch.isfinite(loss), f'loss should be finite in float64 for these valid log-ratios, got {loss}'
""",
        },
    ],
}
