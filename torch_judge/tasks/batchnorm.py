"""BatchNorm implementation task."""

TASK = {
    "title": "Implement BatchNorm",
    "difficulty": "Medium",
    "function_name": "my_batch_norm",
    "hint": (
        "Implement train/eval BatchNorm: in training, use batch stats over dim=0 "
        "and update running_mean/running_var with momentum; in inference, normalize "
        "using the running statistics only."
    ),
    "explanation": r"""
**What BatchNorm does.** Batch normalization standardizes each feature using
statistics gathered across the examples in the current mini-batch. It then applies
a learnable feature-wise scale (`gamma`) and shift (`beta`). During inference,
stable running statistics replace the current batch's statistics so one prediction
does not depend on other examples beside it.

**Contract:** `my_batch_norm(x, gamma, beta, running_mean, running_var, eps=1e-5,
momentum=0.1, training=True)` receives `x` with shape `(N, D)` and feature tensors
`gamma`, `beta`, `running_mean`, and `running_var`, each with shape `(D,)` and a
compatible floating dtype/device. It returns shape `(N, D)`.

When `training=True`, compute the mean and population variance (`unbiased=False`)
over `dim=0`, normalize with them, and update each running tensor **in place** as
`(1 - momentum) * old + momentum * batch_stat`. Detach batch statistics for those
updates because running tensors are state, not trainable parameters. When
`training=False`, do not alter the running tensors and use only their stored
values. In both modes apply `gamma * normalized + beta`, preserve autograd for
`x`, `gamma`, and `beta`, and use `eps` inside the square root.

Example: for `x = tensor([[1., 10.], [3., 14.]])`, the training batch mean is
`tensor([2., 12.])` and population variance is `tensor([1., 4.])`; with unit
`gamma` and zero `beta`, the output is approximately `[[-1., -1.], [1., 1.]]`.
""",
    "hints": [
        "Start with the mode branch: training uses statistics from `x`; evaluation uses `running_mean` and `running_var` as-is.",
        "For `(N, D)` input, reduce over `dim=0` so every one of the `D` features gets its own mean and variance. Use `unbiased=False` for the batch variance.",
        "In training, update each running tensor in place with `(1 - momentum) * running + momentum * batch_stat`; detach the batch statistic in this state update.",
        "Choose `mean` and `var` for the current mode, compute `(x - mean) / sqrt(var + eps)`, then broadcast `gamma` and `beta` across the batch.",
        "Methods such as `mul_` and `add_` are useful for the required in-place buffer update, but do not perform in-place operations on `x`, `gamma`, or `beta`.",
    ],
    "examples": [
        {
            "title": "Training normalizes down each feature column",
            "input": "x = torch.tensor([[1., 10.], [3., 14.]])\ngamma, beta = torch.ones(2), torch.zeros(2)\nrunning_mean, running_var = torch.zeros(2), torch.ones(2)\nmy_batch_norm(x, gamma, beta, running_mean, running_var, eps=0.0, training=True)",
            "output": "tensor([[-1.0, -1.0], [1.0, 1.0]])",
            "explanation": "The two feature columns have means `[2, 12]` and population variances `[1, 4]`. BatchNorm uses those column statistics for every row.",
        },
        {
            "title": "Training updates running state",
            "input": "x = torch.tensor([[1.0], [3.0]])\nrunning_mean = torch.tensor([0.0])\nrunning_var = torch.tensor([1.0])\nmy_batch_norm(x, torch.ones(1), torch.zeros(1), running_mean, running_var, eps=0.0, momentum=0.1, training=True)\n(running_mean, running_var)",
            "output": "(tensor([0.2]), tensor([1.0]))",
            "explanation": "The batch mean is 2 and variance is 1. Momentum 0.1 moves the old mean from 0 to 0.2, while the variance remains 1 because old and batch variances match.",
        },
        {
            "title": "Evaluation uses stored statistics without changing them",
            "input": "x = torch.tensor([[4., 13.]])\ngamma, beta = torch.tensor([1., 2.]), torch.tensor([0., -1.])\nrunning_mean, running_var = torch.tensor([2., 10.]), torch.tensor([4., 1.])\nmy_batch_norm(x, gamma, beta, running_mean, running_var, eps=0.0, training=False)",
            "output": "tensor([[1.0, 5.0]])  # running_mean and running_var stay unchanged",
            "explanation": "Evaluation ignores the current batch's statistics: `(x - running_mean) / sqrt(running_var)` is `[1, 3]`, then gamma and beta transform it to `[1, 5]`.",
        },
    ],
    "tests": [
        {
            "name": "Training mode — zero mean per feature",
            "code": """
import torch
x = torch.randn(8, 4)
gamma = torch.ones(4)
beta = torch.zeros(4)
running_mean = torch.zeros(4)
running_var = torch.ones(4)
out = {fn}(x, gamma, beta, running_mean, running_var, training=True)
assert out.shape == x.shape, f'Shape mismatch: {out.shape}'
col_means = out.mean(dim=0)
assert torch.allclose(col_means, torch.zeros(4), atol=1e-5), f'Column means not zero: {col_means}'
""",
        },
        {
            "name": "Training mode — numerical correctness and running stats update",
            "code": """
import torch
torch.manual_seed(0)
x = torch.randn(16, 8)
gamma = torch.randn(8)
beta = torch.randn(8)
running_mean = torch.zeros(8)
running_var = torch.ones(8)
momentum = 0.1
out = {fn}(x, gamma, beta, running_mean, running_var, momentum=momentum, training=True)

# Reference using batch stats
mean = x.mean(dim=0)
var = x.var(dim=0, unbiased=False)
ref = gamma * (x - mean) / torch.sqrt(var + 1e-5) + beta
assert torch.allclose(out, ref, atol=1e-4), 'Value mismatch'

# Running stats should have moved toward batch stats
expected_mean = (1 - momentum) * torch.zeros_like(mean) + momentum * mean
expected_var = (1 - momentum) * torch.ones_like(var) + momentum * var
assert torch.allclose(running_mean, expected_mean, atol=1e-6), 'running_mean not updated correctly'
assert torch.allclose(running_var, expected_var, atol=1e-6), 'running_var not updated correctly'
""",
        },
        {
            "name": "Inference mode — uses running statistics",
            "code": """
import torch
torch.manual_seed(0)
x = torch.randn(4, 8)
gamma = torch.randn(8)
beta = torch.randn(8)

# Pretend these came from previous training
running_mean = torch.randn(8)
running_var = torch.rand(8) + 0.5  # positive

out = {fn}(x, gamma, beta, running_mean.clone(), running_var.clone(), training=False)
ref = gamma * (x - running_mean) / torch.sqrt(running_var + 1e-5) + beta
assert torch.allclose(out, ref, atol=1e-4), 'Inference should use running stats'
""",
        },
        {
            "name": "Gradient flow w.r.t inputs and affine params",
            "code": """
import torch
x = torch.randn(4, 8, requires_grad=True)
gamma = torch.ones(8, requires_grad=True)
beta = torch.zeros(8, requires_grad=True)
running_mean = torch.zeros(8)
running_var = torch.ones(8)
out = {fn}(x, gamma, beta, running_mean, running_var, training=True)
out.sum().backward()
assert x.grad is not None, 'x.grad is None'
assert gamma.grad is not None, 'gamma.grad is None'
assert beta.grad is not None, 'beta.grad is None'
""",
        },
        {
            "name": "Inference leaves running state unchanged",
            "code": """
import torch
torch.manual_seed(41)
x = torch.randn(6, 3)
gamma = torch.tensor([0.5, -2.0, 3.0])
beta = torch.tensor([1.0, 0.0, -1.0])
running_mean = torch.tensor([2.0, -1.0, 0.5])
running_var = torch.tensor([4.0, 0.25, 2.0])
mean_before = running_mean.clone()
var_before = running_var.clone()
out = {fn}(x, gamma, beta, running_mean, running_var, training=False)
expected = gamma * (x - mean_before) / torch.sqrt(var_before + 1e-5) + beta
assert torch.allclose(out, expected, atol=1e-6), 'Evaluation output must use stored running statistics'
assert torch.equal(running_mean, mean_before), 'Evaluation must not update running_mean'
assert torch.equal(running_var, var_before), 'Evaluation must not update running_var'
""",
        },
        {
            "name": "Custom epsilon and momentum with float64",
            "code": """
import torch
x = torch.tensor([[1., 4., -2.], [5., 2., 6.], [3., 8., 1.]], dtype=torch.float64)
gamma = torch.tensor([1.5, -0.5, 2.0], dtype=torch.float64)
beta = torch.tensor([0.25, 1.0, -3.0], dtype=torch.float64)
running_mean = torch.tensor([10., 20., 30.], dtype=torch.float64)
running_var = torch.tensor([2., 3., 4.], dtype=torch.float64)
old_mean, old_var = running_mean.clone(), running_var.clone()
eps, momentum = 1e-2, 0.35
out = {fn}(x, gamma, beta, running_mean, running_var, eps=eps, momentum=momentum, training=True)
mean = x.mean(dim=0)
var = x.var(dim=0, unbiased=False)
expected = gamma * (x - mean) / torch.sqrt(var + eps) + beta
assert out.dtype == torch.float64, f'Expected float64 output, got {out.dtype}'
assert out.device == x.device, f'Expected device {x.device}, got {out.device}'
assert torch.allclose(out, expected, atol=1e-12, rtol=1e-10), 'Incorrect output for custom eps'
assert torch.allclose(running_mean, (1 - momentum) * old_mean + momentum * mean), 'Custom-momentum mean update is wrong'
assert torch.allclose(running_var, (1 - momentum) * old_var + momentum * var), 'Custom-momentum variance update is wrong'
""",
        },
        {
            "name": "Single-example batch has zero population variance",
            "code": """
import torch
x = torch.tensor([[2.0, -5.0, 8.0]], requires_grad=True)
gamma = torch.tensor([2.0, 3.0, 4.0], requires_grad=True)
beta = torch.tensor([-1.0, 0.5, 7.0], requires_grad=True)
running_mean = torch.zeros(3)
running_var = torch.ones(3)
momentum = 0.2
out = {fn}(x, gamma, beta, running_mean, running_var, momentum=momentum, training=True)
assert torch.all(torch.isfinite(out)), 'A one-example batch must not produce NaN or Inf'
assert torch.allclose(out, beta.unsqueeze(0), atol=1e-6), 'Zero-variance normalized values should be zero, leaving beta'
assert torch.allclose(running_mean, momentum * x.detach().squeeze(0)), 'running_mean update is wrong for one example'
assert torch.allclose(running_var, torch.full((3,), 1 - momentum)), 'Population variance should be zero for one example'
out.sum().backward()
assert x.grad is not None and torch.all(torch.isfinite(x.grad)), 'Input gradient must remain finite'
""",
        },
    ],
}
