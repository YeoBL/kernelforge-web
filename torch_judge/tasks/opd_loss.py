"""OPD (On-Policy Distillation) Loss task."""

TASK = {
    "title": "OPD (On-Policy Distillation) Loss",
    "difficulty": "Hard",
    "function_name": "opd_loss",
    "explanation": r"""
On-Policy Distillation (OPD) trains a smaller **student** policy to match one or
more **teacher** policies on tokens sampled during training. Logits are unnormalized
scores over the vocabulary; softmax converts the final vocabulary dimension into
a probability distribution.

### Signature

```python
def opd_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    teacher_weights: Tensor | None = None,
    mask: Tensor | None = None,
    temperature: float = 1.0,
) -> Tensor:
```

### Inputs

- `student_logits`: floating-point tensor of shape `(..., V)`, commonly
  `(B, L, V)`, where `V` is vocabulary size. This is the only trainable input.
- `teacher_logits`: either the same shape `(..., V)` for one teacher, or
  `(T, ..., V)` for `T` teachers. Teacher logits are frozen targets and must not
  receive gradients.
- `teacher_weights`: optional non-negative floating tensor of shape `(T,)` with
  at least one positive entry. Normalize these weights so they sum to one. If
  omitted, weight all teachers equally. Treat the weights as constants.
- `mask`: optional tensor of shape `...` (for example `(B, L)`). A nonzero value
  includes that token; zero ignores it. If every entry is zero, return a finite
  zero loss.
- `temperature`: positive Python float. Divide every teacher and student logit by
  this value before softmax.

### Output and required behavior

For every teacher and token, compute the reverse KL divergence

`KL(student || teacher) = sum_v p_student[v] * (log_p_student[v] - log_p_teacher[v])`.

Average the teacher KLs using the normalized weights, then average over included
tokens. Finally multiply by `temperature ** 2` and return one scalar tensor.
Use `log_softmax` rather than `log(softmax(...))` for numerical stability. A
student identical to every teacher has zero loss. The implementation must work
for both one teacher and a leading teacher dimension without duplicating the
student tensor.
""",
    "examples": [
        {
            "title": "Student already matches one teacher",
            "input": "student_logits = tensor([[[2.0, 0.0, -1.0]]])  # (B=1, L=1, V=3)\nteacher_logits = student_logits.clone()",
            "output": "tensor(0.0)  # scalar, up to floating-point roundoff",
            "explanation": "Identical logits produce identical probability distributions, so every term in KL(student || teacher) is zero.",
        },
        {
            "title": "Weighted teachers",
            "input": "student_logits = tensor([[[0.0, 0.0]]])\nteacher_logits = tensor([[[[0.0, 0.0]]], [[[log(3.0), 0.0]]]])\nteacher_weights = tensor([0.25, 0.75])",
            "output": "tensor(0.1079)  # approximately",
            "explanation": "The first teacher matches the uniform student and contributes zero. The second contributes KL = 0.5*log(4/3), and its normalized weight is 0.75.",
        },
        {
            "title": "Mask ignores a padded token",
            "input": "student_logits = tensor([[[0.0, 0.0], [0.0, 0.0]]])\nteacher_logits = tensor([[[0.0, 0.0], [100.0, -100.0]]])\nmask = tensor([[1.0, 0.0]])",
            "output": "tensor(0.0)",
            "explanation": "The included first token matches exactly. The very different second token is masked out, so it cannot affect the average loss.",
        },
    ],
    "hint": (
        "Compute a reverse KL from the student to each teacher, combine teachers, "
        "then apply the token mask and temperature scaling."
    ),
    "hints": [
        "Convert student and teacher logits into log-probabilities with `F.log_softmax(logits / temperature, dim=-1)`. Detach the teacher logits first.",
        "Make the teacher representation uniform: if there is one teacher, temporarily add a leading dimension so both cases have shape `(T, ..., V)`.",
        "For each teacher, multiply `student_prob` by `student_logp - teacher_logp`, then sum only over the vocabulary dimension. This leaves shape `(T, ...)`.",
        "Normalize `teacher_weights`, broadcast them across all non-teacher dimensions, and sum over teachers. Apply `mask` to the resulting per-token KL before reducing, then multiply by `temperature ** 2`.",
        "Common pitfalls: computing forward instead of reverse KL, allowing teacher/weight gradients, averaging masked-out padding, and using `log(softmax(x))` on extreme logits.",
    ],
    "tests": [
        {
            "name": "Basic shape & type",
            "code": "\n"
            "import torch\n"
            "from torch import Tensor\n"
            "student_logits = torch.randn(2, 3, 5, requires_grad=True)\n"
            "teacher_logits = torch.randn(2, 3, 5)\n"
            "loss = {fn}(student_logits, teacher_logits)\n"
            "assert isinstance(loss, Tensor) and loss.dim() == 0, 'Loss must be a scalar Tensor'\n"
        },
        {
            "name": "Zero when student matches teacher",
            "code": "\n"
            "import torch\n"
            "torch.manual_seed(0)\n"
            "student_logits = torch.randn(2, 3, 4, requires_grad=True)\n"
            "teacher_logits = student_logits.detach().clone()\n"
            "loss = {fn}(student_logits, teacher_logits)\n"
            "assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6), f'Expected near-zero loss, got {loss.item():.8f}'\n"
        },
        {
            "name": "Numeric check vs single-teacher reverse KL",
            "code": "\n"
            "import torch\n"
            "import torch.nn.functional as F\n"
            "student_logits = torch.tensor([[[2.0, 0.0, -1.0], [0.5, 1.0, -0.5]]])\n"
            "teacher_logits = torch.tensor([[[1.0, 1.5, -0.5], [0.0, 2.0, -1.0]]])\n"
            "student_logits = student_logits.requires_grad_()\n"
            "loss = {fn}(student_logits, teacher_logits)\n"
            "s_logp = F.log_softmax(student_logits, dim=-1)\n"
            "t_logp = F.log_softmax(teacher_logits, dim=-1)\n"
            "expected = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1).mean()\n"
            "assert torch.allclose(loss, expected, atol=1e-6), f'{loss.item():.6f} vs {expected.item():.6f}'\n"
        },
        {
            "name": "Multi-teacher weighted reverse KL",
            "code": "\n"
            "import torch\n"
            "import torch.nn.functional as F\n"
            "student_logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)\n"
            "teacher_logits = torch.stack([\n"
            "    torch.tensor([[[2.0, -1.0], [1.0, 0.0]]]),\n"
            "    torch.tensor([[[-1.0, 2.0], [0.0, 1.0]]]),\n"
            "])\n"
            "weights = torch.tensor([0.25, 0.75])\n"
            "loss = {fn}(student_logits, teacher_logits, teacher_weights=weights)\n"
            "s_logp = F.log_softmax(student_logits, dim=-1)\n"
            "s_prob = s_logp.exp()\n"
            "t_logp = F.log_softmax(teacher_logits, dim=-1)\n"
            "kl = (s_prob.unsqueeze(0) * (s_logp.unsqueeze(0) - t_logp)).sum(dim=-1)\n"
            "expected = (weights.view(-1, 1, 1) * kl).sum(dim=0).mean()\n"
            "assert torch.allclose(loss, expected, atol=1e-6), f'{loss.item():.6f} vs {expected.item():.6f}'\n"
        },
        {
            "name": "Mask ignores padded tokens",
            "code": "\n"
            "import torch\n"
            "import torch.nn.functional as F\n"
            "student_logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]], requires_grad=True)\n"
            "teacher_logits = torch.tensor([[[0.0, 2.0], [0.0, 2.0], [100.0, -100.0]]])\n"
            "mask = torch.tensor([[1.0, 1.0, 0.0]])\n"
            "loss = {fn}(student_logits, teacher_logits, mask=mask)\n"
            "s_logp = F.log_softmax(student_logits, dim=-1)\n"
            "t_logp = F.log_softmax(teacher_logits, dim=-1)\n"
            "per_token = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)\n"
            "expected = (per_token * mask).sum() / mask.sum()\n"
            "assert torch.allclose(loss, expected, atol=1e-6), 'Masked positions should not affect the loss'\n"
        },
        {
            "name": "Gradient flows only through student logits",
            "code": "\n"
            "import torch\n"
            "student_logits = torch.randn(2, 3, 4, requires_grad=True)\n"
            "teacher_logits = torch.randn(2, 3, 4, requires_grad=True)\n"
            "loss = {fn}(student_logits, teacher_logits)\n"
            "loss.backward()\n"
            "assert student_logits.grad is not None, 'Student logits should receive gradients'\n"
            "assert teacher_logits.grad is None, 'Teacher logits should be treated as frozen targets'\n"
        },
        {
            "name": "Teacher weights are normalized and frozen",
            "code": "\n"
            "import torch\n"
            "student = torch.tensor([[[1.0, -1.0]]], requires_grad=True)\n"
            "teachers = torch.tensor([[[[2.0, 0.0]]], [[[0.0, 2.0]]]], requires_grad=True)\n"
            "weights = torch.tensor([1.0, 3.0], requires_grad=True)\n"
            "loss_a = {fn}(student, teachers, teacher_weights=weights)\n"
            "loss_b = {fn}(student, teachers.detach(), teacher_weights=weights.detach() * 10.0)\n"
            "assert torch.allclose(loss_a, loss_b, atol=1e-7), 'Only relative teacher weights should matter'\n"
            "loss_a.backward()\n"
            "assert student.grad is not None and teachers.grad is None and weights.grad is None, 'Only student logits should receive gradients'\n"
        },
        {
            "name": "All-zero mask returns differentiable zero",
            "code": "\n"
            "import torch\n"
            "student = torch.randn(2, 3, 4, requires_grad=True)\n"
            "teacher = torch.randn(2, 3, 4)\n"
            "loss = {fn}(student, teacher, mask=torch.zeros(2, 3))\n"
            "loss.backward()\n"
            "assert torch.isfinite(loss) and loss.item() == 0.0, f'empty mask should give zero, got {loss}'\n"
            "assert torch.allclose(student.grad, torch.zeros_like(student)), student.grad\n"
        },
        {
            "name": "Temperature scaling",
            "code": "\n"
            "import torch\n"
            "import torch.nn.functional as F\n"
            "student_logits = torch.tensor([[[2.0, 0.0, -1.0]]], requires_grad=True)\n"
            "teacher_logits = torch.tensor([[[0.0, 1.0, -1.0]]])\n"
            "temperature = 2.0\n"
            "loss = {fn}(student_logits, teacher_logits, temperature=temperature)\n"
            "s_logp = F.log_softmax(student_logits / temperature, dim=-1)\n"
            "t_logp = F.log_softmax(teacher_logits / temperature, dim=-1)\n"
            "expected = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1).mean() * (temperature ** 2)\n"
            "assert torch.allclose(loss, expected, atol=1e-6), f'{loss.item():.6f} vs {expected.item():.6f}'\n"
        },
        {
            "name": "Extreme logits remain finite",
            "code": "\n"
            "import torch\n"
            "student = torch.tensor([[[10000.0, 0.0, -10000.0]]], requires_grad=True)\n"
            "teacher = torch.tensor([[[-10000.0, 0.0, 10000.0]]])\n"
            "loss = {fn}(student, teacher)\n"
            "loss.backward()\n"
            "assert torch.isfinite(loss), f'use a stable log-softmax formulation, got {loss}'\n"
            "assert student.grad is not None and torch.isfinite(student.grad).all(), student.grad\n"
        },
    ],
}
