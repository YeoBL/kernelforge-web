"""Cross-Entropy Loss task."""

TASK = {
    "title": "Cross-Entropy Loss",
    "difficulty": "Easy",
    "function_name": "cross_entropy_loss",
    "explanation": """Implement mean multiclass cross-entropy loss directly from logits, without using `F.cross_entropy` or `nn.CrossEntropyLoss`.

**Function contract**
- `logits`: floating-point tensor of shape `(B, C)`. Each row contains unnormalized scores for `C` classes; values need not be probabilities.
- `targets`: `torch.long` tensor of shape `(B,)`. `targets[b]` is the correct class index in `[0, C)` for example `b`.
- Return one scalar floating-point tensor: the mean negative log-probability of the target classes. The result must preserve the logits' dtype/device and remain connected to `logits` for autograd.

For each row, convert logits to log-probabilities with `logits - logsumexp(logits)`, select the target class, negate it, and average over the batch. `logsumexp` is important because directly computing `log(exp(logits).sum())` can overflow. For example, logits `[[0, 0], [0, 0]]` with targets `[0, 1]` return `log(2) ≈ 0.6931`.""",
    "hints": [
        "Cross-entropy only needs the log-probability at each row's target index; you do not need to build a one-hot target tensor.",
        "Compute stable log-probabilities as `logits - torch.logsumexp(logits, dim=1, keepdim=True)`.",
        "Select one value per row with `log_probs.gather(1, targets[:, None])` (or matching row/column indices), then negate and average.",
        "The complete data flow is: stable log-softmax -> gather target columns -> negative -> mean. Avoid `exp` followed by `log`, which loses numerical stability.",
    ],
    "examples": [
        {
            "title": "Two equally likely classes",
            "input": "logits = torch.tensor([[0., 0.]])\ntargets = torch.tensor([1])\ncross_entropy_loss(logits, targets)",
            "output": "tensor(0.6931)  # log(2)",
            "explanation": "Equal logits give each class probability 1/2. The negative log-probability of the target is -log(1/2) = log(2).",
        },
        {
            "title": "Mean over a batch",
            "input": "logits = torch.tensor([[2., 0.],\n                       [0., 2.]])\ntargets = torch.tensor([0, 1])\ncross_entropy_loss(logits, targets)",
            "output": "tensor(0.1269)",
            "explanation": "Both rows confidently favor their target class and each has loss log(1 + exp(-2)) ≈ 0.1269. The returned scalar is their mean.",
        },
        {
            "title": "Stable with very large logits",
            "input": "logits = torch.tensor([[1000., 0.]])\ntargets = torch.tensor([0])\ncross_entropy_loss(logits, targets)",
            "output": "tensor(0.)  # approximately",
            "explanation": "The first class has probability extremely close to one. A stable logsumexp calculation stays finite even though directly computing exp(1000) would overflow.",
        },
    ],
    "hint": "log_probs = logits - logsumexp(logits, dim=-1, keepdim=True). Loss = -log_probs[arange(B), targets].mean(). Subtract max for stability (logsumexp handles this).",
    "tests": [
        {
            "name": "Matches F.cross_entropy",
            "code": "\nimport torch\ntorch.manual_seed(0)\nlogits = torch.randn(4, 10)\ntargets = torch.randint(0, 10, (4,))\nout = {fn}(logits, targets)\nref = torch.nn.functional.cross_entropy(logits, targets)\nassert torch.allclose(out, ref, atol=1e-5), f'Mismatch: {out.item():.4f} vs {ref.item():.4f}'\n"
        },
        {
            "name": "Numerical stability",
            "code": "\nimport torch\nlogits = torch.tensor([[1000., 0., 0.], [0., 1000., 0.]])\ntargets = torch.tensor([0, 1])\nout = {fn}(logits, targets)\nassert not torch.isnan(out), 'NaN with large logits'\nassert not torch.isinf(out), 'Inf with large logits'\nassert out.item() < 0.01, 'Should be ~0 for confident correct predictions'\n"
        },
        {
            "name": "Scalar output",
            "code": "\nimport torch\nout = {fn}(torch.randn(8, 5), torch.randint(0, 5, (8,)))\nassert out.dim() == 0, 'Loss must be a scalar'\n"
        },
        {
            "name": "Gradient flow",
            "code": "\nimport torch\nlogits = torch.randn(8, 5, requires_grad=True)\ntargets = torch.randint(0, 5, (8,))\n{fn}(logits, targets).backward()\nassert logits.grad is not None, 'logits.grad is None'\n"
        },
        {
            "name": "Uniform logits have known loss",
            "code": "\nimport math, torch\nlogits = torch.zeros(3, 7, dtype=torch.float64)\ntargets = torch.tensor([0, 3, 6], dtype=torch.long)\nout = {fn}(logits, targets)\nassert out.dtype == torch.float64, f'Expected float64, got {out.dtype}'\nassert abs(out.item() - math.log(7)) < 1e-12, f'Expected log(7), got {out.item()}'\n"
        },
        {
            "name": "Extreme wrong predictions remain finite",
            "code": "\nimport torch\nlogits = torch.tensor([[10000., -10000., 0.], [-9000., 9000., 0.]])\ntargets = torch.tensor([1, 0])\nout = {fn}(logits, targets)\nref = torch.nn.functional.cross_entropy(logits, targets)\nassert torch.isfinite(out), f'Loss must be finite, got {out}'\nassert torch.allclose(out, ref, atol=1e-3, rtol=1e-6), f'{out.item()} vs {ref.item()}'\n"
        },
        {
            "name": "Gradient values and row sums",
            "code": "\nimport torch\ntorch.manual_seed(14)\nlogits = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)\ntargets = torch.tensor([0, 3, 1, 1, 2])\nlogits_ref = logits.detach().clone().requires_grad_(True)\n{fn}(logits, targets).backward()\ntorch.nn.functional.cross_entropy(logits_ref, targets).backward()\nassert torch.allclose(logits.grad, logits_ref.grad, atol=1e-10, rtol=1e-10), 'Gradient values differ from PyTorch'\nassert torch.allclose(logits.grad.sum(dim=1), torch.zeros(5, dtype=torch.float64), atol=1e-12), 'Each row gradient should sum to zero'\n"
        }
    ]
}
