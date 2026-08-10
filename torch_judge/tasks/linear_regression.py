"""Linear Regression Three Ways task."""

TASK = {
    "title": "Linear Regression",
    "difficulty": "Medium",
    "function_name": "LinearRegression",
    "explanation": r"""
Linear regression fits a straight-line model to numeric data. With `N` examples
and `D` features per example, it predicts

`prediction = X @ w + b`,

where `w` contains one learned weight per feature and `b` is one scalar bias.
This exercise implements the same model three ways so you can connect linear
algebra, manual optimization, and PyTorch autograd.

### Signature

```python
class LinearRegression:
    def closed_form(self, X: Tensor, y: Tensor) -> tuple[Tensor, Tensor]: ...
    def gradient_descent(
        self, X: Tensor, y: Tensor, lr: float = 0.01, steps: int = 1000
    ) -> tuple[Tensor, Tensor]: ...
    def nn_linear(
        self, X: Tensor, y: Tensor, lr: float = 0.01, steps: int = 1000
    ) -> tuple[Tensor, Tensor]: ...
```

### Inputs and outputs

- `X`: floating-point tensor of shape `(N, D)`. Row `i` is one example and
  column `j` is one feature. `N > 0` and `D > 0`.
- `y`: floating-point tensor of shape `(N,)`, with the same dtype and device as
  `X`. `y[i]` is the target for row `X[i]`.
- `lr`: positive Python float learning rate for the iterative methods.
- `steps`: non-negative Python integer number of updates.
- Every method returns `(w, b)`: `w` is a detached tensor of shape `(D,)` and
  `b` is a detached scalar tensor of shape `()`. Preserve `X`'s floating dtype
  and device.

### Required behavior

1. `closed_form` must solve least squares without iterative optimization. Append
   a column of ones to `X` so the final coefficient represents the bias. Prefer
   `torch.linalg.lstsq`, which is safer than explicitly inverting `X.T @ X` and
   works even when columns are redundant.
2. `gradient_descent` must initialize `w` and `b` to zero and manually calculate
   the mean-squared-error gradients; do not use autograd.
3. `nn_linear` must create `nn.Linear(D, 1)`, train it using autograd and an
   optimizer, then return its weight and bias in the required shapes.

Example: with `X.shape == (100, 3)`, all methods return `w.shape == (3,)` and
`b.shape == ()`. The prediction vector `X @ w + b` has shape `(100,)`.
Do not use NumPy or scikit-learn.
""",
    "examples": [
        {
            "title": "Fit a line with one feature",
            "input": "X = tensor([[0.0], [1.0], [2.0]])  # shape (3, 1)\ny = tensor([1.0, 3.0, 5.0])\nw, b = model.closed_form(X, y)",
            "output": "w = tensor([2.0])  # shape (1,)\nb = tensor(1.0)    # shape ()",
            "explanation": "The targets follow y = 2*x + 1 exactly, so the fitted weight is 2 and the scalar bias is 1.",
        },
        {
            "title": "Redundant features still give correct predictions",
            "input": "X = tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])\ny = tensor([3.0, 5.0, 7.0])\nw, b = model.closed_form(X, y)",
            "output": "X @ w + b = tensor([3.0, 5.0, 7.0])\n# One minimum-norm solution is w ≈ [1.0, 1.0], b ≈ 1.0",
            "explanation": "The two feature columns are identical, so individual weights are not uniquely identifiable. A least-squares solver should still return coefficients whose predictions match every target.",
        },
        {
            "title": "All methods share the same output contract",
            "input": "X.shape == (100, 3)\ny.shape == (100,)\nw, b = model.nn_linear(X, y, lr=0.05, steps=1000)",
            "output": "w.shape == (3,)\nb.shape == ()\n(X @ w + b).shape == (100,)",
            "explanation": "Regardless of whether the parameters come from least squares, manual gradient descent, or nn.Linear, there is one weight per feature and one scalar bias.",
        },
    ],
    "hint": "Each method fits the same equation `X @ w + b`; pay close attention to the bias column, MSE gradients, and returned tensor shapes.",
    "hints": [
        "Start with the shape contract: `(N, D) @ (D,) + scalar -> (N,)`. Every method must return exactly `(D,)` and `()`.",
        "Closed form: append `X.new_ones((N, 1))` to make `(N, D+1)`, then use `torch.linalg.lstsq(X_aug, y).solution`. Split the last coefficient off as `b`.",
        "Manual gradient descent: from zero parameters, repeatedly compute `error = X @ w + b - y`, then `grad_w = (2/N) * X.T @ error` and `grad_b = (2/N) * error.sum()`.",
        "For the PyTorch method, construct `nn.Linear(D, 1)` with `X`'s dtype/device, squeeze only its final size-1 output dimension, and use the normal `zero_grad → forward → backward → step` loop.",
        "Return detached parameters. Use `new_zeros`/`new_ones` or explicit `dtype=` and `device=` so float64 or accelerator inputs do not cause mismatches.",
    ],
    "tests": [
        {
            "name": "Closed form recovers exact weights and shapes",
            "code": r"""
import torch
X = torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [-1.0, 2.0]])
true_w = torch.tensor([2.0, -3.0])
y = X @ true_w + 1.5
w, b = {fn}().closed_form(X, y)
assert w.shape == (2,), f'expected w shape (2,), got {tuple(w.shape)}'
assert b.shape == (), f'expected scalar b, got {tuple(b.shape)}'
assert torch.allclose(w, true_w, atol=1e-5), f'{w} vs {true_w}'
assert torch.allclose(b, torch.tensor(1.5), atol=1e-5), b
""",
        },
        {
            "name": "Closed form handles rank-deficient features",
            "code": r"""
import torch
# The second feature duplicates the first, so individual weights are not unique.
X = torch.tensor([[-2.0, -2.0], [-1.0, -1.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
y = 4.0 * X[:, 0] - 2.0
w, b = {fn}().closed_form(X, y)
prediction = X @ w + b
assert w.dtype == X.dtype and b.dtype == X.dtype
assert torch.allclose(prediction, y, atol=1e-10), f'max residual {(prediction-y).abs().max()}'
assert not w.requires_grad and not b.requires_grad
""",
        },
        {
            "name": "Manual gradient descent converges without autograd",
            "code": r"""
import torch
torch.manual_seed(12)
X = torch.randn(80, 3, dtype=torch.float64, requires_grad=True)
true_w = torch.tensor([1.5, -0.75, 2.0], dtype=torch.float64)
y = (X.detach() @ true_w - 0.4).requires_grad_()
w, b = {fn}().gradient_descent(X, y, lr=0.05, steps=1200)
assert w.dtype == torch.float64 and b.dtype == torch.float64
assert not w.requires_grad and not b.requires_grad, 'manual method must not build an autograd graph'
assert X.grad is None and y.grad is None, 'manual method must not call backward'
assert torch.allclose(w, true_w, atol=2e-3), f'{w} vs {true_w}'
assert abs(b.item() + 0.4) < 2e-3, b
""",
        },
        {
            "name": "Zero gradient-descent steps preserve initialization",
            "code": r"""
import torch
X = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64)
y = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64)
w, b = {fn}().gradient_descent(X, y, steps=0)
assert torch.equal(w, torch.zeros(1, dtype=torch.float64)), w
assert torch.equal(b, torch.tensor(0.0, dtype=torch.float64)), b
""",
        },
        {
            "name": "nn.Linear approach converges and returns detached tensors",
            "code": r"""
import torch
torch.manual_seed(21)
X = torch.randn(96, 2, dtype=torch.float64)
true_w = torch.tensor([-1.25, 0.8], dtype=torch.float64)
y = X @ true_w + 2.25
w, b = {fn}().nn_linear(X, y, lr=0.05, steps=1000)
assert w.shape == (2,) and b.shape == ()
assert w.dtype == torch.float64 and b.dtype == torch.float64
assert not w.requires_grad and not b.requires_grad
assert torch.allclose(w, true_w, atol=2e-2), f'{w} vs {true_w}'
assert abs(b.item() - 2.25) < 2e-2, b
""",
        },
        {
            "name": "All three methods agree on noisy data",
            "code": r"""
import torch
torch.manual_seed(5)
X = torch.randn(120, 2)
y = X @ torch.tensor([0.7, -1.8]) + 0.6 + 0.03 * torch.randn(120)
model = {fn}()
w_cf, b_cf = model.closed_form(X, y)
w_gd, b_gd = model.gradient_descent(X, y, lr=0.05, steps=1000)
torch.manual_seed(5)
w_nn, b_nn = model.nn_linear(X, y, lr=0.05, steps=1000)
assert torch.allclose(w_cf, w_gd, atol=2e-2) and torch.allclose(w_cf, w_nn, atol=2e-2)
assert torch.allclose(b_cf, b_gd, atol=2e-2) and torch.allclose(b_cf, b_nn, atol=2e-2)
""",
        },
    ],
}
