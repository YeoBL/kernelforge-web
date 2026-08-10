"""Embedding Layer task."""

TASK = {
    "title": "Embedding Layer",
    "difficulty": "Easy",
    "function_name": "MyEmbedding",
    "hint": "An embedding is a learnable lookup table: store one vector per integer ID, then index that table in `forward`.",
    "hints": [
        "Create a table with shape `(num_embeddings, embedding_dim)`. Row `i` is the learnable vector for ID `i`.",
        "Wrap the table in `nn.Parameter`, otherwise PyTorch will not expose it through `module.parameters()` or optimize it.",
        "If `indices` has shape `(batch, sequence)`, ordinary advanced indexing `weight[indices]` produces `(batch, sequence, embedding_dim)` automatically.",
        "Repeated IDs should return repeated rows. During backpropagation PyTorch adds all gradient contributions into the corresponding row of `weight.grad`.",
    ],
    "explanation": """
### What an embedding layer does

Models cannot directly learn from token IDs such as `0`, `7`, or `42`: those integers are labels, not meaningful magnitudes. An embedding layer is a learnable table that replaces every ID with a dense vector. Similar items can acquire similar vectors during training.

Implement `MyEmbedding(nn.Module)` with:

- `__init__(num_embeddings: int, embedding_dim: int)`: create `self.weight` as an `nn.Parameter` of shape `(num_embeddings, embedding_dim)`. `num_embeddings` is the vocabulary/table size; `embedding_dim` is the number of learned features per ID.
- `forward(indices: torch.Tensor) -> torch.Tensor`: `indices` is an integer (`torch.long`) tensor containing values from `0` through `num_embeddings - 1`, with any shape `S`.
- The output is floating point, uses `self.weight`'s dtype and device, and has shape `(*S, embedding_dim)`. Its value at an index is exactly that row of `self.weight`.

For a table of shape `(5, 3)`, input IDs `[[2, 0], [2, 4]]` have shape `(2, 2)` and produce an output of shape `(2, 2, 3)`. Both occurrences of ID `2` return `weight[2]` and both contribute to that row's gradient.
""",
    "examples": [
        {
            "title": "Looking up individual IDs",
            "input": "emb = MyEmbedding(num_embeddings=4, embedding_dim=2)\nwith torch.no_grad():\n    emb.weight.copy_(torch.tensor([[1., 0.], [0., 1.], [2., 3.], [-1., 2.]]))\nemb(torch.tensor([2, 0]))",
            "output": "tensor([[2., 3.],\n        [1., 0.]], grad_fn=<IndexBackward0>)",
            "explanation": "ID 2 selects row 2 and ID 0 selects row 0. IDs are row labels; their numeric distance is not used in the lookup.",
        },
        {
            "title": "A batch of token sequences",
            "input": "emb = MyEmbedding(num_embeddings=10, embedding_dim=4)\nids = torch.tensor([[1, 5, 2], [3, 3, 0]])  # shape (2, 3)\nout = emb(ids)\nout.shape",
            "output": "torch.Size([2, 3, 4])",
            "explanation": "The input has two sequences of three IDs. Each scalar ID becomes a length-4 vector, so one embedding dimension is appended to the input shape.",
        },
        {
            "title": "Repeated IDs share and accumulate gradients",
            "input": "emb = MyEmbedding(num_embeddings=4, embedding_dim=2)\nemb(torch.tensor([1, 1, 1])).sum().backward()\nemb.weight.grad",
            "output": "tensor([[0., 0.],\n        [3., 3.],\n        [0., 0.],\n        [0., 0.]])",
            "explanation": "Row 1 was used three times, so three gradients of [1, 1] add into that one shared row. Unused rows receive zero gradient.",
        },
    ],
    "tests": [
        {
            "name": "Weight shape",
            "code": "\nimport torch, torch.nn as nn\nemb = {fn}(100, 32)\nassert isinstance(emb, nn.Module), 'Must inherit from nn.Module'\nassert hasattr(emb, 'weight'), 'Need self.weight'\nassert emb.weight.shape == (100, 32), f'Weight shape: {emb.weight.shape}'\nassert emb.weight.requires_grad, 'weight must require grad'\n"
        },
        {
            "name": "Lookup correctness",
            "code": "\nimport torch\nemb = {fn}(10, 4)\nidx = torch.tensor([0, 3, 7])\nout = emb(idx)\nassert out.shape == (3, 4), f'Output shape: {out.shape}'\nassert torch.equal(out[0], emb.weight[0]), 'Mismatch at index 0'\nassert torch.equal(out[1], emb.weight[3]), 'Mismatch at index 3'\n"
        },
        {
            "name": "Batch of indices",
            "code": "\nimport torch\nemb = {fn}(20, 8)\nidx = torch.tensor([[1, 2], [3, 4]])\nout = emb(idx)\nassert out.shape == (2, 2, 8), f'Batch output shape: {out.shape}'\n"
        },
        {
            "name": "Gradient flow",
            "code": "\nimport torch\nemb = {fn}(10, 4)\nout = emb(torch.tensor([2, 5]))\nout.sum().backward()\nassert emb.weight.grad is not None, 'weight.grad is None'\nassert emb.weight.grad[2].abs().sum() > 0, 'Grad at used index should be non-zero'\nassert emb.weight.grad[0].abs().sum() == 0, 'Grad at unused index should be zero'\n"
        },
        {
            "name": "Exact lookup with repeated IDs",
            "code": """
import torch
emb = {fn}(5, 3)
with torch.no_grad():
    emb.weight.copy_(torch.arange(15, dtype=emb.weight.dtype).reshape(5, 3))
idx = torch.tensor([[2, 0], [2, 4]], dtype=torch.long)
out = emb(idx)
expected = emb.weight.detach()[idx]
assert torch.equal(out, expected), f'Lookup mismatch: {out} vs {expected}'
assert torch.equal(out[0, 0], out[1, 0]), 'Repeated ID 2 must return the same row'
""",
        },
        {
            "name": "Scalar and higher-rank index shapes",
            "code": """
import torch
emb = {fn}(7, 4)
scalar_out = emb(torch.tensor(3, dtype=torch.long))
cube_out = emb(torch.zeros(2, 3, 5, dtype=torch.long))
assert scalar_out.shape == (4,), f'Scalar ID should produce (4,), got {scalar_out.shape}'
assert cube_out.shape == (2, 3, 5, 4), f'Expected (2,3,5,4), got {cube_out.shape}'
assert scalar_out.dtype == emb.weight.dtype, 'Output dtype must match weight dtype'
""",
        },
        {
            "name": "Repeated IDs accumulate gradients",
            "code": """
import torch
emb = {fn}(6, 3)
idx = torch.tensor([2, 2, 2, 5], dtype=torch.long)
emb(idx).sum().backward()
expected = torch.zeros_like(emb.weight)
expected[2] = 3
expected[5] = 1
assert torch.equal(emb.weight.grad, expected), f'Unexpected accumulated gradient: {emb.weight.grad}'
""",
        }
    ]
}
