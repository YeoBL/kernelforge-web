"""Speculative Decoding task."""

TASK = {
    "title": "Speculative Decoding",
    "difficulty": "Hard",
    "function_name": "speculative_decode",
    "explanation": """
Speculative decoding lets a small draft model propose several tokens, then uses a
larger target model to accept or correct those proposals. This exercise implements
only that accept/reject step; it does not run either model.

Implement `speculative_decode(target_probs, draft_probs, draft_tokens)`.

**Inputs**
- `target_probs`: floating-point `torch.Tensor` of shape `(K, V)`. Row `i` is
  the target model's normalized probability distribution at draft position `i`.
- `draft_probs`: floating-point tensor of the same shape `(K, V)`, containing
  the draft model's normalized distributions.
- `draft_tokens`: integer tensor of shape `(K,)`. `draft_tokens[i]` is the token
  proposed from `draft_probs[i]`, and every value lies in `[0, V)`.

**Output**
- A Python `list[int]` with length from `1` through `K` (or an empty list when
  `K == 0`). It contains accepted draft tokens in order. At the first rejection,
  append one replacement sampled from the correction distribution and stop.

At position `i`, accept proposed token `t` with probability
`min(1, target_probs[i,t] / draft_probs[i,t])`. On rejection, construct
`clamp(target_probs[i] - draft_probs[i], min=0)`, normalize it, sample one
replacement, append it, and return. Do not mutate any input tensor.
""".strip(),
    "hint": "Walk left-to-right, applying the target/draft acceptance ratio; on the first rejection, sample once from normalized clamp(target - draft, min=0) and return.",
    "hints": [
        "Think of each draft token as a proposal. If the target model likes that exact token at least as much as the draft model, its acceptance probability is 1.",
        "For row `i`, gather `t = int(draft_tokens[i])` and compute `accept_prob = min(1, target_probs[i, t] / draft_probs[i, t])`. Compare one `torch.rand` draw with that scalar.",
        "After a rejection, the replacement distribution is not simply the target row. Use `torch.clamp(target_probs[i] - draft_probs[i], min=0)`, divide by its sum, and sample with `torch.multinomial`.",
        "Return immediately after appending the replacement. Convert appended tensor scalars to Python ints with `.item()`, and avoid in-place changes to the probability tensors.",
    ],
    "examples": [
        {
            "title": "A perfect draft is fully accepted",
            "input": "`target_probs == draft_probs` for three rows and `draft_tokens = tensor([2, 0, 1])`",
            "output": "`[2, 0, 1]`",
            "explanation": "Every target/draft ratio is 1, so every proposed token is accepted with probability 1.",
        },
        {
            "title": "Guaranteed rejection and correction",
            "input": "`target_probs=[[0, 1, 0]]`, `draft_probs=[[1, 0, 0]]`, `draft_tokens=[0]`",
            "output": "`[1]`",
            "explanation": "Draft token 0 has acceptance probability 0. The positive part of target minus draft puts all correction mass on token 1.",
        },
        {
            "title": "Accepted prefix followed by one replacement",
            "input": "The first proposal has acceptance probability 1; the second has probability 0 and its correction distribution selects token 4.",
            "output": "`[first_draft_token, 4]`",
            "explanation": "Accepted tokens stay in order. The algorithm appends exactly one correction at the first rejection and stops without checking later draft positions.",
        },
    ],
    "tests": [
        {
            "name": "Identical target and draft accept every token",
            "code": """
import torch
torch.manual_seed(0)
probs = torch.softmax(torch.randn(5, 9), dim=-1)
tokens = torch.tensor([2, 5, 1, 8, 0])
result = {fn}(probs, probs, tokens)
assert result == tokens.tolist(), f'Identical distributions should accept all drafts, got {result}'
assert all(isinstance(token, int) for token in result), 'Return Python ints, not scalar tensors'
""",
        },
        {
            "name": "Guaranteed rejection uses correction distribution",
            "code": """
import torch
target = torch.tensor([[0.0, 1.0, 0.0]])
draft = torch.tensor([[1.0, 0.0, 0.0]])
tokens = torch.tensor([0])
for seed in range(10):
    torch.manual_seed(seed)
    result = {fn}(target, draft, tokens)
    assert result == [1], f'The correction distribution has all mass on token 1, got {result}'
""",
        },
        {
            "name": "Accepted prefix is kept before first correction",
            "code": """
import torch
target = torch.tensor([[0.7, 0.3, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
draft = torch.tensor([[0.7, 0.3, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
tokens = torch.tensor([0, 1, 0])
torch.manual_seed(4)
result = {fn}(target, draft, tokens)
assert result == [0, 2], f'Expected one accepted token followed by correction token 2, got {result}'
""",
        },
        {
            "name": "Acceptance probability follows target/draft ratio",
            "code": """
import torch
target = torch.tensor([[0.2, 0.8]])
draft = torch.tensor([[0.8, 0.2]])
tokens = torch.tensor([0])
torch.manual_seed(123)
accepted_count = sum({fn}(target, draft, tokens)[0] == 0 for _ in range(400))
assert 70 <= accepted_count <= 130, (
    f'Acceptance ratio is 0.2/0.8 = 0.25, but accepted {accepted_count}/400 proposals'
)
""",
        },
        {
            "name": "Seeded output is reproducible and inputs stay unchanged",
            "code": """
import torch
target = torch.tensor([[0.4, 0.6], [0.9, 0.1], [0.3, 0.7]])
draft = torch.tensor([[0.8, 0.2], [0.2, 0.8], [0.5, 0.5]])
tokens = torch.tensor([0, 1, 0])
target_before, draft_before, tokens_before = target.clone(), draft.clone(), tokens.clone()
torch.manual_seed(2026)
first = {fn}(target, draft, tokens)
torch.manual_seed(2026)
second = {fn}(target, draft, tokens)
assert first == second, 'The function should use PyTorch RNG and respect torch.manual_seed'
assert torch.equal(target, target_before) and torch.equal(draft, draft_before), 'Probability inputs were modified'
assert torch.equal(tokens, tokens_before), 'draft_tokens was modified'
""",
        },
        {
            "name": "Empty draft returns an empty list",
            "code": """
import torch
target = torch.empty((0, 4))
draft = torch.empty((0, 4))
tokens = torch.empty((0,), dtype=torch.long)
result = {fn}(target, draft, tokens)
assert result == [], f'K=0 should produce an empty list, got {result}'
""",
        },
    ],
}
