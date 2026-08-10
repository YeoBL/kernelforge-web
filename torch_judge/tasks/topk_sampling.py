"""Top-k / Top-p Sampling task."""

TASK = {
    "title": "Top-k / Top-p Sampling",
    "difficulty": "Medium",
    "function_name": "sample_top_k_top_p",
    "explanation": """
Sampling turns a language model's scores into one next-token choice. Temperature
controls how sharp the distribution is, while top-k and top-p remove unlikely
tokens before sampling.

Implement `sample_top_k_top_p(logits, top_k=0, top_p=1.0, temperature=1.0)`.

**Inputs**
- `logits`: a 1-D floating-point `torch.Tensor` of shape `(V,)`, where `V` is
  the vocabulary size. Values are unnormalized scores; they are not probabilities.
- `top_k`: a non-negative Python `int`. `0` disables top-k filtering; otherwise
  only the `top_k` largest scores may be sampled.
- `top_p`: a Python `float` in `(0, 1]`. `1.0` disables nucleus filtering;
  otherwise keep the most likely prefix whose cumulative probability reaches
  `top_p`.
- `temperature`: a positive Python `float`. Divide logits by this value before
  filtering. Smaller values make high-scoring tokens more likely.

**Output**
- A Python `int` in `[0, V)` containing the sampled token index.

Do not modify `logits` in place. Apply temperature, then top-k, then top-p, and
finally sample once from the filtered softmax distribution. For example, with
`logits=[1, 5, 2]` and `top_k=1`, the answer is always index `1`.
""".strip(),
    "hint": "Work on a filtered copy of the temperature-scaled logits, mask discarded entries with -inf, then sample from softmax.",
    "hints": [
        "Start with the mental model: temperature changes the probabilities, while top-k and top-p decide which token indices remain eligible. Keep a separate filtered tensor so the caller's logits are unchanged.",
        "For top-k, `torch.topk` can find the k-th largest score. Values below that threshold can be replaced by `-torch.inf` before softmax.",
        "For top-p, sort logits descending, softmax the sorted values, and compute their cumulative sum. Shift the cutoff mask right by one position so the first token that crosses `top_p` is still kept.",
        "After masking in sorted order, scatter the scores back to their original indices. Then use `torch.multinomial(torch.softmax(...), 1).item()`. Common mistakes are mutating the input and applying top-p to unsorted probabilities.",
    ],
    "examples": [
        {
            "title": "Top-k=1 becomes greedy decoding",
            "input": "`logits = tensor([1.0, 5.0, 2.0])`, `top_k=1`, `top_p=1.0`, `temperature=1.0`",
            "output": "`1`",
            "explanation": "Only the largest logit survives top-k filtering. Its token index is 1, so sampling must return 1.",
        },
        {
            "title": "Top-p limits the possible tokens",
            "input": "`logits = log(tensor([0.50, 0.30, 0.15, 0.05]))`, `top_p=0.70`, `top_k=0`",
            "output": "Either `0` or `1`; indices `2` and `3` must never be returned.",
            "explanation": "The two most likely tokens form the retained nucleus. Sampling remains random within that retained set.",
        },
        {
            "title": "Temperature changes likelihood, not vocabulary indices",
            "input": "`logits = tensor([0.0, 1.0])` with no top-k/top-p filtering; compare `temperature=0.2` and `temperature=5.0`",
            "output": "Both calls return `0` or `1`, but temperature 0.2 returns `1` much more often over repeated samples.",
            "explanation": "Dividing by a small temperature widens the score gap before softmax; a large temperature flattens it.",
        },
    ],
    "tests": [
        {
            "name": "Top-k=1 returns argmax without mutating input",
            "code": """
import torch
logits = torch.tensor([1.0, 5.0, 2.0, 0.5])
original = logits.clone()
for seed in range(8):
    torch.manual_seed(seed)
    result = {fn}(logits, top_k=1)
    assert result == 1, f'top_k=1 should return index 1, got {result}'
assert torch.equal(logits, original), 'The input logits must not be modified in place'
""",
        },
        {
            "name": "Top-k support and seeded determinism",
            "code": """
import torch
logits = torch.tensor([4.0, 3.0, 2.0, 1.0, 0.0])
torch.manual_seed(1234)
first = [{fn}(logits, top_k=2) for _ in range(40)]
torch.manual_seed(1234)
second = [{fn}(logits, top_k=2) for _ in range(40)]
assert first == second, 'Sampling should respect torch.manual_seed'
assert set(first) <= {0, 1}, f'top_k=2 allowed filtered tokens: {set(first)}'
assert set(first) == {0, 1}, 'Both retained tokens should remain sampleable'
""",
        },
        {
            "name": "Top-p keeps only the nucleus",
            "code": """
import torch
logits = torch.log(torch.tensor([0.50, 0.30, 0.15, 0.05]))
torch.manual_seed(7)
samples = [{fn}(logits, top_p=0.70) for _ in range(80)]
assert set(samples) <= {0, 1}, f'top_p=0.70 should filter indices 2 and 3, got {set(samples)}'
assert set(samples) == {0, 1}, 'The retained nucleus should contain both indices 0 and 1'
""",
        },
        {
            "name": "Temperature changes concentration",
            "code": """
import torch
logits = torch.tensor([0.0, 1.0])
torch.manual_seed(99)
low_temp_argmax = sum({fn}(logits, temperature=0.20) == 1 for _ in range(400))
torch.manual_seed(99)
high_temp_argmax = sum({fn}(logits, temperature=5.0) == 1 for _ in range(400))
assert low_temp_argmax > high_temp_argmax + 120, (
    f'Lower temperature should concentrate samples: low={low_temp_argmax}, high={high_temp_argmax}'
)
""",
        },
        {
            "name": "No filtering leaves every token reachable",
            "code": """
import torch
logits = torch.zeros(5)
torch.manual_seed(2025)
seen = {{fn}(logits) for _ in range(100)}
assert seen == set(range(5)), f'With equal logits and no filtering, all tokens should be reachable; saw {seen}'
""",
        },
        {
            "name": "Combined filters return a Python index in range",
            "code": """
import torch
torch.manual_seed(314)
logits = torch.linspace(-20.0, 20.0, 101)
for _ in range(30):
    token = {fn}(logits, top_k=12, top_p=0.85, temperature=0.7)
    assert isinstance(token, int), f'Expected a Python int, got {type(token).__name__}'
    assert 0 <= token < logits.numel(), f'Token {token} is outside the vocabulary'
""",
        },
    ],
}
