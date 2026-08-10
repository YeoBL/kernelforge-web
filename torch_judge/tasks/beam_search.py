"""Beam Search Decoding task."""

TASK = {
    "title": "Beam Search Decoding",
    "difficulty": "Medium",
    "function_name": "beam_search",
    "explanation": """
Beam search generates a sequence while keeping several promising partial
sequences alive. Unlike greedy decoding, it can recover when the locally best
next token leads to a poor sequence later.

Implement `beam_search(log_prob_fn, start_token, max_len, beam_width, eos_token)`.

**Inputs**
- `log_prob_fn`: a callable. Given a 1-D `torch.long` tensor containing one
  partial sequence with shape `(current_length,)`, it returns a floating-point
  tensor of next-token log-probabilities with shape `(V,)`.
- `start_token`: Python `int` placed at the beginning of every sequence.
- `max_len`: positive Python `int`; the returned sequence may contain at most
  this many tokens, including `start_token`.
- `beam_width`: positive Python `int`; keep at most this many active hypotheses.
- `eos_token`: Python `int` marking end-of-sequence.

**Output**
- A `list[int]` containing the highest-total-log-probability sequence. It starts
  with `start_token`, never grows past `max_len`, and must not be expanded after
  `eos_token` is appended.

Store each hypothesis as `(score, tokens)`, where `score` is the sum of chosen
log-probabilities. At each step, expand unfinished beams, rank all candidates by
total score, and keep the best `beam_width`. For example, with `max_len=1`, the
result is simply `[start_token]` and the callback is never needed.
""".strip(),
    "hint": "Track (cumulative_score, token_list) hypotheses, expand unfinished hypotheses, then prune globally to the best beam_width candidates.",
    "hints": [
        "A beam is just a partial token list plus the sum of its chosen log-probabilities. Initialize one beam with score `0.0` and `[start_token]`.",
        "For every unfinished beam, call `log_prob_fn(torch.tensor(sequence, dtype=torch.long))`. Combine that beam with its best next-token choices and add each token's log-probability to the old score.",
        "Pruning must be global: collect expansions from every active beam, sort by cumulative score, and retain only `beam_width`. A locally second-best token can lead to the globally best completed sequence.",
        "Keep sequences ending in `eos_token` as completed candidates and never call the model on them again. Since `max_len` includes the start token, perform at most `max_len - 1` expansion rounds.",
    ],
    "examples": [
        {
            "title": "No room to generate",
            "input": "`start_token=2`, `max_len=1`, any positive `beam_width`, and any `log_prob_fn`",
            "output": "`[2]`",
            "explanation": "The start token already fills the one-token length budget, so the callback is never called.",
        },
        {
            "title": "Greedy decoding with one beam",
            "input": "`start_token=0`, `beam_width=1`, `eos_token=3`; the callback's highest-scoring next tokens are 1, then 2, then 3",
            "output": "`[0, 1, 2, 3]`",
            "explanation": "With one beam, only the locally best continuation survives at each step. Generation stops as soon as EOS is appended.",
        },
        {
            "title": "A wider beam recovers a better sequence",
            "input": "From `[0]`, token 2 scores -0.5 and token 1 scores -1.0; their eventual EOS scores are -10.0 and 0.0 respectively; `beam_width=2`",
            "output": "`[0, 1, eos_token]` with total score -1.0",
            "explanation": "Beam search keeps both first-step choices. It prefers the globally better total score -1.0 over the initially attractive path's -10.5.",
        },
    ],
    "tests": [
        {
            "name": "Max length includes the start token",
            "code": """
import torch
calls = 0
def should_not_run(tokens):
    global calls
    calls += 1
    return torch.zeros(3)
seq = {fn}(should_not_run, start_token=2, max_len=1, beam_width=2, eos_token=0)
assert seq == [2], f'max_len=1 should return only the start token, got {seq}'
assert calls == 0, 'The model should not be called when no token can be appended'
""",
        },
        {
            "name": "Greedy path when beam width is one",
            "code": """
import torch
def greedy_fn(tokens):
    scores = torch.full((5,), -20.0)
    scores[min(tokens.numel(), 4)] = 0.0
    return scores
seq = {fn}(greedy_fn, start_token=0, max_len=5, beam_width=1, eos_token=4)
assert seq == [0, 1, 2, 3, 4], f'Expected the greedy path, got {seq}'
assert all(isinstance(token, int) for token in seq), 'Return a list of Python ints'
""",
        },
        {
            "name": "Beam search beats a locally greedy choice",
            "code": """
import torch
def tricky(tokens):
    scores = torch.full((6,), -100.0)
    if tokens.numel() == 1:
        scores[1] = -1.0
        scores[2] = -0.5
    elif tokens[-1].item() == 1:
        scores[5] = 0.0
    elif tokens[-1].item() == 2:
        scores[5] = -10.0
    return scores
seq = {fn}(tricky, start_token=0, max_len=5, beam_width=2, eos_token=5)
assert seq == [0, 1, 5], f'Beam search should recover [0, 1, 5], got {seq}'
""",
        },
        {
            "name": "Uses cumulative rather than last-step score",
            "code": """
import torch
def cumulative(tokens):
    scores = torch.full((4,), -100.0)
    if tokens.numel() == 1:
        scores[1] = -0.1
        scores[2] = -0.2
    elif tokens[-1].item() == 1:
        scores[3] = -0.3
    else:
        scores[3] = -0.4
    return scores
seq = {fn}(cumulative, start_token=0, max_len=3, beam_width=2, eos_token=3)
assert seq == [0, 1, 3], f'Expected total score -0.4 to win, got {seq}'
""",
        },
        {
            "name": "Stops immediately after EOS",
            "code": """
import torch
calls = 0
def eos_fn(tokens):
    global calls
    calls += 1
    scores = torch.full((4,), -50.0)
    scores[3] = 0.0
    return scores
seq = {fn}(eos_fn, start_token=0, max_len=20, beam_width=1, eos_token=3)
assert seq == [0, 3], f'Expected immediate EOS, got {seq}'
assert calls == 1, f'A completed beam must not be expanded again; callback ran {calls} times'
""",
        },
        {
            "name": "Beam width larger than vocabulary is handled",
            "code": """
import torch
def tiny_vocab(tokens):
    return torch.tensor([-0.2, -0.1])
seq = {fn}(tiny_vocab, start_token=0, max_len=3, beam_width=5, eos_token=1)
assert seq[0] == 0 and len(seq) <= 3, f'Invalid sequence: {seq}'
assert all(token in (0, 1) for token in seq), f'Token outside the two-token vocabulary: {seq}'
""",
        },
    ],
}
