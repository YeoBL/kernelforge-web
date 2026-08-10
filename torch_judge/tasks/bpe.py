"""Byte-Pair Encoding (BPE) task."""

TASK = {
    "title": "Byte-Pair Encoding (BPE)",
    "difficulty": "Hard",
    "function_name": "SimpleBPE",
    "explanation": """
Byte-Pair Encoding learns reusable subword tokens. It starts with individual
characters, repeatedly joins the most frequent neighboring pair, and can then
apply those learned joins to new text. Real tokenizers add byte handling and a
fixed vocabulary; this exercise focuses on the core merge algorithm.

Implement the class `SimpleBPE` with these methods:

**`__init__()`**
- Create `self.merges`, initially an empty `list[tuple[str, str]]`. Its order is
  the order in which pair rules were learned.

**`train(corpus, num_merges)`**
- `corpus`: `list[str]`, with one whitespace-free word per item. Duplicate words
  count multiple times.
- `num_merges`: non-negative Python `int`, the maximum number of merge rules.
- Return `None`. Reset old rules, represent each word as its characters followed
  by the literal end marker `"</w>"`, and repeatedly merge the most frequent
  adjacent pair. Stop early if no adjacent pair remains.

**`encode(text)`**
- `text`: Python `str`, possibly containing multiple whitespace-separated words.
- Return `list[str]`. Split each word into characters plus `"</w>"`, apply every
  learned merge in training order, and concatenate the resulting token lists.

The tokens must reconstruct the non-whitespace input when concatenated after
removing `"</w>"`. For example, if `("a", "b")` and then `("ab", "</w>")`
were learned, `encode("ab")` returns `["ab</w>"]`.
""".strip(),
    "hint": "Represent each word as a tuple of characters plus </w>, count adjacent pairs weighted by word frequency, and apply the winning merge everywhere before the next round.",
    "hints": [
        "Use a dictionary from a symbol tuple to its corpus frequency. Duplicate corpus words should increase the frequency rather than create separate work items.",
        "During each training round, loop over every adjacent pair in every vocabulary tuple and add that word's frequency to the pair count. The largest count determines the next merge.",
        "To apply one pair `(a, b)` to a symbol list, scan left-to-right. When adjacent symbols match, append `a + b` and advance by two; otherwise append one symbol and advance by one.",
        "Reset `self.merges` on every call to `train`. In `encode`, process whitespace-separated words independently and apply merge rules in their learned order; do not relearn or sort them.",
    ],
    "examples": [
        {
            "title": "The initial word representation",
            "input": "The corpus contains the word `low` and `num_merges=0`.",
            "output": "`encode('low')` returns `['l', 'o', 'w', '</w>']`.",
            "explanation": "Before any rules are learned, every character is a token and the end-of-word marker is a separate token.",
        },
        {
            "title": "Applying a learned pair everywhere",
            "input": "After training on repeated `aaaa` with one merge, `self.merges == [('a', 'a')]`; encode `aaaa`.",
            "output": "`['aa', 'aa', '</w>']`",
            "explanation": "The pair rule is applied left-to-right to both non-overlapping occurrences in the word.",
        },
        {
            "title": "Later rules combine earlier subwords",
            "input": "Learn `[('a', 'b'), ('ab', '</w>')]`, then encode `ab cab`.",
            "output": "`['ab</w>', 'c', 'ab</w>']`",
            "explanation": "Rules are applied in learned order and words are processed separately. Removing both end markers and joining the tokens reconstructs `abcab`.",
        },
    ],
    "tests": [
        {
            "name": "Starts empty and learns requested merges",
            "code": """
bpe = {fn}()
assert bpe.merges == [], f'A new tokenizer should have no merges, got {bpe.merges}'
result = bpe.train(['low', 'low', 'low', 'lower', 'newest', 'widest'], num_merges=5)
assert result is None, 'train should update the object and return None'
assert len(bpe.merges) == 5, f'Expected 5 merges, got {len(bpe.merges)}'
assert all(isinstance(pair, tuple) and len(pair) == 2 for pair in bpe.merges), 'Each merge must be a pair tuple'
""",
        },
        {
            "name": "Pair counts include duplicate-word frequency",
            "code": """
bpe = {fn}()
bpe.train(['aaa', 'aaa', 'aaa', 'bbb'], num_merges=1)
assert bpe.merges == [('a', 'a')], f'The frequency-weighted first merge should be (a, a), got {bpe.merges}'
""",
        },
        {
            "name": "Merges all non-overlapping occurrences",
            "code": """
bpe = {fn}()
bpe.train(['aaaa'] * 4, num_merges=1)
assert bpe.merges[0] == ('a', 'a'), f'Unexpected merge: {bpe.merges[0]}'
tokens = bpe.encode('aaaa')
assert tokens == ['aa', 'aa', '</w>'], f'The learned pair should be applied twice, got {tokens}'
""",
        },
        {
            "name": "Encode applies learned rules in order",
            "code": """
bpe = {fn}()
bpe.train(['ab', 'ab', 'ab', 'abc'], num_merges=2)
assert bpe.merges == [('a', 'b'), ('ab', '</w>')], f'Unexpected learned rules: {bpe.merges}'
assert bpe.encode('ab cab') == ['ab</w>', 'c', 'ab</w>'], f'Unexpected encoding: {bpe.encode("ab cab")}'
""",
        },
        {
            "name": "Encoding is lossless across several words",
            "code": """
bpe = {fn}()
bpe.train(['low', 'lower', 'lowest', 'newer'] * 3, num_merges=8)
text = 'low newer unseen'
tokens = bpe.encode(text)
assert isinstance(tokens, list) and all(isinstance(token, str) for token in tokens), 'encode must return list[str]'
reconstructed = ''.join(token.replace('</w>', '') for token in tokens)
assert reconstructed == text.replace(' ', ''), f'Encoding lost characters: {tokens}'
""",
        },
        {
            "name": "Training resets old rules and stops when exhausted",
            "code": """
bpe = {fn}()
bpe.train(['hello'] * 5, num_merges=3)
old_merges = list(bpe.merges)
bpe.train(['x'], num_merges=100)
assert bpe.merges != old_merges, 'A second train call must replace old merge rules'
assert bpe.merges == [('x', '</w>')], f'A one-character word has only one possible merge, got {bpe.merges}'
assert bpe.encode('x') == ['x</w>']
""",
        },
        {
            "name": "Empty corpus and empty text are supported",
            "code": """
bpe = {fn}()
bpe.train([], num_merges=10)
assert bpe.merges == [], f'Empty training data should learn nothing, got {bpe.merges}'
assert bpe.encode('') == [], f'Empty text should encode to [], got {bpe.encode("")}'
""",
        },
    ],
}
