"""KV Cache Attention task."""

TASK = {
    "title": "KV Cache Attention",
    "difficulty": "Hard",
    "function_name": "KVCacheAttention",
    "explanation": r"""
Autoregressive models generate tokens from left to right. A key/value (KV) cache
stores the projected keys and values of earlier tokens, so a decode step only
projects the new token(s) instead of recomputing the whole prefix.

**Constructor contract**

- `d_model` (`int`): token embedding width, divisible by `num_heads`.
- `num_heads` (`int`): attention-head count `H`; `d_k = d_model // H`.
- Inherit from `nn.Module` and create `W_q`, `W_k`, `W_v`, and `W_o` as
  `nn.Linear(d_model, d_model)` layers.

**`forward(x, cache=None)` contract**

- `x`: floating-point tensor `(B, S_new, d_model)` for the newly supplied tokens.
- `cache`: `None` or `(K_past, V_past)`. Each cached tensor has shape
  `(B, H, S_past, d_k)` and matches the module's dtype/device.
- Return `(output, new_cache)`, where `output` is `(B, S_new, d_model)` and
  `new_cache=(K_all, V_all)` contains `(B, H, S_past+S_new, d_k)` tensors.
- Append new K/V along sequence dimension 2. Queries come only from `x`; keys
  and values come from the complete updated cache.
- Apply a causal mask: new query `i` may see every past cached position and new
  positions through `i`, but not later positions in the same call.

Example: prefill four tokens with `x: (1, 4, 32)` and `H=2`; the cache becomes
`(1, 2, 4, 16)`. A later call with two new tokens returns output `(1, 2, 32)`
and cache `(1, 2, 6, 16)`. Within that call, the first new token must not see
the second. Concatenating outputs from chunked calls must match one full causal
forward pass.
""",
    "hint": "Project and reshape new Q/K/V, append K/V to the cache, then build a causal mask offset by the number of cached positions.",
    "hints": [
        "The cache stores projected K and V, not original token embeddings. Its sequence dimension is dimension 2 in `(B, H, S, d_k)` layout.",
        "Project only `x`, reshape each projection to `(B, H, S_new, d_k)`, and concatenate cached K/V before computing scores. Do not add old queries to Q.",
        "If `S_past = S_total - S_new`, new query row `i` may attend through key index `S_past + i`. An upper-triangular boolean mask with diagonal `S_past + 1` gives this offset causal mask.",
        "Compute scaled attention, join the heads, apply `W_o`, and return both output and the complete `(K_all, V_all)` tuple. A common bug is skipping the mask whenever a cache exists; that fails when a call contains more than one new token.",
    ],
    "examples": [
        {
            "title": "Prefill creates the initial cache",
            "input": "attn = KVCacheAttention(d_model=32, num_heads=2)\nx = torch.randn(1, 4, 32)\nout, cache = attn(x)",
            "output": "out.shape == torch.Size([1, 4, 32])\ncache[0].shape == torch.Size([1, 2, 4, 16])\ncache[1].shape == torch.Size([1, 2, 4, 16])",
            "explanation": "Four tokens are projected into two heads of width 16. The prefill output is causal, and projected keys and values for all four positions become the cache.",
        },
        {
            "title": "A decode step appends one position",
            "input": "attn = KVCacheAttention(d_model=32, num_heads=2)\n_, cache = attn(torch.randn(1, 4, 32))\nnew_token = torch.randn(1, 1, 32)\nnew_out, new_cache = attn(new_token, cache=cache)",
            "output": "new_out.shape == torch.Size([1, 1, 32])\nnew_cache[0].shape == torch.Size([1, 2, 5, 16])\nnew_cache[1].shape == torch.Size([1, 2, 5, 16])",
            "explanation": "Only the new token is projected. Its K and V are appended after the four cached positions, while its query attends to the four past positions and itself.",
        },
        {
            "title": "Multiple new tokens need an offset causal mask",
            "input": "attn = KVCacheAttention(d_model=32, num_heads=2)\n_, cache = attn(torch.randn(1, 4, 32))\ntwo_tokens = torch.randn(1, 2, 32)\ntwo_out, cache6 = attn(two_tokens, cache=cache)",
            "output": "two_out.shape == torch.Size([1, 2, 32])\ncache6[0].shape == torch.Size([1, 2, 6, 16])",
            "explanation": "Both new K/V pairs are appended, but the first new query may see only the four cached positions plus itself. It must not see the second new token; the second query may see all six positions.",
        },
    ],
    "tests": [
        {
            "name": "Module, projection, output, and cache contracts",
            "code": """
import torch, torch.nn as nn
for seed, D, H, B, S in [(0, 16, 4, 1, 3), (5, 24, 3, 2, 5)]:
    torch.manual_seed(seed)
    attn = {fn}(d_model=D, num_heads=H)
    assert isinstance(attn, nn.Module), 'KVCacheAttention must inherit from nn.Module'
    for name in ('W_q', 'W_k', 'W_v', 'W_o'):
        layer = getattr(attn, name)
        assert isinstance(layer, nn.Linear), f'{name} must be nn.Linear'
        assert layer.weight.shape == (D, D), f'{name} weight shape is {tuple(layer.weight.shape)}'
    out, cache = attn(torch.randn(B, S, D))
    assert out.shape == (B, S, D), f'Output shape is {tuple(out.shape)}'
    assert isinstance(cache, tuple) and len(cache) == 2, 'Cache must be a (K, V) tuple'
    expected = (B, H, S, D // H)
    assert cache[0].shape == expected and cache[1].shape == expected, f'Expected cache {expected}'
""",
        },
        {
            "name": "Prefill matches explicit causal attention",
            "code": """
import torch, math
torch.manual_seed(11)
B, S, D, H = 2, 6, 16, 4
attn = {fn}(d_model=D, num_heads=H)
x = torch.randn(B, S, D)
out, cache = attn(x)
d_k = D // H
q = attn.W_q(x).reshape(B, S, H, d_k).transpose(1, 2)
k = attn.W_k(x).reshape(B, S, H, d_k).transpose(1, 2)
v = attn.W_v(x).reshape(B, S, H, d_k).transpose(1, 2)
scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
future = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
weights = torch.softmax(scores.masked_fill(future, float('-inf')), dim=-1)
ref = attn.W_o((weights @ v).transpose(1, 2).reshape(B, S, D))
assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), f'Causal prefill max error {(out-ref).abs().max().item():.3g}'
assert torch.equal(cache[0], k) and torch.equal(cache[1], v), 'Cache must contain the projected K and V tensors'
""",
        },
        {
            "name": "Chunked decoding appends cache and matches full forward",
            "code": """
import torch
torch.manual_seed(19)
attn = {fn}(d_model=24, num_heads=3)
x = torch.randn(1, 8, 24)
full, _ = attn(x)
pieces, cache = [], None
start = 0
for width in (3, 2, 1, 2):
    previous = cache
    out, cache = attn(x[:, start:start + width], cache=cache)
    pieces.append(out)
    start += width
    assert cache[0].shape[2] == start and cache[1].shape[2] == start, 'Cache length did not grow correctly'
    if previous is not None:
        old_len = previous[0].shape[2]
        assert torch.equal(cache[0][:, :, :old_len], previous[0]), 'Old K cache entries changed'
        assert torch.equal(cache[1][:, :, :old_len], previous[1]), 'Old V cache entries changed'
chunked = torch.cat(pieces, dim=1)
assert torch.allclose(chunked, full, atol=1e-5, rtol=1e-5), f'Chunked/full max error {(chunked-full).abs().max().item():.3g}'
""",
        },
        {
            "name": "Causality and finite gradient flow",
            "code": """
import torch
torch.manual_seed(27)
attn = {fn}(d_model=16, num_heads=4)
x = torch.randn(2, 5, 16, requires_grad=True)
out, _ = attn(x)
x_changed = x.detach().clone()
x_changed[:, 3:] = 100 * torch.randn_like(x_changed[:, 3:])
changed, _ = attn(x_changed)
assert torch.allclose(out[:, :3].detach(), changed[:, :3], atol=1e-6), 'Future tokens influenced earlier outputs'
out.square().mean().backward()
assert x.grad is not None and torch.isfinite(x.grad).all(), 'Input gradient is missing or non-finite'
params = list(attn.named_parameters())
assert params, 'Module has no registered parameters; did you call super().__init__()?'
for name, param in params:
    assert param.grad is not None, f'{name} did not receive a gradient'
    assert torch.isfinite(param.grad).all(), f'{name} gradient contains NaN or Inf'
""",
        },
        {
            "name": "Decode appends exact projected K and V suffixes",
            "code": """
import torch
torch.manual_seed(37)
B, D, H = 2, 20, 4
attn = {fn}(d_model=D, num_heads=H)
_, cache = attn(torch.randn(B, 3, D))
new_x = torch.randn(B, 2, D)
_, new_cache = attn(new_x, cache=cache)
d_k = D // H
expected_k = attn.W_k(new_x).reshape(B, 2, H, d_k).transpose(1, 2)
expected_v = attn.W_v(new_x).reshape(B, 2, H, d_k).transpose(1, 2)
assert torch.equal(new_cache[0][:, :, :3], cache[0]) and torch.equal(new_cache[1][:, :, :3], cache[1]), 'Cached prefix changed during append'
assert torch.equal(new_cache[0][:, :, 3:], expected_k), 'K suffix is not the projected new keys'
assert torch.equal(new_cache[1][:, :, 3:], expected_v), 'V suffix is not the projected new values'
""",
        },
        {
            "name": "Cached multi-token calls still mask later new tokens",
            "code": """
import torch
torch.manual_seed(43)
attn = {fn}(d_model=16, num_heads=2)
past = torch.randn(1, 4, 16)
new = torch.randn(1, 3, 16)
_, cache = attn(past)
base, _ = attn(new, cache=cache)
changed_new = new.clone()
changed_new[:, 1:] = 100 * torch.randn_like(changed_new[:, 1:])
changed, _ = attn(changed_new, cache=cache)
assert torch.allclose(base[:, :1], changed[:, :1], atol=1e-6, rtol=1e-5), 'First new query attended to later new tokens'
""",
        },
    ],
}
