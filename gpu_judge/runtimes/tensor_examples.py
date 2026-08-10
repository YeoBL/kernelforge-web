"""Representative starter/model snippets for tensor correctness modes."""

PYTORCH_VECTOR_ADD = '''import torch

def solve(buffers, params):
    return {"out": buffers["a"] + buffers["b"]}
'''

PYTORCH_ROW_SOFTMAX = '''import torch

def solve(buffers, params):
    x = buffers["x"].reshape(params["rows"], params["cols"])
    return {"out": torch.softmax(x, dim=1)}
'''

JAX_VECTOR_ADD = '''import jax.numpy as jnp

def solve(buffers, params):
    return {"out": jnp.add(buffers["a"], buffers["b"])}
'''

JAX_MATRIX_MULTIPLY = '''import jax.numpy as jnp

def solve(buffers, params):
    a = buffers["a"].reshape(params["m"], params["k"])
    b = buffers["b"].reshape(params["k"], params["n"])
    return {"out": jnp.matmul(a, b)}
'''
