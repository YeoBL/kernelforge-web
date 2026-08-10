"""Optional correctness runtimes for KernelForge GPU-track solutions.

Runtime adapters are loaded lazily.  In particular, importing the native CUDA
checker in the small Modal image must not also import local-only NumPy, JAX, or
PyTorch compatibility runtimes.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_LAZY_EXPORTS = {
    "JAX_COMPAT_RUNTIME": (".tensor_jax", "JAX_COMPAT_RUNTIME"),
    "execute_jax_compat_code": (".tensor_jax", "execute_jax_compat_code"),
    "PYTORCH_RUNTIME": (".tensor_pytorch", "PYTORCH_RUNTIME"),
    "execute_pytorch_code": (".tensor_pytorch", "execute_pytorch_code"),
    "execute_runtime": (".registry", "execute_runtime"),
    "runtime_capabilities": (".registry", "runtime_capabilities"),
    "starter_for": (".registry", "starter_for"),
    "variant_for": (".registry", "variant_for"),
}


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute_name = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(name) from error
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value

__all__ = [
    "JAX_COMPAT_RUNTIME",
    "PYTORCH_RUNTIME",
    "execute_jax_compat_code",
    "execute_pytorch_code",
    "execute_runtime",
    "runtime_capabilities",
    "starter_for",
    "variant_for",
]
