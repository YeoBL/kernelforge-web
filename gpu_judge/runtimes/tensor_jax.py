"""NumPy-backed compatibility runtime for common JAX array solutions.

JAX is intentionally not a dependency of the local app. This adapter supports
the pure array subset useful for deterministic forward-pass checks and exposes
``jax.numpy`` as NumPy. It must be presented as compatibility mode, not as a
JAX/XLA compiler or accelerator.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .tensor_common import RuntimeDescriptor, execute_tensor_code


def _softmax(x: Any, axis: int = -1) -> np.ndarray:
    values = np.asarray(x)
    shifted = values - np.max(values, axis=axis, keepdims=True)
    numerator = np.exp(shifted)
    return numerator / np.sum(numerator, axis=axis, keepdims=True)


def _log_softmax(x: Any, axis: int = -1) -> np.ndarray:
    values = np.asarray(x)
    high = np.max(values, axis=axis, keepdims=True)
    shifted = values - high
    return shifted - np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))


def _jit(function: Callable[..., Any] | None = None, **_options: Any) -> Any:
    if function is None:
        return lambda inner: inner
    return function


class _JaxFacade(SimpleNamespace):
    """Small module-like object sufficient for normal import statements."""


JAX_FACADE = _JaxFacade(
    numpy=np,
    Array=np.ndarray,
    jit=_jit,
    device_put=np.asarray,
    nn=SimpleNamespace(
        relu=lambda x: np.maximum(x, 0),
        sigmoid=lambda x: 1 / (1 + np.exp(-np.asarray(x))),
        softmax=_softmax,
        log_softmax=_log_softmax,
    ),
    lax=SimpleNamespace(
        stop_gradient=lambda x: x,
        select=lambda pred, on_true, on_false: np.where(pred, on_true, on_false),
    ),
)


class JaxCompatAdapter:
    allowed_imports = frozenset({"jax", "jax.numpy", "numpy", "math"})
    descriptor = RuntimeDescriptor(
        id="jax_compat",
        label="JAX syntax (compatibility)",
        implementation=f"NumPy {np.__version__} compatibility layer",
        available=True,
        accelerated=False,
        device="cpu",
        limitations=(
            "This is not JAX or XLA; jax.numpy operations execute through NumPy on CPU.",
            "jit is a no-op, autodiff/vmap/pmap are unavailable, and immutable-array semantics are only approximated.",
            "Measures deterministic forward correctness only, never kernel performance.",
        ),
    )

    def namespace(self) -> dict[str, Any]:
        return {"jax": JAX_FACADE, "jnp": np, "np": np}

    def import_module(
        self,
        name: str,
        globals_: Mapping[str, Any] | None,
        locals_: Mapping[str, Any] | None,
        fromlist: Sequence[str],
        level: int,
    ) -> Any:
        if level or name not in self.allowed_imports:
            raise ImportError(f"Import '{name}' is unavailable in JAX compatibility mode")
        if name == "math":
            import math

            return math
        if name == "numpy":
            return np
        if name == "jax.numpy":
            return np if fromlist else JAX_FACADE
        return JAX_FACADE

    def tensor(self, values: list[Any]) -> np.ndarray:
        array = np.asarray(values).copy()
        array.flags.writeable = False
        return array

    def values(self, value: Any) -> list[Any]:
        return np.asarray(value).reshape(-1).tolist()

    def synchronize(self) -> None:
        return None


JAX_COMPAT_RUNTIME = JaxCompatAdapter.descriptor


def execute_jax_compat_code(
    code: str,
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return execute_tensor_code(code, cases, JaxCompatAdapter())
