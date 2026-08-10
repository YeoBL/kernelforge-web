"""Real JAX/XLA correctness runtime used by the isolated Modal GPU worker."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .tensor_common import RuntimeDescriptor, execute_tensor_code


class JaxNativeAdapter:
    allowed_imports = frozenset({"jax", "jax.numpy", "numpy", "math"})

    def __init__(self) -> None:
        devices = jax.devices("gpu")
        if not devices:
            raise RuntimeError("JAX did not detect a GPU device.")
        self.device = devices[0]
        self.descriptor = RuntimeDescriptor(
            id="jax",
            label="JAX",
            implementation=f"JAX {jax.__version__} with XLA",
            available=True,
            accelerated=True,
            device=str(self.device),
            limitations=(
                "Correctness workloads use the shared deterministic KernelForge fixtures.",
                "Reported case time is not a standalone kernel benchmark.",
            ),
        )

    def namespace(self) -> dict[str, Any]:
        return {"jax": jax, "jnp": jnp, "np": np}

    def import_module(
        self,
        name: str,
        globals_: Mapping[str, Any] | None,
        locals_: Mapping[str, Any] | None,
        fromlist: Sequence[str],
        level: int,
    ) -> Any:
        if level or name not in self.allowed_imports:
            raise ImportError(f"Import '{name}' is unavailable in the JAX runtime")
        if name == "math":
            import math

            return math
        if name == "numpy":
            return np
        if name == "jax.numpy":
            return jnp if fromlist else jax
        return jax

    def tensor(self, values: list[Any]) -> Any:
        return jax.device_put(jnp.asarray(values), self.device)

    def values(self, value: Any) -> list[Any]:
        return np.asarray(jax.device_get(value)).reshape(-1).tolist()

    def synchronize(self) -> None:
        # Outputs are explicitly synchronized by device_get() in values().
        return None


def execute_jax_code(code: str, cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return execute_tensor_code(code, cases, JaxNativeAdapter())


__all__ = ["JaxNativeAdapter", "execute_jax_code"]
