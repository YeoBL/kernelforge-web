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
        # Keep matrix products in full FP32 precision instead of permitting
        # TF32-style reduced mantissas in XLA/cuBLAS.
        jax.config.update("jax_default_matmul_precision", "highest")
        devices = jax.devices("gpu")
        if not devices:
            raise RuntimeError("JAX did not detect a GPU device.")
        self.device = devices[0]
        self._compiled: dict[tuple[tuple[str, Any], ...], Any] = {}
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
        # JAX defaults Python integers to signed 32-bit values. Preserve the
        # curriculum's full unsigned domain (notably UINT32_MAX in radix sort)
        # without changing the ordinary signed integer fixtures.
        dtype = None
        if values and all(isinstance(value, (int, np.integer)) for value in values):
            low = min(int(value) for value in values)
            high = max(int(value) for value in values)
            if low >= 0 and high > np.iinfo(np.int32).max:
                if high > np.iinfo(np.uint32).max:
                    raise OverflowError("Integer fixture exceeds JAX's supported uint32 domain")
                dtype = jnp.uint32
        return jax.device_put(jnp.asarray(values, dtype=dtype), self.device)

    def values(self, value: Any) -> list[Any]:
        return np.asarray(jax.device_get(value)).reshape(-1).tolist()

    def synchronize(self) -> None:
        # Outputs are explicitly synchronized by device_get() in values().
        return None

    def invoke(
        self,
        solve: Any,
        buffers: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> Any:
        """Compile each shape/configuration as a genuine XLA computation.

        Scalar task parameters control shapes, slices, and Python loop bounds,
        so they must remain static. Closing over a fresh plain-Python mapping
        gives XLA those constants while buffers stay device-valued arguments.
        """

        key = tuple(sorted(params.items()))
        compiled = self._compiled.get(key)
        if compiled is None:
            static_params = dict(params)
            compiled = jax.jit(
                lambda device_buffers: solve(device_buffers, static_params)
            )
            self._compiled[key] = compiled
        return compiled(buffers)


def execute_jax_code(code: str, cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return execute_tensor_code(code, cases, JaxNativeAdapter())


__all__ = ["JaxNativeAdapter", "execute_jax_code"]
