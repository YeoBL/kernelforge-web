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


def _fori_loop(lower: int, upper: int, body: Callable[[int, Any], Any], value: Any) -> Any:
    state = value
    for index in range(int(lower), int(upper)):
        state = body(index, state)
    return state


def _dynamic_slice_in_dim(
    operand: Any,
    start_index: int,
    slice_size: int,
    *,
    axis: int = 0,
) -> np.ndarray:
    """NumPy equivalent of ``jax.lax.dynamic_slice_in_dim`` for local checks."""

    array = np.asarray(operand)
    slices = [slice(None)] * array.ndim
    start = int(start_index)
    slices[int(axis)] = slice(start, start + int(slice_size))
    return array[tuple(slices)]


def _dynamic_index_in_dim(
    operand: Any,
    index: int,
    *,
    axis: int = 0,
    keepdims: bool = True,
) -> Any:
    array = np.asarray(operand)
    selected = np.take(array, int(index), axis=int(axis))
    return np.expand_dims(selected, axis=int(axis)) if keepdims else selected


def _dynamic_update_index_in_dim(
    operand: Any,
    update: Any,
    index: int,
    *,
    axis: int = 0,
) -> np.ndarray:
    result = np.array(operand, copy=True)
    slices = [slice(None)] * result.ndim
    slices[int(axis)] = int(index)
    result[tuple(slices)] = np.asarray(update)
    return result


def _scan(
    body: Callable[[Any, Any], tuple[Any, Any]],
    initial: Any,
    values: Any,
    *,
    reverse: bool = False,
) -> tuple[Any, np.ndarray]:
    arrays = tuple(np.asarray(item) for item in values) if isinstance(values, tuple) else (np.asarray(values),)
    indices = range(len(arrays[0]) - 1, -1, -1) if reverse else range(len(arrays[0]))
    state = initial
    outputs: list[Any] = []
    for index in indices:
        item = tuple(array[index] for array in arrays)
        if len(item) == 1:
            item = item[0]
        state, output = body(state, item)
        outputs.append(output)
    if reverse:
        outputs.reverse()
    return state, np.stack(outputs, axis=0)


def _while_loop(
    condition: Callable[[Any], Any],
    body: Callable[[Any], Any],
    value: Any,
) -> Any:
    state = value
    while bool(np.asarray(condition(state))):
        state = body(state)
    return state


def _top_k(values: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(values)
    order = np.argsort(-array, axis=-1, kind="stable")[..., : int(k)]
    selected = np.take_along_axis(array, order, axis=-1)
    return selected, order


def _conv_general_dilated(
    lhs: Any,
    rhs: Any,
    window_strides: tuple[int, ...],
    padding: tuple[tuple[int, int], ...],
    *,
    dimension_numbers: tuple[str, str, str],
    feature_group_count: int = 1,
) -> np.ndarray:
    """Small NumPy oracle for the generated one-, two-, and three-D models."""

    inputs = np.asarray(lhs)
    weights = np.asarray(rhs)
    if any(stride != 1 for stride in window_strides):
        raise NotImplementedError("JAX compatibility convolution supports unit strides only")

    if dimension_numbers == ("NWC", "WIO", "NWC"):
        padded = np.pad(inputs, ((0, 0), padding[0], (0, 0)))
        output = np.zeros(
            (inputs.shape[0], inputs.shape[1], weights.shape[2]),
            dtype=np.result_type(inputs, weights),
        )
        for tap in range(weights.shape[0]):
            window = padded[:, tap : tap + inputs.shape[1], :]
            if feature_group_count == inputs.shape[2] and weights.shape[1] == 1:
                output += window * weights[tap, 0, :]
            else:
                output += np.einsum("bwi,io->bwo", window, weights[tap])
        return output

    if dimension_numbers == ("NHWC", "HWIO", "NHWC"):
        padded = np.pad(inputs, ((0, 0), padding[0], padding[1], (0, 0)))
        output = np.zeros(
            (*inputs.shape[:3], weights.shape[3]),
            dtype=np.result_type(inputs, weights),
        )
        for row in range(weights.shape[0]):
            for col in range(weights.shape[1]):
                window = padded[
                    :, row : row + inputs.shape[1], col : col + inputs.shape[2], :
                ]
                output += np.einsum("bhwi,io->bhwo", window, weights[row, col])
        return output

    if dimension_numbers == ("NDHWC", "DHWIO", "NDHWC"):
        padded = np.pad(
            inputs, ((0, 0), padding[0], padding[1], padding[2], (0, 0))
        )
        output = np.zeros(
            (*inputs.shape[:4], weights.shape[4]),
            dtype=np.result_type(inputs, weights),
        )
        for depth in range(weights.shape[0]):
            for row in range(weights.shape[1]):
                for col in range(weights.shape[2]):
                    window = padded[
                        :,
                        depth : depth + inputs.shape[1],
                        row : row + inputs.shape[2],
                        col : col + inputs.shape[3],
                        :,
                    ]
                    output += np.einsum(
                        "bdhwi,io->bdhwo", window, weights[depth, row, col]
                    )
        return output

    raise NotImplementedError(
        f"Unsupported JAX compatibility convolution layout: {dimension_numbers}"
    )


def _segment_min(data: Any, segment_ids: Any, num_segments: int) -> np.ndarray:
    values = np.asarray(data)
    result = np.full(int(num_segments), np.inf, dtype=values.dtype)
    np.minimum.at(result, np.asarray(segment_ids, dtype=np.int64), values)
    return result


def _segment_sum(data: Any, segment_ids: Any, num_segments: int) -> np.ndarray:
    values = np.asarray(data)
    result = np.zeros((int(num_segments),) + values.shape[1:], dtype=values.dtype)
    np.add.at(result, np.asarray(segment_ids, dtype=np.int64), values)
    return result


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
        fori_loop=_fori_loop,
        dynamic_slice_in_dim=_dynamic_slice_in_dim,
        dynamic_index_in_dim=_dynamic_index_in_dim,
        dynamic_update_index_in_dim=_dynamic_update_index_in_dim,
        scan=_scan,
        while_loop=_while_loop,
        top_k=_top_k,
        conv_general_dilated=_conv_general_dilated,
    ),
    ops=SimpleNamespace(segment_min=_segment_min, segment_sum=_segment_sum),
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
        # NumPy lazily imports private implementation modules while executing
        # ordinary public reductions/FFT operations. User source still passes
        # the AST allowlist above; this branch serves only NumPy's own imports.
        if not level and name.startswith("numpy."):
            return __import__(name, globals_, locals_, fromlist, 0)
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
