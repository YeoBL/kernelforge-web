"""Real PyTorch correctness runtime for the GPU curriculum."""

from __future__ import annotations

import sys
import types
from typing import Any, Mapping, Sequence

import torch

from .tensor_common import RuntimeDescriptor, execute_tensor_code


def _best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PyTorchAdapter:
    allowed_imports = frozenset({"torch", "torch.nn.functional", "math"})

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device) if device else _best_device()
        self.descriptor = RuntimeDescriptor(
            id="pytorch",
            label="PyTorch",
            implementation=f"PyTorch {torch.__version__}",
            available=True,
            accelerated=self.device.type != "cpu",
            device=str(self.device),
            limitations=(
                "Measures correctness only; timings are not GPU benchmark results.",
                "Task buffers are flat tensors; reshape them using values in params when needed.",
            ),
        )

    def namespace(self) -> dict[str, Any]:
        return {"torch": torch}

    def import_module(
        self,
        name: str,
        globals_: Mapping[str, Any] | None,
        locals_: Mapping[str, Any] | None,
        fromlist: Sequence[str],
        level: int,
    ) -> Any:
        if level or name not in self.allowed_imports:
            raise ImportError(f"Import '{name}' is unavailable in the PyTorch runtime")
        if name == "math":
            import math

            return math
        if name == "torch.nn.functional":
            return torch.nn.functional if fromlist else torch
        return torch

    def tensor(self, values: list[Any]) -> torch.Tensor:
        return torch.tensor(values, device=self.device)

    def invoke(
        self,
        solve: Any,
        buffers: Mapping[str, Any],
        params: Mapping[str, Any],
    ) -> Any:
        """Invoke code with a discoverable module for TorchDynamo.

        Tensor submissions are evaluated in an isolated namespace named
        ``submission``. Structured operators such as ``torch.while_loop`` ask
        TorchDynamo to resolve the function's module while capturing its body,
        so expose that namespace only for the duration of the call.
        """
        module_name = str(getattr(solve, "__module__", "submission"))
        previous = sys.modules.get(module_name)
        module = types.ModuleType(module_name)
        module.__dict__.update(solve.__globals__)
        sys.modules[module_name] = module
        try:
            return solve(buffers, params)
        finally:
            if previous is None:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = previous

    def values(self, value: Any) -> list[Any]:
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        return tensor.detach().reshape(-1).cpu().tolist()

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()


PYTORCH_RUNTIME = PyTorchAdapter().descriptor


def execute_pytorch_code(
    code: str,
    cases: Sequence[Mapping[str, Any]],
    *,
    device: str | None = None,
) -> dict[str, Any]:
    return execute_tensor_code(code, cases, PyTorchAdapter(device))
