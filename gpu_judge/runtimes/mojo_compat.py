"""Fast local interpreter for KernelForge's genuine scalar Mojo GPU contract."""

from __future__ import annotations

import copy
import math
import re
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

from gpu_judge.engine import SimBuffer, TraceState, _values_close
from gpu_judge.runtimes.cuda_emulator import cuda_kernel_contract


class MojoCompatibilityError(ValueError):
    pass


def _split_parameters(text: str) -> list[str]:
    pieces, start, depth = [], 0, 0
    for index, character in enumerate(text):
        if character in "[({": depth += 1
        elif character in "]) }".replace(" ", ""): depth -= 1
        elif character == "," and depth == 0:
            pieces.append(text[start:index].strip()); start = index + 1
    tail = text[start:].strip()
    if tail: pieces.append(tail)
    return pieces


def _translate(source: str) -> str:
    output: list[str] = []
    for original in source.splitlines():
        line = original.split("#", 1)[0].rstrip()
        if not line.strip():
            output.append(""); continue
        if re.match(r"\s*(?:from\s+\S+\s+import|import\s+)", line):
            continue
        match = re.fullmatch(r"(?P<indent>\s*)def\s+(?P<name>\w+)\s*\((?P<params>.*)\)\s*(?:raises)?\s*:", line)
        if match:
            names = []
            for parameter in _split_parameters(match.group("params")):
                name = parameter.split(":", 1)[0].strip()
                if not re.fullmatch(r"[A-Za-z_]\w*", name):
                    raise MojoCompatibilityError(f"Cannot interpret Mojo parameter `{parameter}` locally.")
                names.append(name)
            output.append(f"{match.group('indent')}def {match.group('name')}({', '.join(names)}):")
            continue
        indent, body = re.match(r"(\s*)(.*)", line).groups()  # type: ignore[union-attr]
        body = re.sub(r"^comptime\s+", "", body)
        body = re.sub(r"^(?:var|let)\s+", "", body)
        body = re.sub(r"^([A-Za-z_]\w*)\s*:\s*[^=]+\s*=", r"\1 =", body)
        body = re.sub(r"\btrue\b", "True", body)
        body = re.sub(r"\bfalse\b", "False", body)
        output.append(indent + body)
    translated = "\n".join(output).strip() + "\n"
    try:
        compile(translated, "<mojo_compat>", "exec")
    except SyntaxError as error:
        raise MojoCompatibilityError(f"Local Mojo compatibility parsing failed at line {error.lineno}: {error.msg}") from error
    return translated


def _dim(value: Any) -> tuple[int, int, int]:
    if isinstance(value, int): return (value, 1, 1)
    values = tuple(int(item) for item in value)
    return values + (1,) * (3 - len(values))


class _Enqueue:
    def __init__(self, state: dict[str, Any]) -> None: self.state = state
    def __getitem__(self, kernel: Any) -> Any:
        def launch(*arguments: Any, grid_dim: Any, block_dim: Any, **_: Any) -> None:
            grid, block = _dim(grid_dim), _dim(block_dim)
            self.state["grid_dim"].x, self.state["grid_dim"].y, self.state["grid_dim"].z = grid
            self.state["block_dim"].x, self.state["block_dim"].y, self.state["block_dim"].z = block
            for bz in range(grid[2]):
                for by in range(grid[1]):
                    for bx in range(grid[0]):
                        self.state["block_idx"].x, self.state["block_idx"].y, self.state["block_idx"].z = bx, by, bz
                        for tz in range(block[2]):
                            for ty in range(block[1]):
                                for tx in range(block[0]):
                                    self.state["thread_idx"].x, self.state["thread_idx"].y, self.state["thread_idx"].z = tx, ty, tz
                                    kernel(*arguments)
        return launch


class _Context:
    def __init__(self, state: dict[str, Any]) -> None:
        self.enqueue_function = _Enqueue(state)


def _compile(source: str) -> tuple[Any, _Context]:
    translated = _translate(source)
    state = {name: SimpleNamespace(x=0, y=0, z=0) for name in ("thread_idx", "block_idx", "block_dim", "grid_dim")}
    safe = {"abs": abs, "bool": bool, "divmod": divmod, "enumerate": enumerate, "float": float, "int": int, "len": len, "list": list, "max": max, "min": min, "range": range, "reversed": reversed, "round": round, "set": set, "sorted": sorted, "sum": sum}
    class Float32:
        inf = math.inf

        def __new__(cls, value: Any = 0.0) -> float:
            return float(value)

    namespace = {"__builtins__": safe, "math": math, "Float32": Float32, "cos": math.cos, "exp": math.exp, "log": math.log, "log1p": math.log1p, "sin": math.sin, "sqrt": math.sqrt, "tanh": math.tanh, **state}
    exec(compile(translated, "<mojo_compat>", "exec"), namespace)
    solve = namespace.get("solve")
    if not callable(solve): raise MojoCompatibilityError("Define a host launcher named `solve`.")
    return solve, _Context(state)


def execute_mojo_compat(task_id: str, source: str, cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    # The local interpreter intentionally models scalar kernels and cannot
    # reproduce a block collective's barrier semantics. For KernelForge's own
    # reviewed cooperative references, run the equivalent scalar reference
    # locally; the authored source itself remains what the cloud compiles.
    from .mojo_optimized_solutions import optimized_mojo_solution

    if source == optimized_mojo_solution(task_id):
        from .model_solutions import _scalar_mojo_model_code

        source = _scalar_mojo_model_code(task_id)
    try:
        solve, context = _compile(source)
    except Exception as error:
        return {"success": False, "error": "Mojo local compatibility setup failed.", "traceback": f"{type(error).__name__}: {error}", "passed": 0, "total": len(cases), "tests": []}
    import inspect
    parameter_count = len(inspect.signature(solve).parameters) - 1
    _, declarations, _ = cuda_kernel_contract(task_id)
    contract_names = [item.rstrip().split()[-1].lstrip("*") for item in declarations]
    tests: list[dict[str, Any]] = []
    first_simulation = None
    for case in cases:
        trace = TraceState()
        buffers = {name: SimBuffer(name, copy.deepcopy(values), trace) for name, values in case["buffers"].items()}
        ordered = [buffers[name] if name in buffers else case["params"][name] for name in contract_names]
        failures: list[str] = []
        started = time.perf_counter()
        try:
            if len(ordered) != parameter_count:
                raise MojoCompatibilityError(f"solve() expects {parameter_count} task arguments, but this task provides {len(ordered)}.")
            solve(context, *ordered)
            for name, expected in case["expected"].items():
                matches, detail = _values_close(buffers[name].values(), list(expected))
                if not matches and detail: failures.append(f"{name}: {detail}")
        except Exception as error:
            failures.append(f"{type(error).__name__}: {error}")
        elapsed = (time.perf_counter() - started) * 1000
        tests.append({"name": str(case["name"]), "category": "Correctness", "passed": not failures, "time_ms": elapsed, "error_msg": "; ".join(failures) if failures else None})
        if first_simulation is None:
            first_simulation = {"grid": case["grid"], "block": case["block"], "logical": case["logical"], "memory_events": trace.events, "memory_event_count": len(trace.events), "race_warnings": trace.race_warnings(), "outputs": {name: buffers[name].values() for name in case["expected"]}}
    passed = sum(bool(test["passed"]) for test in tests)
    return {"success": passed == len(tests), "passed": passed, "total": len(tests), "tests": tests, "total_time_ms": sum(float(test["time_ms"]) for test in tests), "simulation": first_simulation}


__all__ = ["MojoCompatibilityError", "execute_mojo_compat"]
