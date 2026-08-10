"""Native Mojo GPU correctness runner for Modal's official MAX image."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from gpu_judge.engine import _values_close
from gpu_judge.cloud_limits import MOJO_PROCESS_TIMEOUT_SECONDS
from gpu_judge.runtimes.cuda_emulator import cuda_kernel_contract


class MojoSourceError(ValueError):
    pass


def _parameter(declaration: str) -> tuple[str, str, bool, str]:
    pointer = "*" in declaration
    name = declaration.rstrip().split()[-1].lstrip("*")
    raw = declaration.replace("const", "").replace("*", " ")
    value_type = " ".join(raw.split()[:-1])
    if value_type in {"float", "double"}:
        return name, "float32", pointer, "Float32"
    if "uint32" in value_type or value_type == "unsigned int":
        return name, "uint32", pointer, "UInt32"
    if "int64" in value_type or "long long" in value_type:
        return name, "int64", pointer, "Int64"
    return name, "int32", pointer, "Int"


def _literal(value: Any, scalar: str) -> str:
    if scalar == "Float32":
        number = float(value)
        if math.isnan(number): return "Float32.nan"
        if math.isinf(number): return "Float32.inf" if number > 0 else "-Float32.inf"
        return f"Float32({number!r})"
    return f"{scalar}({int(value)})"


def _harness(task_id: str, cases: Sequence[Mapping[str, Any]]) -> str:
    _, declarations, _ = cuda_kernel_contract(task_id)
    parameters = [_parameter(item) for item in declarations]
    lines = ["", "def main() raises:", "    var ctx = DeviceContext()"]
    for case_index, case in enumerate(cases):
        arguments: list[str] = []
        output_names = set(case["expected"])
        for name, dtype, pointer, scalar in parameters:
            if pointer:
                values = list(case["buffers"][name])
                host = f"h_{case_index}_{name}"
                device = f"d_{case_index}_{name}"
                lines.append(
                    f"    var {host} = ctx.enqueue_create_host_buffer[DType.{dtype}]({len(values)})"
                )
                lines.append(
                    f"    var {device} = ctx.enqueue_create_buffer[DType.{dtype}]({len(values)})"
                )
                lines.append("    ctx.synchronize()")
                for value_index, value in enumerate(values):
                    lines.append(f"    {host}[{value_index}] = {_literal(value, scalar)}")
                lines.append(f"    ctx.enqueue_copy(dst_buf={device}, src_buf={host})")
                arguments.append(device)
            else:
                value = case["params"][name]
                local = f"p_{case_index}_{name}"
                lines.append(f"    var {local} = {_literal(value, scalar)}")
                arguments.append(local)
        lines.append(f"    solve(ctx, {', '.join(arguments)})")
        for name, _, pointer, _ in parameters:
            if pointer and name in output_names:
                lines.append(
                    f"    ctx.enqueue_copy(dst_buf=h_{case_index}_{name}, src_buf=d_{case_index}_{name})"
                )
        lines.append("    ctx.synchronize()")
        for name, expected in case["expected"].items():
            for value_index in range(len(expected)):
                lines.append(
                    f'    print("KFOUT", {case_index}, "{name}", {value_index}, h_{case_index}_{name}[{value_index}])'
                )
    return "\n".join(lines) + "\n"


def _parse_outputs(stdout: str) -> dict[tuple[int, str], list[Any]]:
    values: dict[tuple[int, str], dict[int, Any]] = {}
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) != 5 or parts[0] != "KFOUT":
            continue
        case_index, name, value_index = int(parts[1]), parts[2], int(parts[3])
        raw = parts[4]
        try:
            value: Any = int(raw)
        except ValueError:
            value = float(raw)
        values.setdefault((case_index, name), {})[value_index] = value
    return {
        key: [items[index] for index in sorted(items)] for key, items in values.items()
    }


def execute_native_mojo(
    task_id: str,
    source: str,
    cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(source.encode("utf-8")) > 100_000:
        raise MojoSourceError("Mojo source is limited to 100 KB.")
    if not re.search(r"(?m)^\s*def\s+kernel\s*\(", source):
        raise MojoSourceError("Define a GPU function named `kernel`.")
    if not re.search(r"(?m)^\s*def\s+solve\s*\(", source):
        raise MojoSourceError("Define a host launcher named `solve`.")
    if re.search(r"(?m)^\s*def\s+main\s*\(", source):
        raise MojoSourceError("KernelForge owns main(); edit only kernel() and solve().")

    program = source.rstrip() + "\n" + _harness(task_id, cases)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="kernelforge_mojo_") as directory:
        path = Path(directory) / "submission.mojo"
        path.write_text(program, encoding="utf-8")
        try:
            run = subprocess.run(
                ["mojo", str(path)],
                capture_output=True,
                text=True,
                timeout=MOJO_PROCESS_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            return {"success": False, "error": "Mojo compilation or execution timed out.", "traceback": str(error), "passed": 0, "total": len(cases), "tests": []}
    elapsed_ms = (time.perf_counter() - started) * 1000
    if run.returncode != 0:
        return {"success": False, "error": "Mojo compilation or execution failed.", "traceback": run.stderr[-12000:], "passed": 0, "total": len(cases), "tests": [], "compile_time_ms": elapsed_ms, "stdout": run.stdout, "stderr": run.stderr}

    outputs = _parse_outputs(run.stdout)
    tests: list[dict[str, Any]] = []
    for case_index, case in enumerate(cases):
        failures: list[str] = []
        for name, expected in case["expected"].items():
            actual = outputs.get((case_index, name), [])
            matches, detail = _values_close(actual, list(expected))
            if not matches and detail: failures.append(f"{name}: {detail}")
        tests.append({"name": str(case["name"]), "category": "Correctness", "passed": not failures, "time_ms": 0.0, "error_msg": "; ".join(failures) if failures else None})
    passed = sum(bool(test["passed"]) for test in tests)
    return {"success": passed == len(tests), "passed": passed, "total": len(tests), "tests": tests, "total_time_ms": 0.0, "compile_time_ms": elapsed_ms, "stdout": run.stdout, "stderr": run.stderr}


__all__ = ["MojoSourceError", "execute_native_mojo"]
