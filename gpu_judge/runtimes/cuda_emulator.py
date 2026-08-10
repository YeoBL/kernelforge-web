"""Correctness-only CUDA C++ emulation prototype for KernelForge.

The prototype accepts one constrained ``__global__ void kernel(...)`` and
compiles it as ordinary C++20 with Clang. A tiny host runtime supplies
CUDA-style indices, block-local static shared memory, barriers, and basic
atomics while running the work items in each block concurrently. The
compiled program runs against KernelForge's existing deterministic
case buffers and the Python judge compares its outputs with the same references
used by the original simulator.

This module is intentionally isolated from the production execution path. It
is a feasibility prototype, not a security boundary or a performance model.
"""

from __future__ import annotations

import copy
import math
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_RUNTIME_HEADER = Path(__file__).with_name("cuda_emulator_runtime.hpp")
_KERNEL_START = re.compile(
    r"(?:extern\s+\"C\"\s+)?__global__\s+void\s+kernel\s*\(",
    re.MULTILINE,
)
_SOLVE_START = re.compile(r'(?:extern\s+"C"\s+)?void\s+solve\s*\(', re.MULTILINE)
_KERNEL_LAUNCH = re.compile(
    r"\bkernel\s*<<<\s*(?P<grid>[A-Za-z_]\w*)\s*,\s*(?P<block>[A-Za-z_]\w*)"
    r"(?:\s*,\s*(?P<shared>.*?))?\s*>>>"
    r"\s*\((?P<arguments>.*?)\)\s*;",
    re.DOTALL,
)
_PARAMETER = re.compile(r"^(?P<type>.+?)(?P<name>[A-Za-z_]\w*)$")
_FORBIDDEN = {
    "asm": "inline assembly is outside the teaching subset",
    "__asm__": "inline assembly is outside the teaching subset",
    "cudaMalloc": "host-side CUDA runtime calls are not accepted",
    "cudaFree": "host-side CUDA runtime calls are not accepted",
    "cudaMemcpy": "host-side CUDA runtime calls are not accepted",
    "cooperative_groups": "cooperative groups are not emulated",
    "__shfl_sync": "warp shuffle intrinsics are not emulated",
    "__ballot_sync": "warp vote intrinsics are not emulated",
    "__activemask": "warp vote intrinsics are not emulated",
    "system": "process and file APIs are not accepted in learner kernels",
    "popen": "process and file APIs are not accepted in learner kernels",
    "fopen": "process and file APIs are not accepted in learner kernels",
    "fork": "process APIs are not accepted in learner kernels",
    "execve": "process APIs are not accepted in learner kernels",
    "__syncthreads_count": "block-wide predicate collectives are not yet emulated",
    "__syncthreads_and": "block-wide predicate collectives are not yet emulated",
    "__syncthreads_or": "block-wide predicate collectives are not yet emulated",
    "atomicAdd_block": "scoped atomic variants are not yet emulated",
    "atomicAdd_system": "scoped atomic variants are not yet emulated",
}
_ALLOWED_TYPES = {
    "bool",
    "float",
    "double",
    "int",
    "unsigned int",
    "long",
    "unsigned long",
    "long long",
    "unsigned long long",
    "size_t",
    "std::size_t",
    "int32_t",
    "uint32_t",
    "int64_t",
    "uint64_t",
    "std::int32_t",
    "std::uint32_t",
    "std::int64_t",
    "std::uint64_t",
}

_SHARED_DECLARATION = re.compile(
    r"\b__shared__\s+"
    r"(?P<type>(?:unsigned\s+)?(?:bool|float|double|int|long|long\s+long|size_t|"
    r"std::size_t|int32_t|uint32_t|int64_t|uint64_t|std::int32_t|std::uint32_t|"
    r"std::int64_t|std::uint64_t))\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*"
    r"(?:\[\s*(?P<size>[1-9]\d*)\s*\])?\s*;"
)
_DYNAMIC_SHARED_DECLARATION = re.compile(
    r"\bextern\s+__shared__\s+"
    r"(?P<type>(?:unsigned\s+)?(?:bool|float|double|int|long|long\s+long|size_t|"
    r"std::size_t|int32_t|uint32_t|int64_t|uint64_t|std::int32_t|std::uint32_t|"
    r"std::int64_t|std::uint64_t))\s+"
    r"(?P<name>[A-Za-z_]\w*)\s*\[\s*\]\s*;"
)


@dataclass(frozen=True)
class CudaParameter:
    declaration: str
    value_type: str
    name: str
    pointer: bool


@dataclass(frozen=True)
class CudaProgram:
    parameters: list[CudaParameter]
    source: str
    owns_launch: bool


class CudaSubsetError(ValueError):
    """Raised when code falls outside the deliberately constrained subset."""


def runtime_status() -> dict[str, Any]:
    """Return local availability without claiming that a CUDA GPU exists."""
    compiler = shutil.which("clang++") or (
        "/usr/bin/clang++" if Path("/usr/bin/clang++").exists() else None
    )
    return {
        "available": compiler is not None and _RUNTIME_HEADER.exists(),
        "compiler": compiler,
        "backend": "Clang C++20 concurrent block emulator",
        "hardware_accelerated": False,
        "performance_data_valid": False,
        "supported": [
            "threadIdx/blockIdx/blockDim/gridDim",
            "1D, 2D, and 3D launches",
            "editable solve() block/grid launch configuration",
            "block-local fixed and dynamic __shared__ storage with read-before-write poison",
            "concurrent work items with reusable __syncthreads() barriers",
            "masked __syncwarp() barriers and host memory-fence approximations",
            "deterministically shuffled block/work-item schedules plus replay probes",
            "per-address atomicAdd/Sub/Min/Max/Exch/CAS/And/Or/Xor",
        ],
    }


def _matching_delimiter(source: str, start: int, opening: str, closing: str) -> int:
    depth = 0
    in_string: str | None = None
    escaped = False
    index = start
    while index < len(source):
        char = source[index]
        next_char = source[index + 1] if index + 1 < len(source) else ""
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == in_string:
                in_string = None
            index += 1
            continue
        if char in {'"', "'"}:
            in_string = char
            index += 1
            continue
        if char == "/" and next_char == "/":
            newline = source.find("\n", index + 2)
            index = len(source) if newline < 0 else newline + 1
            continue
        if char == "/" and next_char == "*":
            end = source.find("*/", index + 2)
            if end < 0:
                raise CudaSubsetError("unterminated block comment")
            index = end + 2
            continue
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise CudaSubsetError(f"unmatched '{opening}' in kernel source")


def _comments_only(source: str) -> bool:
    without_blocks = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    without_lines = re.sub(r"//[^\n]*", "", without_blocks)
    return not without_lines.strip()


def _canonical_type(raw: str, pointer: bool) -> str:
    value = raw.replace("__restrict__", " ").replace("restrict", " ")
    value = re.sub(r"\b(const|volatile)\b", " ", value)
    value = value.replace("*", " ")
    value = " ".join(value.split())
    if value not in _ALLOWED_TYPES:
        kind = "pointer element" if pointer else "scalar"
        raise CudaSubsetError(f"unsupported {kind} type '{value}'")
    return value


def _transform_shared_memory(source: str) -> str:
    """Lower fixed and dynamic ``__shared__`` declarations to host storage."""
    dynamic_declarations = list(_DYNAMIC_SHARED_DECLARATION.finditer(source))
    if len(dynamic_declarations) > 1:
        raise CudaSubsetError("only one extern __shared__ declaration is supported per kernel")

    def replace_dynamic(match: re.Match[str]) -> str:
        value_type = _canonical_type(match.group("type"), False)
        name = match.group("name")
        return f"auto* {name} = kf_cuda::dynamic_shared_array<{value_type}>();"

    transformed = _DYNAMIC_SHARED_DECLARATION.sub(replace_dynamic, source)
    slot = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal slot
        value_type = _canonical_type(match.group("type"), False)
        name = match.group("name")
        size = match.group("size")
        current = slot
        slot += 1
        if size is None:
            return f"auto& {name} = kf_cuda::shared_scalar<{value_type}>({current});"
        return f"auto& {name} = kf_cuda::shared_array<{value_type}, {size}>({current});"

    transformed = _SHARED_DECLARATION.sub(replace, transformed)
    if re.search(r"\b__shared__\b", transformed):
        raise CudaSubsetError(
            "unsupported shared-memory declaration; use `__shared__ T name[N];` "
            "or `__shared__ T name;` with a built-in scalar type and literal N"
        )
    return transformed


def _parse_parameter_contract(raw_parameters: str, owner: str) -> list[CudaParameter]:
    if not raw_parameters or raw_parameters == "void":
        raise CudaSubsetError(f"{owner} parameters must name the task buffers and runtime values")
    parameters: list[CudaParameter] = []
    names: set[str] = set()
    for raw in raw_parameters.split(","):
        declaration = " ".join(raw.strip().split())
        if not declaration or any(symbol in declaration for symbol in "[]&="):
            raise CudaSubsetError(f"unsupported parameter declaration '{declaration}'")
        parameter_match = _PARAMETER.match(declaration)
        if parameter_match is None:
            raise CudaSubsetError(f"could not parse parameter declaration '{declaration}'")
        raw_type = parameter_match.group("type").strip()
        name = parameter_match.group("name")
        pointer = "*" in raw_type
        if raw_type.count("*") > 1:
            raise CudaSubsetError("pointer-to-pointer parameters are not supported")
        value_type = _canonical_type(raw_type, pointer)
        if name in names:
            raise CudaSubsetError(f"duplicate {owner} parameter '{name}'")
        names.add(name)
        parameters.append(CudaParameter(declaration, value_type, name, pointer))
    return parameters


def parse_kernel(source: str) -> tuple[list[CudaParameter], str]:
    """Validate the source shape and return its kernel parameter contract."""
    if re.search(r"^\s*#", source, re.MULTILINE):
        raise CudaSubsetError("preprocessor directives are not accepted; math helpers are built in")
    if "<<<" in source or ">>>" in source:
        raise CudaSubsetError("provide only the device kernel; KernelForge owns the launch")
    for token, reason in _FORBIDDEN.items():
        if re.search(rf"\b{re.escape(token)}\b", source):
            raise CudaSubsetError(f"'{token}' is unavailable: {reason}")

    match = _KERNEL_START.search(source)
    if match is None:
        raise CudaSubsetError("define exactly one `__global__ void kernel(...)` function")
    if _KERNEL_START.search(source, match.end()) is not None:
        raise CudaSubsetError("only one CUDA kernel definition is accepted")

    open_paren = match.end() - 1
    close_paren = _matching_delimiter(source, open_paren, "(", ")")
    body_start = source.find("{", close_paren + 1)
    if body_start < 0:
        raise CudaSubsetError("kernel definition is missing a body")
    if source[close_paren + 1 : body_start].strip():
        raise CudaSubsetError("attributes after the kernel signature are not supported")
    body_end = _matching_delimiter(source, body_start, "{", "}")
    if not _comments_only(source[: match.start()]) or not _comments_only(source[body_end + 1 :]):
        raise CudaSubsetError("source may contain comments and one kernel definition only")

    raw_parameters = source[open_paren + 1 : close_paren].strip()
    parameters = _parse_parameter_contract(raw_parameters, "kernel")
    return parameters, source[match.start() : body_end + 1]


def _extract_solve(source: str) -> tuple[list[CudaParameter], str, tuple[int, int]]:
    match = _SOLVE_START.search(source)
    if match is None:
        raise CudaSubsetError("define an `extern \"C\" void solve(...)` launch function")
    if _SOLVE_START.search(source, match.end()) is not None:
        raise CudaSubsetError("only one solve function is accepted")
    open_paren = match.end() - 1
    close_paren = _matching_delimiter(source, open_paren, "(", ")")
    body_start = source.find("{", close_paren + 1)
    if body_start < 0:
        raise CudaSubsetError("solve definition is missing a body")
    if source[close_paren + 1 : body_start].strip():
        raise CudaSubsetError("attributes after the solve signature are not supported")
    body_end = _matching_delimiter(source, body_start, "{", "}")
    parameters = _parse_parameter_contract(source[open_paren + 1 : close_paren].strip(), "solve")
    return parameters, source[match.start() : body_end + 1], (match.start(), body_end + 1)


def parse_cuda_program(source: str) -> CudaProgram:
    """Accept a kernel plus an editable solve launcher, with legacy fallback."""
    if _SOLVE_START.search(source) is None:
        parameters, kernel_source = parse_kernel(source)
        if _DYNAMIC_SHARED_DECLARATION.search(kernel_source):
            raise CudaSubsetError(
                "extern __shared__ requires an editable solve() with a third launch argument"
            )
        return CudaProgram(parameters, _transform_shared_memory(kernel_source), False)
    if re.search(r"^\s*#", source, re.MULTILINE):
        raise CudaSubsetError("preprocessor directives are not accepted; CUDA helpers are built in")
    for token, reason in _FORBIDDEN.items():
        if re.search(rf"\b{re.escape(token)}\b", source):
            raise CudaSubsetError(f"'{token}' is unavailable: {reason}")

    kernel_match = _KERNEL_START.search(source)
    if kernel_match is None:
        raise CudaSubsetError("define exactly one `__global__ void kernel(...)` function")
    kernel_open = kernel_match.end() - 1
    kernel_close = _matching_delimiter(source, kernel_open, "(", ")")
    kernel_body_start = source.find("{", kernel_close + 1)
    if kernel_body_start < 0:
        raise CudaSubsetError("kernel definition is missing a body")
    kernel_body_end = _matching_delimiter(source, kernel_body_start, "{", "}")
    kernel_span = (kernel_match.start(), kernel_body_end + 1)
    kernel_source = source[kernel_span[0] : kernel_span[1]]
    kernel_parameters, _ = parse_kernel(kernel_source)
    kernel_source = _transform_shared_memory(kernel_source)

    solve_parameters, solve_source, solve_span = _extract_solve(source)
    kernel_contract = [(item.name, item.value_type, item.pointer) for item in kernel_parameters]
    solve_contract = [(item.name, item.value_type, item.pointer) for item in solve_parameters]
    if solve_contract != kernel_contract:
        raise CudaSubsetError("solve must preserve the generated parameter names, order, and types")

    remainder = source
    for start, end in sorted((kernel_span, solve_span), reverse=True):
        remainder = remainder[:start] + remainder[end:]
    if not _comments_only(remainder):
        raise CudaSubsetError("source may contain comments, one kernel, and one solve function only")

    def replace_launch(match: re.Match[str]) -> str:
        dynamic_bytes = (match.group("shared") or "0").strip()
        return (
            f"kf_cuda::launch({match.group('grid')}, {match.group('block')}, {dynamic_bytes}, "
            f"[&] {{ ::kernel({match.group('arguments')}); }});"
        )

    transformed_solve, launch_count = _KERNEL_LAUNCH.subn(replace_launch, solve_source)
    if launch_count != 1:
        raise CudaSubsetError("solve must launch kernel exactly once using `kernel<<<grid, block>>>(...)`")
    transformed_solve = re.sub(r"\bcudaDeviceSynchronize\s*\(\s*\)\s*;", "", transformed_solve)
    if "<<<" in transformed_solve or ">>>" in transformed_solve:
        raise CudaSubsetError("only the standard two-argument kernel launch syntax is supported")
    return CudaProgram(solve_parameters, f"{kernel_source}\n\n{transformed_solve}", True)


def _cuda_value_type(values: list[int | float | bool]) -> str:
    if any(isinstance(value, float) for value in values):
        return "float"
    integer_values = [int(value) for value in values]
    if integer_values and all(0 <= value <= 0xFFFFFFFF for value in integer_values) and any(
        value > 0x7FFFFFFF for value in integer_values
    ):
        return "uint32_t"
    if integer_values and any(value < -0x80000000 or value > 0x7FFFFFFF for value in integer_values):
        return "int64_t"
    return "int"


def cuda_kernel_contract(task_id: str) -> tuple[Any, list[str], tuple[str, str, str]]:
    """Return the task metadata, typed parameters, and collision-free IDs."""
    from gpu_judge.engine import _SPECS_BY_ID, _base_cases

    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        raise KeyError(f"Unknown GPU task '{task_id}'.")
    cases = _base_cases(spec)
    first = cases[0]
    outputs = set(first["expected"])
    declarations: list[str] = []
    for name, values in first["buffers"].items():
        observed_values = [
            value
            for case in cases
            for value in (
                [*case["buffers"][name], *case["expected"].get(name, [])]
            )
        ]
        value_type = _cuda_value_type(observed_values or values)
        qualifier = "" if name in outputs else "const "
        declarations.append(f"{qualifier}{value_type}* {name}")
    for name, value in first["params"].items():
        value_type = "float" if isinstance(value, float) else "int"
        declarations.append(f"{value_type} {name}")

    # GPU exercises commonly have buffers named x/y/z. Keep generated work-item
    # coordinates distinct from every kernel parameter so the untouched starter
    # always compiles, including for future tasks with global_x-style names.
    occupied_names = {*first["buffers"], *first["params"]}

    def fresh_identifier(base: str) -> str:
        candidate = base
        suffix = 2
        while candidate in occupied_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        occupied_names.add(candidate)
        return candidate

    global_x = fresh_identifier("global_x")
    global_y = fresh_identifier("global_y")
    global_z = fresh_identifier("global_z")
    return spec, declarations, (global_x, global_y, global_z)


def _logical_expressions(task_id: str) -> tuple[str, str, str]:
    from gpu_judge.engine import _SPECS_BY_ID, _base_cases

    spec = _SPECS_BY_ID[task_id]
    cases = _base_cases(spec)
    special = {
        "max_window_sum": ("n - width + 1", "1", "1"),
        "parallel_merge": ("m + n", "1", "1"),
        "rope": ("dim / 2", "seq", "1"),
        # These reductions intentionally launch a single work item that walks
        # the selected region. Range origins may validly be zero and must not
        # be mistaken for launch extents by the symbolic heuristic.
        "subarray2d": ("1", "1", "1"),
        "subarray3d": ("1", "1", "1"),
    }
    if spec.operation in special:
        return special[spec.operation]

    preferences = (
        ("n", "cols", "out_cols", "dim", "value_dim", "channels", "outputs", "model", "pixels", "rows", "batch", "tokens", "groups", "queries", "keys", "points_count", "edges_count", "bodies", "k", "m"),
        ("rows", "out_rows", "seq", "length", "batch", "queries", "tokens_count", "m"),
        ("depth", "batch", "heads"),
    )
    expressions: list[str] = []
    for axis in range(3):
        chosen = None
        for name in preferences[axis]:
            if all(name in case["params"] and int(case["params"][name]) == int(case["logical"][axis]) for case in cases):
                chosen = name
                break
        if chosen is None:
            all_names = cases[0]["params"]
            for name in all_names:
                if all(int(case["params"][name]) == int(case["logical"][axis]) for case in cases):
                    chosen = name
                    break
        if chosen is None and all(int(case["logical"][axis]) == 1 for case in cases):
            chosen = "1"
        if chosen is None:
            raise KeyError(f"No symbolic launch expression for {task_id} axis {axis}.")
        expressions.append(chosen)
    return expressions[0], expressions[1], expressions[2]


def cuda_solve_code(task_id: str, declarations: list[str] | None = None) -> str:
    """Generate the editable host launcher that owns block and grid sizing."""
    if declarations is None:
        _, declarations, _ = cuda_kernel_contract(task_id)
    logical_x, logical_y, logical_z = _logical_expressions(task_id)
    from gpu_judge.engine import _SPECS_BY_ID, _base_cases
    first = _base_cases(_SPECS_BY_ID[task_id])[0]
    logical = first["logical"]
    if logical[2] > 1:
        threads = (8, 8, 4)
    elif logical[1] > 1:
        threads = (16, 16, 1)
    else:
        threads = (128, 1, 1)
    argument_names = [_PARAMETER.match(declaration).group("name") for declaration in declarations]
    return f'''extern "C" void solve({", ".join(declarations)}) {{
    // You own the launch configuration. Keep the product at or below 1,024.
    dim3 threads_per_block({threads[0]}, {threads[1]}, {threads[2]});
    dim3 blocks_per_grid(
        ({logical_x} + threads_per_block.x - 1) / threads_per_block.x,
        ({logical_y} + threads_per_block.y - 1) / threads_per_block.y,
        ({logical_z} + threads_per_block.z - 1) / threads_per_block.z
    );
    ::kernel<<<blocks_per_grid, threads_per_block>>>({", ".join(argument_names)});
    cudaDeviceSynchronize();
}}
'''


def starter_cuda_code(task_id: str) -> str:
    """Generate a compilable CUDA-style starter signature for a current task."""
    spec, declarations, (global_x, global_y, global_z) = cuda_kernel_contract(task_id)
    kernel_source = f'''__global__ void kernel({", ".join(declarations)}) {{
    int {global_x} = int(blockIdx.x * blockDim.x + threadIdx.x);
    int {global_y} = int(blockIdx.y * blockDim.y + threadIdx.y);
    int {global_z} = int(blockIdx.z * blockDim.z + threadIdx.z);
    // TODO: implement {spec.title}. Guard every logical dimension.
}}
'''
    return f"{kernel_source}\n{cuda_solve_code(task_id, declarations)}"


def _cpp_number(value: int | float | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if math.isnan(value):
        return "std::numeric_limits<double>::quiet_NaN()"
    if math.isinf(value):
        prefix = "-" if value < 0 else ""
        return f"{prefix}std::numeric_limits<double>::infinity()"
    return repr(value)


def _case_function(index: int, case: dict[str, Any], parameters: list[CudaParameter], owns_launch: bool) -> str:
    declarations: list[str] = []
    arguments: list[str] = []
    buffer_names = set(case["buffers"])
    parameter_names = set(case["params"])

    for parameter in parameters:
        if parameter.pointer:
            if parameter.name not in buffer_names:
                raise CudaSubsetError(
                    f"pointer parameter '{parameter.name}' does not match a task buffer"
                )
            values = case["buffers"][parameter.name]
            literals = ", ".join(
                f"static_cast<{parameter.value_type}>({_cpp_number(value)})" for value in values
            )
            declarations.append(
                f"std::vector<{parameter.value_type}> {parameter.name}{{{literals}}};"
            )
            arguments.append(f"{parameter.name}.data()")
        else:
            if parameter.name not in parameter_names:
                raise CudaSubsetError(
                    f"scalar parameter '{parameter.name}' does not match a runtime parameter"
                )
            value = case["params"][parameter.name]
            declarations.append(
                f"const {parameter.value_type} {parameter.name} = "
                f"static_cast<{parameter.value_type}>({_cpp_number(value)});"
            )
            arguments.append(parameter.name)

    grid = case["grid"]
    block = case["block"]
    outputs: list[str] = []
    for name in case["expected"]:
        parameter = next((item for item in parameters if item.name == name and item.pointer), None)
        if parameter is None:
            raise CudaSubsetError(f"output buffer '{name}' is missing from the kernel signature")
        outputs.append(
            f'''std::cout << "KFOUT\\t{index}\\t{name}\\t" << {name}.size();
    for (const auto value : {name}) {{ std::cout << '\\t' << value; }}
    std::cout << '\\n';'''
        )

    invocation = (
        f"::solve({', '.join(arguments)});"
        if owns_launch
        else f'''kf_cuda::launch(dim3({grid[0]}, {grid[1]}, {grid[2]}),
                    dim3({block[0]}, {block[1]}, {block[2]}),
                    [&] {{ ::kernel({', '.join(arguments)}); }});'''
    )
    return f"""void run_case_{index}() {{
    {' '.join(declarations)}
    kf_cuda::set_schedule({index});
    kf_cuda::clear_launch_records();
    const auto kf_case_started = std::chrono::steady_clock::now();
    {invocation}
    const auto kf_case_finished = std::chrono::steady_clock::now();
    const double kf_case_ms = std::chrono::duration<double, std::milli>(kf_case_finished - kf_case_started).count();
    std::cout << "KFTIME\\t{index}\\t" << kf_case_ms << '\\n';
    std::cout << "KFCASE\\t{index}\\n";
    std::size_t kf_launch_index = 0;
    for (const auto& launch : kf_cuda::recorded_launches()) {{
        std::cout << "KFLAUNCH\\t{index}\\t" << kf_launch_index++
                  << '\\t' << launch.grid.x << '\\t' << launch.grid.y << '\\t' << launch.grid.z
                  << '\\t' << launch.block.x << '\\t' << launch.block.y << '\\t' << launch.block.z
                  << '\\t' << launch.dynamic_shared_bytes << '\\n';
    }}
    {' '.join(outputs)}
}}
"""


def build_translation_unit(source: str, cases: list[dict[str, Any]]) -> str:
    """Create a standalone C++20 program for the supplied KernelForge cases."""
    program = parse_cuda_program(source)
    case_functions = "\n".join(
        _case_function(index, case, program.parameters, program.owns_launch)
        for index, case in enumerate(cases)
    )
    calls = "\n    ".join(f"run_case_{index}();" for index in range(len(cases)))
    header = _RUNTIME_HEADER.as_posix().replace('"', '\\"')
    return f'''#include "{header}"
#include <chrono>
#include <iomanip>
#include <iostream>

{program.source}

{case_functions}

int main() {{
    std::cout << std::setprecision(17);
    {calls}
    return 0;
}}
'''


def _parse_outputs(stdout: str, case_count: int) -> tuple[list[dict[str, list[int | float]]], list[float]]:
    outputs: list[dict[str, list[int | float]]] = [{} for _ in range(case_count)]
    timings: list[float | None] = [None] * case_count
    for line in stdout.splitlines():
        fields = line.split("\t")
        if len(fields) == 3 and fields[0] == "KFTIME":
            timings[int(fields[1])] = float(fields[2])
            continue
        if len(fields) < 4 or fields[0] != "KFOUT":
            continue
        case_index = int(fields[1])
        name = fields[2]
        length = int(fields[3])
        raw_values = fields[4:]
        if len(raw_values) != length:
            raise RuntimeError(f"emulator returned {len(raw_values)} of {length} values for {name}")
        values: list[int | float] = []
        for raw in raw_values:
            try:
                values.append(int(raw))
            except ValueError:
                values.append(float(raw))
        outputs[case_index][name] = values
    if any(value is None for value in timings):
        raise RuntimeError("emulator did not report every per-case timing")
    return outputs, [float(value) for value in timings if value is not None]


def _parse_launches(stdout: str, case_count: int) -> list[list[dict[str, Any]]]:
    launches: list[list[dict[str, Any]]] = [[] for _ in range(case_count)]
    for line in stdout.splitlines():
        fields = line.split("\t")
        if len(fields) != 10 or fields[0] != "KFLAUNCH":
            continue
        case_index = int(fields[1])
        launch_index = int(fields[2])
        if not 0 <= case_index < case_count:
            raise RuntimeError(f"emulator reported launch for invalid case {case_index}")
        if launch_index != len(launches[case_index]):
            raise RuntimeError(f"emulator reported launch {launch_index} out of order")
        launches[case_index].append(
            {
                "grid": [int(fields[3]), int(fields[4]), int(fields[5])],
                "block": [int(fields[6]), int(fields[7]), int(fields[8])],
                "dynamic_shared_bytes": int(fields[9]),
            }
        )
    return launches


def execute_cuda_code(
    task_id: str,
    source: str,
    *,
    compile_timeout: float = 20.0,
    run_timeout: float = 20.0,
) -> dict[str, Any]:
    """Compile and check a CUDA-subset kernel against the current task cases."""
    # Local import keeps the prototype from affecting the production engine's
    # module initialization order.
    from gpu_judge.engine import _SPECS_BY_ID, _make_cases, _values_close

    spec = _SPECS_BY_ID.get(task_id)
    if spec is None:
        return {"success": False, "error": f"Unknown GPU task '{task_id}'.", "tests": []}
    cases = _make_cases(spec)
    # Re-run the largest logical case twice with identical data but different
    # deterministic launch orders. This is inexpensive compared with compiling
    # the submission and catches a useful class of block/work-item order bugs
    # that a single execution can accidentally hide.
    schedule_probe_index = max(
        range(len(cases)),
        key=lambda index: math.prod(cases[index]["logical"]),
    )
    schedule_probe_sources = [schedule_probe_index, schedule_probe_index]
    execution_cases = [*cases, *(copy.deepcopy(cases[index]) for index in schedule_probe_sources)]
    status = runtime_status()
    compiler = status["compiler"]
    if compiler is None:
        return {
            "success": False,
            "error": "Clang C++ is unavailable in the isolated checker.",
            "passed": 0,
            "total": len(cases),
            "total_time_ms": 0.0,
            "tests": [],
        }

    try:
        translation_unit = build_translation_unit(source, execution_cases)
    except CudaSubsetError as error:
        return {"success": False, "error": str(error), "passed": 0, "total": len(cases), "tests": []}

    with tempfile.TemporaryDirectory(prefix="kernelforge_cuda_") as directory:
        source_path = Path(directory) / "submission.cpp"
        executable_path = Path(directory) / "submission"
        source_path.write_text(translation_unit, encoding="utf-8")
        started = time.perf_counter()
        try:
            compilation = subprocess.run(
                [compiler, "-std=c++20", "-O0", "-pthread", str(source_path), "-o", str(executable_path)],
                capture_output=True,
                text=True,
                timeout=compile_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "CUDA emulation compile timed out.", "passed": 0, "total": len(cases), "tests": []}
        compile_ms = (time.perf_counter() - started) * 1000
        if compilation.returncode != 0:
            return {
                "success": False,
                "error": "CUDA-subset compilation failed.",
                "compiler_output": compilation.stderr,
                "passed": 0,
                "total": len(cases),
                "tests": [],
            }

        started = time.perf_counter()
        try:
            execution = subprocess.run(
                [str(executable_path)],
                capture_output=True,
                text=True,
                timeout=run_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "CUDA emulation run timed out (possible barrier divergence).", "passed": 0, "total": len(cases), "tests": []}
        run_ms = (time.perf_counter() - started) * 1000
        if execution.returncode != 0:
            return {
                "success": False,
                "error": f"CUDA emulation exited with status {execution.returncode}.",
                "stderr": execution.stderr,
                "passed": 0,
                "total": len(cases),
                "tests": [],
            }

    try:
        actual_outputs, case_timings = _parse_outputs(execution.stdout, len(execution_cases))
        launches = _parse_launches(execution.stdout, len(execution_cases))
    except (ValueError, RuntimeError) as error:
        return {"success": False, "error": f"Could not parse emulator output: {error}", "passed": 0, "total": len(cases), "tests": []}

    tests = []
    for case, actual, case_time_ms in zip(cases, actual_outputs[: len(cases)], case_timings[: len(cases)]):
        failures = []
        for name, expected in case["expected"].items():
            if name not in actual:
                failures.append(f"{name}: emulator produced no output")
                continue
            matches, error = _values_close(actual[name], expected)
            if not matches and error:
                failures.append(f"{name}: {error}")
        tests.append(
            {
                "name": case["name"],
                "category": "Correctness",
                "passed": not failures,
                "time_ms": case_time_ms,
                "error_msg": "; ".join(failures) if failures else None,
            }
        )

    for probe_offset, original_index in enumerate(schedule_probe_sources, start=len(cases)):
        case = cases[original_index]
        actual = actual_outputs[probe_offset]
        failures = []
        for name, expected in case["expected"].items():
            if name not in actual:
                failures.append(f"{name}: schedule replay produced no output")
                continue
            matches, error = _values_close(actual[name], expected)
            if not matches and error:
                failures.append(f"{name}: {error}")
        if failures:
            replay_number = probe_offset - len(cases) + 1
            prefix = f"Schedule replay {replay_number} failed: "
            existing = tests[original_index]["error_msg"]
            tests[original_index]["error_msg"] = "; ".join(
                part for part in (existing, prefix + "; ".join(failures)) if part
            )
            tests[original_index]["passed"] = False

    passed = sum(test["passed"] for test in tests)
    measured_case_time_ms = sum(case_timings[: len(cases)])
    schedule_probe_time_ms = sum(case_timings[len(cases) :])
    inspector_case = cases[schedule_probe_index]
    inspector_launches = launches[schedule_probe_index]
    simulation = None
    if inspector_launches:
        primary_launch = inspector_launches[0]
        simulation = {
            "case_name": inspector_case["name"],
            "grid": primary_launch["grid"],
            "block": primary_launch["block"],
            "logical": list(inspector_case["logical"]),
            "threads_launched": math.prod(primary_launch["grid"]) * math.prod(primary_launch["block"]),
            "launch_count": len(inspector_launches),
            "dynamic_shared_bytes": primary_launch["dynamic_shared_bytes"],
            "memory_events": [],
            "memory_event_count": 0,
            "memory_trace_available": False,
            "race_warnings": [],
            "outputs": actual_outputs[schedule_probe_index],
            "limitations": [
                "The CUDA C++ compatibility checker captures launch geometry and outputs, but cannot intercept raw-pointer memory reads and writes."
            ],
        }
    return {
        "success": passed == len(tests),
        "passed": passed,
        "total": len(tests),
        "compile_time_ms": compile_ms,
        "total_time_ms": measured_case_time_ms + schedule_probe_time_ms,
        "visible_case_time_ms": measured_case_time_ms,
        "schedule_probe_time_ms": schedule_probe_time_ms,
        "schedule_probe_count": len(schedule_probe_sources),
        "process_time_ms": run_ms,
        "wrapper_overhead_ms": max(0.0, run_ms - measured_case_time_ms - schedule_probe_time_ms),
        "tests": tests,
        "simulation": simulation,
        "stdout": "\n".join(
            line for line in execution.stdout.splitlines() if not line.startswith(("KFCASE", "KFOUT", "KFTIME", "KFLAUNCH"))
        ),
        "stderr": execution.stderr,
        "runtime": status,
    }
