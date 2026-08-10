"""A constrained CuTe-shaped source adapter for KernelForge correctness tests.

CuTe is a C++ template DSL used together with CUDA.  Its layouts, tiled copies,
and MMA operations are compile-time abstractions, so a Python CPU simulator
cannot faithfully interpret arbitrary CuTe programs.  This module therefore
defines an explicit *KernelForge CuTe correctness profile*: C++-shaped scalar
code using the same portable ``kernel(ctx, buffers, params)`` ABI as the rest
of KernelForge.  It is useful for indexing and output-correctness exercises,
but must never be described as a CuTe compiler or performance simulator.

Example profile source::

    KF_CUTE_KERNEL(kernel, ctx, buffers, params) {
      auto i = ctx.global_id(0);
      if (i < params["n"]) {
        buffers["out"][i] = buffers["a"][i] + buffers["b"][i];
      }
    }
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeDescriptor:
    id: str
    label: str
    execution: str
    supported: tuple[str, ...]
    unsupported: tuple[str, ...]


CUTE_RUNTIME = RuntimeDescriptor(
    id="cute-profile",
    label="CuTe-shaped correctness profile",
    execution="Translated to the KernelForge CPU simulator; no CUDA or CuTe compiler is invoked.",
    supported=(
        "one KF_CUTE_KERNEL with ctx, buffers, and params",
        "scalar locals, assignments, if/else, and counted for loops",
        "scalar buffer accesses and ctx atomic helpers",
        "std:: math and min/max scalar helpers",
    ),
    unsupported=(
        "#include, CUDA launches, __global__, device pointers, and shared memory",
        "cute::Tensor, Layout, Shape, Stride, make_tensor, and tensor partitioning",
        "templates, constexpr, concepts, C++ overload resolution, and MMA/copy atoms",
        "GPU code generation, performance timing, and actual CuTe diagnostics",
    ),
)


CUTE_STARTER = '''// KernelForge CuTe-shaped correctness profile — CPU simulator
// This is not compiled by NVCC or the CuTe DSL.
KF_CUTE_KERNEL(kernel, ctx, buffers, params) {
  auto i = ctx.global_id(0);
  // TODO: guard i and write the output buffer.
}
'''


class CuteProfileError(ValueError):
    """Raised when source requires a real CUDA/CuTe C++ toolchain."""


_UNSUPPORTED = {
    r"^\s*#\s*include": "C++ headers",
    r"\b__global__\b|\b__device__\b|\b__host__\b": "CUDA function qualifiers",
    r"\bthreadIdx\b|\bblockIdx\b|\bblockDim\b|\bgridDim\b": "raw CUDA built-ins",
    r"\b__shared__\b|\b__syncthreads\b": "CUDA shared memory or barriers",
    r"\bcute\s*::|\bmake_tensor\b|\bmake_layout\b|\bTiledMMA\b|\bTiledCopy\b": "CuTe tensor/layout operations",
    r"\btemplate\s*<|\bconstexpr\b|\bconcept\b": "C++ compile-time features",
    r"<<<|>>>": "CUDA launches",
}


def _remove_comments(source: str) -> str:
    source = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return "\n".join(line.split("//", 1)[0] for line in source.splitlines())


def _normalise_expression(expression: str) -> str:
    expression = expression.strip()
    expression = re.sub(r"\btrue\b", "True", expression)
    expression = re.sub(r"\bfalse\b", "False", expression)
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression)
    expression = re.sub(r"\bstd::(exp|sqrt|tanh|log|sin|cos)\b", r"math.\1", expression)
    expression = re.sub(r"\bstd::(min|max)\b", r"\1", expression)
    expression = re.sub(r"\b(?:static_cast|reinterpret_cast)\s*<[^>]+>\s*\(", "(", expression)
    expression = re.sub(r"\((?:float|double|int|long|size_t)\)\s*", "", expression)
    if "?" in expression:
        raise CuteProfileError("The CuTe correctness profile does not support C++ ternary expressions; use an if/else block.")
    return expression.strip()


def _counted_for(statement: str) -> str | None:
    """Translate `for (int i = start; i < stop; ++i)` to Python range."""
    match = re.fullmatch(
        r"for\s*\(\s*(?:auto|int|long|size_t)\s+([A-Za-z_]\w*)\s*=\s*(.+?)\s*;\s*\1\s*<\s*(.+?)\s*;\s*(?:\+\+\1|\1\+\+)\s*\)",
        statement,
    )
    if not match:
        return None
    variable, start, stop = match.groups()
    return f"for {variable} in range({_normalise_expression(start)}, {_normalise_expression(stop)}):"


def _statement_to_python(statement: str) -> str:
    statement = statement.strip().rstrip(";").strip()
    if not statement:
        return ""
    counted = _counted_for(statement)
    if counted is not None:
        return counted
    if statement.startswith("if "):
        match = re.fullmatch(r"if\s*\((.*)\)", statement)
        if not match:
            raise CuteProfileError("Use `if (condition) {` in the CuTe correctness profile.")
        return f"if {_normalise_expression(match.group(1))}:"
    if statement.startswith("else if "):
        match = re.fullmatch(r"else\s+if\s*\((.*)\)", statement)
        if not match:
            raise CuteProfileError("Use `else if (condition) {` in the CuTe correctness profile.")
        return f"elif {_normalise_expression(match.group(1))}:"
    if statement == "else":
        return "else:"
    statement = re.sub(r"^(?:auto|int|long|size_t|float|double|bool)\s+([A-Za-z_]\w*)\s*=", r"\1 =", statement)
    statement = re.sub(r"^\+\+([A-Za-z_]\w*)$", r"\1 += 1", statement)
    statement = re.sub(r"^([A-Za-z_]\w*)\+\+$", r"\1 += 1", statement)
    return _normalise_expression(statement)


def translate_cute_profile(source: str) -> str:
    """Translate the explicit scalar profile into a portable Python kernel.

    Integration contract: execute the returned code with ``math`` available,
    then pass the resulting ``kernel(ctx, buffers, params)`` to
    ``gpu_judge.engine._run_case``.  Do not call this a C++ or CuTe compile.
    """
    if not source.strip():
        raise CuteProfileError("No CuTe-profile source was provided.")
    for pattern, feature in _UNSUPPORTED.items():
        if re.search(pattern, source, flags=re.MULTILINE):
            raise CuteProfileError(
                f"This source uses {feature}, which requires a real CUDA/CuTe toolchain. "
                "KernelForge only emulates the documented scalar correctness profile."
            )

    lines = _remove_comments(source).splitlines()
    output: list[str] = []
    indent = 0
    saw_header = False

    for line_number, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text:
            continue
        if text == "}":
            indent -= 1
            if indent < 0:
                raise CuteProfileError(f"Unexpected closing brace on line {line_number}.")
            continue
        header = re.fullmatch(
            r"KF_CUTE_KERNEL\s*\(\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*\)\s*\{",
            text,
        )
        if header:
            if saw_header or indent != 0:
                raise CuteProfileError("The profile supports exactly one top-level KF_CUTE_KERNEL.")
            name, ctx, buffers, params = header.groups()
            if name != "kernel":
                raise CuteProfileError("Name the entry point `kernel` so KernelForge can execute it.")
            output.append(f"def kernel({ctx}, {buffers}, {params}):")
            saw_header = True
            indent = 1
            continue
        if not saw_header:
            raise CuteProfileError(
                f"Expected `KF_CUTE_KERNEL(kernel, ctx, buffers, params) {{` before line {line_number}."
            )
        opens = text.endswith("{")
        if opens:
            text = text[:-1].rstrip()
        if text.startswith("}"):
            # `} else {` is the only combined-brace spelling in the profile.
            if not re.fullmatch(r"}\s*else\s*", text):
                raise CuteProfileError(f"Unsupported brace structure on line {line_number}.")
            indent -= 1
            text = "else"
        statement = _statement_to_python(text)
        if statement:
            output.append("    " * indent + statement)
        if opens:
            if not statement.endswith(":"):
                raise CuteProfileError(f"A block on line {line_number} must start with if, else if, else, or a counted for loop.")
            indent += 1

    if not saw_header:
        raise CuteProfileError("Expected one KF_CUTE_KERNEL entry point.")
    if indent != 0:
        raise CuteProfileError("Unclosed brace in the CuTe correctness-profile source.")
    translated = "\n".join(output) + "\n"
    try:
        compile(translated, "<cute_profile>", "exec")
    except SyntaxError as error:
        raise CuteProfileError(
            "This source is outside the CuTe-shaped scalar correctness profile. "
            "Use simple scalar statements and explicit braces."
        ) from error
    return translated


def self_check() -> None:
    """Fast smoke check for integrators; it deliberately does not execute code."""
    translated = translate_cute_profile(CUTE_STARTER)
    if "def kernel(ctx, buffers, params):" not in translated:
        raise AssertionError("CuTe profile starter did not produce the portable kernel ABI")


if __name__ == "__main__":
    self_check()
