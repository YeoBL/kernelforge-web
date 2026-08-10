"""A deliberately small, CPU-only Mojo *syntax* adapter for KernelForge.

This is not the Mojo compiler and does not claim to implement Mojo's type,
ownership, SIMD, pointer, or compile-time semantics.  It translates a narrow
teaching subset into KernelForge's existing portable kernel ABI:

    fn kernel(ctx: KernelContext, buffers: Buffers, params: Params):
        let i = ctx.global_id(0)
        if i < params["n"]:
            buffers["out"][i] = buffers["a"][i] + buffers["b"][i]

The translated Python is then run by the same CPU grid simulator and reference
tests as the native KernelForge track.  Its value is source-level correctness
feedback for simple scalar kernels on machines where the Mojo toolchain is not
installed; it is explicitly not a compatibility promise for real Mojo code.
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


MOJO_RUNTIME = RuntimeDescriptor(
    id="mojo-subset",
    label="Mojo teaching subset",
    execution="Translated to the KernelForge CPU simulator; no Mojo compiler is invoked.",
    supported=(
        "fn functions with scalar parameters",
        "let and var declarations",
        "if/elif/else and range loops",
        "scalar arithmetic, buffer indexing, and ctx atomic helpers",
    ),
    unsupported=(
        "Mojo stdlib imports and packages",
        "SIMD, DType, Tensor, LayoutTensor, and pointers",
        "ownership/borrow checking, traits, structs, and comptime features",
        "GPU code generation, hardware timing, and compiler diagnostics",
    ),
)


MOJO_STARTER = '''# KernelForge Mojo teaching subset — CPU correctness simulator
# This is source-compatible only with the supported subset documented in the UI.
fn kernel(ctx: KernelContext, buffers: Buffers, params: Params):
    let i = ctx.global_id(0)
    # TODO: guard i and write the output buffer.
'''


class MojoSubsetError(ValueError):
    """Raised when submitted source needs a real Mojo compiler."""


_UNSUPPORTED = {
    r"\bcomptime\b": "compile-time parameters",
    r"\bSIMD\b": "SIMD values",
    r"\bDType\b": "DType values",
    r"\bLayoutTensor\b": "layout tensors",
    r"\bTensor\b": "tensor values",
    r"\bUnsafePointer\b": "unsafe pointers",
    r"\bstruct\b": "struct declarations",
    r"\btrait\b": "traits",
    r"\bborrowed\b|\binout\b|\bmut\b": "ownership modifiers",
    r"@\w+": "decorators",
}


def _split_parameters(parameters: str) -> list[str]:
    """Split a signature's comma-separated parameters outside brackets."""
    pieces: list[str] = []
    start, depth = 0, 0
    for index, char in enumerate(parameters):
        if char in "([<{":
            depth += 1
        elif char in ")]>":
            depth -= 1
        elif char == "," and depth == 0:
            pieces.append(parameters[start:index])
            start = index + 1
    pieces.append(parameters[start:])
    return [piece.strip() for piece in pieces if piece.strip()]


def _parameter_name(parameter: str) -> str:
    parameter = re.sub(r"^(?:mut|borrowed|inout)\s+", "", parameter.strip())
    name = parameter.split(":", 1)[0].split("=", 1)[0].strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise MojoSubsetError(f"Cannot translate Mojo parameter `{parameter}`. Use a simple scalar parameter name.")
    return name


def _translate_signature(line: str, line_number: int) -> str | None:
    match = re.fullmatch(
        r"(?P<indent>\s*)fn\s+(?P<name>[A-Za-z_]\w*)\s*\((?P<params>.*)\)\s*(?:->\s*[^:]+)?\s*:\s*",
        line,
    )
    if not match:
        return None
    parameters = ", ".join(_parameter_name(item) for item in _split_parameters(match.group("params")))
    return f"{match.group('indent')}def {match.group('name')}({parameters}):"


def _translate_statement(line: str, line_number: int) -> str:
    indent, body = re.match(r"(\s*)(.*)", line).groups()  # type: ignore[union-attr]
    body = re.sub(r"^(?:let|var)\s+", "", body)
    # A typed local declaration such as `let i: Int = ...` becomes `i = ...`.
    body = re.sub(r"^([A-Za-z_]\w*)\s*:\s*[^=]+\s*=", r"\1 =", body)
    body = re.sub(r"\btrue\b", "True", body)
    body = re.sub(r"\bfalse\b", "False", body)
    body = re.sub(r"\b(?:Int|Int32|Int64|UInt|UInt32|UInt64)\s*\(", "int(", body)
    body = re.sub(r"\b(?:Float16|Float32|Float64|Float)\s*\(", "float(", body)
    return indent + body


def translate_mojo_subset(source: str) -> str:
    """Translate a documented scalar Mojo subset to the portable kernel ABI.

    The result must be executed in the same namespace as ``gpu_judge.engine``:
    ``math`` plus a callable ``kernel(ctx, buffers, params)``.  Callers should
    show :class:`MojoSubsetError` verbatim, rather than presenting it as a Mojo
    compiler error.
    """
    if not source.strip():
        raise MojoSubsetError("No Mojo source was provided.")
    for pattern, feature in _UNSUPPORTED.items():
        if re.search(pattern, source):
            raise MojoSubsetError(
                f"The KernelForge Mojo teaching subset does not emulate {feature}. "
                "Use the portable scalar kernel contract or select a real Mojo runner."
            )

    output: list[str] = []
    for line_number, original in enumerate(source.splitlines(), start=1):
        # Mojo uses // comments; preserving the code before one is sufficient
        # for this teaching subset.  Floor division is not part of the profile.
        line = original.split("//", 1)[0].rstrip()
        if not line.strip():
            output.append("")
            continue
        if re.match(r"\s*(?:from\s+\S+\s+import\s+\S+|import\s+\S+)\s*$", line):
            raise MojoSubsetError(
                "The KernelForge Mojo teaching subset has no module-import surface. "
                "Use the provided scalar helpers or select a real Mojo runner."
            )
        signature = _translate_signature(line, line_number)
        output.append(signature if signature is not None else _translate_statement(line, line_number))

    translated = "\n".join(output).strip() + "\n"
    try:
        compile(translated, "<mojo_subset>", "exec")
    except SyntaxError as error:
        location = f" at translated line {error.lineno}" if error.lineno else ""
        raise MojoSubsetError(
            "This source is outside the KernelForge Mojo teaching subset" + location +
            ". Use indentation-based fn/let/var scalar code and the portable kernel ABI."
        ) from error
    return translated


def self_check() -> None:
    """Fast smoke check for integrators; it deliberately does not execute code."""
    translated = translate_mojo_subset(MOJO_STARTER)
    if "def kernel(ctx, buffers, params):" not in translated:
        raise AssertionError("Mojo starter did not produce the portable kernel ABI")


if __name__ == "__main__":
    self_check()
