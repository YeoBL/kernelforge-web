"""Dialect-specific reference solutions for the GPU curriculum.

The tensor-framework references deliberately favour clarity and portability:
they execute the curriculum's canonical work-item algorithm over ordinary
Python values, then materialise the result in the selected framework.  This
keeps one audited algorithmic source of truth for all 110 challenges while
still returning genuine PyTorch or JAX tensors on the active device.
"""

from __future__ import annotations

import ast
import re
from textwrap import indent

from gpu_judge.engine import _SPECS_BY_ID, _base_cases, _solution_body
from gpu_judge.runtimes.cuda_emulator import _logical_expressions, cuda_kernel_contract


def _python_expression(expression: str) -> str:
    expression = expression.replace(" / ", " // ")
    return re.sub(r"\b[A-Za-z_]\w*\b", lambda match: f"params[{match.group(0)!r}]", expression)


def _normalised_kernel_body(operation: str) -> str:
    lines = _solution_body(operation).splitlines()
    return "\n".join(
        line if index == 0 else (line[4:] if line.startswith("    ") else line)
        for index, line in enumerate(lines)
    )


def _tensor_model_code(task_id: str, runtime_id: str) -> str:
    spec = _SPECS_BY_ID[task_id]
    first = _base_cases(spec)[0]
    outputs = tuple(first["expected"])
    logical = tuple(_python_expression(value) for value in _logical_expressions(task_id))
    body = _solution_body(spec.operation)
    output_literal = repr(outputs)

    if runtime_id == "pytorch":
        imports = "import torch\nimport math"
        host_value = 'value.detach().cpu().tolist()'
        materialise = (
            "torch.tensor(data[name], device=buffers[name].device, "
            "dtype=buffers[name].dtype)"
        )
    else:
        imports = "import jax\nimport jax.numpy as jnp\nimport math"
        host_value = 'value.tolist()'
        materialise = "jnp.asarray(data[name], dtype=buffers[name].dtype)"

    return f'''{imports}

class WorkItem:
    def global_id(self, axis):
        return (self.x, self.y, self.z)[axis]

    def atomic_add(self, buffer, index, value):
        buffer[index] += value

    def atomic_min(self, buffer, index, value):
        buffer[index] = min(buffer[index], value)

    def atomic_max(self, buffer, index, value):
        buffer[index] = max(buffer[index], value)


def kernel(ctx, buffers, params):
    {body}


def solve(buffers, params):
    # Work on host values so the reference remains readable and deterministic;
    # the returned arrays are materialised by the selected framework.
    data = {{name: {host_value}
            for name, value in buffers.items()}}
    ctx = WorkItem()
    for z in range({logical[2]}):
        for y in range({logical[1]}):
            for x in range({logical[0]}):
                ctx.x, ctx.y, ctx.z = x, y, z
                kernel(ctx, data, params)
    output_names = {output_literal}
    return {{name: {materialise} for name in output_names}}
'''


class _DirectBody(ast.NodeTransformer):
    """Turn the canonical ctx/buffers/params body into direct scalar code."""

    def __init__(self, buffer_names: set[str], parameter_names: set[str]) -> None:
        self.buffer_names = buffer_names
        self.parameter_names = parameter_names

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.buffer_names or node.id in self.parameter_names:
            return ast.copy_location(ast.Name(id=f"local_{node.id}", ctx=node.ctx), node)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            if node.value.id in {"buffers", "params"} and isinstance(node.slice, ast.Constant):
                prefix = "buffer" if node.value.id == "buffers" else "parameter"
                return ast.copy_location(ast.Name(id=f"{prefix}_{node.slice.value}", ctx=node.ctx), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ctx"
            and node.func.attr == "global_id"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            return ast.copy_location(ast.Name(id=("global_x", "global_y", "global_z")[int(node.args[0].value)], ctx=ast.Load()), node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        node = self.generic_visit(node)
        call = node.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "ctx"
            and call.func.attr in {"atomic_add", "atomic_min", "atomic_max"}
            and len(call.args) == 3
        ):
            return node
        buffer, index, value = call.args
        target = ast.Subscript(value=buffer, slice=index, ctx=ast.Store())
        if call.func.attr == "atomic_add":
            return ast.copy_location(ast.AugAssign(target=target, op=ast.Add(), value=value), node)
        function = "min" if call.func.attr == "atomic_min" else "max"
        current = ast.Subscript(value=buffer, slice=index, ctx=ast.Load())
        return ast.copy_location(ast.Assign(targets=[target], value=ast.Call(func=ast.Name(function, ast.Load()), args=[current, value], keywords=[])), node)


def _direct_body(task_id: str) -> str:
    spec = _SPECS_BY_ID[task_id]
    ordered_overrides = {
        "sort": '''i = global_x
if i < parameter_n:
    for candidate in range(parameter_n):
        rank = 0
        for other in range(parameter_n):
            if buffer_x[other] < buffer_x[candidate] or (buffer_x[other] == buffer_x[candidate] and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = buffer_x[candidate]
''',
        "radix_sort": '''i = global_x
if i < parameter_n:
    for candidate in range(parameter_n):
        rank = 0
        for other in range(parameter_n):
            if buffer_x[other] < buffer_x[candidate] or (buffer_x[other] == buffer_x[candidate] and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = buffer_x[candidate]
''',
        "topk": '''i = global_x
if i < parameter_k:
    for candidate in range(parameter_n):
        rank = 0
        for other in range(parameter_n):
            if buffer_x[other] > buffer_x[candidate] or (buffer_x[other] == buffer_x[candidate] and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = buffer_x[candidate]
''',
        "parallel_merge": '''i = global_x
if i < parameter_m + parameter_n:
    total_count = parameter_m + parameter_n
    for candidate in range(total_count):
        candidate_value = buffer_a[candidate] if candidate < parameter_m else buffer_b[candidate - parameter_m]
        rank = 0
        for other in range(total_count):
            other_value = buffer_a[other] if other < parameter_m else buffer_b[other - parameter_m]
            if other_value < candidate_value or (other_value == candidate_value and other < candidate):
                rank += 1
        if rank == i:
            buffer_out[i] = candidate_value
''',
        "attention": '''feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_value_dim:
    highest = -1.0e30
    for key in range(parameter_seq):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        highest = max(highest, score / math.sqrt(parameter_dim * 1.0))
    normalizer = 0.0
    result = 0.0
    for key in range(parameter_seq):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        weight = math.exp(score / math.sqrt(parameter_dim * 1.0) - highest)
        normalizer += weight
        result += weight * buffer_v[key * parameter_value_dim + feature]
    buffer_out[query * parameter_value_dim + feature] = result / normalizer''',
        "causal_attention": '''feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_value_dim:
    highest = -1.0e30
    for key in range(query + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        highest = max(highest, score / math.sqrt(parameter_dim * 1.0))
    normalizer = 0.0
    result = 0.0
    for key in range(query + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        weight = math.exp(score / math.sqrt(parameter_dim * 1.0) - highest)
        normalizer += weight
        result += weight * buffer_v[key * parameter_value_dim + feature]
    buffer_out[query * parameter_value_dim + feature] = result / normalizer''',
        "sliding_attention": '''feature, query = global_x, global_y
if query < parameter_seq and feature < parameter_value_dim:
    first_key = max(0, query - parameter_window)
    last_key = min(parameter_seq - 1, query + parameter_window)
    highest = -1.0e30
    for key in range(first_key, last_key + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        highest = max(highest, score / math.sqrt(parameter_dim * 1.0))
    normalizer = 0.0
    result = 0.0
    for key in range(first_key, last_key + 1):
        score = 0.0
        for d in range(parameter_dim):
            score += buffer_q[query * parameter_dim + d] * buffer_k[key * parameter_dim + d]
        weight = math.exp(score / math.sqrt(parameter_dim * 1.0) - highest)
        normalizer += weight
        result += weight * buffer_v[key * parameter_value_dim + feature]
    buffer_out[query * parameter_value_dim + feature] = result / normalizer''',
        "bfs_grid": '''i = global_x
if i == 0:
    total = parameter_rows * parameter_cols
    for index in range(parameter_rows * parameter_cols):
        buffer_distances[index] = parameter_infinity
    buffer_distances[parameter_source] = 0
    for iteration in range(parameter_rows * parameter_cols):
        for cell in range(parameter_rows * parameter_cols):
            row = cell // parameter_cols
            col = cell % parameter_cols
            best = buffer_distances[cell]
            if buffer_grid[cell] == 0:
                if row > 0:
                    best = min(best, buffer_distances[cell - parameter_cols] + 1)
                if row + 1 < parameter_rows:
                    best = min(best, buffer_distances[cell + parameter_cols] + 1)
                if col > 0:
                    best = min(best, buffer_distances[cell - 1] + 1)
                if col + 1 < parameter_cols:
                    best = min(best, buffer_distances[cell + 1] + 1)
                buffer_distances[cell] = min(best, parameter_infinity)''',
    }
    if spec.operation in ordered_overrides:
        return ordered_overrides[spec.operation]
    parameters, _ = _contract(task_id)
    buffers = {name for name, _, pointer in parameters if pointer}
    scalars = {name for name, _, pointer in parameters if not pointer}
    wrapped = ast.parse("def reference():\n" + indent(_normalised_kernel_body(spec.operation), "    "), mode="exec")
    tree = ast.Module(body=wrapped.body[0].body, type_ignores=[])
    tree = _DirectBody(buffers, scalars).visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _contract(task_id: str) -> tuple[list[tuple[str, str, bool]], tuple[str, str, str]]:
    _, declarations, _ = cuda_kernel_contract(task_id)
    values: list[tuple[str, str, bool]] = []
    for declaration in declarations:
        name = declaration.rstrip().split()[-1].lstrip("*")
        pointer = "*" in declaration
        if "float" in declaration or "double" in declaration:
            kind = "float"
        elif "uint32" in declaration or "unsigned int" in declaration:
            kind = "uint32"
        elif "64" in declaration or "long" in declaration:
            kind = "int64"
        else:
            kind = "int"
        values.append((name, kind, pointer))
    logical = tuple(value.replace(" / ", " // ") for value in _logical_expressions(task_id))
    return values, logical


def _cute_model_code(task_id: str) -> str:
    parameters, logical = _contract(task_id)
    annotations = {
        "float": "cutlass.Float32", "uint32": "cutlass.Uint32",
        "int64": "cutlass.Int64", "int": "cutlass.Int32",
    }
    signature = ", ".join(
        f"{name}: {'cute.Tensor' if pointer else annotations[kind]}"
        for name, kind, pointer in parameters
    )
    arguments = ", ".join(name for name, _, _ in parameters)
    kernel_name = "task_kernel" if any(name == "kernel" for name, _, _ in parameters) else "kernel"
    aliases = "\n".join(
        f"    {'buffer' if pointer else 'parameter'}_{name} = {name}"
        for name, _, pointer in parameters
    )
    cute_tree = ast.parse(_direct_body(task_id), mode="exec")

    class CuteMath(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            node = self.generic_visit(node)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr == "pi":
                    return ast.copy_location(ast.Constant(3.141592653589793), node)
                return ast.copy_location(ast.Attribute(ast.Name("cute", ast.Load()), node.attr, ast.Load()), node)
            return node

    cute_tree = CuteMath().visit(cute_tree)
    ast.fix_missing_locations(cute_tree)
    body = indent(ast.unparse(cute_tree), " " * 16)
    return f'''import math
import cutlass
import cutlass.cute as cute

@cute.kernel
def {kernel_name}({signature}):
{aliases}
    for global_z in range({logical[2]}):
        for global_y in range({logical[1]}):
            for global_x in range({logical[0]}):
{body}

@cute.jit
def solve({signature}):
    {kernel_name}({arguments}).launch(grid=(1, 1, 1), block=(1, 1, 1))
'''


def _mojo_model_code(task_id: str) -> str:
    parameters, logical = _contract(task_id)
    mojo_name = lambda name: "output" if name == "out" else name
    scalar = {"float": "Float32", "uint32": "UInt32", "int64": "Int64", "int": "Int"}
    pointer_scalar = {"float": "Float32", "uint32": "UInt32", "int64": "Int64", "int": "Int32"}
    dtype = {"float": "float32", "uint32": "uint32", "int64": "int64", "int": "int32"}
    kernel_signature = ", ".join(
        f"{mojo_name(name)}: UnsafePointer[mut=True, {pointer_scalar[kind]}, MutAnyOrigin]" if pointer else f"{mojo_name(name)}: {scalar[kind]}"
        for name, kind, pointer in parameters
    )
    solve_signature = ", ".join(
        ["ctx: DeviceContext"] + [
            f"{mojo_name(name)}: DeviceBuffer[DType.{dtype[kind]}]" if pointer else f"{mojo_name(name)}: {scalar[kind]}"
            for name, kind, pointer in parameters
        ]
    )
    arguments = ", ".join(mojo_name(name) for name, _, _ in parameters)
    kernel_name = "task_kernel" if any(name == "kernel" for name, _, _ in parameters) else "kernel"
    required_kernel = "def kernel():\n    pass\n\n" if kernel_name != "kernel" else ""
    aliases = "\n".join(
        f"    {'buffer' if pointer else 'parameter'}_{name} = {mojo_name(name)}"
        for name, _, pointer in parameters
    )
    mojo_tree = ast.parse(_direct_body(task_id), mode="exec")

    class MojoTypes(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, float):
                return ast.copy_location(ast.Call(ast.Name("Float32", ast.Load()), [node], []), node)
            return node

        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            node = self.generic_visit(node)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                if node.attr == "pi":
                    return ast.copy_location(ast.Call(ast.Name("Float32", ast.Load()), [ast.Constant(3.141592653589793)], []), node)
                return ast.copy_location(ast.Name(node.attr, ast.Load()), node)
            return node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "float" and node.args:
                return ast.copy_location(ast.Attribute(ast.Name("Float32", ast.Load()), "inf", ast.Load()), node)
            return node

    mojo_tree = MojoTypes().visit(mojo_tree)
    ast.fix_missing_locations(mojo_tree)
    body = indent(ast.unparse(mojo_tree), " " * 16)
    return f'''from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer
from std.math import cos, exp, log, log1p, sin, sqrt, tanh

{required_kernel}def {kernel_name}({kernel_signature}):
{aliases}
    for global_z in range({logical[2]}):
        for global_y in range({logical[1]}):
            for global_x in range({logical[0]}):
{body}

def solve({solve_signature}) raises:
    ctx.enqueue_function[{kernel_name}]({arguments}, grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
'''


class _TritonBody(_DirectBody):
    pointer_names: set[str]

    def __init__(self, pointer_names: set[str], parameter_names: set[str]) -> None:
        super().__init__(pointer_names, parameter_names)
        self.pointer_names = {f"buffer_{name}" for name in pointer_names}

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        node = super().visit_Subscript(node)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.pointer_names:
            pointer = ast.BinOp(left=ast.Name(node.value.id, ast.Load()), op=ast.Add(), right=node.slice)
            if isinstance(node.ctx, ast.Load):
                return ast.copy_location(ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "load", ast.Load()), args=[pointer], keywords=[]), node)
        return node

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        transformed = super().visit_Expr(node)
        if isinstance(transformed, ast.AugAssign):
            return self.visit_AugAssign(transformed)
        if isinstance(transformed, ast.Assign):
            return self.visit_Assign(transformed)
        return transformed

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        original_targets = node.targets
        node = self.generic_visit(node)
        if len(original_targets) == 1 and isinstance(original_targets[0], ast.Subscript):
            target = original_targets[0]
            direct = _DirectBody(set(), set()).visit_Subscript(target)
            if isinstance(direct, ast.Subscript) and isinstance(direct.value, ast.Name) and direct.value.id in self.pointer_names:
                pointer = ast.BinOp(left=ast.Name(direct.value.id, ast.Load()), op=ast.Add(), right=self.visit(direct.slice))
                return ast.copy_location(ast.Expr(ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "store", ast.Load()), args=[pointer, node.value], keywords=[])), node)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        target = node.target
        if isinstance(target, ast.Subscript):
            direct = _DirectBody(set(), set()).visit_Subscript(target)
            if isinstance(direct, ast.Subscript) and isinstance(direct.value, ast.Name) and direct.value.id in self.pointer_names:
                pointer = ast.BinOp(left=ast.Name(direct.value.id, ast.Load()), op=ast.Add(), right=self.visit(direct.slice))
                current = ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "load", ast.Load()), args=[pointer], keywords=[])
                value = self.visit(node.value)
                combined = ast.BinOp(left=current, op=node.op, right=value)
                return ast.copy_location(ast.Expr(ast.Call(func=ast.Attribute(ast.Name("tl", ast.Load()), "store", ast.Load()), args=[pointer, combined], keywords=[])), node)
        return self.generic_visit(node)

    def visit_For(self, node: ast.For) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
            node.iter.func = ast.Attribute(ast.Name("tl", ast.Load()), "static_range", ast.Load())
            class ConstexprAliases(ast.NodeTransformer):
                def visit_Name(self, item: ast.Name) -> ast.AST:
                    if item.id.startswith("parameter_"):
                        return ast.copy_location(ast.Name(item.id.removeprefix("parameter_"), item.ctx), item)
                    return item
            node.iter.args = [ConstexprAliases().visit(arg) for arg in node.iter.args]
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
            return ast.copy_location(ast.Attribute(ast.Name("tl", ast.Load()), node.attr, ast.Load()), node)
        return node


def _triton_model_code(task_id: str) -> str:
    parameters, logical = _contract(task_id)
    pointers = {name for name, _, pointer in parameters if pointer}
    scalars = {name for name, _, pointer in parameters if not pointer}
    tree = ast.parse(_direct_body(task_id), mode="exec")
    tree = _TritonBody(pointers, scalars).visit(tree)
    ast.fix_missing_locations(tree)
    body = indent(ast.unparse(tree), " " * 16)
    signature = ", ".join(
        [name if pointer else f"{name}: tl.constexpr" for name, _, pointer in parameters]
        + ["KF_SINGLE_PROGRAM: tl.constexpr"]
    )
    aliases = "\n".join(
        f"    {'buffer' if pointer else 'parameter'}_{name} = {name}"
        for name, _, pointer in parameters
    )
    return f'''import triton
import triton.language as tl

@triton.jit
def kernel({signature}):
{aliases}
    for global_z in tl.static_range(0, {logical[2]}):
        for global_y in tl.static_range(0, {logical[1]}):
            for global_x in tl.static_range(0, {logical[0]}):
{body}
'''


def model_solution_for(task_id: str, runtime_id: str) -> str:
    """Return the authored reference for one supported public dialect."""
    if runtime_id in {"pytorch", "jax"}:
        return _tensor_model_code(task_id, runtime_id)
    if runtime_id == "triton":
        return _triton_model_code(task_id)
    if runtime_id == "mojo":
        return _mojo_model_code(task_id)
    if runtime_id == "cute":
        return _cute_model_code(task_id)
    return ""


__all__ = ["model_solution_for"]
