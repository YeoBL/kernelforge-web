from __future__ import annotations

import unittest

from gpu_judge import get_gpu_task
from gpu_judge.runtimes.registry import execute_runtime, starter_for
from gpu_judge.runtimes.triton_compat import (
    TritonBufferMap,
    TritonCompatibilityError,
    compile_triton_source,
)


ORCHESTRATED_VECTOR_ADD = """import triton
import triton.language as tl

@triton.jit
def copy_kernel(a, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, tl.load(a + offsets, mask=mask), mask=mask)

@triton.jit
def add_kernel(b, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    current = tl.load(out + offsets, mask=mask)
    right = tl.load(b + offsets, mask=mask)
    tl.store(out + offsets, current + right, mask=mask)

def solve(buffers, params):
    block = 4
    grid = (triton.cdiv(params["n"], block),)
    copy_kernel[grid](buffers["a"], buffers["out"], params["n"], BLOCK=block)
    add_kernel[grid](buffers["b"], buffers["out"], params["n"], BLOCK=block)
"""


LEGACY_VECTOR_ADD = """import triton
import triton.language as tl

@triton.jit
def kernel(a, b, out, n, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr, BLOCK_Z: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_X + tl.arange(0, BLOCK_X)
    mask = offsets < n
    left = tl.load(a + offsets, mask=mask)
    right = tl.load(b + offsets, mask=mask)
    tl.store(out + offsets, left + right, mask=mask)
"""


class TritonOrchestrationTests(unittest.TestCase):
    def test_buffer_map_allocates_backend_owned_scratch(self) -> None:
        allocations: list[tuple[object, str]] = []
        output = [1.0, 2.0]
        buffers = TritonBufferMap(
            {"out": output},
            lambda reference, name, count: allocations.append((reference, name)) or [0.0] * count,
        )
        first = buffers.scratch_like("out")
        second = buffers.scratch_like("out")
        self.assertEqual(first, [0.0, 0.0])
        self.assertEqual(second, [0.0, 0.0])
        self.assertEqual([name for _, name in allocations], ["_scratch_0_out", "_scratch_1_out"])
        self.assertEqual(buffers.scratch(5, like="out"), [0.0] * 5)

    def test_solve_can_launch_multiple_jit_helpers(self) -> None:
        compiled = compile_triton_source(ORCHESTRATED_VECTOR_ADD)
        self.assertTrue(compiled.has_orchestrator)
        self.assertEqual(set(compiled.kernels), {"copy_kernel", "add_kernel"})

        result = execute_runtime("vector_add", ORCHESTRATED_VECTOR_ADD, "triton")
        self.assertTrue(result["success"], result)

    def test_legacy_single_kernel_auto_launch_still_works(self) -> None:
        compiled = compile_triton_source(LEGACY_VECTOR_ADD)
        self.assertFalse(compiled.has_orchestrator)
        self.assertEqual(compiled.kernel().name, "kernel")

        result = execute_runtime("vector_add", LEGACY_VECTOR_ADD, "triton")
        self.assertTrue(result["success"], result)

    def test_multiple_kernels_require_an_orchestrator(self) -> None:
        source = ORCHESTRATED_VECTOR_ADD.rsplit("def solve", 1)[0]
        result = execute_runtime("vector_add", source, "triton")
        self.assertFalse(result["success"])
        self.assertIn("Choose a kernel explicitly", result["traceback"])

    def test_solve_signature_is_exact(self) -> None:
        source = ORCHESTRATED_VECTOR_ADD.replace(
            "def solve(buffers, params):",
            "def solve(buffers, params, scratch=None):",
        )
        with self.assertRaisesRegex(TritonCompatibilityError, "exactly"):
            compile_triton_source(source)

    def test_solve_must_return_none(self) -> None:
        source = ORCHESTRATED_VECTOR_ADD + "\n# function body above returns None\n"
        source = source.replace(
            '    add_kernel[grid](buffers["b"], buffers["out"], params["n"], BLOCK=block)\n',
            '    add_kernel[grid](buffers["b"], buffers["out"], params["n"], BLOCK=block)\n    return buffers["out"]\n',
        )
        result = execute_runtime("vector_add", source, "triton")
        self.assertFalse(result["success"])
        self.assertTrue(
            all("must launch JIT kernels and return None" in test["error_msg"] for test in result["tests"]),
            result,
        )

    def test_generated_starter_documents_and_uses_solve_contract(self) -> None:
        task = get_gpu_task("vector_add")
        assert task is not None
        source = starter_for("vector_add", "triton", task["initial_code"])
        compiled = compile_triton_source(source)
        self.assertTrue(compiled.has_orchestrator)
        self.assertIn("def solve(buffers, params):", source)
        self.assertIn("kernel[grid]", source)


if __name__ == "__main__":
    unittest.main()
