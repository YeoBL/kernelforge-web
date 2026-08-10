"""Smoke-test every GPU-track correctness dialect against shared fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gpu_judge.runtimes import execute_runtime, runtime_capabilities
from gpu_judge.runtimes.cuda_emulator_validation import SAMPLES as CUDA_SAMPLES


VECTOR_ADD_SOURCES = {
    "cuda": CUDA_SAMPLES["vector_add"],
    "triton": """import triton
import triton.language as tl

@triton.jit
def kernel(a, b, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, tl.load(a + offsets, mask=mask) + tl.load(b + offsets, mask=mask), mask=mask)
""",
    "pytorch": """import torch

def solve(buffers, params):
    return buffers["a"] + buffers["b"]
""",
    "jax": """import jax.numpy as jnp

def solve(buffers, params):
    return buffers["a"] + buffers["b"]
""",
    "mojo": """from std.gpu import block_idx, block_dim, thread_idx
from std.gpu.host import DeviceContext, DeviceBuffer
from std.memory import UnsafePointer

def kernel(a: UnsafePointer[mut=True, Float32, MutAnyOrigin], b: UnsafePointer[mut=True, Float32, MutAnyOrigin], output: UnsafePointer[mut=True, Float32, MutAnyOrigin], n: Int):
    var i = block_idx.x * block_dim.x + thread_idx.x
    if i < n:
        output[i] = a[i] + b[i]

def solve(ctx: DeviceContext, a: DeviceBuffer[DType.float32], b: DeviceBuffer[DType.float32], output: DeviceBuffer[DType.float32], n: Int) raises:
    ctx.enqueue_function[kernel](a, b, output, n, grid_dim=((n + 127) // 128, 1, 1), block_dim=(128, 1, 1))
""",
    "cute": """import cutlass
import cutlass.cute as cute

@cute.kernel
def kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, n: cutlass.Int32):
    thread_x, _, _ = cute.arch.thread_idx()
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    i = block_x * block_dim_x + thread_x
    if i < n:
        out[i] = a[i] + b[i]

@cute.jit
def solve(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, n: cutlass.Int32):
    kernel(a, b, out, n).launch(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))
""",
}


def main() -> int:
    runtime_ids = {runtime["id"] for runtime in runtime_capabilities()["runtimes"]}
    expected = set(VECTOR_ADD_SOURCES)
    if runtime_ids != expected:
        raise AssertionError(f"Runtime registry mismatch: expected {sorted(expected)}, got {sorted(runtime_ids)}")

    for runtime_id, source in VECTOR_ADD_SOURCES.items():
        result = execute_runtime("vector_add", source, runtime_id)
        if not result.get("success"):
            raise AssertionError(f"{runtime_id} vector_add failed: {result}")
        print(f"✓ {runtime_id}: {result['passed']}/{result['total']} shared cases")

    for task_id in ("matrix_add", "count_volume_value"):
        result = execute_runtime(task_id, CUDA_SAMPLES[task_id], "cuda")
        if not result.get("success"):
            raise AssertionError(f"cuda {task_id} failed: {result}")
        print(f"✓ cuda {task_id}: {result['passed']}/{result['total']} shared cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
