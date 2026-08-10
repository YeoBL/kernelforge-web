"""Audited wall-clock limits for KernelForge's Modal grading functions."""

from __future__ import annotations


# Limits include framework import, compilation/JIT, all 30 correctness cases,
# result serialization, and clearance above observed successful runs. Queue
# time is outside the Function container and is not billed as execution time.
CLOUD_TIMEOUT_SECONDS: dict[str, int] = {
    "cuda": 75,
    "triton": 30,
    "pytorch": 20,
    "jax": 30,
    "mojo": 60,
    "cute": 35,
}

# Highest worker time observed in the validation pass used to choose the
# limits. CUDA is the maximum across all 110 model solutions and prior audited
# batches; the other dialects are genuine vector-add compile/execution probes.
OBSERVED_SUCCESS_WORKER_SECONDS: dict[str, float] = {
    "cuda": 19.976,
    "triton": 8.716,
    "pytorch": 5.809,
    "jax": 3.495,
    "mojo": 22.383,
    "cute": 7.795,
}

# CUDA has three sequential phases. Keeping each phase below the outer limit
# returns a useful failure where possible instead of waiting for Modal's hard
# function timeout.
CUDA_COMPILE_TIMEOUT_SECONDS = 15.0
# Five warmed-up attempts at the largest 5 s task limit can legitimately use
# about 25 s before correctness fixtures and harness overhead are counted.
# Keep this ceiling above that envelope so a slow-but-terminating kernel can
# return a proper TLE verdict instead of losing its benchmark diagnostics.
CUDA_RUN_TIMEOUT_SECONDS = 45.0
CUDA_SANITIZER_TIMEOUT_SECONDS = 12.0

# The official Mojo command performs compilation and execution in one child
# process. Leave ten seconds for harness generation and result serialization.
MOJO_PROCESS_TIMEOUT_SECONDS = 50.0


__all__ = [
    "CLOUD_TIMEOUT_SECONDS",
    "OBSERVED_SUCCESS_WORKER_SECONDS",
    "CUDA_COMPILE_TIMEOUT_SECONDS",
    "CUDA_RUN_TIMEOUT_SECONDS",
    "CUDA_SANITIZER_TIMEOUT_SECONDS",
    "MOJO_PROCESS_TIMEOUT_SECONDS",
]
