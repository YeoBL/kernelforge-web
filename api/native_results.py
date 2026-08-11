"""Authoritative-result checks shared by grading and model-solution audits.

Compatibility interpreters are useful developer scaffolding, but they are not
grading authorities.  A result may produce an accepted verdict, mark a model
ready, or seed a baseline only when it carries the explicit attestation added
by KernelForge's native Modal worker.
"""

from __future__ import annotations

import math
from typing import Any


GPU_RUNTIME_IDS = ("cuda", "triton", "pytorch", "jax", "mojo", "cute")
EXPECTED_GPU_CASES = 30
NATIVE_EXECUTION_MODE = "nvidia_cloud"
NATIVE_AUTHORITY = "modal_native"
NATIVE_PROVIDER = "modal"


def native_attestation_error(result: Any, *, expected_runtime_id: str) -> str | None:
    """Return why a result is not an attested native Modal execution."""

    if expected_runtime_id not in GPU_RUNTIME_IDS:
        return f"Unknown native GPU runtime {expected_runtime_id!r}."
    if not isinstance(result, dict):
        return "Modal returned an invalid result payload."

    execution = result.get("execution")
    if not isinstance(execution, dict):
        return "Result is missing native execution metadata."
    if execution.get("mode") != NATIVE_EXECUTION_MODE:
        return "Result was not produced by native NVIDIA cloud execution."
    if execution.get("authority") != NATIVE_AUTHORITY:
        return "Result is missing the native Modal authority attestation."

    cloud = result.get("cloud")
    if not isinstance(cloud, dict) or cloud.get("provider") != NATIVE_PROVIDER:
        return "Result is missing Modal provider metadata."
    actual_runtime_id = result.get("runtime_id") or cloud.get("runtime_id")
    if actual_runtime_id != expected_runtime_id:
        return (
            f"Checker runtime mismatch: expected {expected_runtime_id!r}, "
            f"got {actual_runtime_id!r}."
        )
    device = cloud.get("device")
    if not isinstance(device, str) or not device.strip():
        return "Result is missing the NVIDIA device name."
    return None


def native_acceptance_error(
    result: Any,
    *,
    expected_runtime_id: str,
    expected_cases: int = EXPECTED_GPU_CASES,
) -> str | None:
    """Return why a result cannot authoritatively count as accepted."""

    attestation_error = native_attestation_error(
        result, expected_runtime_id=expected_runtime_id
    )
    if attestation_error:
        return attestation_error
    assert isinstance(result, dict)
    if result.get("success") is not True:
        return "The native checker did not report success."
    if result.get("passed") != expected_cases or result.get("total") != expected_cases:
        return (
            f"Incomplete native result: expected {expected_cases}/{expected_cases}, got "
            f"{result.get('passed')!r}/{result.get('total')!r}."
        )
    tests = result.get("tests")
    if (
        not isinstance(tests, list)
        or len(tests) != expected_cases
        or any(
            not isinstance(test, dict) or test.get("passed") is not True
            for test in tests
        )
    ):
        return "Native result does not contain every passing correctness case."
    return None


def native_performance_baseline_error(
    result: Any, *, expected_runtime_id: str
) -> str | None:
    """Return why a result cannot calibrate a timing/leaderboard baseline."""

    acceptance_error = native_acceptance_error(
        result, expected_runtime_id=expected_runtime_id
    )
    if acceptance_error:
        return acceptance_error
    if expected_runtime_id != "cuda":
        return "Only CUDA currently emits a native device-event benchmark."
    assert isinstance(result, dict)
    execution = result["execution"]
    if execution.get("performance_valid") is not True:
        return "Native result does not mark its performance data as valid."
    benchmark = result.get("benchmark")
    if not isinstance(benchmark, dict):
        return "Native result is missing its CUDA benchmark."
    if benchmark.get("authority") != NATIVE_AUTHORITY:
        return "Benchmark is missing native Modal provenance."
    if benchmark.get("timing_source") != "cuda_event":
        return "Benchmark was not measured with CUDA events."
    timings = benchmark.get("timings_ms")
    if not isinstance(timings, list) or not timings:
        return "Benchmark does not contain measured attempts."
    try:
        numbers = [float(value) for value in timings]
    except (TypeError, ValueError):
        return "Benchmark timings are not numeric."
    if any(not math.isfinite(value) or value < 0 for value in numbers):
        return "Benchmark timings must be finite non-negative values."
    if benchmark.get("attempts") != len(numbers):
        return "Benchmark attempt count does not match its timing samples."
    try:
        worst = float(benchmark.get("worst_time_ms"))
    except (TypeError, ValueError):
        return "Benchmark is missing its worst measured time."
    if not math.isclose(worst, max(numbers), rel_tol=1e-9, abs_tol=1e-9):
        return "Benchmark worst time does not match its timing samples."
    return None


def native_submission_verdict(
    result: Any, *, expected_runtime_id: str
) -> tuple[str, str | None]:
    """Classify one worker result without ever accepting an unattested result."""

    attestation_error = native_attestation_error(
        result, expected_runtime_id=expected_runtime_id
    )
    if attestation_error:
        return "system_error", attestation_error
    assert isinstance(result, dict)
    if result.get("verdict") == "time_limit_exceeded":
        return "time_limit_exceeded", None
    if result.get("success") is True:
        acceptance_error = native_acceptance_error(
            result, expected_runtime_id=expected_runtime_id
        )
        return (
            ("accepted", None)
            if acceptance_error is None
            else ("system_error", acceptance_error)
        )
    return ("wrong_answer", None) if result.get("tests") else ("runtime_error", None)


__all__ = [
    "EXPECTED_GPU_CASES",
    "GPU_RUNTIME_IDS",
    "NATIVE_AUTHORITY",
    "NATIVE_EXECUTION_MODE",
    "NATIVE_PROVIDER",
    "native_acceptance_error",
    "native_attestation_error",
    "native_performance_baseline_error",
    "native_submission_verdict",
]
