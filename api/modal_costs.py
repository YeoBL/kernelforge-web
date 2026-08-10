"""Transparent cost estimates for KernelForge's Modal T4 verifier."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

from gpu_judge.cloud_limits import CLOUD_TIMEOUT_SECONDS


# Modal public pricing, checked 2026-08-09.  These are deliberately kept in
# one place so changing a published rate does not rewrite stored submissions.
T4_USD_PER_SECOND = 0.000164
L4_USD_PER_SECOND = 0.000222
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
CPU_CORES = 2.0
MEMORY_GIB = 2.0
FIXED_PLAN_USD_PER_MONTH = 0.0
PUBLISHED_STARTER_CREDIT_USD = 30.0
STARTUP_ALLOWANCE_SECONDS = 5.0
PRICING_URL = "https://modal.com/pricing"


def _seconds_between(start: str | None, end: str | None) -> float | None:
    if not start or not end:
        return None
    try:
        return max(0.0, (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())
    except (TypeError, ValueError):
        return None


def estimate_submission_cost(
    result: dict[str, Any] | None,
    submitted_at: str | None,
    completed_at: str | None,
) -> dict[str, Any] | None:
    """Estimate billable compute without pretending queue time is GPU time."""

    if not result:
        return None
    cloud = result.get("cloud") or {}
    runtime_id = str(result.get("runtime_id") or cloud.get("runtime_id") or "cuda")
    is_cpu_checker = runtime_id == "torch"
    timeout_seconds = 90.0 if is_cpu_checker else float(
        CLOUD_TIMEOUT_SECONDS.get(runtime_id, max(CLOUD_TIMEOUT_SECONDS.values()))
    )
    worker_ms = cloud.get("worker_time_ms")
    turnaround = _seconds_between(submitted_at, completed_at)
    if isinstance(worker_ms, (int, float)) and worker_ms >= 0:
        measured = worker_ms / 1000.0
        allowance = STARTUP_ALLOWANCE_SECONDS
        if turnaround is not None:
            allowance = min(allowance, max(0.0, turnaround - measured))
        seconds = min(timeout_seconds, measured + allowance)
        basis = "measured worker time + up to 5s container-start allowance"
    elif turnaround is not None:
        seconds = min(timeout_seconds, turnaround)
        basis = "conservative turnaround upper bound; queue time may make this estimate high"
    else:
        return None

    request = cloud.get("resource_request") or {}
    gpu_name = "CPU" if is_cpu_checker else str(request.get("gpu") or "T4").upper()
    gpu_rate = 0.0 if is_cpu_checker else (L4_USD_PER_SECOND if gpu_name == "L4" else T4_USD_PER_SECOND)
    cpu_cores = float(request.get("cpu_cores") or CPU_CORES)
    memory_gib = float(request.get("memory_gib") or (3.0 if is_cpu_checker else MEMORY_GIB))
    gpu = seconds * gpu_rate
    cpu = seconds * cpu_cores * CPU_USD_PER_CORE_SECOND
    memory = seconds * memory_gib * MEMORY_USD_PER_GIB_SECOND
    return {
        "estimated_billable_seconds": seconds,
        "estimated_cost_usd": gpu + cpu + memory,
        "gpu_usd": gpu,
        "cpu_usd": cpu,
        "memory_usd": memory,
        "gpu_type": gpu_name,
        "function_timeout_seconds": timeout_seconds,
        "basis": basis,
    }


def monthly_cost_analytics(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    months: dict[str, dict[str, Any]] = {}
    for record in records:
        submitted_at = record.get("submitted_at") or ""
        month = submitted_at[:7] if len(submitted_at) >= 7 else "unknown"
        bucket = months.setdefault(
            month,
            {
                "month": month,
                "submission_count": 0,
                "personal_submission_count": 0,
                "model_audit_count": 0,
                "priced_submission_count": 0,
                "unpriced_submission_count": 0,
                "gpu_usd": 0.0,
                "cpu_usd": 0.0,
                "memory_usd": 0.0,
                "fixed_plan_usd": FIXED_PLAN_USD_PER_MONTH,
                "volume_usd": 0.0,
                "other_known_usd": 0.0,
            },
        )
        bucket["submission_count"] += 1
        if record.get("category") == "model_solution_audit":
            bucket["model_audit_count"] += 1
        else:
            bucket["personal_submission_count"] += 1
        estimate = record.get("cost_estimate")
        if not estimate:
            bucket["unpriced_submission_count"] += 1
            continue
        bucket["priced_submission_count"] += 1
        for key in ("gpu_usd", "cpu_usd", "memory_usd"):
            bucket[key] += float(estimate.get(key) or 0.0)

    ordered = []
    for month in sorted(months, reverse=True):
        bucket = months[month]
        bucket["variable_compute_usd"] = bucket["gpu_usd"] + bucket["cpu_usd"] + bucket["memory_usd"]
        bucket["gross_estimated_usd"] = (
            bucket["variable_compute_usd"]
            + bucket["fixed_plan_usd"]
            + bucket["volume_usd"]
            + bucket["other_known_usd"]
        )
        bucket["estimated_after_published_credit_usd"] = max(
            0.0, bucket["gross_estimated_usd"] - PUBLISHED_STARTER_CREDIT_USD
        )
        ordered.append(bucket)

    return {
        "currency": "USD",
        "pricing_checked_at": "2026-08-09",
        "pricing_url": PRICING_URL,
        "rates": {
            "t4_gpu_per_second": T4_USD_PER_SECOND,
            "l4_gpu_per_second": L4_USD_PER_SECOND,
            "cpu_per_core_second": CPU_USD_PER_CORE_SECOND,
            "memory_per_gib_second": MEMORY_USD_PER_GIB_SECOND,
            "requested_cpu_cores": CPU_CORES,
            "requested_memory_gib": MEMORY_GIB,
        },
        "fixed_costs": {
            "starter_plan_per_month": FIXED_PLAN_USD_PER_MONTH,
            "volumes_per_month": 0.0,
            "published_starter_credit_per_month": PUBLISHED_STARTER_CREDIT_USD,
        },
        "notes": [
            "Modal does not charge for time waiting in the scheduler queue.",
            "KernelForge uses no Modal Volume and keeps no warm containers, so those fixed costs are zero.",
            "Image-build and network charges are not attributable from FunctionCall results and are not included.",
            "The published Starter credit is shown separately; your workspace-specific credit can differ.",
        ],
        "months": ordered,
    }


__all__ = ["estimate_submission_cost", "monthly_cost_analytics"]
