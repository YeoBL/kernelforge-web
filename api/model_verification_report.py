"""Separate persistence for model-solution audits (never learner history)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from api.native_results import (
    GPU_RUNTIME_IDS,
    NATIVE_AUTHORITY,
    NATIVE_EXECUTION_MODE,
    NATIVE_PROVIDER,
    native_acceptance_error,
    native_attestation_error,
    native_performance_baseline_error,
)


REPORT_PATH = Path.home() / "Library" / "Application Support" / "KernelForge" / "model_solution_verifications.json"
REPORT_SCHEMA_VERSION = 2


def _normalized_run(run: dict[str, Any]) -> dict[str, Any]:
    """Derive readiness from native evidence instead of a stored verdict label."""

    normalized = dict(run)
    runtime_id = str(run.get("runtime_id") or "")
    result = run.get("result")
    reported_verdict = str(run.get("verdict") or "pending")
    calibration_candidate = bool(
        run.get("calibration_candidate", run.get("calibration_eligible", False))
    )
    if runtime_id in GPU_RUNTIME_IDS and isinstance(result, dict):
        attestation_error = native_attestation_error(
            result, expected_runtime_id=runtime_id
        )
        acceptance_error = native_acceptance_error(
            result, expected_runtime_id=runtime_id
        )
    else:
        attestation_error = "No native Modal result has completed."
        acceptance_error = attestation_error
    model_ready = acceptance_error is None
    native_performance_error = (
        native_performance_baseline_error(result, expected_runtime_id=runtime_id)
        if model_ready
        else acceptance_error
    )
    certification = run.get("certification")
    certification_status = "teaching_only"
    if model_ready and isinstance(certification, dict):
        certification_status = str(
            certification.get("status") or "native_correctness"
        )
    elif model_ready:
        certification_status = "native_correctness"
    efficiency_certified = bool(
        model_ready
        and isinstance(certification, dict)
        and certification.get("certified") is True
        and certification_status == "efficiency_certified"
    )
    performance_error = native_performance_error
    if performance_error is None and not efficiency_certified:
        performance_error = (
            "Native timing exists, but the reference has not passed the algorithm, "
            "orchestration, repeatability, and comparator certification gate."
        )
    if reported_verdict == "accepted" and not model_ready:
        normalized["verdict"] = "verification_error"
        normalized["error"] = acceptance_error
    normalized.update(
        reported_verdict=reported_verdict,
        native_attested=attestation_error is None,
        model_ready=model_ready,
        correctness_baseline_eligible=model_ready,
        leaderboard_baseline_eligible=efficiency_certified,
        certification_status=certification_status,
        efficiency_certified=efficiency_certified,
        calibration_candidate=calibration_candidate,
        calibration_eligible=calibration_candidate and performance_error is None,
        timing_baseline_eligible=calibration_candidate and performance_error is None,
        authority_error=attestation_error,
        readiness_error=acceptance_error,
        calibration_error=performance_error,
    )
    return normalized


def _normalized_batch(batch: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(batch)
    runs = [
        _normalized_run(run)
        for run in (batch.get("runs") or [])
        if isinstance(run, dict)
    ]
    normalized.update(
        schema_version=REPORT_SCHEMA_VERSION,
        verification_authority={
            "authority": NATIVE_AUTHORITY,
            "provider": NATIVE_PROVIDER,
            "execution_mode": NATIVE_EXECUTION_MODE,
            "runtime_ids": list(GPU_RUNTIME_IDS),
        },
        runs=runs,
        accepted=sum(bool(run["model_ready"]) for run in runs),
    )
    if batch.get("status") in {"passed", "failed"}:
        requested = int(batch.get("requested") or len(runs))
        normalized["failed"] = max(0, requested - normalized["accepted"])
        normalized["status"] = (
            "passed" if normalized["accepted"] == requested else "failed"
        )
    return normalized


def load_batches() -> list[dict[str, Any]]:
    try:
        payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    batches = payload.get("batches") if isinstance(payload, dict) else None
    return (
        [_normalized_batch(batch) for batch in batches if isinstance(batch, dict)]
        if isinstance(batches, list)
        else []
    )


def save_batch(batch: dict[str, Any]) -> None:
    normalized = _normalized_batch(batch)
    batches = [item for item in load_batches() if item.get("id") != normalized.get("id")]
    batches.insert(0, normalized)
    REPORT_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = REPORT_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps({"batches": batches[:12]}, indent=2), encoding="utf-8")
    temporary.replace(REPORT_PATH)
    REPORT_PATH.chmod(0o600)


def model_verification_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for batch in load_batches():
        for run in batch.get("runs") or []:
            records.append(run)
    return records


def model_readiness(task_id: str, runtime_id: str) -> dict[str, Any]:
    """Return the newest authoritative readiness state for one model variant."""

    for run in model_verification_records():
        if run.get("task_id") == task_id and run.get("runtime_id") == runtime_id:
            return {
                key: run.get(key)
                for key in (
                    "model_ready",
                    "native_attested",
                    "correctness_baseline_eligible",
                    "leaderboard_baseline_eligible",
                    "certification_status",
                    "efficiency_certified",
                    "calibration_eligible",
                    "timing_baseline_eligible",
                    "completed_at",
                    "modal_job_id",
                    "readiness_error",
                )
            }
    return {
        "model_ready": False,
        "native_attested": False,
        "correctness_baseline_eligible": False,
        "leaderboard_baseline_eligible": False,
        "certification_status": "teaching_only",
        "efficiency_certified": False,
        "calibration_eligible": False,
        "timing_baseline_eligible": False,
        "completed_at": None,
        "modal_job_id": None,
        "readiness_error": "No authoritative native Modal verification is recorded.",
    }


def model_certification_summary() -> dict[str, Any]:
    """Summarize the newest certification state for each runtime/task pair."""

    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for run in model_verification_records():
        key = (str(run.get("runtime_id") or "unknown"), str(run.get("task_id") or "unknown"))
        latest.setdefault(key, run)

    statuses = {
        "teaching_only": 0,
        "native_correctness": 0,
        "performance_candidate": 0,
        "efficiency_certified": 0,
    }
    by_runtime: dict[str, dict[str, int]] = {}
    for (runtime_id, _), run in latest.items():
        certification = run.get("certification")
        status = "teaching_only"
        if run.get("model_ready") is True and isinstance(certification, dict):
            status = certification.get("status") or "native_correctness"
        elif run.get("model_ready") is True:
            status = "native_correctness"
        if status not in statuses:
            status = "teaching_only"
        statuses[status] += 1
        runtime_counts = by_runtime.setdefault(runtime_id, {name: 0 for name in statuses})
        runtime_counts[status] += 1
    return {
        "scope": (
            "Efficiency certification is relative to recorded native workloads, hardware, "
            "toolchains, runner revisions, and comparator implementations. Simulator results "
            "never certify readiness."
        ),
        "latest_pairs": len(latest),
        "statuses": statuses,
        "by_runtime": by_runtime,
    }


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "load_batches",
    "model_certification_summary",
    "model_readiness",
    "model_verification_records",
    "save_batch",
]
