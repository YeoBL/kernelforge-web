"""Persist synchronous PyTorch-track checks in the shared submission history."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from api.web_submission_store import (
    SubmissionRejected,
    get_submission,
    prepare_submission,
    update_submission,
)


PYTORCH_TRACK_RUNTIME = "torch"


def run_pytorch_submission(
    *, user_id: str, idempotency_key: str, task_id: str, task_title: str,
    difficulty: str, source_code: str, checker: Callable[[str, str], dict[str, Any]],
) -> dict[str, Any]:
    prepared = prepare_submission(
        user_id=user_id,
        idempotency_key=idempotency_key,
        task_id=task_id,
        task_title=task_title,
        difficulty=difficulty,
        source_code=source_code,
        sanitizer_mode="pytorch-tests",
        runtime_id=PYTORCH_TRACK_RUNTIME,
    )
    submission_id = prepared["submission_id"]
    if not prepared["created"]:
        existing = get_submission(submission_id, user_id=user_id)
        if existing and isinstance(existing.get("result"), dict):
            return {
                **existing["result"],
                "submission_id": submission_id,
                "quota": prepared["quota"],
                "deduplicated": True,
            }
        raise SubmissionRejected("This PyTorch submission is already being checked.")

    started_at = datetime.now(timezone.utc).isoformat()
    update_submission(submission_id, {"status": "running", "started_at": started_at})
    try:
        result = checker(task_id, source_code)
        if not isinstance(result, dict):
            raise RuntimeError("The PyTorch checker returned an invalid result.")
        checker_wall_time = result.get("checker_wall_time_ms")
        result = {
            **result,
            "runtime_id": PYTORCH_TRACK_RUNTIME,
            "cloud": {
                "runtime_id": PYTORCH_TRACK_RUNTIME,
                "device": "Modal CPU",
                "worker_time_ms": checker_wall_time,
                "resource_request": {"cpu_cores": 2.0, "memory_gib": 3.0},
            },
        }
        verdict = "accepted" if result.get("success") else (
            "wrong_answer" if result.get("tests") else "runtime_error"
        )
        update_submission(submission_id, {
            "status": "completed",
            "verdict": verdict,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "result_json": result,
            "error": result.get("error"),
        })
    except Exception as error:
        update_submission(submission_id, {
            "status": "failed",
            "verdict": "system_error",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": str(error)[:2000],
        })
        raise

    return {
        **result,
        "submission_id": submission_id,
        "quota": prepared["quota"],
    }


__all__ = ["PYTORCH_TRACK_RUNTIME", "run_pytorch_submission"]
