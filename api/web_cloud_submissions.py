"""Authenticated cloud-submission orchestration backed by Supabase."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any

from api.modal_cuda import cancel_verification, ModalCudaError, poll_verification, submit_verification
from api.native_results import native_submission_verdict
from api.web_runtime import start_submission_reconciler, WebRuntimeError
from api.web_submission_store import (
    active_submission_ids,
    cancel_prepared_submission,
    get_submission,
    list_submission_page,
    prepare_submission,
    update_submission,
    WebStoreError,
)


_QUEUE_TIMEOUT_SECONDS = 30 * 60


def enqueue_submission(*, user_id: str, task_id: str, task_title: str, difficulty: str,
                       source_code: str, sanitizer_mode: str, runtime_id: str,
                       idempotency_key: str) -> dict[str, Any]:
    prepared = prepare_submission(
        user_id=user_id,
        idempotency_key=idempotency_key,
        task_id=task_id,
        task_title=task_title,
        difficulty=difficulty,
        source_code=source_code,
        sanitizer_mode=sanitizer_mode,
        runtime_id=runtime_id,
    )
    submission_id = prepared["submission_id"]
    if not prepared["created"]:
        submission = get_submission(submission_id, user_id=user_id)
        if submission is None:
            raise RuntimeError("The idempotent submission could not be loaded.")
        submission["quota"] = prepared["quota"]
        submission["deduplicated"] = True
        return submission
    try:
        remote = submit_verification(task_id, source_code, sanitizer_mode, runtime_id)
        update_submission(submission_id, {"modal_job_id": remote["job_id"], "status": "queued"})
    except Exception:
        cancel_prepared_submission(submission_id, user_id)
        raise
    try:
        start_submission_reconciler(submission_id)
    except WebRuntimeError as error:
        # A grading call without a reconciler would leave the page polling
        # forever. Fail visibly and cancel the untracked call instead.
        try:
            cancel_verification(remote["job_id"])
        except ModalCudaError:
            pass
        update_submission(submission_id, {
            "status": "failed",
            "verdict": "system_error",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": str(error)[:2000],
        })
    submission = get_submission(submission_id, user_id=user_id)
    if submission is None:
        raise RuntimeError("The queued submission could not be loaded.")
    submission["quota"] = prepared["quota"]
    return submission


def _is_stale(submission: dict[str, Any]) -> bool:
    if submission.get("status") not in {"preparing", "queued"} or not submission.get("submitted_at"):
        return False
    submitted = datetime.fromisoformat(submission["submitted_at"].replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - submitted).total_seconds() > _QUEUE_TIMEOUT_SECONDS


def refresh_submission(submission_id: str, *, user_id: str | None) -> dict[str, Any] | None:
    submission = get_submission(submission_id, user_id=user_id, include_source=False)
    if submission is None or submission["status"] in {"completed", "failed"}:
        return submission
    try:
        if not submission.get("modal_job_id"):
            if _is_stale(submission):
                update_submission(submission_id, {
                    "status": "failed", "verdict": "system_error", "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error": "Submission preparation did not create a remote job.",
                })
            return get_submission(submission_id, user_id=user_id, include_source=False)
        response = poll_verification(submission["modal_job_id"])
        if response["status"] == "completed":
            result = response.get("result")
            if not isinstance(result, dict):
                update_submission(submission_id, {
                    "status": "failed", "verdict": "system_error", "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error": "Modal returned an invalid grading result.",
                })
            else:
                verdict, authority_error = native_submission_verdict(
                    result, expected_runtime_id=submission["runtime_id"]
                )
                if authority_error:
                    update_submission(submission_id, {
                        "status": "failed", "verdict": "system_error",
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "result_json": result,
                        "error": f"Modal result could not be authenticated as native: {authority_error}"[:2000],
                    })
                else:
                    update_submission(submission_id, {
                        "status": "completed", "verdict": verdict, "completed_at": datetime.now(timezone.utc).isoformat(),
                        "result_json": result, "error": result.get("error"),
                    })
        elif response["status"] == "queued":
            if _is_stale(submission):
                update_submission(submission_id, {
                    "status": "failed", "verdict": "system_error", "completed_at": datetime.now(timezone.utc).isoformat(),
                    "error": "Submission remained queued beyond the scheduler grace period.",
                })
        else:
            update_submission(submission_id, {
                "status": "running", "started_at": submission.get("started_at") or datetime.now(timezone.utc).isoformat(),
            })
    except ModalCudaError as error:
        update_submission(submission_id, {
            "status": "failed", "verdict": "system_error", "completed_at": datetime.now(timezone.utc).isoformat(),
            "error": str(error)[:2000],
        })
    return get_submission(submission_id, user_id=user_id, include_source=False)


def current_submission_page(*, user_id: str | None, task_id: str | None, page: int,
                            page_size: int, query: str | None, verdict: str | None,
                            track: str | None = None, runtime_id: str | None = None) -> dict[str, Any]:
    return list_submission_page(
        user_id=user_id, task_id=task_id, page=page, page_size=page_size, query=query,
        verdict=verdict, track=track, runtime_id=runtime_id,
    )


def reconcile_active_submissions(*, limit: int = 250) -> dict[str, int]:
    """Refresh all active jobs from one externally scheduled invocation."""
    identifiers = active_submission_ids(user_id=None, limit=limit)
    for submission_id in identifiers:
        refresh_submission(submission_id, user_id=None)
    return {"active": len(identifiers), "refreshed": len(identifiers)}


def follow_submission(submission_id: str, *, poll_interval_seconds: float = 5.0,
                      max_wait_seconds: float = _QUEUE_TIMEOUT_SECONDS + 30) -> dict[str, Any]:
    """Follow one grading call until Supabase contains a terminal result."""
    deadline = time.monotonic() + max_wait_seconds
    checks = 0
    while True:
        try:
            submission = refresh_submission(submission_id, user_id=None)
        except WebStoreError:
            pass
        else:
            if submission is None:
                return {"submission_id": submission_id, "status": "missing", "checks": checks + 1}
            if submission["status"] in {"completed", "failed"}:
                return {
                    "submission_id": submission_id,
                    "status": submission["status"],
                    "checks": checks + 1,
                }
        checks += 1
        if time.monotonic() >= deadline:
            update_submission(submission_id, {
                "status": "failed",
                "verdict": "system_error",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "error": "Submission reconciliation exceeded its tracking window.",
            })
            return {"submission_id": submission_id, "status": "failed", "checks": checks}
        time.sleep(max(0.0, poll_interval_seconds))


__all__ = [
    "current_submission_page", "enqueue_submission", "reconcile_active_submissions",
    "follow_submission", "refresh_submission",
]
