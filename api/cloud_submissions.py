"""Orchestration between Modal function calls and persistent submissions."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from api.modal_cuda import ModalCudaError, poll_verification, submit_verification
from api.native_results import native_submission_verdict
from api.submission_store import (
    active_submission_ids,
    create_submission,
    get_submission,
    list_submission_page,
    list_submissions,
    mark_completed,
    mark_failed,
    mark_queued,
    mark_running,
)

_QUEUE_TIMEOUT_SECONDS = 30 * 60


def _parse_utc_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_stale_queue(submission: dict[str, Any], *, now: datetime | None = None) -> bool:
    if submission["status"] != "queued":
        return False
    submitted_at = submission.get("submitted_at")
    if not submitted_at:
        return False
    try:
        submitted_time = _parse_utc_datetime(submitted_at)
    except (TypeError, ValueError):
        return False
    observed_now = now or datetime.now(timezone.utc)
    return (observed_now - submitted_time).total_seconds() > _QUEUE_TIMEOUT_SECONDS


def enqueue_submission(
    *,
    task_id: str,
    task_title: str,
    difficulty: str,
    source_code: str,
    sanitizer_mode: str,
    runtime_id: str = "cuda",
) -> dict[str, Any]:
    remote = submit_verification(task_id, source_code, sanitizer_mode, runtime_id)
    return create_submission(
        modal_job_id=remote["job_id"],
        task_id=task_id,
        task_title=task_title,
        difficulty=difficulty,
        source_code=source_code,
        sanitizer_mode=sanitizer_mode,
        runtime_id=runtime_id,
    )


def refresh_submission(submission_id: str) -> dict[str, Any] | None:
    submission = get_submission(submission_id, include_source=False)
    if submission is None or submission["status"] in {"completed", "failed"}:
        return submission
    try:
        response = poll_verification(submission["modal_job_id"])
        if response["status"] == "completed":
            result = response.get("result")
            if not isinstance(result, dict):
                mark_failed(submission_id, "Modal returned an invalid grading result.")
            else:
                verdict, authority_error = native_submission_verdict(
                    result, expected_runtime_id=submission["runtime_id"]
                )
                if authority_error:
                    mark_failed(
                        submission_id,
                        f"Modal result could not be authenticated as native: {authority_error}",
                    )
                else:
                    mark_completed(submission_id, result, verdict=verdict)
        elif response["status"] == "queued":
            if _is_stale_queue(submission):
                mark_failed(
                    submission_id,
                    "Submission has been queued too long; likely Modal scheduler or connectivity issue.",
                )
            else:
                mark_queued(submission_id)
        else:
            mark_running(submission_id)
    except ModalCudaError as error:
        mark_failed(submission_id, str(error))
    return get_submission(submission_id, include_source=False)


def refresh_active_submissions(limit: int = 20) -> None:
    identifiers = active_submission_ids(limit)
    if not identifiers:
        return
    with ThreadPoolExecutor(max_workers=min(6, len(identifiers))) as executor:
        list(executor.map(refresh_submission, identifiers))


def current_submissions(task_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    refresh_active_submissions()
    return list_submissions(task_id, limit)


def current_submission_page(
    *, task_id: str | None = None, page: int = 1, page_size: int = 20,
    query: str | None = None, verdict: str | None = None,
    track: str | None = None, runtime_id: str | None = None,
) -> dict[str, Any]:
    refresh_active_submissions()
    return list_submission_page(
        task_id=task_id, page=page, page_size=page_size, query=query, verdict=verdict,
        track=track, runtime_id=runtime_id,
    )


__all__ = [
    "current_submissions",
    "current_submission_page",
    "enqueue_submission",
    "refresh_submission",
]
