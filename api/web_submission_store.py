"""Supabase persistence for authenticated KernelForge Web submissions."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from typing import Any
import uuid

import httpx

from api.modal_costs import estimate_submission_cost
from api.native_results import (
    GPU_RUNTIME_IDS,
    native_acceptance_error,
    native_attestation_error,
)
from gpu_judge.engine import _SPECS_BY_ID
from gpu_judge.performance import performance_spec
from torch_judge.topics import pytorch_topic


TERMINAL_STATUSES = {"completed", "failed"}


class WebStoreError(RuntimeError):
    pass


class QuotaExceeded(WebStoreError):
    pass


class SubmissionRejected(WebStoreError):
    pass


class AdminAuthorizationError(WebStoreError):
    pass


def _settings() -> tuple[str, str]:
    url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not url or not key:
        raise WebStoreError("Supabase persistence is not configured.")
    return url, key


def _request(method: str, path: str, *, params=None, json_body=None, headers=None) -> httpx.Response:
    url, key = _settings()
    merged_headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    if headers:
        merged_headers.update(headers)
    try:
        response = httpx.request(
            method,
            f"{url}/rest/v1/{path.lstrip('/')}",
            params=params,
            json=json_body,
            headers=merged_headers,
            timeout=10.0,
        )
        response.raise_for_status()
        return response
    except httpx.HTTPStatusError as error:
        detail = error.response.text[:500]
        raise WebStoreError(f"Supabase request failed ({error.response.status_code}): {detail}") from error
    except httpx.HTTPError as error:
        raise WebStoreError("Could not reach Supabase persistence.") from error


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def reserve_quota(user_id: str) -> dict[str, int]:
    limit = max(1, int(os.environ.get("KF_MONTHLY_SUBMISSION_LIMIT", "100")))
    try:
        response = _request(
            "POST",
            "rpc/reserve_submission_quota",
            json_body={"p_user_id": user_id, "p_default_limit": limit},
        )
    except WebStoreError as error:
        if "monthly_submission_limit_reached" in str(error):
            raise QuotaExceeded("Monthly submission limit reached.") from error
        raise
    rows = response.json()
    if not rows:
        raise WebStoreError("Supabase did not return quota state.")
    return {key: int(rows[0][key]) for key in ("used", "submission_limit", "remaining")}


def release_quota(user_id: str) -> None:
    _request("POST", "rpc/release_submission_quota", json_body={"p_user_id": user_id})


def prepare_submission(
    *, user_id: str, idempotency_key: str, task_id: str, task_title: str,
    difficulty: str, source_code: str, sanitizer_mode: str, runtime_id: str,
) -> dict[str, Any]:
    submission_id = uuid.uuid4().hex[:12]
    limit = max(1, int(os.environ.get("KF_MONTHLY_SUBMISSION_LIMIT", "100")))
    try:
        response = _request(
            "POST",
            "rpc/prepare_submission",
            json_body={
                "p_id": submission_id,
                "p_user_id": user_id,
                "p_idempotency_key": idempotency_key,
                "p_task_id": task_id,
                "p_task_title": task_title,
                "p_difficulty": difficulty,
                "p_runtime_id": runtime_id,
                "p_sanitizer_mode": sanitizer_mode,
                "p_source_code": source_code,
                "p_default_limit": limit,
            },
        )
    except WebStoreError as error:
        message = str(error)
        if "monthly_submission_limit_reached" in message:
            raise QuotaExceeded("Monthly submission limit reached.") from error
        if "concurrent_submission_limit_reached" in message:
            raise SubmissionRejected("Finish one of your two active submissions before submitting again.") from error
        if "submission_rate_limit_reached" in message:
            raise SubmissionRejected("Submission rate limit reached; wait one minute before trying again.") from error
        if "global_submission_budget_reached" in message:
            raise SubmissionRejected("Cloud grading is temporarily paused because the platform monthly limit was reached.") from error
        if "account_suspended_or_missing" in message:
            raise SubmissionRejected("This account cannot submit kernels.") from error
        raise
    rows = response.json()
    if not rows:
        raise WebStoreError("Supabase did not return the prepared submission.")
    row = rows[0]
    return {
        "submission_id": str(row["submission_id"]),
        "created": bool(row["created"]),
        "quota": {
            "used": int(row["used"]),
            "submission_limit": int(row["submission_limit"]),
            "remaining": int(row["remaining"]),
        },
    }


def cancel_prepared_submission(submission_id: str, user_id: str) -> None:
    _request(
        "POST", "rpc/cancel_prepared_submission",
        json_body={"p_submission_id": submission_id, "p_user_id": user_id},
    )


def quota_status(user_id: str) -> dict[str, int]:
    limit = max(1, int(os.environ.get("KF_MONTHLY_SUBMISSION_LIMIT", "100")))
    profile = _request(
        "GET",
        "profiles",
        params={"id": f"eq.{user_id}", "select": "monthly_submission_limit", "limit": "1"},
    ).json()
    if profile:
        limit = int(profile[0].get("monthly_submission_limit") or limit)
    month = datetime.now(timezone.utc).date().replace(day=1).isoformat()
    rows = _request(
        "GET",
        "monthly_usage",
        params={
            "user_id": f"eq.{user_id}",
            "month_start": f"eq.{month}",
            "select": "submission_count",
            "limit": "1",
        },
    ).json()
    used = int(rows[0].get("submission_count") or 0) if rows else 0
    return {"used": used, "submission_limit": limit, "remaining": max(limit - used, 0)}


def _summary(row: dict[str, Any]) -> dict[str, Any]:
    result = row.get("result_json")
    if isinstance(result, str):
        result = json.loads(result)
    result = result if isinstance(result, dict) else None
    benchmark = (result.get("benchmark") or {}) if result else {}
    spec = _SPECS_BY_ID.get(row["task_id"])
    runtime_id = row.get("runtime_id", "cuda")
    track = "pytorch" if runtime_id == "torch" else "gpu"
    is_cuda = runtime_id == "cuda"
    configured_limit = performance_spec(spec.operation).time_limit_ms if spec and is_cuda else None
    stored_verdict = row["verdict"]
    native_authority_error = None
    if runtime_id in GPU_RUNTIME_IDS:
        native_authority_error = native_attestation_error(
            result, expected_runtime_id=runtime_id
        )
    native_error = None
    if stored_verdict == "accepted" and runtime_id in GPU_RUNTIME_IDS:
        native_error = native_acceptance_error(
            result, expected_runtime_id=runtime_id
        )
    reported_verdict = "system_error" if native_error else stored_verdict
    summary = {
        "id": row["id"],
        "user_id": row.get("user_id"),
        "modal_job_id": row["modal_job_id"],
        "task_id": row["task_id"],
        "task_title": row["task_title"],
        "difficulty": row["difficulty"],
        "runtime_id": runtime_id,
        "track": track,
        "topic": pytorch_topic(row["task_id"]) if track == "pytorch" else (spec.category if spec else "General"),
        "sanitizer_mode": row.get("sanitizer_mode", "basic"),
        "status": row["status"],
        "verdict": reported_verdict,
        "native_authoritative": (
            runtime_id in GPU_RUNTIME_IDS
            and native_authority_error is None
        ),
        "submitted_at": row["submitted_at"],
        "started_at": row.get("started_at"),
        "completed_at": row.get("completed_at"),
        "passed": result.get("passed") if result else None,
        "total": result.get("total") if result else None,
        "gpu_time_ms": result.get("total_time_ms") if result and is_cuda else None,
        "run_time_ms": (
            result.get("checker_wall_time_ms", result.get("total_time_ms")) if result else None
        ),
        "gpu_time_basis": benchmark.get("basis"),
        "time_limit_ms": benchmark.get("time_limit_ms", configured_limit) if is_cuda else None,
        "device": (result.get("cloud") or {}).get("device") if result else None,
        "error": (
            f"Stored acceptance is not an authoritative native result: {native_error}"
            if native_error
            else row.get("error") or (result.get("error") if result else None)
        ),
    }
    summary["cost_estimate"] = estimate_submission_cost(
        result, row.get("submitted_at"), row.get("completed_at")
    )
    return summary


def add_submission_usernames(submissions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    user_ids = sorted({str(item.get("user_id")) for item in submissions if item.get("user_id")})
    if not user_ids:
        return submissions
    profiles = _request(
        "GET", "profiles",
        params={"id": f"in.({','.join(user_ids)})", "select": "id,username"},
    ).json()
    usernames = {str(profile["id"]): str(profile.get("username") or "unknown") for profile in profiles}
    return [
        {**item, "owner_username": usernames.get(str(item.get("user_id")), "unknown")}
        for item in submissions
    ]


def create_submission(
    *, user_id: str, modal_job_id: str, task_id: str, task_title: str,
    difficulty: str, source_code: str, sanitizer_mode: str, runtime_id: str,
) -> dict[str, Any]:
    row = {
        "id": uuid.uuid4().hex[:12],
        "user_id": user_id,
        "modal_job_id": modal_job_id,
        "task_id": task_id,
        "task_title": task_title,
        "difficulty": difficulty,
        "runtime_id": runtime_id,
        "sanitizer_mode": sanitizer_mode,
        "source_code": source_code,
        "status": "queued",
        "verdict": "pending",
        "submitted_at": _now(),
    }
    response = _request("POST", "submissions", json_body=row, headers={"Prefer": "return=representation"})
    return _summary(response.json()[0])


def progress_for_user(user_id: str) -> list[dict[str, Any]]:
    return _request(
        "GET", "user_progress",
        params={"user_id": f"eq.{user_id}", "select": "*", "order": "updated_at.desc"},
    ).json()


def public_profile_by_username(username: str) -> dict[str, Any] | None:
    rows = _request(
        "GET", "profiles",
        params={"username": f"eq.{username}", "select": "id,username,created_at", "limit": "1"},
    ).json()
    return rows[0] if rows else None


def public_profiles() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 1000
    while True:
        page = _request(
            "GET", "profiles",
            params={
                "select": "id,username,created_at",
                "order": "username.asc",
                "offset": str(offset),
                "limit": str(page_size),
            },
        ).json()
        rows.extend(page)
        if len(page) < page_size:
            return rows
        offset += page_size


def solved_progress_rows(user_id: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 1000
    while True:
        params: dict[str, str] = {
            "status": "eq.solved",
            "select": "user_id,track,task_id,runtime_id,solved_at,updated_at",
            "order": "solved_at.desc.nullslast,updated_at.desc",
            "offset": str(offset),
            "limit": str(page_size),
        }
        if user_id:
            params["user_id"] = f"eq.{user_id}"
        page = _request("GET", "user_progress", params=params).json()
        rows.extend(page)
        if len(page) < page_size:
            return rows
        offset += page_size


def save_progress(
    *, user_id: str, track: str, task_id: str, progress_status: str,
    draft_code: str | None, runtime_id: str | None,
) -> dict[str, Any]:
    now = _now()
    row = {
        "user_id": user_id,
        "track": track,
        "task_id": task_id,
        "status": progress_status,
        "draft_code": draft_code,
        "runtime_id": runtime_id,
        "solved_at": now if progress_status == "solved" else None,
        "updated_at": now,
    }
    response = _request(
        "POST", "user_progress", json_body=row,
        params={"on_conflict": "user_id,track,task_id"},
        headers={"Prefer": "resolution=merge-duplicates,return=representation"},
    )
    return response.json()[0]


def admin_users() -> list[dict[str, Any]]:
    profiles = _request(
        "GET", "profiles",
        params={
            "select": "id,username,email,is_admin,is_superadmin,monthly_submission_limit,suspended_at,created_at",
            "order": "created_at.desc",
        },
    ).json()
    return profiles


def update_user_admin(
    *, actor_id: str, user_id: str, monthly_submission_limit: int | None,
    is_admin: bool | None, suspended: bool | None,
) -> dict[str, Any]:
    try:
        response = _request(
            "POST", "rpc/admin_update_user",
            json_body={
                "p_actor_id": actor_id,
                "p_target_id": user_id,
                "p_monthly_submission_limit": monthly_submission_limit,
                "p_is_admin": is_admin,
                "p_suspended": suspended,
            },
        )
    except WebStoreError as error:
        message = str(error)
        if any(reason in message for reason in (
            "administrator_required",
            "superadmin_required_for_role_change",
            "protected_admin_account",
            "cannot_demote_superadmin",
        )):
            raise AdminAuthorizationError("This administrative change is not permitted.") from error
        if "invalid_monthly_submission_limit" in message:
            raise ValueError("Monthly submission limit must be positive.") from error
        if "user_profile_not_found" in message:
            raise WebStoreError("User profile not found.") from error
        raise
    rows = response.json()
    if not rows:
        raise WebStoreError("User profile not found.")
    return rows[0]


def audit_log(limit: int = 100) -> list[dict[str, Any]]:
    events = _request(
        "GET", "admin_audit_log",
        params={"select": "*", "order": "created_at.desc", "limit": str(max(1, min(limit, 500)))},
    ).json()
    identifiers: set[str] = set()
    for event in events:
        for value in (event.get("actor_id"), event.get("target_id")):
            try:
                identifiers.add(str(uuid.UUID(str(value))))
            except (ValueError, TypeError, AttributeError):
                pass
    profiles = []
    if identifiers:
        profiles = _request(
            "GET", "profiles",
            params={"id": f"in.({','.join(sorted(identifiers))})", "select": "id,username"},
        ).json()
    usernames = {str(profile["id"]): str(profile.get("username") or "unknown") for profile in profiles}
    enriched = []
    for event in events:
        details = event.get("details") if isinstance(event.get("details"), dict) else {}
        enriched.append({
            **event,
            "details": details,
            "actor_username": details.get("actor_username") or usernames.get(str(event.get("actor_id"))),
            "target_username": details.get("target_username") or usernames.get(str(event.get("target_id"))),
        })
    return enriched


def list_submission_page(
    *, user_id: str | None, page: int = 1, page_size: int = 20,
    task_id: str | None = None, query: str | None = None, verdict: str | None = None,
    track: str | None = None, runtime_id: str | None = None,
) -> dict[str, Any]:
    page = max(1, page)
    page_size = max(1, min(page_size, 100))
    params: list[tuple[str, str]] = [("select", "*")]
    if user_id:
        params.append(("user_id", f"eq.{user_id}"))
    if task_id:
        params.append(("task_id", f"eq.{task_id}"))
    if runtime_id:
        params.append(("runtime_id", f"eq.{runtime_id}"))
    elif track == "pytorch":
        params.append(("runtime_id", "eq.torch"))
    elif track == "gpu":
        params.append(("runtime_id", "neq.torch"))
    if verdict == "active":
        params.append(("status", "not.in.(completed,failed)"))
    elif verdict and verdict != "all":
        params.append(("verdict", f"eq.{verdict}"))
    if query and query.strip():
        escaped = query.strip().replace("%", "")
        params.append(("or", f"(task_title.ilike.*{escaped}*,id.ilike.*{escaped}*)"))
    offset = (page - 1) * page_size
    response = _request(
        "GET",
        "submissions",
        params=params + [("order", "submitted_at.desc"), ("offset", str(offset)), ("limit", str(page_size))],
        headers={"Prefer": "count=exact"},
    )
    content_range = response.headers.get("content-range", "0-0/0")
    try:
        total = int(content_range.rsplit("/", 1)[1])
    except (IndexError, ValueError):
        total = len(response.json())
    page_count = max(1, (total + page_size - 1) // page_size)
    return {
        "submissions": [_summary(row) for row in response.json()],
        "pagination": {"page": min(page, page_count), "page_size": page_size, "total": total, "page_count": page_count},
    }


def get_submission(submission_id: str, *, user_id: str | None, include_source: bool = True) -> dict[str, Any] | None:
    params = [("id", f"eq.{submission_id}"), ("select", "*"), ("limit", "1")]
    if user_id:
        params.append(("user_id", f"eq.{user_id}"))
    rows = _request("GET", "submissions", params=params).json()
    if not rows:
        return None
    item = _summary(rows[0])
    result = rows[0].get("result_json")
    item["result"] = result if isinstance(result, dict) else None
    if include_source:
        item["source_code"] = rows[0]["source_code"]
    return item


def active_submission_ids(*, user_id: str | None, limit: int = 20) -> list[str]:
    params = [("select", "id"), ("status", "not.in.(completed,failed)"), ("order", "submitted_at.asc"), ("limit", str(limit))]
    if user_id:
        params.append(("user_id", f"eq.{user_id}"))
    return [row["id"] for row in _request("GET", "submissions", params=params).json()]


def update_submission(submission_id: str, values: dict[str, Any]) -> None:
    _request("PATCH", "submissions", params={"id": f"eq.{submission_id}"}, json_body=values)


def all_submission_summaries(limit: int = 500) -> list[dict[str, Any]]:
    rows = _request(
        "GET", "submissions",
        params={"select": "*", "order": "submitted_at.desc", "limit": str(max(1, min(limit, 1000)))},
    ).json()
    return [_summary(row) for row in rows]


def admin_overview() -> dict[str, Any]:
    month = datetime.now(timezone.utc).date().replace(day=1).isoformat()
    profiles = _request("GET", "profiles", params={"select": "id,is_admin,is_superadmin"}).json()
    usage = _request(
        "GET", "monthly_usage",
        params={"month_start": f"eq.{month}", "select": "submission_count"},
    ).json()
    submissions = _request(
        "GET", "submissions",
        params={"select": "status,verdict", "submitted_at": f"gte.{month}T00:00:00Z"},
    ).json()
    return {
        "users": len(profiles),
        "admins": sum(1 for row in profiles if row.get("is_admin")),
        "superadmins": sum(1 for row in profiles if row.get("is_superadmin")),
        "monthly_quota_used": sum(int(row.get("submission_count") or 0) for row in usage),
        "monthly_submissions": len(submissions),
        "active_submissions": sum(1 for row in submissions if row.get("status") not in TERMINAL_STATUSES),
        "accepted_submissions": sum(1 for row in submissions if row.get("verdict") == "accepted"),
        "month": month[:7],
    }


__all__ = [
    "AdminAuthorizationError", "QuotaExceeded", "SubmissionRejected", "TERMINAL_STATUSES", "WebStoreError", "active_submission_ids",
    "add_submission_usernames", "admin_overview", "admin_users", "all_submission_summaries", "audit_log", "cancel_prepared_submission",
    "create_submission", "get_submission", "list_submission_page", "prepare_submission", "progress_for_user",
    "public_profile_by_username", "public_profiles", "quota_status", "release_quota", "reserve_quota",
    "save_progress", "solved_progress_rows", "update_submission", "update_user_admin",
]
