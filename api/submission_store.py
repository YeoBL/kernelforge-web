"""Persistent local history for asynchronous KernelForge cloud submissions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from api.modal_costs import estimate_submission_cost
from api.native_results import (
    GPU_RUNTIME_IDS,
    native_acceptance_error,
    native_attestation_error,
)
from gpu_judge.engine import _SPECS_BY_ID
from gpu_judge.performance import performance_spec


DATA_DIR = Path.home() / "Library" / "Application Support" / "KernelForge"
DATABASE_PATH = DATA_DIR / "submissions.sqlite3"
TERMINAL_STATUSES = {"completed", "failed"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cloud_submissions (
            id TEXT PRIMARY KEY,
            modal_job_id TEXT NOT NULL UNIQUE,
            task_id TEXT NOT NULL,
            task_title TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            runtime_id TEXT NOT NULL DEFAULT 'cuda',
            sanitizer_mode TEXT NOT NULL,
            source_code TEXT NOT NULL,
            status TEXT NOT NULL,
            verdict TEXT NOT NULL,
            submitted_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            result_json TEXT,
            error TEXT
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS cloud_submissions_task_time "
        "ON cloud_submissions(task_id, submitted_at DESC)"
    )
    connection.commit()
    return connection


def _summary(row: sqlite3.Row) -> dict[str, Any]:
    result = json.loads(row["result_json"]) if row["result_json"] else None
    benchmark = (result.get("benchmark") or {}) if result else {}
    spec = _SPECS_BY_ID.get(row["task_id"])
    is_cuda = row["runtime_id"] == "cuda"
    configured_limit = performance_spec(spec.operation).time_limit_ms if spec and is_cuda else None
    stored_verdict = row["verdict"]
    native_authority_error = None
    if row["runtime_id"] in GPU_RUNTIME_IDS:
        native_authority_error = native_attestation_error(
            result, expected_runtime_id=row["runtime_id"]
        )
    native_error = None
    if stored_verdict == "accepted" and row["runtime_id"] in GPU_RUNTIME_IDS:
        native_error = native_acceptance_error(
            result, expected_runtime_id=row["runtime_id"]
        )
    reported_verdict = "system_error" if native_error else stored_verdict
    summary = {
        "id": row["id"],
        "modal_job_id": row["modal_job_id"],
        "task_id": row["task_id"],
        "task_title": row["task_title"],
        "difficulty": row["difficulty"],
        "runtime_id": row["runtime_id"],
        "sanitizer_mode": row["sanitizer_mode"],
        "status": row["status"],
        "verdict": reported_verdict,
        "native_authoritative": (
            row["runtime_id"] in GPU_RUNTIME_IDS
            and native_authority_error is None
        ),
        "submitted_at": row["submitted_at"],
        "started_at": row["started_at"],
        "completed_at": row["completed_at"],
        "passed": result.get("passed") if result else None,
        "total": result.get("total") if result else None,
        "gpu_time_ms": result.get("total_time_ms") if result and is_cuda else None,
        "gpu_time_basis": benchmark.get("basis"),
        "time_limit_ms": benchmark.get("time_limit_ms", configured_limit) if is_cuda else None,
        "device": (result.get("cloud") or {}).get("device") if result else None,
        "error": (
            f"Stored acceptance is not an authoritative native result: {native_error}"
            if native_error
            else row["error"] or (result.get("error") if result else None)
        ),
    }
    summary["cost_estimate"] = estimate_submission_cost(
        result, row["submitted_at"], row["completed_at"]
    )
    return summary


def create_submission(
    *,
    modal_job_id: str,
    task_id: str,
    task_title: str,
    difficulty: str,
    source_code: str,
    sanitizer_mode: str,
    runtime_id: str = "cuda",
    submission_id: str | None = None,
) -> dict[str, Any]:
    identifier = submission_id or uuid.uuid4().hex[:12]
    submitted_at = _now()
    with _connect() as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO cloud_submissions (
                id, modal_job_id, task_id, task_title, difficulty, runtime_id, sanitizer_mode,
                source_code, status, verdict, submitted_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', 'pending', ?)
            """,
            (
                identifier,
                modal_job_id,
                task_id,
                task_title,
                difficulty,
                runtime_id,
                sanitizer_mode,
                source_code,
                submitted_at,
            ),
        )
        row = connection.execute(
            "SELECT * FROM cloud_submissions WHERE modal_job_id = ?", (modal_job_id,)
        ).fetchone()
    return _summary(row)


def list_submissions(task_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    return list_submission_page(task_id=task_id, page=1, page_size=limit)["submissions"]


def list_submission_page(
    *,
    task_id: str | None = None,
    page: int = 1,
    page_size: int = 20,
    query: str | None = None,
    verdict: str | None = None,
    track: str | None = None,
    runtime_id: str | None = None,
) -> dict[str, Any]:
    bounded_page = max(1, page)
    bounded_size = max(1, min(page_size, 100))
    conditions: list[str] = []
    parameters: list[Any] = []
    if task_id:
        conditions.append("task_id = ?")
        parameters.append(task_id)
    if runtime_id:
        conditions.append("runtime_id = ?")
        parameters.append(runtime_id)
    elif track == "pytorch":
        conditions.append("runtime_id = 'torch'")
    elif track == "gpu":
        conditions.append("runtime_id != 'torch'")
    if query and query.strip():
        conditions.append("(LOWER(task_title) LIKE ? OR LOWER(id) LIKE ? OR LOWER(modal_job_id) LIKE ?)")
        pattern = f"%{query.strip().lower()}%"
        parameters.extend((pattern, pattern, pattern))
    if verdict == "active":
        conditions.append("status NOT IN ('completed', 'failed')")
    elif verdict and verdict != "all":
        conditions.append("verdict = ?")
        parameters.append(verdict)
    where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    with _connect() as connection:
        total = connection.execute(
            f"SELECT COUNT(*) FROM cloud_submissions{where}", parameters
        ).fetchone()[0]
        page_count = max(1, (total + bounded_size - 1) // bounded_size)
        bounded_page = min(bounded_page, page_count)
        offset = (bounded_page - 1) * bounded_size
        rows = connection.execute(
            f"SELECT * FROM cloud_submissions{where} ORDER BY submitted_at DESC LIMIT ? OFFSET ?",
            (*parameters, bounded_size, offset),
        ).fetchall()
    return {
        "submissions": [_summary(row) for row in rows],
        "pagination": {
            "page": bounded_page,
            "page_size": bounded_size,
            "total": total,
            "page_count": page_count,
        },
    }


def get_submission(submission_id: str, *, include_source: bool = True) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM cloud_submissions WHERE id = ?", (submission_id,)
        ).fetchone()
    if row is None:
        return None
    submission = _summary(row)
    submission["result"] = json.loads(row["result_json"]) if row["result_json"] else None
    if include_source:
        submission["source_code"] = row["source_code"]
    return submission


def active_submission_ids(limit: int = 50) -> list[str]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id FROM cloud_submissions WHERE status NOT IN ('completed', 'failed') "
            "ORDER BY submitted_at ASC LIMIT ?",
            (limit,),
        ).fetchall()
    return [row["id"] for row in rows]


def mark_running(submission_id: str) -> None:
    with _connect() as connection:
        connection.execute(
            "UPDATE cloud_submissions SET status = 'running', started_at = COALESCE(started_at, ?) "
            "WHERE id = ? AND status = 'queued'",
            (_now(), submission_id),
        )


def mark_queued(submission_id: str) -> None:
    with _connect() as connection:
        connection.execute(
            "UPDATE cloud_submissions SET status = 'queued' "
            "WHERE id = ? AND status NOT IN ('completed', 'failed')",
            (submission_id,),
        )


def mark_completed(
    submission_id: str, result: dict[str, Any], *, verdict: str
) -> None:
    """Persist a verdict already authenticated by the cloud orchestrator."""

    if verdict not in {
        "accepted", "wrong_answer", "time_limit_exceeded", "runtime_error"
    }:
        raise ValueError("mark_completed requires an authenticated terminal verdict")
    with _connect() as connection:
        connection.execute(
            """
            UPDATE cloud_submissions
            SET status = 'completed', verdict = ?, completed_at = ?, result_json = ?, error = ?
            WHERE id = ?
            """,
            (
                verdict,
                _now(),
                json.dumps(result),
                result.get("error"),
                submission_id,
            ),
        )


def mark_failed(submission_id: str, error: str) -> None:
    with _connect() as connection:
        connection.execute(
            """
            UPDATE cloud_submissions
            SET status = 'failed', verdict = 'system_error', completed_at = ?, error = ?
            WHERE id = ?
            """,
            (_now(), error[:2000], submission_id),
        )


__all__ = [
    "DATABASE_PATH",
    "TERMINAL_STATUSES",
    "active_submission_ids",
    "create_submission",
    "get_submission",
    "list_submissions",
    "list_submission_page",
    "mark_completed",
    "mark_failed",
    "mark_queued",
    "mark_running",
]
