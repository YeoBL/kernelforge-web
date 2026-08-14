from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from pathlib import Path
from datetime import datetime, timezone
from typing import Literal
from collections import defaultdict
import hmac
import json
import logging
import subprocess
import sys
import os

# Add the root directory to PYTHONPATH so we can import torch_judge
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch_judge.tasks import TASKS, get_task
from torch_judge.topics import pytorch_topic
from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.runtimes import runtime_capabilities, variant_for
from gpu_judge.runtimes.cuda_emulator import CudaSubsetError
from gpu_judge.runtimes.cuda_native import MAX_SOURCE_BYTES, _validate_native_source
from api.modal_cuda import (
    ModalCudaError,
    integration_status as modal_integration_status,
    poll_verification as poll_modal_verification,
)
from api.cloud_submissions import (
    current_submission_page,
    current_submissions,
    enqueue_submission,
    refresh_submission as refresh_cloud_submission,
)
from api.submission_store import get_submission as get_stored_submission
from api.submission_store import list_submissions as list_stored_submissions
from api.modal_costs import estimate_submission_cost, monthly_cost_analytics
from api.model_verification_report import (
    load_batches,
    model_certification_summary,
    model_verification_records,
)
from api.parser import get_all_solutions, get_all_templates
from api.web_auth import (
    UserContext, WEB_MODE, normalize_username, require_admin, require_superadmin,
    require_user, sign_in_with_identifier,
)
from api.web_runtime import WebRuntimeError, check_pytorch
from api.web_submission_store import (
    AdminAuthorizationError,
    QuotaExceeded,
    SubmissionRejected,
    WebStoreError,
    add_submission_usernames,
    admin_overview,
    admin_users,
    all_submission_summaries,
    audit_log,
    get_submission as get_web_submission,
    progress_for_user,
    public_profile_by_username,
    public_profiles,
    quota_status,
    save_progress,
    solved_progress_rows,
    update_user_admin,
)
from api.web_cloud_submissions import (
    current_submission_page as current_web_submission_page,
    enqueue_submission as enqueue_web_submission,
    reconcile_active_submissions,
    refresh_submission as refresh_web_submission,
)
from api.web_pytorch_submissions import run_pytorch_submission

app = FastAPI(title="KernelForge Web API" if WEB_MODE else "KernelForge Local Backend")

configured_origins = {
    origin.strip().rstrip("/")
    for origin in os.environ.get("KF_ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
}
allowed_origins = sorted(configured_origins | {"http://localhost:3000", "http://127.0.0.1:3000"})
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=86_400,
)

# Load templates on startup
TEMPLATES = get_all_templates()
SOLUTIONS = get_all_solutions()
ACTIVITY_FILE = Path(__file__).resolve().parents[1] / ".run" / "last_activity"
SHUTDOWN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "shutdown_kernelforge.sh"
SUBMISSION_DIR = Path.home() / "Library" / "Application Support" / "KernelForge"
LATEST_SUBMISSION_FILE = SUBMISSION_DIR / "latest_submission.json"
LOGGER = logging.getLogger(__name__)


def _without_costs(payload: dict) -> dict:
    cleaned = dict(payload)
    cleaned.pop("cost_estimate", None)
    return cleaned


def _solve_entry(row: dict) -> dict:
    track = str(row.get("track") or "gpu")
    task_id = str(row.get("task_id") or "")
    if track == "pytorch":
        task = get_task(task_id) or {}
        topic = pytorch_topic(task_id)
    else:
        task = get_gpu_task(task_id) or {}
        topic = str(task.get("category") or "General")
    return {
        "task_id": task_id,
        "title": str(task.get("title") or task_id.replace("_", " ").title()),
        "difficulty": str(task.get("difficulty") or "Unknown"),
        "topic": topic,
        "track": track,
        "runtime_id": row.get("runtime_id"),
        "solved_at": row.get("solved_at") or row.get("updated_at"),
    }


def _solve_summary(rows: list[dict]) -> dict:
    history = sorted(
        (_solve_entry(row) for row in rows),
        key=lambda item: str(item.get("solved_at") or ""),
        reverse=True,
    )
    by_difficulty = {"Easy": 0, "Medium": 0, "Hard": 0}
    by_track = {"pytorch": 0, "gpu": 0}
    for item in history:
        difficulty = item["difficulty"]
        by_difficulty[difficulty] = by_difficulty.get(difficulty, 0) + 1
        track = item["track"]
        by_track[track] = by_track.get(track, 0) + 1
    return {
        "total_solved": len(history),
        "by_difficulty": by_difficulty,
        "by_track": by_track,
        "last_solved_at": history[0]["solved_at"] if history else None,
        "history": history,
    }


def _rank_solve_profiles(profiles: list[dict], rows: list[dict]) -> list[dict]:
    rows_by_user: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        rows_by_user[str(row.get("user_id"))].append(row)
    ranking = []
    for profile in profiles:
        summary = _solve_summary(rows_by_user.get(str(profile["id"]), []))
        ranking.append({
            "username": profile["username"],
            "joined_at": profile.get("created_at"),
            "total_solved": summary["total_solved"],
            "by_difficulty": summary["by_difficulty"],
            "by_track": summary["by_track"],
            "last_solved_at": summary["last_solved_at"],
        })
    ranking.sort(key=lambda item: (
        -item["total_solved"],
        -item["by_difficulty"].get("Hard", 0),
        -item["by_difficulty"].get("Medium", 0),
        -item["by_difficulty"].get("Easy", 0),
        str(item["username"]).lower(),
    ))
    previous_score: tuple[int, int, int, int] | None = None
    current_rank = 0
    for position, item in enumerate(ranking, start=1):
        score = (
            item["total_solved"],
            item["by_difficulty"].get("Hard", 0),
            item["by_difficulty"].get("Medium", 0),
            item["by_difficulty"].get("Easy", 0),
        )
        if score != previous_score:
            current_rank = position
            previous_score = score
        item["rank"] = current_rank
    return ranking

class SubmitRequest(BaseModel):
    code: str
    runtime_id: str | None = None
    idempotency_key: str | None = None


class ModalCudaRequest(BaseModel):
    code: str
    sanitizer_mode: Literal["basic", "full"] = "basic"
    runtime_id: Literal["cuda", "triton", "pytorch", "jax", "mojo", "cute"] = "cuda"
    idempotency_key: str | None = None


class ProgressRequest(BaseModel):
    status: Literal["in_progress", "solved"] = "in_progress"
    draft_code: str | None = None
    runtime_id: str | None = None


class AdminUserUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    monthly_submission_limit: int | None = None
    is_admin: bool | None = None
    suspended: bool | None = None


class SignInRequest(BaseModel):
    identifier: str
    password: str


def record_latest_submission(task_id: str, code: str, result: dict, track: str = "pytorch", runtime_id: str | None = None) -> None:
    """Persist the latest local submission for Codex review."""
    if track == "gpu":
        task = get_gpu_task(task_id) or {}
        function_name = "kernel"
    else:
        task = get_task(task_id) or {}
        function_name = task.get("function_name")
    submission = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "track": track,
        "runtime_id": runtime_id,
        "task": {
            "id": task_id,
            "title": task.get("title"),
            "function_name": function_name,
        },
        "code": code,
        "result": result,
    }

    try:
        SUBMISSION_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary_file = SUBMISSION_DIR / "latest_submission.tmp"
        temporary_file.write_text(json.dumps(submission, indent=2), encoding="utf-8")
        temporary_file.replace(LATEST_SUBMISSION_FILE)
        LATEST_SUBMISSION_FILE.chmod(0o600)
    except OSError:
        # Do not block grading if the optional local recorder cannot write.
        LOGGER.exception("Unable to save the latest KernelForge submission")


@app.post("/api/activity")
def record_activity():
    """Record local UI activity for the launcher idle watchdog."""
    if WEB_MODE:
        return {"ok": True, "mode": "web"}
    ACTIVITY_FILE.parent.mkdir(exist_ok=True)
    ACTIVITY_FILE.touch()
    return {"ok": True}


@app.post("/api/auth/sign-in")
def sign_in(request: SignInRequest):
    if not WEB_MODE:
        raise HTTPException(status_code=404, detail="Account sign-in is available only in web deployments.")
    if len(request.identifier) > 320 or len(request.password) > 1_024:
        raise HTTPException(status_code=400, detail="Invalid username/email or password.")
    return sign_in_with_identifier(request.identifier, request.password)


@app.post("/api/shutdown")
def shutdown_kernelforge(request: Request, user: UserContext = Depends(require_admin)):
    """Schedule a local shutdown after the response reaches the browser."""
    if WEB_MODE:
        raise HTTPException(status_code=404, detail="Managed deployments do not expose a shutdown endpoint.")
    origin = request.headers.get("origin")
    allowed_origins = {"http://localhost:3000", "http://127.0.0.1:3000"}
    if origin and origin not in allowed_origins:
        raise HTTPException(status_code=403, detail="Shutdown is only available from the local KernelForge UI")
    control = request.headers.get("x-kernelforge-control")
    if control != "shutdown":
        raise HTTPException(status_code=403, detail="Missing local shutdown confirmation")

    subprocess.Popen(
        ["/bin/zsh", str(SHUTDOWN_SCRIPT)],
        cwd=str(SHUTDOWN_SCRIPT.parent.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return {"ok": True, "message": "KernelForge is shutting down"}

def _cache_public(response: Response, seconds: int = 3600) -> None:
    response.headers["Cache-Control"] = f"public, max-age={seconds}, stale-while-revalidate=86400"


@app.get("/api/tasks")
def list_tasks(response: Response):
    _cache_public(response)
    tasks_list = []
    template_order = {task_id: index for index, task_id in enumerate(TEMPLATES)}
    ordered_tasks = sorted(
        TASKS.items(),
        key=lambda item: template_order.get(item[0], len(template_order)),
    )
    for task_id, task_data in ordered_tasks:
        tasks_list.append({
            "id": task_id,
            "title": task_data["title"],
            "difficulty": task_data.get("difficulty", "Unknown"),
            "test_count": len(task_data.get("tests", [])),
            "hint_count": len(task_data.get("hints", [])),
        })
    return tasks_list

@app.get("/api/tasks/{task_id}")
def get_task_details(task_id: str, response: Response):
    _cache_public(response)
    task = get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    template = TEMPLATES.get(task_id, {})
    legacy_hint = task.get("hint", "")
    hints = task.get("hints") or ([legacy_hint] if legacy_hint else [])
    description_parts = [template.get("description", "Description not found.")]
    if task.get("explanation"):
        description_parts.append(task["explanation"])

    return {
        "id": task_id,
        "title": task["title"],
        "difficulty": task.get("difficulty", "Unknown"),
        "hint": legacy_hint,
        "hints": hints,
        "examples": task.get("examples", []),
        "description": "\n\n".join(description_parts),
        "initial_code": template.get("initial_code", "# Write your code here."),
        "solution": SOLUTIONS.get(task_id, ""),
    }

@app.get("/api/me")
def current_user(user: UserContext = Depends(require_user)):
    quota = quota_status(user.id) if WEB_MODE else {"used": 0, "submission_limit": 0, "remaining": 0}
    return {
        "id": user.id, "email": user.email, "username": user.username,
        "is_admin": user.is_admin, "is_superadmin": user.is_superadmin,
        "quota": quota, "mode": "web" if WEB_MODE else "local",
    }


@app.get("/api/profiles/{username}")
def public_profile(username: str, response: Response):
    _cache_public(response, seconds=30)
    if not WEB_MODE:
        if username.lower() != "local":
            raise HTTPException(status_code=404, detail="Profile not found.")
        return {
            "username": "local", "joined_at": None,
            **_solve_summary([]),
        }
    normalized = normalize_username(username)
    profile = public_profile_by_username(normalized)
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found.")
    return {
        "username": profile["username"],
        "joined_at": profile.get("created_at"),
        **_solve_summary(solved_progress_rows(str(profile["id"]))),
    }


@app.get("/api/admin/overview")
def administrator_overview(user: UserContext = Depends(require_admin)):
    if not WEB_MODE:
        return {"users": 1, "admins": 1, "superadmins": 1, "monthly_quota_used": 0, "monthly_submissions": 0,
                "active_submissions": 0, "accepted_submissions": 0, "month": "local"}
    return admin_overview()


@app.get("/api/admin/users")
def administrator_users(user: UserContext = Depends(require_admin)):
    return {"users": admin_users() if WEB_MODE else []}


@app.get("/api/leaderboard")
def solve_leaderboard(response: Response):
    _cache_public(response, seconds=30)
    if not WEB_MODE:
        return {"ranking": [{
            "rank": 1, "username": "local", "joined_at": None, "total_solved": 0,
            "by_difficulty": {"Easy": 0, "Medium": 0, "Hard": 0},
            "by_track": {"pytorch": 0, "gpu": 0}, "last_solved_at": None,
        }]}
    return {"ranking": _rank_solve_profiles(public_profiles(), solved_progress_rows())}


@app.patch("/api/admin/users/{user_id}")
def administrator_update_user(user_id: str, request: AdminUserUpdate, user: UserContext = Depends(require_admin)):
    if request.is_admin is not None and not user.is_superadmin:
        raise HTTPException(status_code=403, detail="Only a superadmin can change administrator roles.")
    if not WEB_MODE:
        raise HTTPException(status_code=404, detail="User administration is available only in web deployments.")
    if request.monthly_submission_limit is not None and request.monthly_submission_limit < 1:
        raise HTTPException(status_code=400, detail="Monthly submission limit must be positive.")
    try:
        return update_user_admin(
            actor_id=user.id,
            user_id=user_id,
            monthly_submission_limit=request.monthly_submission_limit,
            is_admin=request.is_admin,
            suspended=request.suspended,
        )
    except AdminAuthorizationError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except WebStoreError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/admin/audit-log")
def administrator_audit_log(limit: int = 100, user: UserContext = Depends(require_superadmin)):
    return {"events": audit_log(limit) if WEB_MODE else []}


@app.get("/api/progress")
def user_progress(user: UserContext = Depends(require_user)):
    return {"progress": progress_for_user(user.id) if WEB_MODE else []}


@app.put("/api/progress/{track}/{task_id}")
def update_progress(track: Literal["pytorch", "gpu"], task_id: str, request: ProgressRequest,
                    user: UserContext = Depends(require_user)):
    if not WEB_MODE:
        return {"track": track, "task_id": task_id, **request.model_dump()}
    if request.draft_code is not None and len(request.draft_code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise HTTPException(status_code=413, detail=f"Draft is limited to {MAX_SOURCE_BYTES // 1000} KB")
    try:
        return save_progress(
            user_id=user.id, track=track, task_id=task_id, progress_status=request.status,
            draft_code=request.draft_code, runtime_id=request.runtime_id,
        )
    except WebStoreError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/submit/{task_id}")
def submit_code(task_id: str, request: SubmitRequest, user: UserContext = Depends(require_user)):
    if len(request.code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise HTTPException(status_code=413, detail=f"Source is limited to {MAX_SOURCE_BYTES // 1000} KB")
    if WEB_MODE:
        task = get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="PyTorch task not found")
        if not request.idempotency_key or len(request.idempotency_key) > 128:
            raise HTTPException(status_code=400, detail="A valid idempotency key is required.")
        try:
            return run_pytorch_submission(
                user_id=user.id,
                idempotency_key=request.idempotency_key,
                task_id=task_id,
                task_title=task["title"],
                difficulty=task.get("difficulty", "Unknown"),
                source_code=request.code,
                checker=check_pytorch,
            )
        except QuotaExceeded as error:
            raise HTTPException(status_code=429, detail=str(error)) from error
        except SubmissionRejected as error:
            raise HTTPException(status_code=429, detail=str(error)) from error
        except (WebRuntimeError, WebStoreError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    from torch_judge.web_engine import execute_code

    result = execute_code(task_id, request.code)
    record_latest_submission(task_id, request.code, result)
    return result


@app.get("/api/gpu/tasks")
def gpu_tasks(response: Response):
    _cache_public(response)
    return list_gpu_tasks()


@app.get("/api/gpu/capabilities")
def gpu_capabilities(response: Response):
    _cache_public(response)
    return runtime_capabilities()


@app.get("/api/gpu/tasks/{task_id}")
def gpu_task_details(task_id: str, response: Response, runtime_id: str = "cuda"):
    _cache_public(response)
    task = get_gpu_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="GPU task not found")
    try:
        variant = variant_for(task_id, runtime_id, task["initial_code"], task["solution"])
    except KeyError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    task["variant"] = variant
    task["initial_code"] = variant["initial_code"]
    task["solution"] = variant["solution"]
    return task


@app.post("/api/gpu/submit/{task_id}")
def submit_gpu_code(task_id: str, request: SubmitRequest, user: UserContext = Depends(require_user)):
    if len(request.code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise HTTPException(status_code=413, detail=f"Source is limited to {MAX_SOURCE_BYTES // 1000} KB")
    raise HTTPException(
        status_code=410,
        detail=(
            "Local GPU checking has been retired. Queue a native Modal submission; "
            "only an attested native result can be accepted."
        ),
    )


@app.get("/api/gpu/cloud/modal/status")
def modal_cuda_status(response: Response):
    """Describe local setup without contacting Modal or exposing credentials."""
    _cache_public(response, seconds=300)
    return modal_integration_status()


@app.post("/api/gpu/cloud/modal/submit/{task_id}")
def submit_modal_cuda(task_id: str, request: ModalCudaRequest, user: UserContext = Depends(require_user)):
    """Compatibility route: queue and persist an independent submission."""
    return _enqueue_modal_cuda(task_id, request, user)


def _enqueue_modal_cuda(task_id: str, request: ModalCudaRequest, user: UserContext):
    task = get_gpu_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="GPU task not found")
    if len(request.code.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise HTTPException(status_code=413, detail=f"Source is limited to {MAX_SOURCE_BYTES // 1000} KB")
    if WEB_MODE and (not request.idempotency_key or len(request.idempotency_key) > 128):
        raise HTTPException(status_code=400, detail="A valid idempotency key is required.")
    try:
        if request.runtime_id == "cuda":
            # Validate the native entry-point contract directly.  The local
            # compatibility parser intentionally models one kernel/launch and
            # must not reject valid multi-kernel CUDA submitted to Modal.
            _validate_native_source(request.code)
        parameters = {
            "task_id": task_id,
            "task_title": task["title"],
            "difficulty": task.get("difficulty", "Unknown"),
            "source_code": request.code,
            "sanitizer_mode": request.sanitizer_mode,
            "runtime_id": request.runtime_id,
        }
        if WEB_MODE:
            return enqueue_web_submission(user_id=user.id, idempotency_key=request.idempotency_key or "", **parameters)
        return enqueue_submission(**parameters)
    except CudaSubsetError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ModalCudaError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except QuotaExceeded as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except SubmissionRejected as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except WebStoreError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/gpu/cloud/modal/submissions/{task_id}")
def create_modal_cuda_submission(task_id: str, request: ModalCudaRequest, user: UserContext = Depends(require_user)):
    """Queue one submission and return immediately; earlier calls continue."""
    return _enqueue_modal_cuda(task_id, request, user)


@app.post("/api/internal/reconcile-submissions")
def reconcile_web_submissions(http_request: Request):
    """Refresh active jobs when invoked by the external scheduler."""
    expected = os.environ.get("KF_RECONCILE_SECRET", "")
    authorization = http_request.headers.get("authorization", "")
    supplied = authorization.removeprefix("Bearer ").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="Submission reconciliation is not configured.")
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid reconciliation credential.")
    try:
        return reconcile_active_submissions()
    except WebStoreError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/gpu/cloud/modal/submissions")
def modal_cuda_submissions(
    http_request: Request,
    response: Response,
    task_id: str | None = None,
    limit: int | None = None,
    page: int = 1,
    page_size: int = 20,
    q: str | None = None,
    verdict: str | None = None,
    track: Literal["pytorch", "gpu"] | None = None,
    runtime_id: Literal["torch", "cuda", "triton", "pytorch", "jax", "mojo", "cute"] | None = None,
    request_all: bool = False,
    user: UserContext = Depends(require_user),
):
    """List persistent submissions without keeping the API container warm."""
    # Supabase Realtime carries submission updates in the web client. A short
    # private cache also protects the API from older tabs that still contain
    # the retired 15-second polling loop; private prevents cross-user reuse.
    response.headers["Cache-Control"] = "private, max-age=300"
    response.headers["Vary"] = "Authorization"
    if WEB_MODE:
        current_admin = require_admin(http_request) if request_all else None
        result = current_web_submission_page(
            user_id=None if current_admin else user.id,
            task_id=task_id,
            page=1 if limit is not None else page,
            page_size=limit or page_size,
            query=q,
            verdict=verdict,
            track=track,
            runtime_id=runtime_id,
        )
        if current_admin:
            result["submissions"] = add_submission_usernames(result["submissions"])
        else:
            result["submissions"] = [_without_costs(item) for item in result["submissions"]]
        return result
    if limit is not None:
        submissions = current_submissions(task_id, limit)
        return {
            "submissions": submissions,
            "pagination": {"page": 1, "page_size": limit, "total": len(submissions), "page_count": 1},
        }
    return current_submission_page(
        task_id=task_id, page=page, page_size=page_size, query=q, verdict=verdict,
        track=track, runtime_id=runtime_id,
    )


@app.get("/api/gpu/cloud/modal/costs")
def modal_cuda_costs(user: UserContext = Depends(require_admin)):
    """Return estimated per-run and monthly costs without exposing credentials."""
    personal = all_submission_summaries(limit=500) if WEB_MODE else list_stored_submissions(limit=500)
    records = [{**item, "category": "personal_submission"} for item in personal]
    for run in model_verification_records():
        records.append(
            {
                **run,
                "category": "model_solution_audit",
                "cost_estimate": estimate_submission_cost(
                    run.get("result"), run.get("submitted_at"), run.get("completed_at")
                ),
            }
        )
    return {
        "analytics": monthly_cost_analytics(records),
        "model_solution_audits": load_batches(),
        "model_solution_certification": model_certification_summary(),
    }


@app.get("/api/gpu/cloud/modal/submissions/{submission_id}")
def modal_cuda_submission(
    submission_id: str,
    http_request: Request,
    refresh: bool = True,
    user: UserContext = Depends(require_user),
):
    """Return source and full result for one local submission record."""
    if WEB_MODE:
        current_admin = None
        if user.is_admin:
            try:
                current_admin = require_admin(http_request)
            except HTTPException as error:
                if error.status_code != 403:
                    raise
        scope_user_id = None if current_admin else user.id
        summary = refresh_web_submission(submission_id, user_id=scope_user_id) if refresh else get_web_submission(
            submission_id, user_id=scope_user_id
        )
        if summary is None:
            raise HTTPException(status_code=404, detail="Submission not found")
        result = get_web_submission(submission_id, user_id=scope_user_id)
        return result if current_admin else _without_costs(result)
    summary = refresh_cloud_submission(submission_id) if refresh else get_stored_submission(submission_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Submission not found")
    return get_stored_submission(submission_id)


@app.get("/api/gpu/cloud/modal/jobs/{job_id}")
def modal_cuda_job(job_id: str, user: UserContext = Depends(require_admin)):
    """Poll a Modal function call without holding an API worker open."""
    try:
        response = poll_modal_verification(job_id)
    except ModalCudaError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return response
