#!/usr/bin/env python3
"""Audit CUDA model solutions on Modal without creating learner submissions."""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep both supported invocations working:
#   python -m scripts.verify_modal_cuda_solutions
#   python scripts/verify_modal_cuda_solutions.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.modal_cuda import ModalCudaError, poll_verification, submit_verification
from api.model_verification_report import save_batch
from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.runtimes import variant_for


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def available_solutions(task_filter: set[str] | None = None) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for summary in list_gpu_tasks():
        if task_filter and summary["id"] not in task_filter:
            continue
        task = get_gpu_task(summary["id"])
        variant = variant_for(summary["id"], "cuda", task["initial_code"], task["solution"])
        if variant.get("solution") and variant.get("solution_status") != "planned":
            selected.append(
                {
                    "task_id": summary["id"],
                    "task_title": summary["title"],
                    "difficulty": summary["difficulty"],
                    "source": variant["solution"],
                }
            )
    return selected


def audit(
    tasks: list[dict[str, Any]], *, concurrency: int, sanitizer_mode: str
) -> dict[str, Any]:
    batch: dict[str, Any] = {
        "id": f"audit-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}",
        "status": "running",
        "started_at": now(),
        "completed_at": None,
        "sanitizer_mode": sanitizer_mode,
        "requested": len(tasks),
        "accepted": 0,
        "failed": 0,
        "runs": [],
    }
    pending = list(tasks)
    active: dict[str, dict[str, Any]] = {}
    save_batch(batch)

    try:
        while pending or active:
            while pending and len(active) < concurrency:
                task = pending.pop(0)
                submitted_at = now()
                try:
                    remote = submit_verification(task["task_id"], task["source"], sanitizer_mode)
                    run = {
                        "task_id": task["task_id"],
                        "task_title": task["task_title"],
                        "difficulty": task["difficulty"],
                        "modal_job_id": remote["job_id"],
                        "status": "queued",
                        "verdict": "pending",
                        "submitted_at": submitted_at,
                        "completed_at": None,
                        "result": None,
                        "error": None,
                    }
                    batch["runs"].append(run)
                    active[remote["job_id"]] = run
                    print(f"queued {task['task_id']} ({len(batch['runs'])}/{len(tasks)})", flush=True)
                except ModalCudaError as error:
                    batch["runs"].append(
                        {
                            "task_id": task["task_id"],
                            "task_title": task["task_title"],
                            "difficulty": task["difficulty"],
                            "modal_job_id": None,
                            "status": "failed",
                            "verdict": "system_error",
                            "submitted_at": submitted_at,
                            "completed_at": now(),
                            "result": None,
                            "error": str(error),
                        }
                    )
                    batch["failed"] += 1
                save_batch(batch)

            changed = False
            for job_id, run in list(active.items()):
                try:
                    response = poll_verification(job_id)
                    status = response["status"]
                    if status == "completed":
                        result = response.get("result")
                        run["status"] = "completed"
                        run["result"] = result
                        run["completed_at"] = now()
                        if isinstance(result, dict) and result.get("success"):
                            run["verdict"] = "accepted"
                            batch["accepted"] += 1
                            print(f"accepted {run['task_id']} ({batch['accepted']} accepted)", flush=True)
                        else:
                            run["verdict"] = "wrong_answer" if isinstance(result, dict) and result.get("tests") else "runtime_error"
                            run["error"] = result.get("error") if isinstance(result, dict) else "Invalid Modal result"
                            batch["failed"] += 1
                            print(f"FAILED {run['task_id']}: {run['error'] or run['verdict']}", flush=True)
                        active.pop(job_id)
                        changed = True
                    elif run["status"] != status:
                        run["status"] = status
                        changed = True
                except ModalCudaError as error:
                    run.update(
                        status="failed", verdict="system_error", completed_at=now(), error=str(error)
                    )
                    batch["failed"] += 1
                    active.pop(job_id)
                    changed = True
                    print(f"FAILED {run['task_id']}: {error}", flush=True)
            if changed:
                save_batch(batch)
            if pending or active:
                time.sleep(2)
    except BaseException:
        batch["status"] = "interrupted"
        save_batch(batch)
        raise

    batch["completed_at"] = now()
    batch["status"] = "passed" if batch["failed"] == 0 else "failed"
    save_batch(batch)
    return batch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--sanitizer-mode", choices=("basic", "full"), default="basic")
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--limit", type=int)
    arguments = parser.parse_args()
    selected = available_solutions(set(arguments.tasks) if arguments.tasks else None)
    if arguments.limit is not None:
        selected = selected[: max(0, arguments.limit)]
    print(f"Auditing {len(selected)} CUDA model solutions; learner submission history is untouched.")
    result = audit(
        selected,
        concurrency=max(1, min(arguments.concurrency, 8)),
        sanitizer_mode=arguments.sanitizer_mode,
    )
    print(f"Audit {result['status']}: {result['accepted']} accepted, {result['failed']} failed")
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
