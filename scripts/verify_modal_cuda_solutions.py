#!/usr/bin/env python3
"""Audit model solutions on their real Modal runtimes without learner records.

The historical filename is kept so existing operational commands continue to
work.  The command now covers every deployed dialect, not only CUDA C++.
"""

from __future__ import annotations

import argparse
import hashlib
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
from api.native_results import EXPECTED_GPU_CASES, native_acceptance_error
from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.certification import (
    AlgorithmClaim,
    assess_efficiency,
    evidence_from_result,
    provisional_claim,
)
from gpu_judge.engine import _SPECS_BY_ID
from gpu_judge.performance import performance_spec
from gpu_judge.runtimes import variant_for


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


RUNTIME_IDS = ("cuda", "triton", "pytorch", "jax", "mojo", "cute")
EXPECTED_CASES = EXPECTED_GPU_CASES
MAX_NATIVE_AUDIT_CONCURRENCY = 10


def validated_concurrency(value: int) -> int:
    """Reject unsafe/accidental fan-out instead of silently changing it."""

    if not 1 <= value <= MAX_NATIVE_AUDIT_CONCURRENCY:
        raise ValueError(
            "Native Modal audit concurrency must be between 1 and "
            f"{MAX_NATIVE_AUDIT_CONCURRENCY}."
        )
    return value


def available_solutions(
    runtime_id: str, task_filter: set[str] | None = None
) -> list[dict[str, Any]]:
    summaries = list_gpu_tasks()
    known_task_ids = {summary["id"] for summary in summaries}
    unknown = sorted((task_filter or set()) - known_task_ids)
    if unknown:
        raise ValueError("Unknown task id(s): " + ", ".join(unknown))
    selected: list[dict[str, Any]] = []
    missing: list[str] = []
    for summary in summaries:
        if task_filter and summary["id"] not in task_filter:
            continue
        task = get_gpu_task(summary["id"])
        variant = variant_for(
            summary["id"], runtime_id, task["initial_code"], task["solution"]
        )
        if not variant.get("solution") or variant.get("solution_status") == "planned":
            missing.append(summary["id"])
            continue
        source = variant["solution"]
        calibration_candidate = "KF_TEACHING_REFERENCE" not in source
        claim = provisional_claim(
            summary["id"],
            runtime_id,
            performance_spec(_SPECS_BY_ID[summary["id"]].operation).complexity,
            reference_kind=(
                "certification_candidate" if calibration_candidate else "teaching"
            ),
        )
        selected.append(
            {
                "task_id": summary["id"],
                "task_title": summary["title"],
                "difficulty": summary["difficulty"],
                "runtime_id": runtime_id,
                "source": source,
                "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "algorithm_claim": claim.__dict__,
                # Some DSL references intentionally prioritize readable,
                # native-valid correctness over benchmark quality. Verify them
                # on the cloud, but never use their timings as leaderboard or
                # time-limit baselines.
                # This is only an intent flag.  Eligibility is derived later
                # from an attested native Modal result and certification
                # evidence; a queued/local result cannot make itself eligible.
                "calibration_candidate": calibration_candidate,
            }
        )
    if missing:
        raise RuntimeError(
            f"{runtime_id} is missing model solution(s): " + ", ".join(missing)
        )
    return selected


def audit(
    tasks: list[dict[str, Any]], *, concurrency: int, sanitizer_mode: str
) -> dict[str, Any]:
    concurrency = validated_concurrency(concurrency)
    if not tasks:
        raise ValueError("No model solutions were selected for native verification.")
    batch: dict[str, Any] = {
        "id": f"audit-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}",
        "status": "running",
        "started_at": now(),
        "completed_at": None,
        "runtime_ids": sorted({task["runtime_id"] for task in tasks}),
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
                    remote = submit_verification(
                        task["task_id"], task["source"], sanitizer_mode,
                        runtime_id=task["runtime_id"],
                    )
                    run = {
                        "task_id": task["task_id"],
                        "task_title": task["task_title"],
                        "difficulty": task["difficulty"],
                        "runtime_id": task["runtime_id"],
                        "calibration_candidate": task["calibration_candidate"],
                        "modal_job_id": remote["job_id"],
                        "status": "queued",
                        "verdict": "pending",
                        "submitted_at": submitted_at,
                        "completed_at": None,
                        "result": None,
                        "error": None,
                        "source_sha256": task["source_sha256"],
                        "algorithm_claim": task["algorithm_claim"],
                        "expected_runner_sha256": task.get("expected_runner_sha256"),
                        "certification": None,
                    }
                    batch["runs"].append(run)
                    active[remote["job_id"]] = run
                    print(
                        f"queued {task['runtime_id']}/{task['task_id']} "
                        f"({len(batch['runs'])}/{len(tasks)})",
                        flush=True,
                    )
                except ModalCudaError as error:
                    batch["runs"].append(
                        {
                            "task_id": task["task_id"],
                            "task_title": task["task_title"],
                            "difficulty": task["difficulty"],
                            "runtime_id": task["runtime_id"],
                            "calibration_candidate": task["calibration_candidate"],
                            "modal_job_id": None,
                            "status": "failed",
                            "verdict": "system_error",
                            "submitted_at": submitted_at,
                            "completed_at": now(),
                            "result": None,
                            "error": str(error),
                            "source_sha256": task["source_sha256"],
                            "algorithm_claim": task["algorithm_claim"],
                            "certification": assess_efficiency(
                                AlgorithmClaim(**task["algorithm_claim"]), []
                            ).as_dict(),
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
                        acceptance_error = native_acceptance_error(
                            result,
                            expected_runtime_id=run["runtime_id"],
                        )
                        if acceptance_error is None and run.get("expected_runner_sha256"):
                            actual_runner = (
                                result.get("cloud", {}).get("runner_sha256")
                                if isinstance(result, dict)
                                and isinstance(result.get("cloud"), dict)
                                else None
                            )
                            if actual_runner != run["expected_runner_sha256"]:
                                acceptance_error = (
                                    "Native worker runner hash does not match the stabilized "
                                    "MUST-rewrite manifest. Redeploy the exact frozen judge sources."
                                )
                        evidence = evidence_from_result(
                            task_id=run["task_id"],
                            runtime_id=run["runtime_id"],
                            result=result if isinstance(result, dict) else {},
                            source_sha256=run["source_sha256"],
                            container_id=run["modal_job_id"],
                        )
                        run["certification"] = assess_efficiency(
                            AlgorithmClaim(**run["algorithm_claim"]),
                            [evidence],
                        ).as_dict()
                        if acceptance_error is None:
                            run["verdict"] = "accepted"
                            batch["accepted"] += 1
                            print(
                                f"accepted {run['runtime_id']}/{run['task_id']} "
                                f"({batch['accepted']} accepted)",
                                flush=True,
                            )
                        else:
                            native_failed = isinstance(result, dict) and result.get("success") is not True
                            run["verdict"] = (
                                "wrong_answer"
                                if native_failed and result.get("tests")
                                else "runtime_error" if native_failed else "verification_error"
                            )
                            run["error"] = (
                                result.get("error") if native_failed else acceptance_error
                            )
                            batch["failed"] += 1
                            print(
                                f"FAILED {run['runtime_id']}/{run['task_id']}: "
                                f"{run['error'] or run['verdict']}",
                                flush=True,
                            )
                        active.pop(job_id)
                        changed = True
                    elif run["status"] != status:
                        run["status"] = status
                        changed = True
                except ModalCudaError as error:
                    run.update(
                        status="failed", verdict="system_error", completed_at=now(), error=str(error),
                        certification=assess_efficiency(
                            AlgorithmClaim(**run["algorithm_claim"]), []
                        ).as_dict(),
                    )
                    batch["failed"] += 1
                    active.pop(job_id)
                    changed = True
                    print(
                        f"FAILED {run['runtime_id']}/{run['task_id']}: {error}",
                        flush=True,
                    )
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
    parser.add_argument(
        "--runtime", action="append", choices=(*RUNTIME_IDS, "all"),
        help="Dialect to audit; repeat for several, or use all (default: all).",
    )
    parser.add_argument("--task", action="append", dest="tasks")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--must-rewrite-manifest",
        type=Path,
        help=(
            "Audit only the exact stabilized 126-pair MUST-rewrite manifest. "
            "The command aborts if any source hash changed or any pair is incomplete."
        ),
    )
    arguments = parser.parse_args()
    try:
        concurrency = validated_concurrency(arguments.concurrency)
    except ValueError as error:
        parser.error(str(error))
    requested_runtimes = arguments.runtime or ["all"]
    runtimes = RUNTIME_IDS if "all" in requested_runtimes else tuple(dict.fromkeys(requested_runtimes))
    if arguments.must_rewrite_manifest:
        if arguments.tasks or arguments.limit is not None or runtimes != RUNTIME_IDS:
            parser.error(
                "--must-rewrite-manifest must audit all six runtimes and cannot be "
                "combined with --task or --limit; partial MUST-rewrite audits are not accepted."
            )
        from scripts.must_rewrite_audit import (
            load_manifest,
            selected_solutions_from_manifest,
        )

        try:
            selected = selected_solutions_from_manifest(
                load_manifest(arguments.must_rewrite_manifest), runtimes=runtimes
            )
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
    else:
        task_filter = set(arguments.tasks) if arguments.tasks else None
        selected = [
            solution
            for runtime_id in runtimes
            for solution in available_solutions(runtime_id, task_filter)
        ]
        if arguments.limit is not None:
            selected = selected[: max(0, arguments.limit)]
    print(
        f"Auditing {len(selected)} model solutions across {', '.join(runtimes)}; "
        "learner submission history is untouched."
    )
    result = audit(
        selected,
        concurrency=concurrency,
        sanitizer_mode=arguments.sanitizer_mode,
    )
    print(f"Audit {result['status']}: {result['accepted']} accepted, {result['failed']} failed")
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
