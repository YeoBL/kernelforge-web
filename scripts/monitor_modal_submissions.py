#!/usr/bin/env python3
"""Monitor specific KernelForge Modal submissions until every one is terminal."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.cloud_submissions import refresh_submission


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("submission_ids", nargs="+")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=1_800.0)
    arguments = parser.parse_args()
    deadline = time.monotonic() + max(1.0, arguments.timeout)
    pending = set(arguments.submission_ids)
    previous: dict[str, tuple[str, str]] = {}

    while pending and time.monotonic() < deadline:
        for submission_id in list(pending):
            submission = refresh_submission(submission_id)
            if submission is None:
                print(f"{submission_id}: missing", flush=True)
                pending.remove(submission_id)
                continue
            state = (submission["status"], submission["verdict"])
            if previous.get(submission_id) != state:
                print(f"{submission_id}: {state[0]} / {state[1]}", flush=True)
                previous[submission_id] = state
            if submission["status"] in {"completed", "failed"}:
                timing = submission.get("gpu_time_ms")
                tests = (
                    f"{submission.get('passed')}/{submission.get('total')}"
                    if submission.get("total") is not None
                    else "—"
                )
                print(
                    f"{submission_id}: final={submission['verdict']} tests={tests} "
                    f"worst_gpu_ms={timing} limit_ms={submission.get('time_limit_ms')}",
                    flush=True,
                )
                pending.remove(submission_id)
        if pending:
            time.sleep(max(1.0, arguments.interval))

    if pending:
        print(f"Timed out while waiting for: {', '.join(sorted(pending))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
