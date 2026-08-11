"""Child-process entry point for :mod:`api.isolated_checker`."""

from __future__ import annotations

import json
import sys


def main() -> int:
    payload = json.load(sys.stdin)
    checker = payload.get("checker")
    task_id = str(payload.get("task_id", ""))
    code = str(payload.get("code", ""))
    if checker == "pytorch":
        from torch_judge.web_engine import execute_code

        result = execute_code(task_id, code)
    elif checker == "gpu":
        # Developer unit-test scaffolding only.  No deployed GPU endpoint calls
        # this branch, and execute_runtime marks the result non-authoritative.
        from gpu_judge.runtimes import execute_runtime

        result = execute_runtime(task_id, code, str(payload.get("runtime_id", "")))
    else:
        result = {
            "success": False,
            "error": f"Unknown isolated checker '{checker}'.",
            "passed": 0,
            "total": 0,
            "tests": [],
        }
    json.dump(result, sys.stdout, separators=(",", ":"), allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
