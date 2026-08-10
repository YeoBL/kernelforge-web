#!/usr/bin/env python3
"""Compile and run every KernelForge GPU model solution."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gpu_judge import execute_gpu_code, get_gpu_task, list_gpu_tasks  # noqa: E402


def main() -> None:
    tasks = list_gpu_tasks()
    total_tests = 0
    failures: list[str] = []

    for task in tasks:
        details = get_gpu_task(task["id"])
        assert details is not None
        compile(details["solution"], f"<{task['id']}-model-solution>", "exec")
        result = execute_gpu_code(task["id"], details["solution"])
        total_tests += result["total"]
        if result["success"]:
            print(f"✓ {task['id']}: {result['passed']}/{result['total']} cases")
        else:
            failures.append(task["id"])
            print(f"✗ {task['id']}: {result['passed']}/{result['total']} cases")

    if failures:
        raise SystemExit(f"GPU validation failed: {', '.join(failures)}")
    print(f"\nValidated {len(tasks)} original GPU challenges and {total_tests} simulator cases.")


if __name__ == "__main__":
    main()
