#!/usr/bin/env python3
"""Validate that every TorchCode exercise has complete learning content."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from api.parser import get_all_solutions, get_all_templates  # noqa: E402
from torch_judge.tasks import TASKS  # noqa: E402
from torch_judge.web_engine import execute_code  # noqa: E402


def main() -> int:
    templates = get_all_templates()
    solutions = get_all_solutions()
    expected_ids = set(TASKS)
    problems: list[str] = []

    for label, available in (("template", templates), ("solution", solutions)):
        missing = expected_ids - set(available)
        extra = set(available) - expected_ids
        if missing:
            problems.append(f"Missing {label}s: {', '.join(sorted(missing))}")
        if extra:
            problems.append(f"Unknown {label}s: {', '.join(sorted(extra))}")

    for task_id, task in sorted(TASKS.items()):
        hints = task.get("hints", [])
        examples = task.get("examples", [])
        tests = task.get("tests", [])
        if not str(task.get("explanation", "")).strip():
            problems.append(f"{task_id}: missing beginner explanation")
        if len(hints) < 3 or any(not str(hint).strip() for hint in hints):
            problems.append(f"{task_id}: expected at least 3 non-empty progressive hints")
        if not str(task.get("hint", "")).strip():
            problems.append(f"{task_id}: missing legacy CLI hint")
        if not 2 <= len(examples) <= 3:
            problems.append(f"{task_id}: expected 2–3 worked examples, found {len(examples)}")
        else:
            required_example_fields = {"title", "input", "output", "explanation"}
            for index, example in enumerate(examples, 1):
                if set(example) != required_example_fields:
                    problems.append(
                        f"{task_id}: example {index} must contain exactly "
                        f"{', '.join(sorted(required_example_fields))}"
                    )
                    continue
                for field in required_example_fields:
                    if not str(example[field]).strip():
                        problems.append(f"{task_id}: example {index} has an empty {field}")
        if len(tests) < 6:
            problems.append(f"{task_id}: expected at least 6 tests, found {len(tests)}")

        solution = solutions.get(task_id, "")
        if not solution.strip():
            continue
        result = execute_code(task_id, solution)
        if not result.get("success"):
            first_failure = next(
                (test for test in result.get("tests", []) if not test.get("passed")),
                None,
            )
            detail = result.get("error") or (first_failure or {}).get("error_msg") or "unknown failure"
            problems.append(f"{task_id}: model solution failed: {detail}")
        else:
            print(f"✓ {task_id}: {result['passed']}/{result['total']} tests")

    if problems:
        print("\nLearning-content validation failed:", file=sys.stderr)
        for problem in problems:
            print(f"- {problem}", file=sys.stderr)
        return 1

    print(f"\nValidated {len(expected_ids)} problems, their content, and model solutions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
