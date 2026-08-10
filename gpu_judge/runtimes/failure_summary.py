"""Framework-independent failure previews shared by local and cloud runners."""

from __future__ import annotations

import copy
from typing import Any


_FAILURE_PREVIEW_VALUES = 24
_FAILURE_PREVIEW_TEXT = 600


def _preview_buffer(values: list[Any]) -> dict[str, Any]:
    preview = copy.deepcopy(values[:_FAILURE_PREVIEW_VALUES])
    return {
        "values": preview,
        "length": len(values),
        "truncated": max(0, len(values) - len(preview)),
    }


def _smallest_failure_case(
    result: dict[str, Any],
    cases: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return one bounded diagnostic: the smallest case that did not pass."""

    tests = result.get("tests") or []
    failing = [
        (index, test, cases[index])
        for index, test in enumerate(tests[: len(cases)])
        if not test.get("passed", False)
    ]
    if not failing:
        return None

    _, test, case = min(
        failing,
        key=lambda item: (
            sum(len(values) for values in item[2]["buffers"].values()),
            len(item[2]["params"]),
            item[0],
        ),
    )
    output_names = set(case["expected"])
    error = test.get("error_msg") or result.get("error") or "Output did not match."
    return {
        "name": case["name"],
        "purpose": case.get("purpose", "correctness edge case"),
        "error": str(error)[:_FAILURE_PREVIEW_TEXT],
        "logical": list(case["logical"]),
        "params": copy.deepcopy(case["params"]),
        "inputs": {
            name: _preview_buffer(values)
            for name, values in case["buffers"].items()
            if name not in output_names
        },
        "expected": {
            name: _preview_buffer(values)
            for name, values in case["expected"].items()
        },
    }


__all__ = ["_smallest_failure_case"]
