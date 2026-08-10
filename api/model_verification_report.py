"""Separate persistence for model-solution audits (never learner history)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


REPORT_PATH = Path.home() / "Library" / "Application Support" / "KernelForge" / "model_solution_verifications.json"


def load_batches() -> list[dict[str, Any]]:
    try:
        payload = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    batches = payload.get("batches") if isinstance(payload, dict) else None
    return batches if isinstance(batches, list) else []


def save_batch(batch: dict[str, Any]) -> None:
    batches = [item for item in load_batches() if item.get("id") != batch.get("id")]
    batches.insert(0, batch)
    REPORT_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = REPORT_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps({"batches": batches[:12]}, indent=2), encoding="utf-8")
    temporary.replace(REPORT_PATH)
    REPORT_PATH.chmod(0o600)


def model_verification_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for batch in load_batches():
        for run in batch.get("runs") or []:
            records.append(run)
    return records


__all__ = ["load_batches", "model_verification_records", "save_batch"]
