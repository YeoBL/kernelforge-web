"""Export immutable curriculum data for the static KernelForge frontend."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.parser import get_all_solutions, get_all_templates  # noqa: E402
from gpu_judge import get_gpu_task, list_gpu_tasks  # noqa: E402
from gpu_judge.runtimes import runtime_capabilities, variant_for  # noqa: E402
from torch_judge.tasks import TASKS  # noqa: E402
from torch_judge.topics import pytorch_topic  # noqa: E402


PUBLIC_DIR = ROOT / "web" / "public" / "curriculum"
GENERATED_DIR = ROOT / "web" / "src" / "generated"
RUNTIME_IDS = ("cuda", "triton", "pytorch", "jax", "mojo", "cute")

def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def _pytorch_curriculum() -> tuple[list[dict], dict[str, dict]]:
    templates = get_all_templates()
    solutions = get_all_solutions()
    template_order = {task_id: index for index, task_id in enumerate(templates)}
    ordered = sorted(TASKS.items(), key=lambda item: template_order.get(item[0], len(template_order)))
    summaries: list[dict] = []
    details: dict[str, dict] = {}
    for task_id, task in ordered:
        topic = pytorch_topic(task_id)
        summaries.append({
            "id": task_id,
            "title": task["title"],
            "difficulty": task.get("difficulty", "Unknown"),
            "category": topic,
            "test_count": len(task.get("tests", [])),
            "hint_count": len(task.get("hints", [])),
        })
        template = templates.get(task_id, {})
        legacy_hint = task.get("hint", "")
        hints = task.get("hints") or ([legacy_hint] if legacy_hint else [])
        description_parts = [template.get("description", "Description not found.")]
        if task.get("explanation"):
            description_parts.append(task["explanation"])
        details[task_id] = {
            "id": task_id,
            "title": task["title"],
            "difficulty": task.get("difficulty", "Unknown"),
            "category": topic,
            "hint": legacy_hint,
            "hints": hints,
            "examples": task.get("examples", []),
            "description": "\n\n".join(description_parts),
            "initial_code": template.get("initial_code", "# Write your code here."),
            "solution": solutions.get(task_id, ""),
        }
    return summaries, details


def _gpu_details(runtime_id: str, summaries: list[dict]) -> dict[str, dict]:
    details: dict[str, dict] = {}
    for summary in summaries:
        task_id = summary["id"]
        task = get_gpu_task(task_id)
        if task is None:
            continue
        variant = variant_for(task_id, runtime_id, task["initial_code"], task["solution"])
        # These bundles target the managed web deployment, whose checker image
        # includes Clang even when the static-site build machine does not.
        variant["status"] = "available"
        exported = dict(task)
        exported["variant"] = variant
        exported["initial_code"] = variant["initial_code"]
        exported["solution"] = variant["solution"]
        details[task_id] = exported
    return details


def main() -> None:
    pytorch_summaries, pytorch_details = _pytorch_curriculum()
    gpu_summaries = list_gpu_tasks()
    capabilities = runtime_capabilities()
    for runtime in capabilities["runtimes"]:
        runtime["availability"] = "available"
    gpu_details = {
        runtime_id: _gpu_details(runtime_id, gpu_summaries)
        for runtime_id in RUNTIME_IDS
    }
    version_payload = json.dumps(
        {"pytorch": pytorch_details, "gpu": gpu_details},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    index = {
        "schema_version": 2,
        "verification_authority": capabilities["verification_authority"],
        "content_version": hashlib.sha256(version_payload).hexdigest()[:16],
        "pytorch": pytorch_summaries,
        "gpu": gpu_summaries,
        "runtimes": capabilities["runtimes"],
    }
    _write_json(GENERATED_DIR / "curriculum-index.json", index)
    _write_json(PUBLIC_DIR / "pytorch-details.json", pytorch_details)
    for runtime_id, details in gpu_details.items():
        _write_json(PUBLIC_DIR / f"gpu-{runtime_id}.json", details)
    print(
        f"Exported {len(pytorch_summaries)} PyTorch and {len(gpu_summaries)} GPU tasks "
        f"across {len(RUNTIME_IDS)} runtimes."
    )


if __name__ == "__main__":
    main()
