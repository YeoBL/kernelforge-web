"""Authoritative scope and preflight checks for the 126 MUST-rewrite variants.

The lists below are the six read-only dialect audits' handoff.  They are kept
as source data rather than reconstructed from the working tree: a file diff is
not evidence that a required variant was reviewed, and can also contain
unrelated SHOULD-level edits.

This module performs local scope/hash validation only.  Native acceptance must
still be established by the existing Modal audit after the solution owners
declare the sources stable.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from gpu_judge import get_gpu_task, list_gpu_tasks
from gpu_judge.modal_worker import _runner_sha256
from gpu_judge.runtimes import variant_for
from gpu_judge.runtimes.registry import RUNTIME_IDS


MUST_REWRITE_TASKS: dict[str, tuple[str, ...]] = {
    "cuda": (
        "feature_batch_norm", "count_grid_value", "count_volume_value",
        "range_sum_1d", "range_sum_2d", "range_sum_3d", "fixed_window_max_sum",
        "alibi_attention", "nucleus_filter", "expert_router",
        "segmented_exclusive_scan", "merge_sorted_buffers", "decimal_digit_adder",
        "grouped_query_attention", "linear_recurrence", "residual_rms_fusion",
        "swiglu_mlp", "low_rank_adapter", "decayed_causal_attention",
        "selective_state_scan", "quantized_cache_attention", "channel_group_norm",
        "ppo_clipped_objective", "group_relative_objective", "gae_reverse_scan",
        "sink_augmented_attention", "multihead_attention", "multihead_cross_attention",
    ),
    "triton": (
        "reduce_sum", "reduce_max", "dot_product", "histogram", "count_matches",
        "inclusive_scan", "exclusive_scan", "stream_compaction", "parallel_sort",
        "top_k", "sliding_attention", "monte_carlo_circle", "mean_squared_error",
        "sampled_integral", "count_grid_value", "count_volume_value", "range_sum_1d",
        "range_sum_2d", "range_sum_3d", "fixed_window_max_sum", "fp16_dot",
        "nucleus_filter", "segmented_exclusive_scan", "merge_sorted_buffers",
        "decimal_digit_adder", "dft2d", "swiglu_mlp", "low_rank_adapter",
        "ppo_clipped_objective", "unsigned_radix_sort", "fft1d",
        "grid_shortest_path", "kernelized_attention", "transformer_residual_block",
        "gated_transformer_block",
    ),
    "pytorch": (
        "least_squares_fit", "rotary_pairs", "draft_token_verification",
        "linear_recurrence", "selective_state_scan", "gae_reverse_scan",
        "grid_shortest_path", "all_pairs_paths",
    ),
    "jax": (
        "parallel_sort", "sliding_attention", "sparse_matvec",
        "merge_sorted_buffers", "sparse_dense_product", "sink_augmented_attention",
        "unsigned_radix_sort", "grid_shortest_path",
    ),
    "mojo": (
        "parallel_sort", "top_k", "sliding_attention", "merge_sorted_buffers",
        "dft2d", "unsigned_radix_sort", "fft1d", "grid_shortest_path",
        "kernelized_attention",
    ),
    "cute": (
        "sigmoid_kernel", "inclusive_scan", "exclusive_scan", "stream_compaction",
        "parallel_sort", "top_k", "row_softmax", "layer_norm", "rms_norm",
        "dense_attention", "causal_attention", "sliding_attention",
        "bfs_edge_relaxation", "least_squares_fit", "range_sum_1d",
        "range_sum_2d", "range_sum_3d", "fixed_window_max_sum", "alibi_attention",
        "nucleus_filter", "merge_sorted_buffers", "dft2d",
        "grouped_query_attention", "residual_rms_fusion", "swiglu_mlp",
        "low_rank_adapter", "decayed_causal_attention", "quantized_cache_attention",
        "sink_augmented_attention", "multihead_attention", "multihead_cross_attention",
        "unsigned_radix_sort", "fft1d", "grid_shortest_path",
        "kernelized_attention", "all_pairs_paths", "transformer_residual_block",
        "gated_transformer_block",
    ),
}

EXPECTED_COUNTS = {
    "cuda": 28,
    "triton": 35,
    "pytorch": 8,
    "jax": 8,
    "mojo": 9,
    "cute": 38,
}
EXPECTED_TOTAL = 126


def pair_keys() -> tuple[str, ...]:
    return tuple(
        f"{runtime_id}/{task_id}"
        for runtime_id in RUNTIME_IDS
        for task_id in MUST_REWRITE_TASKS[runtime_id]
    )


def validate_scope() -> None:
    if set(MUST_REWRITE_TASKS) != set(RUNTIME_IDS):
        raise ValueError("MUST-rewrite scope does not contain exactly the six runtime ids.")
    known_tasks = {item["id"] for item in list_gpu_tasks()}
    errors: list[str] = []
    for runtime_id in RUNTIME_IDS:
        tasks = MUST_REWRITE_TASKS[runtime_id]
        if len(tasks) != EXPECTED_COUNTS[runtime_id]:
            errors.append(
                f"{runtime_id} has {len(tasks)} tasks; expected {EXPECTED_COUNTS[runtime_id]}"
            )
        duplicates = sorted(task for task, count in Counter(tasks).items() if count != 1)
        if duplicates:
            errors.append(f"{runtime_id} contains duplicates: {', '.join(duplicates)}")
        unknown = sorted(set(tasks) - known_tasks)
        if unknown:
            errors.append(f"{runtime_id} contains unknown tasks: {', '.join(unknown)}")
    keys = pair_keys()
    if len(keys) != EXPECTED_TOTAL or len(set(keys)) != EXPECTED_TOTAL:
        errors.append(
            f"scope contains {len(keys)} rows / {len(set(keys))} unique pairs; "
            f"expected {EXPECTED_TOTAL}"
        )
    if errors:
        raise ValueError("Invalid MUST-rewrite audit scope: " + "; ".join(errors))


def current_manifest() -> dict[str, Any]:
    """Return the exact current source hash for every required pair.

    Missing, planned, empty, or still teaching-marked solutions are rejected;
    they are incomplete rewrites, not rows to silently skip.
    """

    validate_scope()
    summaries = {item["id"]: item for item in list_gpu_tasks()}
    pairs: list[dict[str, Any]] = []
    errors: list[str] = []
    for runtime_id in RUNTIME_IDS:
        for task_id in MUST_REWRITE_TASKS[runtime_id]:
            task = get_gpu_task(task_id)
            if task is None:
                errors.append(f"{runtime_id}/{task_id}: task details are missing")
                continue
            variant = variant_for(
                task_id, runtime_id, task["initial_code"], task["solution"]
            )
            source = variant.get("solution")
            if not isinstance(source, str) or not source.strip():
                errors.append(f"{runtime_id}/{task_id}: model solution is empty")
                continue
            if variant.get("solution_status") != "available":
                errors.append(f"{runtime_id}/{task_id}: model solution is not available")
                continue
            if "KF_TEACHING_REFERENCE" in source:
                errors.append(f"{runtime_id}/{task_id}: rewrite is still teaching-marked")
                continue
            pairs.append(
                {
                    "key": f"{runtime_id}/{task_id}",
                    "runtime_id": runtime_id,
                    "task_id": task_id,
                    "task_title": summaries[task_id]["title"],
                    "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                    "source_bytes": len(source.encode("utf-8")),
                }
            )
    if errors:
        raise RuntimeError("Incomplete MUST-rewrite variants:\n- " + "\n- ".join(errors))
    if len(pairs) != EXPECTED_TOTAL or {item["key"] for item in pairs} != set(pair_keys()):
        raise RuntimeError("MUST-rewrite manifest is incomplete after source resolution.")
    return {
        "schema_version": 1,
        "kind": "kernelforge_must_rewrite_source_manifest",
        "expected_pairs": EXPECTED_TOTAL,
        "runtime_counts": dict(EXPECTED_COUNTS),
        "runner_sha256": _runner_sha256(),
        "pairs": pairs,
    }


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != 1 or payload.get("kind") != "kernelforge_must_rewrite_source_manifest":
        raise ValueError("Not a KernelForge MUST-rewrite source manifest.")
    if not isinstance(payload.get("runner_sha256"), str) or len(payload["runner_sha256"]) != 64:
        raise ValueError("MUST-rewrite source manifest has no valid runner hash.")
    pairs = payload.get("pairs")
    if not isinstance(pairs, list):
        raise ValueError("MUST-rewrite source manifest has no pairs list.")
    keys = [item.get("key") for item in pairs if isinstance(item, dict)]
    if (
        payload.get("expected_pairs") != EXPECTED_TOTAL
        or len(pairs) != EXPECTED_TOTAL
        or len(set(keys)) != EXPECTED_TOTAL
        or set(keys) != set(pair_keys())
    ):
        raise ValueError("MUST-rewrite source manifest is missing, duplicating, or adding pairs.")
    return payload


def assert_manifest_matches_current(manifest: dict[str, Any]) -> None:
    current = current_manifest()
    if manifest["runner_sha256"] != current["runner_sha256"]:
        raise RuntimeError("GPU judge source changed after the MUST-rewrite manifest was stabilized.")
    expected = {item["key"]: item["source_sha256"] for item in manifest["pairs"]}
    actual = {item["key"]: item["source_sha256"] for item in current["pairs"]}
    changed = sorted(key for key in expected if expected[key] != actual[key])
    if changed:
        raise RuntimeError(
            "MUST-rewrite source changed after stabilization:\n- " + "\n- ".join(changed)
        )


def selected_solutions_from_manifest(
    manifest: dict[str, Any],
    *,
    runtimes: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Resolve audit payloads only after the complete manifest is verified."""

    assert_manifest_matches_current(manifest)
    requested = set(runtimes or RUNTIME_IDS)
    unknown = sorted(requested - set(RUNTIME_IDS))
    if unknown:
        raise ValueError("Unknown runtime id(s): " + ", ".join(unknown))
    from scripts.verify_modal_cuda_solutions import available_solutions

    selected: list[dict[str, Any]] = []
    expected_keys = {
        item["key"] for item in manifest["pairs"] if item["runtime_id"] in requested
    }
    for runtime_id in RUNTIME_IDS:
        if runtime_id not in requested:
            continue
        task_ids = set(MUST_REWRITE_TASKS[runtime_id])
        selected.extend(available_solutions(runtime_id, task_ids))
    for item in selected:
        item["expected_runner_sha256"] = manifest["runner_sha256"]
    actual_keys = {f"{item['runtime_id']}/{item['task_id']}" for item in selected}
    if actual_keys != expected_keys or len(selected) != len(expected_keys):
        raise RuntimeError("Native audit selection does not exactly match the stabilized manifest.")
    return selected


def run_local_compatibility_gate(manifest: dict[str, Any]) -> dict[str, Any]:
    """Run all 126 developer checkers without claiming native acceptance."""

    from api.native_results import EXPECTED_GPU_CASES
    from gpu_judge.runtimes.registry import execute_runtime

    selected = selected_solutions_from_manifest(manifest)
    runs: list[dict[str, Any]] = []
    for item in selected:
        result = execute_runtime(item["task_id"], item["source"], item["runtime_id"])
        tests = result.get("tests") if isinstance(result, dict) else None
        complete = (
            isinstance(result, dict)
            and result.get("success") is True
            and result.get("passed") == EXPECTED_GPU_CASES
            and result.get("total") == EXPECTED_GPU_CASES
            and isinstance(tests, list)
            and len(tests) == EXPECTED_GPU_CASES
            and all(isinstance(test, dict) and test.get("passed") is True for test in tests)
        )
        runs.append(
            {
                "key": f"{item['runtime_id']}/{item['task_id']}",
                "passed": complete,
                "error": None if complete else (
                    result.get("error") if isinstance(result, dict) else "invalid local result"
                ),
            }
        )
    # Catch an owner edit that landed while a long local gate was running.
    assert_manifest_matches_current(manifest)
    failures = [run for run in runs if not run["passed"]]
    return {
        "mode": "local_compatibility_non_authoritative",
        "expected": EXPECTED_TOTAL,
        "passed": len(runs) - len(failures),
        "failed": len(failures),
        "runs": runs,
        "native_verification_required": True,
    }


__all__ = [
    "EXPECTED_COUNTS",
    "EXPECTED_TOTAL",
    "MUST_REWRITE_TASKS",
    "assert_manifest_matches_current",
    "current_manifest",
    "load_manifest",
    "pair_keys",
    "run_local_compatibility_gate",
    "selected_solutions_from_manifest",
    "validate_scope",
]
