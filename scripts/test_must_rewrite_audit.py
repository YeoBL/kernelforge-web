from __future__ import annotations

import copy
import unittest
from unittest import mock

from scripts import must_rewrite_audit as scope


class MustRewriteAuditScopeTests(unittest.TestCase):
    def test_authoritative_six_lists_are_exactly_126_unique_pairs(self) -> None:
        scope.validate_scope()
        self.assertEqual(
            {runtime: len(tasks) for runtime, tasks in scope.MUST_REWRITE_TASKS.items()},
            scope.EXPECTED_COUNTS,
        )
        self.assertEqual(len(scope.pair_keys()), scope.EXPECTED_TOTAL)
        self.assertEqual(len(set(scope.pair_keys())), scope.EXPECTED_TOTAL)

    def test_manifest_loader_rejects_missing_duplicate_or_extra_pair(self) -> None:
        pairs = [
            {
                "key": key,
                "runtime_id": key.split("/", 1)[0],
                "task_id": key.split("/", 1)[1],
                "source_sha256": "a" * 64,
            }
            for key in scope.pair_keys()
        ]
        complete = {
            "schema_version": 1,
            "kind": "kernelforge_must_rewrite_source_manifest",
            "expected_pairs": scope.EXPECTED_TOTAL,
            "runner_sha256": "b" * 64,
            "pairs": pairs,
        }
        with mock.patch.object(scope.Path, "read_text", return_value=__import__("json").dumps(complete)):
            loaded = scope.load_manifest(scope.Path("unused.json"))
        self.assertEqual(len(loaded["pairs"]), 126)

        for name, mutate in (
            ("missing", lambda rows: rows.pop()),
            ("duplicate", lambda rows: rows.__setitem__(-1, copy.deepcopy(rows[0]))),
            ("extra", lambda rows: rows.append({"key": "cuda/not_a_task"})),
        ):
            payload = copy.deepcopy(complete)
            mutate(payload["pairs"])
            with self.subTest(name=name):
                with mock.patch.object(
                    scope.Path,
                    "read_text",
                    return_value=__import__("json").dumps(payload),
                ):
                    with self.assertRaisesRegex(ValueError, "missing, duplicating, or adding"):
                        scope.load_manifest(scope.Path("unused.json"))

    def test_current_manifest_rejects_an_empty_required_solution(self) -> None:
        summaries = [
            {"id": task_id, "title": task_id}
            for task_id in {key.split("/", 1)[1] for key in scope.pair_keys()}
        ]
        with (
            mock.patch.object(scope, "validate_scope"),
            mock.patch.object(scope, "list_gpu_tasks", return_value=summaries),
            mock.patch.object(
                scope,
                "get_gpu_task",
                return_value={"initial_code": "starter", "solution": "legacy"},
            ),
            mock.patch.object(
                scope,
                "variant_for",
                return_value={"solution": "", "solution_status": "planned"},
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "model solution is empty"):
                scope.current_manifest()

    def test_current_manifest_rejects_teaching_marker(self) -> None:
        summaries = [
            {"id": task_id, "title": task_id}
            for task_id in {key.split("/", 1)[1] for key in scope.pair_keys()}
        ]
        with (
            mock.patch.object(scope, "validate_scope"),
            mock.patch.object(scope, "list_gpu_tasks", return_value=summaries),
            mock.patch.object(
                scope,
                "get_gpu_task",
                return_value={"initial_code": "starter", "solution": "legacy"},
            ),
            mock.patch.object(
                scope,
                "variant_for",
                return_value={
                    "solution": "# KF_TEACHING_REFERENCE\ndef solve(): pass",
                    "solution_status": "available",
                },
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "still teaching-marked"):
                scope.current_manifest()

    def test_local_gate_requires_every_correctness_case(self) -> None:
        selected = [{"runtime_id": "jax", "task_id": "parallel_sort", "source": "source"}]
        incomplete = {
            "success": True,
            "passed": 1,
            "total": 1,
            "tests": [{"passed": True}],
        }
        with (
            mock.patch.object(scope, "selected_solutions_from_manifest", return_value=selected),
            mock.patch.object(scope, "assert_manifest_matches_current"),
            mock.patch(
                "gpu_judge.runtimes.registry.execute_runtime",
                return_value=incomplete,
            ),
        ):
            result = scope.run_local_compatibility_gate({"pairs": []})
        self.assertEqual(result["passed"], 0)
        self.assertEqual(result["failed"], 1)
        self.assertTrue(result["native_verification_required"])


if __name__ == "__main__":
    unittest.main()
