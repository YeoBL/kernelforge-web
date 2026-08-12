from __future__ import annotations

import contextlib
import io
import sys
import unittest
from unittest import mock

from scripts import verify_modal_cuda_solutions as verifier


def _native_result(runtime_id: str = "triton", runner_sha256: str = "runner-v1") -> dict:
    return {
        "success": True,
        "passed": verifier.EXPECTED_CASES,
        "total": verifier.EXPECTED_CASES,
        "tests": [
            {"name": f"case-{index}", "passed": True}
            for index in range(verifier.EXPECTED_CASES)
        ],
        "execution": {
            "mode": "nvidia_cloud",
            "authority": "modal_native",
            "authoritative": True,
        },
        "cloud": {
            "provider": "modal",
            "runtime_id": runtime_id,
            "device": "NVIDIA T4",
            "runner_sha256": runner_sha256,
        },
    }


class ModelSolutionAuditTests(unittest.TestCase):
    def test_accepts_only_complete_matching_native_results(self) -> None:
        self.assertIsNone(
            verifier.native_acceptance_error(
                _native_result(), expected_runtime_id="triton"
            )
        )

    def test_rejects_truthy_compatibility_result(self) -> None:
        result = _native_result()
        result["execution"] = {"mode": "cpu_compatibility"}
        self.assertIn(
            "not produced by native",
            verifier.native_acceptance_error(
                result, expected_runtime_id="triton"
            ) or "",
        )

    def test_rejects_incomplete_or_mismatched_result(self) -> None:
        incomplete = _native_result()
        incomplete["passed"] = incomplete["total"] = 1
        incomplete["tests"] = [{"passed": True}]
        self.assertIn(
            "Incomplete native result",
            verifier.native_acceptance_error(
                incomplete, expected_runtime_id="triton"
            ) or "",
        )

        mismatched = _native_result("jax")
        self.assertIn(
            "runtime mismatch",
            verifier.native_acceptance_error(
                mismatched, expected_runtime_id="triton"
            ) or "",
        )

    def test_missing_model_solution_is_not_silently_filtered(self) -> None:
        summary = {"id": "vector_add", "title": "Vector add", "difficulty": "Easy"}
        with (
            mock.patch.object(verifier, "list_gpu_tasks", return_value=[summary]),
            mock.patch.object(verifier, "get_gpu_task", return_value={
                "initial_code": "starter", "solution": "legacy"
            }),
            mock.patch.object(verifier, "variant_for", return_value={
                "solution": "", "solution_status": "planned"
            }),
        ):
            with self.assertRaisesRegex(RuntimeError, "missing model solution"):
                verifier.available_solutions("triton")

    def test_teaching_references_are_verified_but_not_calibrated(self) -> None:
        summary = {"id": "vector_add", "title": "Vector add", "difficulty": "Easy"}
        with (
            mock.patch.object(verifier, "list_gpu_tasks", return_value=[summary]),
            mock.patch.object(verifier, "get_gpu_task", return_value={
                "initial_code": "starter", "solution": "legacy"
            }),
            mock.patch.object(verifier, "variant_for", return_value={
                "solution": "# KF_TEACHING_REFERENCE\ndef solve(): pass",
                "solution_status": "available",
            }),
        ):
            selected = verifier.available_solutions("cute")
        self.assertEqual(len(selected), 1)
        self.assertFalse(selected[0]["calibration_candidate"])
        self.assertEqual(selected[0]["algorithm_claim"]["reference_kind"], "teaching")

    def test_empty_audit_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "No model solutions"):
            verifier.audit([], concurrency=1, sanitizer_mode="basic")

    def test_native_audit_concurrency_is_hard_capped_at_ten(self) -> None:
        self.assertEqual(verifier.validated_concurrency(10), 10)
        for value in (0, 11):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "between 1 and 10"):
                    verifier.validated_concurrency(value)
                with self.assertRaisesRegex(ValueError, "between 1 and 10"):
                    verifier.audit([], concurrency=value, sanitizer_mode="basic")

    def test_stabilized_audit_rejects_a_different_deployed_runner(self) -> None:
        task = {
            "task_id": "vector_add",
            "task_title": "Vector add",
            "difficulty": "Easy",
            "runtime_id": "triton",
            "source": "def solve(): pass",
            "source_sha256": "source-v1",
            "algorithm_claim": verifier.provisional_claim(
                "vector_add", "triton", "O(n)", reference_kind="certification_candidate"
            ).__dict__,
            "calibration_candidate": True,
            "expected_runner_sha256": "frozen-runner",
        }
        with (
            mock.patch.object(
                verifier,
                "submit_verification",
                return_value={"job_id": "job-1"},
            ),
            mock.patch.object(
                verifier,
                "poll_verification",
                return_value={"status": "completed", "result": _native_result("triton", "other-runner")},
            ),
            mock.patch.object(verifier, "save_batch"),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                result = verifier.audit([task], concurrency=1, sanitizer_mode="basic")
        self.assertEqual(result["failed"], 1)
        self.assertIn("runner hash", result["runs"][0]["error"])

    def test_must_rewrite_audit_rejects_partial_runtime_selection(self) -> None:
        with mock.patch.object(
            sys,
            "argv",
            [
                "verify_modal_cuda_solutions.py",
                "--must-rewrite-manifest",
                "stable.json",
                "--runtime",
                "cuda",
            ],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    verifier.main()
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
