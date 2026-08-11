from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from api import cloud_submissions, submission_store


class SubmissionStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        data_dir = Path(self.directory.name)
        self.patches = (
            patch.object(submission_store, "DATA_DIR", data_dir),
            patch.object(submission_store, "DATABASE_PATH", data_dir / "submissions.sqlite3"),
        )
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.directory.cleanup()

    def _create(self, job_id: str):
        return submission_store.create_submission(
            modal_job_id=job_id,
            task_id="vector_add",
            task_title="Vector Addition Kernel",
            difficulty="Easy",
            source_code=f"// {job_id}",
            sanitizer_mode="basic",
        )

    @staticmethod
    def _native_result(runtime_id: str = "cuda") -> dict:
        return {
            "runtime_id": runtime_id,
            "success": True,
            "passed": 30,
            "total": 30,
            "total_time_ms": 0.25,
            "tests": [
                {"name": f"case-{index}", "passed": True}
                for index in range(30)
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
            },
        }

    def test_keeps_independent_submissions_for_the_same_problem(self):
        first = self._create("fc-first")
        second = self._create("fc-second")

        records = submission_store.list_submissions("vector_add")
        self.assertEqual(len(records), 2)
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual({item["modal_job_id"] for item in records}, {"fc-first", "fc-second"})

    def test_refresh_persists_completed_result_and_source(self):
        submission = self._create("fc-complete")
        result = self._native_result()
        with patch.object(
            cloud_submissions,
            "poll_verification",
            return_value={"status": "completed", "result": result},
        ):
            refreshed = cloud_submissions.refresh_submission(submission["id"])

        self.assertEqual(refreshed["verdict"], "accepted")
        detail = submission_store.get_submission(submission["id"])
        self.assertEqual(detail["source_code"], "// fc-complete")
        self.assertEqual(detail["time_limit_ms"], 0.25)
        self.assertEqual(detail["result"]["passed"], 30)

    def test_time_limit_verdict_is_preserved(self):
        submission = self._create("fc-tle")
        submission_store.mark_completed(
            submission["id"],
            {
                "success": False,
                "verdict": "time_limit_exceeded",
                "error": "Time limit exceeded",
                "passed": 30,
                "total": 30,
                "total_time_ms": 2641.0,
                "tests": [{"passed": True}],
            },
            verdict="time_limit_exceeded",
        )

        stored = submission_store.get_submission(submission["id"])
        self.assertEqual(stored["status"], "completed")
        self.assertEqual(stored["verdict"], "time_limit_exceeded")

    def test_framework_submission_has_no_cuda_time_limit_or_gpu_benchmark(self):
        submission = submission_store.create_submission(
            modal_job_id="fc-jax",
            task_id="vector_add",
            task_title="Vector Addition Kernel",
            difficulty="Easy",
            source_code="import jax.numpy as jnp",
            sanitizer_mode="basic",
            runtime_id="jax",
        )
        submission_store.mark_completed(
            submission["id"],
            self._native_result("jax"),
            verdict="accepted",
        )
        stored = submission_store.get_submission(submission["id"])
        self.assertEqual(stored["runtime_id"], "jax")
        self.assertIsNone(stored["time_limit_ms"])
        self.assertIsNone(stored["gpu_time_ms"])

    def test_truthy_compatibility_result_cannot_be_accepted(self):
        submission = self._create("fc-compat")
        result = self._native_result()
        result["execution"] = {"mode": "developer_compatibility"}
        with patch.object(
            cloud_submissions,
            "poll_verification",
            return_value={"status": "completed", "result": result},
        ):
            refreshed = cloud_submissions.refresh_submission(submission["id"])

        self.assertEqual(refreshed["status"], "failed")
        self.assertEqual(refreshed["verdict"], "system_error")
        self.assertFalse(refreshed["native_authoritative"])
        self.assertIn("authenticated as native", refreshed["error"])

    def test_refresh_stale_queued_submission_fails(self):
        submission = self._create("fc-stale")
        with patch.object(
            cloud_submissions,
            "poll_verification",
            return_value={"status": "queued"},
        ), patch.object(cloud_submissions, "_is_stale_queue", return_value=True):
            refreshed = cloud_submissions.refresh_submission(submission["id"])

        self.assertEqual(refreshed["status"], "failed")
        self.assertEqual(refreshed["verdict"], "system_error")
        self.assertIn("queued too long", refreshed["error"])

    def test_mark_queued_does_not_clear_started_at(self):
        submission = self._create("fc-persist")
        submission_store.mark_running(submission["id"])
        started_at = submission_store.get_submission(submission["id"])["started_at"]
        self.assertIsNotNone(started_at)

        submission_store.mark_queued(submission["id"])
        after = submission_store.get_submission(submission["id"])["started_at"]
        self.assertEqual(after, started_at)

    def test_paginates_and_filters_submission_history(self):
        for index in range(7):
            self._create(f"fc-page-{index}")

        second_page = submission_store.list_submission_page(page=2, page_size=3)
        self.assertEqual(second_page["pagination"], {
            "page": 2,
            "page_size": 3,
            "total": 7,
            "page_count": 3,
        })
        self.assertEqual(len(second_page["submissions"]), 3)

        match = submission_store.list_submission_page(query="page-4", page_size=3)
        self.assertEqual(match["pagination"]["total"], 1)
        self.assertEqual(match["submissions"][0]["modal_job_id"], "fc-page-4")

        active = submission_store.list_submission_page(verdict="active", page_size=20)
        self.assertEqual(active["pagination"]["total"], 7)

    def test_filters_submission_history_by_language(self):
        self._create("fc-cuda")
        submission_store.create_submission(
            modal_job_id="fc-triton",
            task_id="vector_add",
            task_title="Vector Addition Kernel",
            difficulty="Easy",
            source_code="def kernel(): pass",
            sanitizer_mode="basic",
            runtime_id="triton",
        )

        result = submission_store.list_submission_page(runtime_id="triton")
        self.assertEqual(result["pagination"]["total"], 1)
        self.assertEqual(result["submissions"][0]["runtime_id"], "triton")


if __name__ == "__main__":
    unittest.main()
