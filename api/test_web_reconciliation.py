import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.web_cloud_submissions import enqueue_submission, follow_submission, reconcile_active_submissions


class WebReconciliationTests(unittest.TestCase):
    def test_enqueue_attaches_reconciler_to_new_grading_call(self):
        with patch(
            "api.web_cloud_submissions.prepare_submission",
            return_value={
                "submission_id": "submission",
                "created": True,
                "quota": {"used": 1, "submission_limit": 100, "remaining": 99},
            },
        ), patch(
            "api.web_cloud_submissions.submit_verification",
            return_value={"job_id": "fc-grader"},
        ), patch("api.web_cloud_submissions.update_submission"), patch(
            "api.web_cloud_submissions.start_submission_reconciler"
        ) as start, patch(
            "api.web_cloud_submissions.get_submission", return_value={"status": "queued"}
        ):
            result = enqueue_submission(
                user_id="user",
                task_id="vector_add",
                task_title="Vector addition",
                difficulty="Easy",
                source_code="source",
                sanitizer_mode="basic",
                runtime_id="cuda",
                idempotency_key="key",
            )
        start.assert_called_once_with("submission")
        self.assertEqual(result["status"], "queued")

    def test_follows_submission_until_terminal(self):
        with patch(
            "api.web_cloud_submissions.refresh_submission",
            side_effect=[{"status": "running"}, {"status": "completed"}],
        ), patch("api.web_cloud_submissions.time.sleep") as sleep:
            result = follow_submission("submission", poll_interval_seconds=0)
        self.assertEqual(result, {"submission_id": "submission", "status": "completed", "checks": 2})
        sleep.assert_called_once_with(0.0)

    def test_tracking_timeout_fails_instead_of_polling_forever(self):
        with patch(
            "api.web_cloud_submissions.refresh_submission", return_value={"status": "running"}
        ), patch("api.web_cloud_submissions.update_submission") as update:
            result = follow_submission("submission", max_wait_seconds=0)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(update.call_args.args[0], "submission")
        self.assertEqual(update.call_args.args[1]["verdict"], "system_error")

    def test_reconciles_each_active_submission_once(self):
        with patch("api.web_cloud_submissions.active_submission_ids", return_value=["a", "b"]), patch(
            "api.web_cloud_submissions.refresh_submission"
        ) as refresh:
            self.assertEqual(reconcile_active_submissions(), {"active": 2, "refreshed": 2})
        self.assertEqual([call.args[0] for call in refresh.call_args_list], ["a", "b"])

    def test_internal_endpoint_requires_bearer_secret(self):
        client = TestClient(app)
        with patch.dict(os.environ, {"KF_RECONCILE_SECRET": "secret"}), patch(
            "api.main.reconcile_active_submissions", return_value={"active": 0, "refreshed": 0}
        ):
            self.assertEqual(client.post("/api/internal/reconcile-submissions").status_code, 401)
            response = client.post(
                "/api/internal/reconcile-submissions",
                headers={"Authorization": "Bearer secret"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"active": 0, "refreshed": 0})


if __name__ == "__main__":
    unittest.main()
