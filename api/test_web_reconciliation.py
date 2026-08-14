import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.web_cloud_submissions import reconcile_active_submissions


class WebReconciliationTests(unittest.TestCase):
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
