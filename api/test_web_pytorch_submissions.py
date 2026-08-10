from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from api.web_pytorch_submissions import run_pytorch_submission


class WebPytorchSubmissionTests(unittest.TestCase):
    @patch("api.web_pytorch_submissions.update_submission")
    @patch("api.web_pytorch_submissions.prepare_submission")
    def test_records_completed_pytorch_check(self, prepare: Mock, update: Mock):
        prepare.return_value = {
            "submission_id": "torch123",
            "created": True,
            "quota": {"used": 3, "submission_limit": 100, "remaining": 97},
        }
        checker = Mock(return_value={
            "success": True,
            "passed": 7,
            "total": 7,
            "total_time_ms": 4.5,
            "checker_wall_time_ms": 120.0,
            "tests": [{"name": "Basic", "category": "Correctness", "passed": True, "time_ms": 1.0}],
        })

        result = run_pytorch_submission(
            user_id="user-1", idempotency_key="request-1", task_id="relu",
            task_title="Implement ReLU", difficulty="Easy", source_code="def relu(x): return x",
            checker=checker,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["submission_id"], "torch123")
        self.assertEqual(result["cloud"]["device"], "Modal CPU")
        self.assertEqual(prepare.call_args.kwargs["runtime_id"], "torch")
        self.assertEqual(update.call_count, 2)
        completed = update.call_args_list[-1]
        self.assertEqual(completed.args[0], "torch123")
        self.assertEqual(completed.args[1]["status"], "completed")
        self.assertEqual(completed.args[1]["verdict"], "accepted")

    @patch("api.web_pytorch_submissions.get_submission")
    @patch("api.web_pytorch_submissions.prepare_submission")
    def test_idempotent_retry_returns_existing_result(self, prepare: Mock, get_submission: Mock):
        prepare.return_value = {
            "submission_id": "torch123",
            "created": False,
            "quota": {"used": 3, "submission_limit": 100, "remaining": 97},
        }
        get_submission.return_value = {"result": {"success": False, "passed": 5, "total": 7}}

        result = run_pytorch_submission(
            user_id="user-1", idempotency_key="request-1", task_id="relu",
            task_title="Implement ReLU", difficulty="Easy", source_code="source", checker=Mock(),
        )

        self.assertTrue(result["deduplicated"])
        self.assertEqual(result["passed"], 5)


if __name__ == "__main__":
    unittest.main()
