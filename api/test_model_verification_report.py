from __future__ import annotations

import unittest
from unittest import mock

from api import model_verification_report


def _native_cuda_result() -> dict:
    timings = [1.0, 1.1, 1.05, 1.08, 1.02]
    return {
        "runtime_id": "cuda",
        "success": True,
        "passed": 30,
        "total": 30,
        "tests": [{"passed": True} for _ in range(30)],
        "execution": {
            "mode": "nvidia_cloud",
            "authority": "modal_native",
            "performance_valid": True,
        },
        "cloud": {"provider": "modal", "runtime_id": "cuda", "device": "NVIDIA T4"},
        "benchmark": {
            "authority": "modal_native",
            "timing_source": "cuda_event",
            "timings_ms": timings,
            "attempts": len(timings),
            "worst_time_ms": max(timings),
        },
    }


class ModelVerificationReportingTests(unittest.TestCase):
    def test_legacy_compatibility_acceptance_is_downgraded_everywhere(self) -> None:
        result = _native_cuda_result()
        result["execution"] = {
            "mode": "developer_compatibility",
            "authority": "none",
            "performance_valid": True,
        }
        normalized = model_verification_report._normalized_run({
            "runtime_id": "cuda",
            "verdict": "accepted",
            "calibration_eligible": True,
            "result": result,
            "certification": {
                "status": "efficiency_certified",
                "certified": True,
            },
        })

        self.assertEqual(normalized["verdict"], "verification_error")
        self.assertFalse(normalized["model_ready"])
        self.assertFalse(normalized["correctness_baseline_eligible"])
        self.assertFalse(normalized["calibration_eligible"])
        self.assertFalse(normalized["leaderboard_baseline_eligible"])
        self.assertEqual(normalized["certification_status"], "teaching_only")

    def test_summary_uses_latest_pair_and_keeps_uncertified_explicit(self) -> None:
        records = [
            {
                "runtime_id": "cuda",
                "task_id": "vector_add",
                "model_ready": True,
                "certification": {"status": "efficiency_certified"},
            },
            {
                "runtime_id": "cuda",
                "task_id": "vector_add",
                "model_ready": True,
                "certification": {"status": "native_correctness"},
            },
            {"runtime_id": "triton", "task_id": "vector_add"},
        ]
        with mock.patch.object(
            model_verification_report,
            "model_verification_records",
            return_value=records,
        ):
            summary = model_verification_report.model_certification_summary()

        self.assertEqual(summary["latest_pairs"], 2)
        self.assertEqual(summary["statuses"]["efficiency_certified"], 1)
        self.assertEqual(summary["statuses"]["teaching_only"], 1)
        self.assertEqual(summary["by_runtime"]["triton"]["teaching_only"], 1)
        self.assertIn("never certify", summary["scope"])

    def test_native_timing_cannot_seed_limits_without_efficiency_certification(self) -> None:
        run = {
            "runtime_id": "cuda",
            "verdict": "accepted",
            "calibration_candidate": True,
            "result": _native_cuda_result(),
            "certification": {
                "status": "native_correctness",
                "certified": False,
            },
        }
        normalized = model_verification_report._normalized_run(run)

        self.assertTrue(normalized["model_ready"])
        self.assertFalse(normalized["calibration_eligible"])
        self.assertFalse(normalized["leaderboard_baseline_eligible"])
        self.assertIn("certification gate", normalized["calibration_error"])

        run["certification"] = {
            "status": "efficiency_certified",
            "certified": True,
        }
        certified = model_verification_report._normalized_run(run)
        self.assertTrue(certified["calibration_eligible"])
        self.assertTrue(certified["leaderboard_baseline_eligible"])


if __name__ == "__main__":
    unittest.main()
