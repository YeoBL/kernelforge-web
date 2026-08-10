from __future__ import annotations

import unittest

from api.modal_costs import estimate_submission_cost, monthly_cost_analytics


class ModalCostTests(unittest.TestCase):
    def test_uses_worker_time_without_charging_full_queue_time(self):
        estimate = estimate_submission_cost(
            {"cloud": {"worker_time_ms": 2500}},
            "2026-08-01T00:00:00+00:00",
            "2026-08-01T00:05:00+00:00",
        )
        self.assertIsNotNone(estimate)
        self.assertEqual(estimate["estimated_billable_seconds"], 7.5)
        self.assertLess(estimate["estimated_cost_usd"], 0.002)

    def test_monthly_analytics_separates_personal_and_hidden_audits(self):
        estimate = estimate_submission_cost(
            {"cloud": {"worker_time_ms": 1000}},
            "2026-08-01T00:00:00+00:00",
            "2026-08-01T00:00:02+00:00",
        )
        analytics = monthly_cost_analytics([
            {"submitted_at": "2026-08-01T00:00:00+00:00", "cost_estimate": estimate},
            {
                "submitted_at": "2026-08-02T00:00:00+00:00",
                "category": "model_solution_audit",
                "cost_estimate": estimate,
            },
        ])
        month = analytics["months"][0]
        self.assertEqual(month["personal_submission_count"], 1)
        self.assertEqual(month["model_audit_count"], 1)
        self.assertGreater(month["gross_estimated_usd"], 0)

    def test_uses_reported_l4_and_memory_reservation(self):
        estimate = estimate_submission_cost(
            {"cloud": {"worker_time_ms": 1000, "resource_request": {"gpu": "L4", "cpu_cores": 2.0, "memory_gib": 4.0}}},
            "2026-08-01T00:00:00+00:00",
            "2026-08-01T00:00:01+00:00",
        )
        self.assertEqual(estimate["gpu_type"], "L4")
        self.assertGreater(estimate["gpu_usd"], 0.00016)

    def test_caps_estimate_at_the_selected_language_timeout(self):
        pytorch = estimate_submission_cost(
            {
                "runtime_id": "pytorch",
                "cloud": {
                    "worker_time_ms": 100_000,
                    "resource_request": {
                        "gpu": "T4",
                        "cpu_cores": 2.0,
                        "memory_gib": 4.0,
                    },
                },
            },
            "2026-08-01T00:00:00+00:00",
            "2026-08-01T00:02:00+00:00",
        )
        cute = estimate_submission_cost(
            {
                "runtime_id": "cute",
                "cloud": {
                    "worker_time_ms": 100_000,
                    "resource_request": {
                        "gpu": "L4",
                        "cpu_cores": 2.0,
                        "memory_gib": 4.0,
                    },
                },
            },
            "2026-08-01T00:00:00+00:00",
            "2026-08-01T00:02:00+00:00",
        )
        self.assertEqual(pytorch["estimated_billable_seconds"], 20.0)
        self.assertEqual(pytorch["function_timeout_seconds"], 20.0)
        self.assertEqual(cute["estimated_billable_seconds"], 35.0)
        self.assertEqual(cute["function_timeout_seconds"], 35.0)

    def test_pytorch_track_checker_does_not_invent_gpu_cost(self):
        estimate = estimate_submission_cost(
            {
                "runtime_id": "torch",
                "cloud": {
                    "worker_time_ms": 2000,
                    "resource_request": {"cpu_cores": 2.0, "memory_gib": 3.0},
                },
            },
            "2026-08-01T00:00:00+00:00",
            "2026-08-01T00:00:02+00:00",
        )
        self.assertEqual(estimate["gpu_type"], "CPU")
        self.assertEqual(estimate["gpu_usd"], 0.0)
        self.assertGreater(estimate["cpu_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
