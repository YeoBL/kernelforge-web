from __future__ import annotations

import unittest

from gpu_judge.cloud_limits import (
    CLOUD_TIMEOUT_SECONDS,
    CUDA_COMPILE_TIMEOUT_SECONDS,
    CUDA_RUN_TIMEOUT_SECONDS,
    CUDA_SANITIZER_TIMEOUT_SECONDS,
    MOJO_PROCESS_TIMEOUT_SECONDS,
    OBSERVED_SUCCESS_WORKER_SECONDS,
)


class CloudLimitTests(unittest.TestCase):
    def test_every_real_cloud_dialect_has_clearance_above_observed_success(self):
        self.assertEqual(set(CLOUD_TIMEOUT_SECONDS), set(OBSERVED_SUCCESS_WORKER_SECONDS))
        for runtime_id, observed in OBSERVED_SUCCESS_WORKER_SECONDS.items():
            with self.subTest(runtime_id=runtime_id):
                self.assertGreater(CLOUD_TIMEOUT_SECONDS[runtime_id], observed)
                self.assertGreaterEqual(CLOUD_TIMEOUT_SECONDS[runtime_id] - observed, 8.0)

    def test_inner_process_limits_fit_inside_outer_function_limits(self):
        self.assertGreaterEqual(
            CLOUD_TIMEOUT_SECONDS["cuda"],
            CUDA_COMPILE_TIMEOUT_SECONDS
            + CUDA_RUN_TIMEOUT_SECONDS
            + CUDA_SANITIZER_TIMEOUT_SECONDS,
        )
        self.assertGreaterEqual(
            CLOUD_TIMEOUT_SECONDS["mojo"] - MOJO_PROCESS_TIMEOUT_SECONDS,
            10.0,
        )


if __name__ == "__main__":
    unittest.main()
