from __future__ import annotations

import unittest

from api.native_results import (
    GPU_RUNTIME_IDS,
    native_acceptance_error,
    native_performance_baseline_error,
    native_submission_verdict,
)


def _native_result(runtime_id: str) -> dict:
    return {
        "runtime_id": runtime_id,
        "success": True,
        "passed": 30,
        "total": 30,
        "tests": [{"name": f"case-{index}", "passed": True} for index in range(30)],
        "execution": {
            "mode": "nvidia_cloud",
            "authority": "modal_native",
            "authoritative": True,
            "performance_valid": runtime_id == "cuda",
        },
        "cloud": {
            "provider": "modal",
            "runtime_id": runtime_id,
            "device": "NVIDIA T4",
        },
    }


class NativeResultTests(unittest.TestCase):
    def test_all_six_runtimes_require_and_accept_the_same_native_attestation(self) -> None:
        for runtime_id in GPU_RUNTIME_IDS:
            with self.subTest(runtime_id=runtime_id):
                result = _native_result(runtime_id)
                self.assertIsNone(
                    native_acceptance_error(result, expected_runtime_id=runtime_id)
                )
                self.assertEqual(
                    native_submission_verdict(result, expected_runtime_id=runtime_id),
                    ("accepted", None),
                )

    def test_compatibility_result_can_never_accept(self) -> None:
        result = _native_result("triton")
        result["execution"] = {
            "mode": "developer_compatibility",
            "authority": "none",
            "authoritative": False,
        }
        verdict, error = native_submission_verdict(
            result, expected_runtime_id="triton"
        )
        self.assertEqual(verdict, "system_error")
        self.assertIn("not produced by native", error or "")

    def test_cuda_baseline_requires_device_event_provenance(self) -> None:
        result = _native_result("cuda")
        timings = [0.25, 0.27, 0.26, 0.28, 0.24]
        result["benchmark"] = {
            "authority": "modal_native",
            "timing_source": "cuda_event",
            "timings_ms": timings,
            "attempts": len(timings),
            "worst_time_ms": max(timings),
        }
        self.assertIsNone(
            native_performance_baseline_error(result, expected_runtime_id="cuda")
        )
        result["benchmark"]["timing_source"] = "wall_clock"
        self.assertIn(
            "CUDA events",
            native_performance_baseline_error(
                result, expected_runtime_id="cuda"
            )
            or "",
        )

    def test_non_cuda_correctness_cannot_seed_timing_baseline(self) -> None:
        result = _native_result("jax")
        self.assertIn(
            "Only CUDA",
            native_performance_baseline_error(result, expected_runtime_id="jax")
            or "",
        )


if __name__ == "__main__":
    unittest.main()
