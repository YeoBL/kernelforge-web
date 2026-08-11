from __future__ import annotations

import unittest

from gpu_judge.certification import (
    AlgorithmClaim,
    BenchmarkEvidence,
    assess_efficiency,
)


def _claim(*, runner_supports_orchestration: bool = True) -> AlgorithmClaim:
    return AlgorithmClaim(
        task_id="vector_add",
        runtime_id="cuda",
        complexity="O(n)",
        strategy="Bounds-checked, coalesced elementwise kernel.",
        orchestration="multi_kernel",
        stage_count=2,
        runner_supports_orchestration=runner_supports_orchestration,
        complexity_reviewed=True,
        orchestration_reviewed=True,
        reference_kind="certification_candidate",
    )


def _evidence(
    *,
    workload: str,
    container: str,
    worst_ms: float,
    source: str = "reference-source",
    role: str | None = None,
    execution_mode: str = "nvidia_cloud",
    execution_authority: str = "modal_native",
    performance_valid: bool = True,
) -> BenchmarkEvidence:
    return BenchmarkEvidence(
        task_id="vector_add",
        runtime_id="cuda",
        source_sha256=source,
        runner_sha256="runner-revision",
        toolchain="nvcc-12.8",
        device="NVIDIA T4",
        workload_id=workload,
        container_id=container,
        timings_ms=(worst_ms * 0.9, worst_ms * 0.92, worst_ms, worst_ms * 0.95, worst_ms * 0.93),
        execution_mode=execution_mode,
        execution_authority=execution_authority,
        provider="modal",
        correctness_passed=30,
        correctness_total=30,
        performance_valid=performance_valid,
        output_validated=True,
        comparator_role=role,  # type: ignore[arg-type]
    )


class EfficiencyCertificationTests(unittest.TestCase):
    def test_simulator_can_never_certify_readiness(self) -> None:
        result = assess_efficiency(
            _claim(),
            [_evidence(workload="large", container="local", worst_ms=1.0, execution_mode="emulated_cpu")],
        )

        self.assertEqual(result.status, "teaching_only")
        self.assertFalse(result.certified)
        self.assertTrue(any("Simulator" in reason for reason in result.reasons))

    def test_native_correctness_is_not_performance_certification(self) -> None:
        result = assess_efficiency(
            _claim(),
            [_evidence(workload="large", container="job-1", worst_ms=1.0, performance_valid=False)],
        )

        self.assertEqual(result.status, "native_correctness")
        self.assertFalse(result.certified)
        self.assertTrue(any("performance-valid" in reason for reason in result.reasons))

    def test_unattested_cloud_label_cannot_be_native_correctness(self) -> None:
        result = assess_efficiency(
            _claim(),
            [_evidence(
                workload="large",
                container="unattested",
                worst_ms=1.0,
                execution_authority="none",
            )],
        )

        self.assertEqual(result.status, "teaching_only")
        self.assertFalse(result.certified)
        self.assertTrue(any("authority attestation" in reason for reason in result.reasons))

    def test_multi_stage_claim_requires_runner_orchestration(self) -> None:
        result = assess_efficiency(
            _claim(runner_supports_orchestration=False),
            [_evidence(workload="large", container="job-1", worst_ms=1.0)],
        )

        self.assertEqual(result.status, "performance_candidate")
        self.assertFalse(result.certified)
        self.assertTrue(any("multi-stage" in reason for reason in result.reasons))

    def test_certifies_only_with_repeated_native_peer_and_inefficient_comparisons(self) -> None:
        references: list[BenchmarkEvidence] = []
        comparators: list[BenchmarkEvidence] = []
        for workload, reference_ms in (("medium", 1.0), ("large", 2.0)):
            for index in range(5):
                references.append(
                    _evidence(
                        workload=workload,
                        container=f"reference-{workload}-{index}",
                        worst_ms=reference_ms,
                    )
                )
                comparators.append(
                    _evidence(
                        workload=workload,
                        container=f"peer-{workload}-{index}",
                        worst_ms=reference_ms * 1.05,
                        source="peer-source",
                        role="same_complexity_peer",
                    )
                )
                comparators.append(
                    _evidence(
                        workload=workload,
                        container=f"inefficient-{workload}-{index}",
                        worst_ms=reference_ms * 2.0,
                        source="inefficient-source",
                        role="inefficient_baseline",
                    )
                )

        result = assess_efficiency(_claim(), references, comparators)

        self.assertEqual(result.status, "efficiency_certified")
        self.assertTrue(result.certified)
        self.assertIn("not a claim of globally optimal code", result.scope)

    def test_rejects_comparators_that_do_not_separate_efficiency(self) -> None:
        references: list[BenchmarkEvidence] = []
        comparators: list[BenchmarkEvidence] = []
        for workload in ("medium", "large"):
            for index in range(5):
                references.append(_evidence(workload=workload, container=f"r-{workload}-{index}", worst_ms=1.0))
                comparators.append(_evidence(workload=workload, container=f"p-{workload}-{index}", worst_ms=0.5, source="peer", role="same_complexity_peer"))
                comparators.append(_evidence(workload=workload, container=f"i-{workload}-{index}", worst_ms=1.1, source="slow", role="inefficient_baseline"))

        result = assess_efficiency(_claim(), references, comparators)

        self.assertEqual(result.status, "performance_candidate")
        self.assertFalse(result.certified)
        self.assertTrue(any("slower than its native peer" in reason for reason in result.reasons))
        self.assertTrue(any("does not beat" in reason for reason in result.reasons))


if __name__ == "__main__":
    unittest.main()
