"""Evidence-based certification for model-solution efficiency claims.

Correctness, native execution, and performance are deliberately separate.
Local simulators are useful teaching tools, but can never produce certification
evidence.  Even native correctness is not evidence that a reference is close
to the best practical implementation: certification additionally requires a
reviewed algorithm claim, repeatable benchmarks, and native comparator runs.

"Efficiency certified" is always relative to the declared workloads, hardware,
toolchain, runner revision, and comparator set.  It is not a proof of global
optimality.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable, Literal, Sequence


CertificationStatus = Literal[
    "teaching_only",
    "native_correctness",
    "performance_candidate",
    "efficiency_certified",
]
ComparatorRole = Literal["same_complexity_peer", "inefficient_baseline"]


@dataclass(frozen=True)
class CertificationPolicy:
    correctness_cases: int = 30
    attempts_per_container: int = 5
    independent_containers_per_profile: int = 5
    workload_profiles: int = 2
    peer_slowdown_limit: float = 1.25
    inefficient_speedup_minimum: float = 1.50


DEFAULT_POLICY = CertificationPolicy()


@dataclass(frozen=True)
class AlgorithmClaim:
    task_id: str
    runtime_id: str
    complexity: str
    strategy: str
    orchestration: Literal[
        "single_kernel", "multi_kernel", "framework_graph", "library_call"
    ]
    stage_count: int
    runner_supports_orchestration: bool
    complexity_reviewed: bool
    orchestration_reviewed: bool
    reference_kind: Literal["teaching", "certification_candidate"]

    @property
    def reviewed(self) -> bool:
        return self.complexity_reviewed and self.orchestration_reviewed


@dataclass(frozen=True)
class BenchmarkEvidence:
    task_id: str
    runtime_id: str
    source_sha256: str
    runner_sha256: str
    toolchain: str
    device: str
    workload_id: str
    container_id: str
    timings_ms: tuple[float, ...]
    execution_mode: str
    execution_authority: str
    provider: str
    correctness_passed: int
    correctness_total: int
    performance_valid: bool
    output_validated: bool
    comparator_role: ComparatorRole | None = None

    @property
    def worst_ms(self) -> float:
        return max(self.timings_ms, default=math.inf)


@dataclass(frozen=True)
class CertificationAssessment:
    status: CertificationStatus
    certified: bool
    label: str
    scope: str
    reasons: tuple[str, ...]
    claim: AlgorithmClaim | None
    reference_evidence_count: int
    comparator_evidence_count: int

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["reasons"] = list(self.reasons)
        return payload


def provisional_claim(
    task_id: str,
    runtime_id: str,
    complexity: str,
    *,
    reference_kind: Literal["teaching", "certification_candidate"] = "teaching",
) -> AlgorithmClaim:
    """Return explicit, deliberately unreviewed metadata for new references."""

    orchestration = (
        "framework_graph"
        if runtime_id in {"pytorch", "jax"}
        else "single_kernel"
    )
    return AlgorithmClaim(
        task_id=task_id,
        runtime_id=runtime_id,
        complexity=complexity,
        strategy="Teaching reference; algorithm strategy has not been independently certified.",
        orchestration=orchestration,
        stage_count=1,
        runner_supports_orchestration=runtime_id in {
            "cuda", "triton", "pytorch", "jax", "mojo", "cute"
        },
        complexity_reviewed=False,
        orchestration_reviewed=False,
        reference_kind=reference_kind,
    )


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return math.inf
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def _native_evidence_error(
    evidence: BenchmarkEvidence, policy: CertificationPolicy
) -> str | None:
    correctness_error = _native_correctness_error(evidence, policy)
    if correctness_error:
        return correctness_error
    if not evidence.performance_valid:
        return "The native runner did not mark its timing as performance-valid."
    if not evidence.output_validated:
        return "The timed workload output was not validated."
    if len(evidence.timings_ms) < policy.attempts_per_container:
        return "Native evidence has too few timed attempts."
    if not all(math.isfinite(value) and value >= 0 for value in evidence.timings_ms):
        return "Native evidence contains an invalid timing."
    if not all(
        value.strip()
        for value in (
            evidence.source_sha256,
            evidence.runner_sha256,
            evidence.toolchain,
            evidence.device,
            evidence.workload_id,
            evidence.container_id,
        )
    ):
        return "Native evidence is missing reproducibility metadata."
    return None


def _native_correctness_error(
    evidence: BenchmarkEvidence, policy: CertificationPolicy
) -> str | None:
    """Authenticate native correctness without requiring benchmark fields."""

    if evidence.execution_mode != "nvidia_cloud":
        return "Simulator or local-framework evidence cannot certify correctness."
    if evidence.execution_authority != "modal_native" or evidence.provider != "modal":
        return "Evidence is missing the native Modal authority attestation."
    if (
        evidence.correctness_passed != policy.correctness_cases
        or evidence.correctness_total != policy.correctness_cases
    ):
        return "Native evidence does not contain the complete correctness suite."
    return None


def _compatible(
    reference: BenchmarkEvidence, comparator: BenchmarkEvidence
) -> bool:
    return (
        reference.task_id == comparator.task_id
        and reference.runtime_id == comparator.runtime_id
        and reference.runner_sha256 == comparator.runner_sha256
        and reference.toolchain == comparator.toolchain
        and reference.device == comparator.device
        and reference.workload_id == comparator.workload_id
    )


def assess_efficiency(
    claim: AlgorithmClaim | None,
    reference_evidence: Iterable[BenchmarkEvidence],
    comparator_evidence: Iterable[BenchmarkEvidence] = (),
    *,
    policy: CertificationPolicy = DEFAULT_POLICY,
) -> CertificationAssessment:
    """Assess a reference against the measurable certification policy."""

    references = tuple(reference_evidence)
    comparators = tuple(comparator_evidence)
    scope = (
        "Relative to the recorded workloads, GPU model, toolchain, runner revision, "
        "and comparator implementations; not a claim of globally optimal code."
    )
    reasons: list[str] = []

    native_correct = [
        evidence
        for evidence in references
        if _native_correctness_error(evidence, policy) is None
    ]
    if not native_correct:
        reasons.append("No complete native correctness result is recorded.")
        reasons.extend(
            dict.fromkeys(
                error
                for evidence in references
                if (error := _native_correctness_error(evidence, policy)) is not None
            )
        )
        return CertificationAssessment(
            "teaching_only", False, "Uncertified teaching reference", scope,
            tuple(reasons), claim, len(references), len(comparators),
        )

    if claim is not None and claim.reference_kind == "teaching":
        reasons.append("This solution is explicitly classified as a teaching reference.")
    if claim is None or not claim.reviewed:
        reasons.append("Algorithmic complexity and orchestration have not both been independently reviewed.")
    elif not claim.complexity.strip() or not claim.strategy.strip():
        reasons.append("The reviewed algorithm claim is missing complexity or strategy metadata.")
    elif any(
        item.task_id != claim.task_id or item.runtime_id != claim.runtime_id
        for item in references
    ):
        reasons.append("Reference evidence does not match the reviewed task/runtime claim.")
    elif claim.stage_count < 1:
        reasons.append("The reviewed algorithm claim has no executable stage.")
    elif claim.stage_count > 1 and not claim.runner_supports_orchestration:
        reasons.append("The selected runner cannot execute the claimed multi-stage orchestration.")

    evidence_errors = [
        error
        for evidence in references
        if (error := _native_evidence_error(evidence, policy)) is not None
    ]
    reasons.extend(dict.fromkeys(evidence_errors))

    valid_references = [
        evidence for evidence in references
        if _native_evidence_error(evidence, policy) is None
    ]
    if not valid_references or claim is None or not claim.reviewed or reasons:
        status: CertificationStatus = (
            "performance_candidate"
            if valid_references
            and claim is not None
            and claim.reference_kind == "certification_candidate"
            else "native_correctness"
        )
        label = (
            "Native benchmark candidate; efficiency unverified"
            if status == "performance_candidate"
            else "Native-correct; efficiency unverified"
        )
        return CertificationAssessment(
            status, False, label, scope, tuple(reasons), claim,
            len(references), len(comparators),
        )

    source_hashes = {item.source_sha256 for item in valid_references}
    runner_hashes = {item.runner_sha256 for item in valid_references}
    toolchains = {item.toolchain for item in valid_references}
    devices = {item.device for item in valid_references}
    if any(len(values) != 1 for values in (source_hashes, runner_hashes, toolchains, devices)):
        reasons.append("Reference evidence mixes source, runner, toolchain, or GPU revisions.")

    profile_ids = {item.workload_id for item in valid_references}
    if len(profile_ids) < policy.workload_profiles:
        reasons.append(
            f"At least {policy.workload_profiles} benchmark workload profiles are required."
        )

    valid_comparators = [
        evidence for evidence in comparators
        if evidence.comparator_role is not None
        and _native_evidence_error(evidence, policy) is None
    ]
    for workload_id in profile_ids:
        profile_references = [
            item for item in valid_references if item.workload_id == workload_id
        ]
        if len({item.container_id for item in profile_references}) < policy.independent_containers_per_profile:
            reasons.append(
                f"Workload {workload_id!r} needs at least "
                f"{policy.independent_containers_per_profile} independent containers."
            )
            continue
        peers = [
            item for item in valid_comparators
            if item.comparator_role == "same_complexity_peer"
            and _compatible(profile_references[0], item)
        ]
        inefficient = [
            item for item in valid_comparators
            if item.comparator_role == "inefficient_baseline"
            and _compatible(profile_references[0], item)
        ]
        if not peers:
            reasons.append(f"Workload {workload_id!r} has no native same-complexity peer.")
        if not inefficient:
            reasons.append(f"Workload {workload_id!r} has no native inefficient baseline.")
        if not peers or not inefficient:
            continue
        if len({item.container_id for item in peers}) < policy.independent_containers_per_profile:
            reasons.append(
                f"Workload {workload_id!r} needs the same-complexity peer on at least "
                f"{policy.independent_containers_per_profile} independent containers."
            )
            continue
        if len({item.container_id for item in inefficient}) < policy.independent_containers_per_profile:
            reasons.append(
                f"Workload {workload_id!r} needs the inefficient baseline on at least "
                f"{policy.independent_containers_per_profile} independent containers."
            )
            continue
        reference_p95 = _p95([item.worst_ms for item in profile_references])
        peer_p95 = min(_p95([item.worst_ms for item in peers]), math.inf)
        inefficient_p95 = min(_p95([item.worst_ms for item in inefficient]), math.inf)
        if reference_p95 > peer_p95 * policy.peer_slowdown_limit:
            reasons.append(
                f"Workload {workload_id!r} is more than "
                f"{policy.peer_slowdown_limit:.2f}× slower than its native peer."
            )
        if inefficient_p95 < reference_p95 * policy.inefficient_speedup_minimum:
            reasons.append(
                f"Workload {workload_id!r} does not beat the inefficient baseline by "
                f"{policy.inefficient_speedup_minimum:.2f}×."
            )

    if reasons:
        return CertificationAssessment(
            "performance_candidate", False,
            "Native benchmark candidate; efficiency unverified", scope,
            tuple(dict.fromkeys(reasons)), claim, len(references), len(comparators),
        )
    return CertificationAssessment(
        "efficiency_certified", True, "Efficiency certified", scope, (), claim,
        len(references), len(comparators),
    )


def evidence_from_result(
    *,
    task_id: str,
    runtime_id: str,
    result: dict[str, Any],
    source_sha256: str = "",
    runner_sha256: str = "",
    toolchain: str = "",
    container_id: str = "",
) -> BenchmarkEvidence:
    """Normalize one checker result without upgrading missing evidence."""

    execution = result.get("execution") if isinstance(result.get("execution"), dict) else {}
    cloud = result.get("cloud") if isinstance(result.get("cloud"), dict) else {}
    benchmark = result.get("benchmark") if isinstance(result.get("benchmark"), dict) else {}
    validation = str(benchmark.get("output_validation") or "").lower()
    return BenchmarkEvidence(
        task_id=task_id,
        runtime_id=runtime_id,
        source_sha256=source_sha256,
        runner_sha256=runner_sha256 or str(cloud.get("runner_sha256") or ""),
        toolchain=toolchain or str(cloud.get("toolchain") or ""),
        device=str(cloud.get("device") or ""),
        workload_id=str(benchmark.get("workload") or ""),
        container_id=container_id,
        timings_ms=tuple(float(value) for value in benchmark.get("timings_ms") or ()),
        execution_mode=str(execution.get("mode") or ""),
        execution_authority=str(execution.get("authority") or ""),
        provider=str(cloud.get("provider") or ""),
        correctness_passed=int(result.get("passed") or 0),
        correctness_total=int(result.get("total") or 0),
        performance_valid=execution.get("performance_valid") is True,
        output_validated="matched" in validation,
    )


__all__ = [
    "AlgorithmClaim",
    "BenchmarkEvidence",
    "CertificationAssessment",
    "CertificationPolicy",
    "DEFAULT_POLICY",
    "assess_efficiency",
    "evidence_from_result",
    "provisional_claim",
]
