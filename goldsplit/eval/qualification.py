"""Content-addressed execution vetoes and evidence binding for qualification.

This pure module cannot score, crown, settle, or grade model quality.  It only
recomputes validator-owned execution and quality-evidence prerequisites.  PASS
is necessary for later qualification, never sufficient.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from typing import ClassVar

from goldsplit.stack_identity import canonical_digest
from goldsplit._strict import _load_dataclass, require_digest, require_exact_fields, require_int

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}\Z")


class QualificationError(ValueError):
    """Qualification policy or evidence is malformed."""


class QualificationDecision(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NO_DECISION = "NO_DECISION"


def _digest(value: object, field: str) -> str:
    return require_digest(value, field=field, error=QualificationError)


def _id(value: object, field: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise QualificationError(f"{field} must be a canonical identifier")
    return value


def _integer(value: object, field: str, minimum: int = 0) -> int:
    return require_int(value, field=field, error=QualificationError, minimum=minimum)


def _boolean(value: object, field: str) -> bool:
    if type(value) is not bool:
        raise QualificationError(f"{field} must be boolean")
    return value


def _array(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise QualificationError(f"{label} must be an array")
    return value


def _strict(value: object, expected: frozenset[str], label: str) -> Mapping[str, object]:
    return require_exact_fields(value, fields=expected, label=label, error=QualificationError)


def _encode(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {field.name: _encode(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    if value is None or type(value) in {str, bool, int}:
        return value
    raise QualificationError(f"canonical record contains unsupported {type(value).__name__}")


def _load(cls, value: object, label: str, **converters):
    return _load_dataclass(cls, value, label, error=QualificationError, **converters)


def _ordered(rows: tuple[object, ...], keys: tuple[object, ...], label: str) -> None:
    if not rows:
        raise QualificationError(f"{label} must not be empty")
    if len(set(keys)) != len(keys):
        raise QualificationError(f"{label} contains duplicates")
    if keys != tuple(sorted(keys)):
        raise QualificationError(f"{label} must be canonically ordered")


class _Canonical:
    _domain: ClassVar[str]

    def to_dict(self) -> dict[str, object]:
        encoded = _encode(self)
        assert isinstance(encoded, dict)
        return encoded

    @property
    def digest(self) -> str:
        return canonical_digest(self._domain, self.to_dict())


@dataclass(frozen=True)
class ReferenceManifest(_Canonical):
    """Exact candidate-free engine and hidden authority used by pristine T."""

    _domain: ClassVar[str] = "goldsplit.qualification.reference-manifest"
    pristine_stack_digest: str
    pristine_tree_digest: str
    pristine_launch_digest: str
    runtime_digest: str
    base_engine_digest: str
    arena_digest: str
    catalog_digest: str
    controller_distribution_digest: str
    worker_distribution_digest: str
    model_revision_digest: str
    model_manifest_digest: str
    model_content_digest: str
    logical_hardware_digest: str
    workload_digest: str
    tokenizer_digest: str
    selection_policy_digest: str

    def __post_init__(self) -> None:
        for item in fields(self):
            object.__setattr__(self, item.name, _digest(getattr(self, item.name), item.name))

    # Controller-sensitive fields: the controller distribution digest names
    # the orchestration code revision, and the pristine launch digest embeds
    # it again through the launch spec. Neither describes the measured
    # system; both change on every controller commit.
    _MEASURED_EXCLUDED: ClassVar[frozenset[str]] = frozenset(
        {"controller_distribution_digest", "pristine_launch_digest"}
    )

    @property
    def measured_digest(self) -> str:
        """Identity of the measured system, blind to controller revisions.

        Calibration and evidence reuse bind to this digest so a controller
        code fix never invalidates sealed measurement authorities. The full
        manifest digest (which still pins the controller) remains the
        provenance record; matching uses measured identity only.
        """
        return canonical_digest(
            "goldsplit.qualification.reference-manifest-measured",
            {
                name: value
                for name, value in self.to_dict().items()
                if name not in self._MEASURED_EXCLUDED
            },
        )

    @classmethod
    def from_pristine(
        cls,
        stack: object,
        launch: object,
        binding: object,
        *,
        workload_digest: str,
        tokenizer_digest: str,
        selection_policy_digest: str,
    ) -> "ReferenceManifest":
        from goldsplit.eval.engine_launch import EngineLaunchSpec
        from goldsplit.eval.marginal_runtime import (
            MaterializedArmBinding,
            _resolve_materialized_binding,
        )
        from goldsplit.stack_manifest import EvaluationStackManifest

        if (
            type(stack) is not EvaluationStackManifest
            or type(launch) is not EngineLaunchSpec
            or type(binding) is not MaterializedArmBinding
        ):
            raise QualificationError("pristine reference stack/launch/binding is not typed")
        if stack.entries:
            raise QualificationError("pristine reference cannot contain proposal contributions")
        if (
            launch.stack_digest != stack.digest
            or (launch.runtime_digest, launch.base_engine_digest, launch.arena_digest)
            != (stack.runtime_digest, stack.base_engine_digest, stack.arena_digest)
        ):
            raise QualificationError("pristine reference launch differs from its empty stack")
        try:
            _resolve_materialized_binding(
                launch, binding, stack, expected_tree_digest=launch.tree_digest
            )
        except (OSError, TypeError, ValueError) as exc:
            raise QualificationError(f"pristine reference tree cannot reopen: {exc}") from None
        return cls(
            stack.digest,
            launch.tree_digest,
            launch.digest,
            launch.runtime_digest,
            launch.base_engine_digest,
            launch.arena_digest,
            stack.catalog_digest,
            launch.controller_distribution_digest,
            launch.worker_distribution_digest,
            launch.model_revision_digest,
            launch.model_manifest_digest,
            launch.model_content_digest,
            launch.hardware.digest,
            workload_digest,
            tokenizer_digest,
            selection_policy_digest,
        )

    @classmethod
    def from_dict(cls, value: object) -> "ReferenceManifest":
        return _load(cls, value, "reference manifest")


@dataclass(frozen=True)
class QualificationProfile(_Canonical):
    """Validator-owned policy; submissions cannot choose gates or calibration."""

    _domain: ClassVar[str] = "goldsplit.qualification.profile"
    reference: ReferenceManifest
    calibration_context_digest: str
    calibration_digest: str
    required_quality_metrics: tuple[str, ...]
    nll_tail_threshold: str
    tokens_per_prompt: int
    runtime_resource_policy_digest: str
    minimum_prompt_count: int
    # v2 dropped v1's graph_requirement_digest: the graph proof is the timed run's
    # captured completion, not a separately published requirement.
    policy_version: str = "qualification.v2"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.reference) is not ReferenceManifest:
            raise QualificationError("qualification reference is not typed")
        for field in (
            "calibration_context_digest",
            "calibration_digest",
            "runtime_resource_policy_digest",
        ):
            object.__setattr__(self, field, _digest(getattr(self, field), field))
        metrics = tuple(_id(value, "quality metric") for value in self.required_quality_metrics)
        _ordered(metrics, metrics, "required quality metrics")
        object.__setattr__(self, "required_quality_metrics", metrics)
        from goldsplit.eval.calibration import decimal_value
        try:
            threshold = decimal_value(self.nll_tail_threshold)
        except ValueError as exc:
            raise QualificationError(f"nll_tail_threshold: {exc}") from None
        if not 0 < threshold <= 1_000_000:
            raise QualificationError("nll_tail_threshold is outside its supported bound")
        object.__setattr__(self, "tokens_per_prompt", _integer(self.tokens_per_prompt, "tokens", 1))
        object.__setattr__(
            self, "minimum_prompt_count", _integer(self.minimum_prompt_count, "prompts", 2)
        )
        if (
            self.policy_version != "qualification.v2"
            or type(self.schema_version) is not int
            or self.schema_version != 1
        ):
            raise QualificationError("unsupported qualification profile policy/schema")

    @classmethod
    def from_dict(cls, value: object) -> "QualificationProfile":
        return _load(
            cls,
            value,
            "qualification profile",
            reference=ReferenceManifest.from_dict,
            required_quality_metrics=lambda rows: tuple(_array(rows, "quality metrics")),
        )


def declared_qualification_entropy_digest(selection_policy_digest: str) -> str:
    """The declared entropy identity for one sealed selection policy.

    Both the commitment sealed before execution and the durable entropy
    provider must name exactly this domain-separated identity; the provider
    compares them at first entropy use.
    """

    return canonical_digest(
        "goldsplit.eval.b300-declared-entropy-provider.v1",
        {
            "selection_policy_digest": _digest(
                selection_policy_digest, "selection policy digest"
            )
        },
    )


@dataclass(frozen=True)
class SelectionCommitment(_Canonical):
    """Prompt pool and secret commitment sealed before candidate results exist."""

    _domain: ClassVar[str] = "goldsplit.qualification.selection-commitment"
    source_plan_digest: str
    reference_manifest_digest: str
    workload_digest: str
    entropy_source_digest: str
    secret_commitment: str
    prompt_digests: tuple[str, ...]
    select_count: int
    policy_version: str = "qualification-selection.v1"
    schema_version: int = 1

    def __post_init__(self) -> None:
        for field in (
            "source_plan_digest",
            "reference_manifest_digest",
            "workload_digest",
            "entropy_source_digest",
            "secret_commitment",
        ):
            object.__setattr__(self, field, _digest(getattr(self, field), field))
        prompts = tuple(_digest(value, "prompt digest") for value in self.prompt_digests)
        _ordered(prompts, prompts, "selection prompt pool")
        object.__setattr__(self, "prompt_digests", prompts)
        count = _integer(self.select_count, "selection count", 1)
        if count > len(prompts):
            raise QualificationError("selection count exceeds its committed prompt pool")
        object.__setattr__(self, "select_count", count)
        if (
            self.policy_version != "qualification-selection.v1"
            or type(self.schema_version) is not int
            or self.schema_version != 1
        ):
            raise QualificationError("unsupported selection policy/schema")

    @classmethod
    def seal(
        cls,
        *,
        source_plan_digest: str,
        reference_manifest: ReferenceManifest,
        entropy_source_digest: str,
        prompt_digests: tuple[str, ...],
        select_count: int,
        secret: bytes,
    ) -> "SelectionCommitment":
        if type(reference_manifest) is not ReferenceManifest:
            raise QualificationError("selection reference manifest is not typed")
        if not isinstance(secret, bytes) or len(secret) < 32:
            raise QualificationError("selection commitment requires 256 secret bits")
        return cls(
            source_plan_digest,
            reference_manifest.digest,
            reference_manifest.workload_digest,
            entropy_source_digest,
            hashlib.sha256(b"goldsplit-selection-secret-v1\0" + secret).hexdigest(),
            prompt_digests,
            select_count,
        )

    @classmethod
    def from_dict(cls, value: object) -> "SelectionCommitment":
        return _load(
            cls,
            value,
            "selection commitment",
            prompt_digests=lambda rows: tuple(_array(rows, "prompt pool")),
        )


@dataclass(frozen=True)
class SelectionEntropyReceipt(_Canonical):
    """Retained entropy value and authority receipt for a committed source."""

    _domain: ClassVar[str] = "goldsplit.qualification.selection-entropy"
    source_digest: str
    commitment_digest: str
    entropy_digest: str
    authority_receipt_digest: str

    def __post_init__(self) -> None:
        for item in fields(self):
            object.__setattr__(self, item.name, _digest(getattr(self, item.name), item.name))

    @classmethod
    def from_dict(cls, value: object) -> "SelectionEntropyReceipt":
        return _load(cls, value, "selection entropy receipt")


@dataclass(frozen=True)
class SelectionReceipt(_Canonical):
    """Reproducible reveal using retained post-commit entropy."""

    _domain: ClassVar[str] = "goldsplit.qualification.selection-receipt"
    commitment_digest: str
    reveal_digest: str
    entropy_receipt_digest: str
    sealed_cohort_trajectory_digest: str
    selected_prompt_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        for field in (
            "commitment_digest",
            "reveal_digest",
            "entropy_receipt_digest",
            "sealed_cohort_trajectory_digest",
        ):
            object.__setattr__(self, field, _digest(getattr(self, field), field))
        selected = tuple(_digest(value, "selected prompt") for value in self.selected_prompt_digests)
        _ordered(selected, selected, "selected prompts")
        object.__setattr__(self, "selected_prompt_digests", selected)

    @classmethod
    def reveal(
        cls,
        commitment: SelectionCommitment,
        *,
        secret: bytes,
        entropy: SelectionEntropyReceipt,
        sealed_cohort_trajectory_digest: str,
    ) -> "SelectionReceipt":
        if type(commitment) is not SelectionCommitment or not isinstance(secret, bytes):
            raise QualificationError("selection reveal is not typed")
        reveal = hashlib.sha256(b"goldsplit-selection-secret-v1\0" + secret).hexdigest()
        if reveal != commitment.secret_commitment:
            raise QualificationError("selection reveal does not open its commitment")
        if (
            type(entropy) is not SelectionEntropyReceipt
            or entropy.source_digest != commitment.entropy_source_digest
            or entropy.commitment_digest != commitment.digest
        ):
            raise QualificationError("selection entropy does not bind its committed source")
        trajectory = _digest(sealed_cohort_trajectory_digest, "cohort trajectory")
        ranked = sorted(
            commitment.prompt_digests,
            key=lambda prompt: canonical_digest(
                "goldsplit.qualification.selection-key",
                {
                    "commitment_digest": commitment.digest,
                    "post_commit_entropy_digest": entropy.entropy_digest,
                    "prompt_digest": prompt,
                    "secret": reveal,
                },
            ),
        )[: commitment.select_count]
        return cls(commitment.digest, reveal, entropy.digest, trajectory, tuple(sorted(ranked)))

    def reopen(
        self, commitment: SelectionCommitment, entropy: SelectionEntropyReceipt
    ) -> "SelectionReceipt":
        if type(commitment) is not SelectionCommitment or (
            self.commitment_digest != commitment.digest
            or self.reveal_digest != commitment.secret_commitment
        ):
            raise QualificationError("selection receipt names another commitment")
        if (
            type(entropy) is not SelectionEntropyReceipt
            or entropy.digest != self.entropy_receipt_digest
            or entropy.source_digest != commitment.entropy_source_digest
            or entropy.commitment_digest != commitment.digest
        ):
            raise QualificationError("selection receipt has unbound entropy")
        ranked = sorted(
            commitment.prompt_digests,
            key=lambda prompt: canonical_digest(
                "goldsplit.qualification.selection-key",
                {
                    "commitment_digest": commitment.digest,
                    "post_commit_entropy_digest": entropy.entropy_digest,
                    "prompt_digest": prompt,
                    "secret": self.reveal_digest,
                },
            ),
        )[: commitment.select_count]
        if self.selected_prompt_digests != tuple(sorted(ranked)):
            raise QualificationError("selection receipt does not reproduce")
        return self

    @classmethod
    def from_dict(cls, value: object) -> "SelectionReceipt":
        return _load(
            cls,
            value,
            "selection receipt",
            selected_prompt_digests=lambda rows: tuple(_array(rows, "selected prompts")),
        )


def _trajectory_rows(lifecycle: object):
    from goldsplit.eval.qualification_trajectories import trajectory_rows
    return trajectory_rows(lifecycle)


def _resident_lifecycle(lifecycle: object):
    """Return the exact paired-replay lifecycle, refusing anything untyped."""

    from goldsplit.eval.crossover_runtime import ResidentMarginalLifecycleEvidence

    if type(lifecycle) is not ResidentMarginalLifecycleEvidence:
        raise QualificationError("quality lifecycle is not typed")
    return lifecycle


def lifecycle_prompt_digests(lifecycle: object) -> tuple[str, ...]:
    """Canonical prompt-occurrence pool fixed before any quality selection."""

    from goldsplit.eval.qualification_trajectories import prompt_pool

    plan = lifecycle.prepared.baseline_session_plan
    if plan.replay is None:
        raise QualificationError("quality prompts come from a sealed session replay")
    return tuple(sorted(prompt_pool(plan.replay)))


def cohort_trajectory_digest(lifecycle: object) -> str:
    """Bind every retained token/top-k frame in complete execution order."""

    from goldsplit.eval.qualification_trajectories import stock_rollouts, trajectory_digest
    from goldsplit.eval.scoring import marginal_workload_digest

    crossover, candidate = lifecycle.crossover, lifecycle.crossover.candidate_execution
    stock = stock_rollouts(crossover)[0] if crossover.prompt_pairs else candidate  # unpaired reads no stock row
    return trajectory_digest(marginal_workload_digest(lifecycle.prepared.baseline_session_plan),
                             crossover.prompt_pairs, stock.session.batches, candidate.session.batches)


def candidate_lifecycle_digest(
    lifecycle: object, *, selected_delta_digest: str
) -> str:
    """Bind the exact retained B/C/B-prime execution used by one qualifier."""

    from goldsplit.eval.crossover_runtime import ResidentMarginalLifecycleEvidence

    if type(lifecycle) is not ResidentMarginalLifecycleEvidence:
        raise QualificationError("candidate lifecycle is not typed")
    candidates = tuple(
        row
        for row in lifecycle.candidates
        if row.arm.selected_delta_digest == selected_delta_digest
    )
    if len(candidates) != 1:
        raise QualificationError("candidate lifecycle is absent or ambiguous")
    candidate = candidates[0]
    return canonical_digest(
        "goldsplit.qualification.candidate-lifecycle.resident-v1",
        {
            "arm_digest": candidate.arm.digest,
            "cohort_trajectory_digest": cohort_trajectory_digest(lifecycle),
            "crossover_evidence_digest": lifecycle.crossover.digest,
            "crossover_plan_digest": lifecycle.plan.digest,
            "selected_delta_digest": _digest(
                selected_delta_digest, "selected delta"
            ),
            "source_digest": lifecycle.source.digest,
        },
    )


def qualification_identity_digest(
    profile: QualificationProfile,
    *,
    selection: SelectionReceipt,
    calibration: object,
    candidate_lifecycle: str,
    t_session: object,
    t_request_sha256: str,
    selected_delta_digest: str,
) -> str:
    """Derive the raw-quality identity from typed validator authority."""

    from goldsplit.eval.calibration import CalibrationManifest
    from goldsplit.eval.oci_reference_session import ReferenceSessionEvidence

    if (
        type(profile) is not QualificationProfile
        or type(selection) is not SelectionReceipt
        or type(calibration) is not CalibrationManifest
        or type(t_session) is not ReferenceSessionEvidence
    ):
        raise QualificationError("qualification identity inputs are not typed")
    return canonical_digest(
        "goldsplit.qualification.candidate-identity",
        {
            "calibration_digest": calibration.digest,
            "candidate_lifecycle_digest": _digest(candidate_lifecycle, "candidate lifecycle"),
            "profile_digest": profile.digest,
            "selected_delta_digest": _digest(selected_delta_digest, "selected delta"),
            "selection_digest": selection.digest,
            "t_session_digest": t_session.digest,
            "t_request_sha256": _digest(t_request_sha256, "T request SHA-256"),
        },
    )


def selected_trajectory_digest(
    lifecycle: object,
    *,
    selected_delta_digest: str,
    selected_prompt_digests: tuple[str, ...],
) -> str:
    """Bind selected B/C/B-prime frames for one exact candidate arm."""

    lifecycle = _resident_lifecycle(lifecycle)

    candidates = tuple(row.arm.selected_delta_digest for row in lifecycle.candidates)
    if candidates.count(selected_delta_digest) != 1:
        raise QualificationError("selected trajectory candidate is absent or ambiguous")
    candidate_index = candidates.index(selected_delta_digest) + 1
    workload, rows = _trajectory_rows(lifecycle)
    selected = tuple(selected_prompt_digests)
    if selected != tuple(sorted(set(selected))) or not set(selected) <= {row[0] for row in rows}:
        raise QualificationError("selected trajectory prompts differ from the lifecycle")
    by_prompt = dict(rows)
    return canonical_digest(
        "goldsplit.qualification.selected-trajectories",
        {
            "selected_delta_digest": _digest(selected_delta_digest, "selected delta"),
            "workload_digest": workload,
            "prompts": [
                [prompt, [by_prompt[prompt][index] for index in (0, candidate_index, -1)]]
                for prompt in selected
            ],
        },
    )


def _validate_teacher_source(
    raw: object,
    execution: object,
    lifecycle: object,
    *,
    reference_request_sha256: str,
) -> None:
    from goldsplit.eval.oci_backend import PristineReferenceExecutionEvidence
    from goldsplit.eval.reference_quality import (
        ReferenceQualityRawArtifact,
        target_nll_from_f32,
    )

    if (
        type(raw) is not ReferenceQualityRawArtifact
        or type(execution) is not PristineReferenceExecutionEvidence
        or execution.schema != "goldsplit.oci-pristine-reference-execution.v1"
    ):
        raise QualificationError("raw quality or pristine execution is not authoritative")
    request_digest = _digest(reference_request_sha256, "T request SHA-256")
    exchanges = tuple(
        row for row in execution.session.exchanges
        if row.request_sha256 == request_digest
    )
    if len(exchanges) != 1:
        raise QualificationError("pristine T request is absent or ambiguous")
    exchange = exchanges[0]
    by_prompt = {}
    for request, evidence in zip(
        exchange.request.prompts, exchange.evidence.prompts, strict=True
    ):
        if request.prompt_digest in by_prompt:
            raise QualificationError("pristine T repeated a selected prompt")
        by_prompt[request.prompt_digest] = (request, evidence)
    expected_text = {row.prompt_digest: row.input_ids for row in lifecycle.crossover.reference_inputs}
    if set(by_prompt) != set(raw.binding.selected_prompt_digests):
        raise QualificationError("pristine T prompt coverage differs from selection")
    for prompt in raw.prompts:
        request, evidence = by_prompt[prompt.prompt_digest]
        if request.input_ids != expected_text.get(prompt.prompt_digest):
            raise QualificationError("pristine T prompt text differs from lifecycle")
        for rollout, role_input, role_evidence in zip(
            (prompt.baseline, prompt.candidate, prompt.stock_control),
            request.roles,
            evidence.roles,
            strict=True,
        ):
            for token, output_id, teacher in zip(
                rollout.tokens,
                role_input.output_ids,
                role_evidence.tokens,
                strict=True,
            ):
                if (
                    token.token_id != output_id
                    or token.target_nll != target_nll_from_f32(teacher.target_logprob)
                ):
                    raise QualificationError("raw teacher evidence differs from pristine T")


def validate_quality_binding(
    profile: QualificationProfile,
    raw_artifact: object,
    lifecycle: object,
    *,
    selected_delta_digest: str,
    commitment: SelectionCommitment,
    entropy: SelectionEntropyReceipt,
    selection: SelectionReceipt,
    calibration: object,
    reference_execution: object,
    reference_request_sha256: str,
    execution_reference: ReferenceManifest | None = None,
):
    """Project frozen workload/trajectory coverage onto one raw T binding."""

    from goldsplit.eval.calibration import CalibrationContext, CalibrationManifest
    from goldsplit.eval.oci_backend import PristineReferenceExecutionEvidence
    from goldsplit.eval.qualification_worker_checkpoint import reference_execution_matches
    from goldsplit.eval.reference_quality import ReferenceQualityRawArtifact

    if (
        type(profile) is not QualificationProfile
        or type(raw_artifact) is not ReferenceQualityRawArtifact
        or type(calibration) is not CalibrationManifest
        or type(reference_execution) is not PristineReferenceExecutionEvidence
    ):
        raise QualificationError("quality profile/binding is not typed")
    binding = raw_artifact.binding
    t_session = reference_execution.session
    selection.reopen(commitment, entropy)
    quality_lifecycle = _resident_lifecycle(lifecycle)
    plan = lifecycle.prepared.baseline_session_plan
    candidates = tuple(
        row for row in quality_lifecycle.candidates
        if row.arm.selected_delta_digest == selected_delta_digest
    )
    if len(candidates) != 1:
        raise QualificationError("quality candidate lifecycle is absent or ambiguous")
    # The verification policy is bound through profile.calibration_context_digest,
    # checked below; the other nine fields are re-derived from the reference.
    expected_calibration_context = CalibrationContext(
        profile.reference.measured_digest,
        profile.reference.arena_digest,
        profile.reference.runtime_digest,
        profile.reference.base_engine_digest,
        profile.reference.model_revision_digest,
        profile.reference.model_manifest_digest,
        profile.reference.model_content_digest,
        profile.reference.logical_hardware_digest,
        profile.reference.workload_digest,
        calibration.context.verification_policy_digest,
    )
    lifecycle_digest = candidate_lifecycle_digest(
        lifecycle, selected_delta_digest=selected_delta_digest
    )
    identity_digest = qualification_identity_digest(
        profile,
        selection=selection,
        calibration=calibration,
        candidate_lifecycle=lifecycle_digest,
        t_session=t_session,
        t_request_sha256=reference_request_sha256,
        selected_delta_digest=selected_delta_digest,
    )
    if (
        commitment.source_plan_digest != lifecycle.source.digest
        or commitment.reference_manifest_digest != profile.reference.digest
        or commitment.workload_digest != profile.reference.workload_digest
        or commitment.entropy_source_digest
        != declared_qualification_entropy_digest(
            profile.reference.selection_policy_digest
        )
        or commitment.prompt_digests != lifecycle_prompt_digests(lifecycle)
        or selection.sealed_cohort_trajectory_digest != cohort_trajectory_digest(lifecycle)
        or binding.selected_trajectory_digest != selected_trajectory_digest(
            lifecycle,
            selected_delta_digest=selected_delta_digest,
            selected_prompt_digests=selection.selected_prompt_digests,
        )
        or binding.selected_prompt_digests != selection.selected_prompt_digests
        or binding.qualification_identity_digest
        != identity_digest
        or binding.candidate_lifecycle_digest
        != lifecycle_digest
        or binding.t_session_digest != t_session.digest
        or binding.t_request_sha256
        != _digest(reference_request_sha256, "T request SHA-256")
        or not reference_execution_matches(profile.reference, execution_reference, t_session)
        or binding.reference_manifest_digest != profile.reference.measured_digest
        or binding.calibration_digest != profile.calibration_digest
        or calibration.digest != profile.calibration_digest
        or calibration.context != expected_calibration_context
        or calibration.context.digest != profile.calibration_context_digest
        or tuple(row.name for row in calibration.quality_metrics)
        != profile.required_quality_metrics
        or binding.selection_digest != selection.digest
        or binding.tokens_per_prompt > profile.tokens_per_prompt
        or plan.quality_tokens_per_prompt != profile.tokens_per_prompt
        or plan.top_logprobs_num != 0
        or binding.nll_tail_threshold != profile.nll_tail_threshold
        or commitment.select_count < profile.minimum_prompt_count
    ):
        raise QualificationError("quality binding differs from frozen workload/trajectories")
    _validate_teacher_source(
        raw_artifact,
        reference_execution,
        lifecycle,
        reference_request_sha256=reference_request_sha256,
    )
    return raw_artifact


__all__ = [
    "QualificationProfile",
    "QualificationDecision",
    "QualificationError",
    "ReferenceManifest",
    "SelectionCommitment",
    "SelectionEntropyReceipt",
    "SelectionReceipt",
    "candidate_lifecycle_digest",
    "cohort_trajectory_digest",
    "lifecycle_prompt_digests",
    "qualification_identity_digest",
    "selected_trajectory_digest",
    "validate_quality_binding",
]
