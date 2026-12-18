"""Accepted qualification candidates and the retained evidence used to settle them."""

from __future__ import annotations

from dataclasses import dataclass

from goldsplit.eval.evidence_store import EvidenceArtifactRef
from goldsplit.stack_identity import canonical_digest
from goldsplit.stack_plan import StackArmIdentity


@dataclass(frozen=True)
class SettlementCandidate:
    """An accepted single-run audited qualification."""

    primary: SettlementQualification

    def __post_init__(self) -> None:
        if type(self.primary) is not SettlementQualification:
            raise SettlementError("settlement candidate requires an exact qualification")

    @classmethod
    def from_qualification(cls, qualification: SettlementQualification) -> "SettlementCandidate":
        """Accept the complete audited PASS without scheduling another evaluator run."""

        return cls(qualification)

    @property
    def qualifications(self) -> tuple[SettlementQualification, ...]:
        """Return the independently retained attempt behind this candidate."""

        return (self.primary,)

    def __getattr__(self, field: str):
        if field in SettlementQualification.__dataclass_fields__:
            return getattr(self.primary, field)
        raise AttributeError(field)

    @property
    def speedup(self) -> str:
        return self.primary.speedup

    @property
    def finalized_order(self) -> tuple[int, int, int, str]:
        return self.primary.finalized_order

    @property
    def incumbent(self) -> StackArmIdentity:
        return self.primary.incumbent

    @property
    def challenger(self) -> StackArmIdentity:
        return self.primary.challenger

    def to_dict(self) -> dict[str, object]:
        return {"primary": self.primary.to_dict()}

    @classmethod
    def from_dict(cls, value: object) -> "SettlementCandidate":
        if type(value) is not dict or set(value) != {"primary"}:
            raise SettlementError("settlement candidate fields do not match")
        return cls(SettlementQualification.from_dict(value["primary"]))

    @property
    def digest(self) -> str:
        return canonical_digest("goldsplit.settlement.candidate.v5", self.to_dict())


@dataclass(frozen=True)
class SettlementEvidence:
    """Receipt that the candidate's retained qualification artifact was reopened."""

    candidate_digest: str
    reservation_digest: str
    primary_authority_digest: str
    primary_attempt_ref: EvidenceArtifactRef
    primary_report_digest: str
    primary_selection_evidence_digest: str

    def __post_init__(self) -> None:
        for field in (
            "candidate_digest", "reservation_digest", "primary_authority_digest",
            "primary_report_digest", "primary_selection_evidence_digest",
        ):
            object.__setattr__(self, field, _digest(getattr(self, field), field))
        if type(self.primary_attempt_ref) is not EvidenceArtifactRef:
            raise SettlementError("settlement attempt reference is not exactly typed")

    @classmethod
    def bind(
        cls,
        candidate: SettlementCandidate,
        *,
        primary_attempt_ref: EvidenceArtifactRef,
    ) -> "SettlementEvidence":
        """Bind the retained attempt represented by the accepted candidate."""

        if type(candidate) is not SettlementCandidate:
            raise SettlementError("settlement evidence candidate is not exactly typed")
        if (
            type(primary_attempt_ref) is not EvidenceArtifactRef
            or primary_attempt_ref.sha256 != candidate.primary.qualification_attempt_digest
        ):
            raise SettlementError("settlement attempt references differ from the candidate")
        return cls(
            candidate.digest,
            candidate.reservation_digest,
            candidate.primary.qualification_authority_digest,
            primary_attempt_ref,
            candidate.primary.qualification_report_digest,
            candidate.primary.selection_evidence_digest,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_digest": self.candidate_digest,
            "primary_attempt_ref": self.primary_attempt_ref.to_dict(),
            "primary_authority_digest": self.primary_authority_digest,
            "primary_report_digest": self.primary_report_digest,
            "primary_selection_evidence_digest": self.primary_selection_evidence_digest,
            "reservation_digest": self.reservation_digest,
        }

    @classmethod
    def from_dict(cls, value: object) -> "SettlementEvidence":
        fields = set(cls.__dataclass_fields__)
        if type(value) is not dict or set(value) != fields:
            raise SettlementError("settlement evidence fields do not match")
        return cls(
            value["candidate_digest"],  # type: ignore[arg-type]
            value["reservation_digest"],  # type: ignore[arg-type]
            value["primary_authority_digest"],  # type: ignore[arg-type]
            EvidenceArtifactRef.from_dict(value["primary_attempt_ref"]),
            value["primary_report_digest"],  # type: ignore[arg-type]
            value["primary_selection_evidence_digest"],  # type: ignore[arg-type]
        )

    @property
    def digest(self) -> str:
        return canonical_digest("goldsplit.settlement.evidence.v2", self.to_dict())


# Both import orders share the facade's exact qualification and error types.
# These imports follow the classes so importing this module directly is safe too.
from goldsplit.settlement import (
    SettlementError, SettlementQualification, _digest,
)
