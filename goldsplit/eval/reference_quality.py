"""Derive pristine-reference quality only from authenticated per-token teacher evidence.

The public summary objects are projections; ``reopen_reference_quality_evidence``
is the authoritative path, and accepts no candidate-supplied aggregate.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import statistics
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from enum import Enum
from pathlib import Path
from typing import ClassVar

from goldsplit._strict import _load_dataclass, require_digest, require_exact_fields, require_int
from goldsplit.eval.calibration import (
    CalibrationContext,
    CalibrationManifest,
    MetricCalibration,
    decimal_value,
)
from goldsplit.eval.evidence_store import (
    DEFAULT_MAX_EVIDENCE_BYTES,
    HARD_MAX_EVIDENCE_BYTES,
    EvidenceArtifactRef,
    EvidenceStoreError,
    reopen_evidence,
)
from goldsplit.stack_identity import (
    StackIdentityError,
    canonical_digest,
    canonical_json_bytes,
)

QUALITY_SCHEMA_VERSION = 1
QUALITY_POLICY_VERSION = "pristine-reference-quality.v1"
RAW_QUALITY_DOMAIN = "reference-quality.raw"
RAW_QUALITY_SCHEMA = "goldsplit.reference-quality-raw.v1"
RAW_QUALITY_MEDIA_TYPE = "application/gzip"
QUALITY_DECISIONS = frozenset({"PASS", "FAIL", "NO_DECISION"})
_METRICS = frozenset({"mean_nll", "worst_nll", "tail_rate", "tail_excess_nll", "entropy_residual", "entropy_delta",
                      "pick_mismatch", "pick_excess", "token_mismatch"})
_MAX_PROMPTS = 4096
_TAIL_EVENT_PROMPTS = 4
_MAX_TOKENS = 1_048_576
_MAX_TOKEN_ID = (1 << 63) - 1
_MAX_DECIMAL = Decimal("1000000000000000000")
_MAX_NLL = Decimal("1000000")


class ReferenceQualityError(ValueError):
    """Raw or projected pristine-reference evidence is invalid."""


def _digest(value: object, field: str) -> str:
    return require_digest(value, field=field, error=ReferenceQualityError)


def _integer(value: object, field: str, minimum: int = 0, maximum: int = _MAX_TOKEN_ID) -> int:
    return require_int(
        value, field=field, error=ReferenceQualityError, minimum=minimum, maximum=maximum
    )


def _decimal(value: object, field: str, maximum: Decimal = _MAX_DECIMAL) -> str:
    if not isinstance(value, str) or len(value) > 96:
        raise ReferenceQualityError(f"{field} must be a bounded canonical decimal string")
    try:
        number = decimal_value(value)
    except ValueError as exc:
        raise ReferenceQualityError(f"{field}: {exc}") from exc
    if not number.is_finite() or number < 0 or number > maximum:
        raise ReferenceQualityError(f"{field} is outside its finite bound")
    return value


def _strict(value: object, expected: frozenset[str], label: str) -> Mapping[str, object]:
    return require_exact_fields(value, fields=expected, label=label, error=ReferenceQualityError)


def _array(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ReferenceQualityError(f"{label} must be an array")
    return value


def _encode(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {f.name: _encode(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    if value is None or type(value) in {str, bool, int}:
        return value
    raise ReferenceQualityError(f"canonical evidence contains {type(value).__name__}")


def _load(cls, value: object, label: str, **converters):
    return _load_dataclass(cls, value, label, error=ReferenceQualityError, **converters)


def _rows(value: object, parser, label: str) -> tuple:
    return tuple(parser(row) for row in _array(value, label))


def _ordered(rows: tuple, keys: tuple, label: str, maximum: int) -> None:
    if not 1 <= len(rows) <= maximum or len(set(keys)) != len(keys) or keys != tuple(sorted(keys)):
        raise ReferenceQualityError(f"{label} must be bounded, unique, and canonically ordered")


def _sumd(values) -> Decimal:
    with localcontext() as context:
        context.prec = 96
        return sum(values, Decimal(0))


def _ratio(numerator: Decimal, denominator: int) -> Decimal:
    with localcontext() as context:
        context.prec = 96
        return numerator / denominator


def _text(value: Decimal, field: str, maximum: Decimal = _MAX_DECIMAL) -> str:
    if not value.is_finite() or value < 0 or value > maximum:
        raise ReferenceQualityError(f"computed {field} is nonfinite or out of range")
    with localcontext() as context:
        context.prec = 96
        # The wire limit counts the decimal point and leading zero as well.
        quantum = Decimal(1).scaleb(max(0, value.adjusted()) - 94)
        text = format(value.quantize(quantum, rounding=ROUND_HALF_EVEN).normalize(), "f")
    if text in {"", "-0"}:
        text = "0"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return _decimal(text, field, maximum)


class _Record:
    _domain: ClassVar[str | None] = None

    def to_dict(self) -> dict[str, object]:
        result = _encode(self)
        assert isinstance(result, dict)
        return result

    @property
    def digest(self) -> str:
        if self._domain is None:
            raise AttributeError("this projection has no standalone digest")
        return canonical_digest(self._domain, self.to_dict())


@dataclass(frozen=True)
class TeacherNLLEvidence(_Record):
    token_count: int
    nll_sum: str
    nll_max: str
    tail_count: int
    tail_excess_sum: str | None = None
    entropy_sum: str | None = None
    pick_misses: int | None = None
    fresh_miss_sum: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "token_count", _integer(self.token_count, "token_count", 1, _MAX_TOKENS))
        if self.pick_misses is not None:
            _integer(self.pick_misses, "pick misses", 0, self.token_count)
        if self.fresh_miss_sum is not None:
            _decimal(self.fresh_miss_sum, "fresh miss sum", Decimal(self.token_count))
        object.__setattr__(self, "nll_sum", _decimal(self.nll_sum, "nll_sum"))
        object.__setattr__(self, "nll_max", _decimal(self.nll_max, "nll_max", _MAX_NLL))
        object.__setattr__(self, "tail_count", _integer(self.tail_count, "tail_count", 0, self.token_count))
        if decimal_value(self.nll_sum) > decimal_value(self.nll_max) * self.token_count:
            raise ReferenceQualityError("NLL sum exceeds token_count * max")
        if self.tail_excess_sum is not None:
            _decimal(self.tail_excess_sum, "tail excess sum", decimal_value(self.nll_sum))
        if self.entropy_sum is not None:
            _decimal(self.entropy_sum, "entropy sum")

    @property
    def mean(self) -> float:
        return float(_ratio(decimal_value(self.nll_sum), self.token_count))

    @property
    def worst(self) -> float:
        return float(decimal_value(self.nll_max))

    @property
    def tail_rate(self) -> float:
        return self.tail_count / self.token_count

    @classmethod
    def from_dict(cls, value: object) -> "TeacherNLLEvidence":
        return _load(cls, value, "teacher NLL")


@dataclass(frozen=True)
class RolloutQualityEvidence(_Record):
    teacher_nll: TeacherNLLEvidence

    def __post_init__(self) -> None:
        if type(self.teacher_nll) is not TeacherNLLEvidence:
            raise ReferenceQualityError("rollout quality types differ")

    @classmethod
    def from_dict(cls, value: object) -> "RolloutQualityEvidence":
        return _load(cls, value, "rollout quality", teacher_nll=TeacherNLLEvidence.from_dict)


@dataclass(frozen=True)
class PromptQualityEvidence(_Record):
    prompt_digest: str
    baseline: RolloutQualityEvidence
    candidate: RolloutQualityEvidence
    stock_control: RolloutQualityEvidence
    exact_token_matches: int
    exact_token_total: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_digest", _digest(self.prompt_digest, "prompt_digest"))
        rows = (self.baseline, self.candidate, self.stock_control)
        if not all(type(row) is RolloutQualityEvidence for row in rows) or len({row.teacher_nll.token_count for row in rows}) != 1:
            raise ReferenceQualityError("prompt rollout types or coverage differ")
        total = next(iter({row.teacher_nll.token_count for row in rows}))
        object.__setattr__(self, "exact_token_total", _integer(self.exact_token_total, "exact total", 1, total))
        object.__setattr__(self, "exact_token_matches", _integer(self.exact_token_matches, "exact matches", 0, total))
        if self.exact_token_total != total:
            raise ReferenceQualityError("exact-token coverage differs from rollout")

    @classmethod
    def from_dict(cls, value: object) -> "PromptQualityEvidence":
        return _load(cls, value, "prompt quality", baseline=RolloutQualityEvidence.from_dict,
                     candidate=RolloutQualityEvidence.from_dict, stock_control=RolloutQualityEvidence.from_dict)


@dataclass(frozen=True)
class ReferenceQualityEvidence(_Record):
    _domain: ClassVar[str] = "goldsplit.qualification.reference-quality"
    reference_manifest_digest: str
    calibration_digest: str
    raw_evidence_digest: str
    prompts: tuple[PromptQualityEvidence, ...]
    policy_version: str = QUALITY_POLICY_VERSION
    schema_version: int = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field in ("reference_manifest_digest", "calibration_digest", "raw_evidence_digest"):
            object.__setattr__(self, field, _digest(getattr(self, field), field))
        if self.policy_version != QUALITY_POLICY_VERSION or type(self.schema_version) is not int or self.schema_version != 1:
            raise ReferenceQualityError("unsupported reference quality policy/schema")
        prompts = tuple(self.prompts)
        if not all(type(row) is PromptQualityEvidence for row in prompts):
            raise ReferenceQualityError("prompt evidence is not typed")
        _ordered(prompts, tuple(row.prompt_digest for row in prompts), "prompts", _MAX_PROMPTS)
        object.__setattr__(self, "prompts", prompts)

    @classmethod
    def from_dict(cls, value: object) -> "ReferenceQualityEvidence":
        return _load(cls, value, "reference quality evidence",
                     prompts=lambda rows: _rows(rows, PromptQualityEvidence.from_dict, "prompts"))


@dataclass(frozen=True)
class ReferenceQualityRawBinding(_Record):
    _domain: ClassVar[str] = "goldsplit.qualification.reference-quality-raw-binding"
    qualification_identity_digest: str
    reference_manifest_digest: str
    calibration_digest: str
    selection_digest: str
    candidate_lifecycle_digest: str
    selected_trajectory_digest: str
    selected_prompt_digests: tuple[str, ...]
    t_session_digest: str
    t_request_sha256: str
    nll_tail_threshold: str
    tokens_per_prompt: int

    def __post_init__(self) -> None:
        for field in fields(self):
            if field.name.endswith("_digest") or field.name == "t_request_sha256":
                object.__setattr__(self, field.name, _digest(getattr(self, field.name), field.name))
        prompts = tuple(_digest(value, "selected prompt") for value in self.selected_prompt_digests)
        _ordered(prompts, prompts, "selected prompts", _MAX_PROMPTS)
        object.__setattr__(self, "selected_prompt_digests", prompts)
        object.__setattr__(self, "nll_tail_threshold", _decimal(self.nll_tail_threshold, "NLL tail threshold", _MAX_NLL))
        object.__setattr__(self, "tokens_per_prompt", _integer(self.tokens_per_prompt, "tokens per prompt", 1, _MAX_TOKENS))

    @classmethod
    def from_dict(cls, value: object) -> "ReferenceQualityRawBinding":
        return _load(cls, value, "raw quality binding",
                     selected_prompt_digests=lambda rows: tuple(_array(rows, "selected prompts")))


def expected_raw_binding(
    profile: object,
    *,
    identity: str,
    calibration_digest: str,
    selection: object,
    t_session_digest: str,
    t_request_sha256: str,
) -> tuple[object, ...]:
    """Rebuild the raw-quality binding the producer wrote, field for field."""

    return (
        identity, profile.reference.measured_digest, calibration_digest,
        selection.digest, selection.selected_prompt_digests,
        t_session_digest, t_request_sha256,
        profile.nll_tail_threshold,
    )


def target_nll_from_f32(logprob: float) -> str:
    if type(logprob) is not float or not math.isfinite(logprob) or logprob > 1e-4:
        raise ReferenceQualityError("target logprob is malformed")
    return _text(max(Decimal(0), -Decimal.from_float(logprob)), "target NLL", _MAX_NLL)


@dataclass(frozen=True)
class RawTokenEvidence(_Record):
    position: int
    token_id: int
    target_nll: str
    teacher_entropy: str | None = None
    pick: int | None = None  # the reference's seeded pick

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _integer(self.position, "position", 0, _MAX_TOKENS - 1))
        if self.pick is not None:
            _integer(self.pick, "pick")
        object.__setattr__(self, "token_id", _integer(self.token_id, "token_id"))
        object.__setattr__(self, "target_nll", _decimal(self.target_nll, "target NLL", _MAX_NLL))
        if self.teacher_entropy is not None:
            object.__setattr__(self, "teacher_entropy", _decimal(self.teacher_entropy, "teacher entropy", _MAX_NLL))

    @classmethod
    def from_dict(cls, value: object) -> "RawTokenEvidence":
        return _load(cls, value, "raw token")


@dataclass(frozen=True)
class RawRolloutEvidence(_Record):
    tokens: tuple[RawTokenEvidence, ...]

    def __post_init__(self) -> None:
        tokens = tuple(self.tokens)
        if not all(type(row) is RawTokenEvidence for row in tokens):
            raise ReferenceQualityError("raw rollout tokens are not typed")
        if not 1 <= len(tokens) <= _MAX_TOKENS or tuple(row.position for row in tokens) != tuple(range(len(tokens))):
            raise ReferenceQualityError("raw rollout token positions are incomplete or reordered")
        object.__setattr__(self, "tokens", tokens)

    @classmethod
    def from_dict(cls, value: object) -> "RawRolloutEvidence":
        return _load(cls, value, "raw rollout",
                     tokens=lambda rows: _rows(rows, RawTokenEvidence.from_dict, "raw tokens"))


@dataclass(frozen=True)
class RawPromptQualityEvidence(_Record):
    prompt_digest: str
    baseline: RawRolloutEvidence
    candidate: RawRolloutEvidence
    stock_control: RawRolloutEvidence

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_digest", _digest(self.prompt_digest, "prompt_digest"))
        rows = (self.baseline, self.candidate, self.stock_control)
        if not all(type(row) is RawRolloutEvidence for row in rows) or len({len(row.tokens) for row in rows}) != 1:
            raise ReferenceQualityError("raw prompt rollout types or token coverage differ")

    @classmethod
    def from_dict(cls, value: object) -> "RawPromptQualityEvidence":
        return _load(cls, value, "raw prompt", baseline=RawRolloutEvidence.from_dict,
                     candidate=RawRolloutEvidence.from_dict, stock_control=RawRolloutEvidence.from_dict)


@dataclass(frozen=True)
class ReferenceQualityRawArtifact(_Record):
    _domain: ClassVar[str] = "goldsplit.qualification.reference-quality-raw"
    binding: ReferenceQualityRawBinding
    prompts: tuple[RawPromptQualityEvidence, ...]
    policy_version: str = QUALITY_POLICY_VERSION
    schema_version: int = QUALITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.binding) is not ReferenceQualityRawBinding:
            raise ReferenceQualityError("raw quality binding is not typed")
        if self.policy_version != QUALITY_POLICY_VERSION or type(self.schema_version) is not int or self.schema_version != 1:
            raise ReferenceQualityError("unsupported raw quality policy/schema")
        prompts = tuple(self.prompts)
        if not all(type(row) is RawPromptQualityEvidence for row in prompts):
            raise ReferenceQualityError("raw prompts are not typed")
        _ordered(prompts, tuple(row.prompt_digest for row in prompts), "raw prompts", _MAX_PROMPTS)
        if tuple(row.prompt_digest for row in prompts) != self.binding.selected_prompt_digests:
            raise ReferenceQualityError("raw prompts differ from the bound selection")
        if max(len(prompt.baseline.tokens) for prompt in prompts) != self.binding.tokens_per_prompt:
            raise ReferenceQualityError("raw token coverage differs from its bound maximum")
        object.__setattr__(self, "prompts", prompts)

    @classmethod
    def from_dict(cls, value: object) -> "ReferenceQualityRawArtifact":
        return _load(cls, value, "raw quality artifact", binding=ReferenceQualityRawBinding.from_dict,
                     prompts=lambda rows: _rows(rows, RawPromptQualityEvidence.from_dict, "raw prompts"))


def _rollout(raw: RawRolloutEvidence, tail_threshold: Decimal, *, measure_excess: bool, fresh: bool = False) -> RolloutQualityEvidence:
    nlls = [decimal_value(token.target_nll) for token in raw.tokens]
    count = len(raw.tokens)
    excess = (_text(_sumd(value - tail_threshold for value in nlls if value > tail_threshold), "tail excess sum")
              if measure_excess else None)
    entropy_sum = (
        _text(_sumd(decimal_value(token.teacher_entropy) for token in raw.tokens), "entropy sum")
        if all(token.teacher_entropy is not None for token in raw.tokens) else None
    )
    misses = (sum(token.token_id != token.pick for token in raw.tokens)
              if all(token.pick is not None for token in raw.tokens) else None)
    fresh_sum = _text(_sumd(1 - (-value).exp() for value in nlls), "fresh miss sum") if fresh and misses is not None else None
    return RolloutQualityEvidence(
        TeacherNLLEvidence(count, _text(_sumd(nlls), "NLL sum"),
                           _text(max(nlls), "NLL max", _MAX_NLL), sum(value > tail_threshold for value in nlls),
                           excess, entropy_sum, misses, fresh_sum),
    )


def _derive(raw: ReferenceQualityRawArtifact, raw_digest: str, *, measure_excess: bool = False, fresh: bool = False) -> ReferenceQualityEvidence:
    threshold = decimal_value(raw.binding.nll_tail_threshold)
    prompts = []
    for prompt in raw.prompts:
        baseline, candidate, control = (
            _rollout(role, threshold, measure_excess=measure_excess, fresh=fresh)
            for role in (prompt.baseline, prompt.candidate, prompt.stock_control))
        prompts.append(PromptQualityEvidence(
            prompt.prompt_digest, baseline, candidate, control,
            sum(left.token_id == right.token_id for left, right in zip(prompt.baseline.tokens, prompt.candidate.tokens)),
            len(prompt.baseline.tokens),
        ))
    return ReferenceQualityEvidence(raw.binding.reference_manifest_digest,
                                    raw.binding.calibration_digest, _digest(raw_digest, "raw evidence digest"),
                                    tuple(prompts))


def _parse_canonical(payload: bytes) -> ReferenceQualityRawArtifact:
    def reject(_value: str):
        raise ReferenceQualityError("raw quality JSON contains a float or nonfinite number")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ReferenceQualityError("raw quality JSON contains a duplicate key")
            result[key] = value
        return result

    try:
        value = json.loads(payload.decode("utf-8"), parse_float=reject,
                           parse_constant=reject, object_pairs_hook=pairs)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReferenceQualityError(f"raw quality JSON is invalid: {exc}") from None
    try:
        if canonical_json_bytes(value) != payload:
            raise ReferenceQualityError("raw quality JSON is not canonically encoded")
    except StackIdentityError as exc:
        raise ReferenceQualityError(f"raw quality JSON is invalid: {exc}") from None
    return ReferenceQualityRawArtifact.from_dict(value)


def reopen_reference_quality_evidence(
    root: str | Path,
    reference: EvidenceArtifactRef,
    *,
    expected_binding: ReferenceQualityRawBinding,
    calibration: CalibrationManifest | None = None,
    max_bytes: int = DEFAULT_MAX_EVIDENCE_BYTES,
) -> ReferenceQualityEvidence:
    """Authenticate canonical raw bytes, bind their authority, and derive summaries."""

    if type(reference) is not EvidenceArtifactRef or type(expected_binding) is not ReferenceQualityRawBinding:
        raise ReferenceQualityError("raw quality reference/binding is not typed")
    if (reference.domain, reference.media_type, reference.schema) != (
        RAW_QUALITY_DOMAIN, RAW_QUALITY_MEDIA_TYPE, RAW_QUALITY_SCHEMA
    ):
        raise ReferenceQualityError("raw quality artifact type is not authoritative")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(reopen_evidence(root, reference, max_bytes=max_bytes))) as handle:
            payload = handle.read(HARD_MAX_EVIDENCE_BYTES + 1)
    except (EvidenceStoreError, OSError, EOFError, zlib.error) as exc:
        raise ReferenceQualityError(f"cannot reopen raw quality evidence: {exc}") from None
    if len(payload) > HARD_MAX_EVIDENCE_BYTES:
        raise ReferenceQualityError("raw quality evidence expands beyond its size limit")
    raw = _parse_canonical(payload)
    if raw.binding != expected_binding:
        raise ReferenceQualityError("raw quality artifact binding was relabeled or is stale")
    if calibration is not None and calibration.digest != raw.binding.calibration_digest:
        raise ReferenceQualityError("raw quality evidence names another calibration")
    sealed = {metric.name for metric in calibration.quality_metrics} if calibration is not None else ()
    return _derive(raw, reference.sha256, measure_excess="tail_excess_nll" in sealed, fresh="pick_excess" in sealed)


@dataclass(frozen=True)
class ReferenceQualityVerdict:
    decision: str
    failed_metrics: tuple[str, ...]
    overlapping_metrics: tuple[str, ...]
    candidate_mean_teacher_nll: str
    evidence_digest: str
    calibration_digest: str
    # How much worse than stock the candidate read on each metric with an ``added_delta``.
    lost: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.decision not in QUALITY_DECISIONS:
            raise ReferenceQualityError("quality decision is invalid")
        for field in ("evidence_digest", "calibration_digest"):
            object.__setattr__(self, field, _digest(getattr(self, field), field))
        object.__setattr__(self, "candidate_mean_teacher_nll", _decimal(self.candidate_mean_teacher_nll, "candidate mean NLL"))
        failed, overlap = tuple(self.failed_metrics), tuple(self.overlapping_metrics)
        if any(not isinstance(name, str) or not name for name in failed + overlap):
            raise ReferenceQualityError("quality metric names must be non-empty strings")
        if failed != tuple(sorted(set(failed))) or overlap != tuple(sorted(set(overlap))):
            raise ReferenceQualityError("quality metric sets must be canonical and unique")
        if set(failed) & set(overlap):
            raise ReferenceQualityError("quality metric cannot fail and overlap")
        expected = "FAIL" if failed else ("NO_DECISION" if overlap else "PASS")
        if self.decision != expected:
            raise ReferenceQualityError("quality decision disagrees with its metric sets")
        object.__setattr__(self, "failed_metrics", failed)
        object.__setattr__(self, "overlapping_metrics", overlap)


def _metric(prompt: PromptQualityEvidence, policy: MetricCalibration) -> tuple[float, float, float]:
    def value(row: RolloutQualityEvidence) -> float:
        nll, pick = row.teacher_nll, "the reference's seeded pick at every token"

        def sealed(amount, what: str):
            if amount is None:
                raise ReferenceQualityError(f"{policy.name} requires {what}")
            return amount

        if policy.name == "tail_excess_nll":
            return float(_ratio(decimal_value(sealed(nll.tail_excess_sum, "the sealed per-token excess")), nll.token_count))
        if policy.name in ("entropy_residual", "entropy_delta"):
            return nll.mean - float(_ratio(decimal_value(sealed(nll.entropy_sum, "sealed per-token teacher entropy")), nll.token_count))
        if policy.name in ("pick_mismatch", "token_mismatch"):
            return sealed(nll.pick_misses, pick) / nll.token_count
        if policy.name == "pick_excess":
            misses = sealed(nll.pick_misses, pick)
            return max(0.0, misses - float(decimal_value(sealed(nll.fresh_miss_sum, "the sealed fresh-draw miss sum"))) / 2)
        return {"mean_nll": nll.mean, "worst_nll": nll.worst, "tail_rate": nll.tail_rate}[policy.name]

    return value(prompt.baseline), value(prompt.candidate), value(prompt.stock_control)


def _bounds(values: list[float], z: float) -> tuple[float, float, float]:
    if not values or not math.isfinite(z) or z <= 0 or any(not math.isfinite(value) for value in values):
        raise ReferenceQualityError("quality statistic or z is empty, nonpositive, or nonfinite")
    mean = statistics.fmean(values)
    error = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    result = mean, mean - z * error, mean + z * error
    if any(not math.isfinite(value) for value in result):
        raise ReferenceQualityError("computed quality bound is nonfinite")
    return result


def stock_drift_upper_bound(
    evidence: ReferenceQualityEvidence,
    policy: MetricCalibration,
    familywise_z: str,
) -> float:
    """Return the exact per-prompt stock statistic used by the quality gate."""

    if type(evidence) is not ReferenceQualityEvidence or type(policy) is not MetricCalibration or policy.name not in _METRICS:
        raise ReferenceQualityError("quality evidence or calibration metric is not exact or supported")
    z = float(decimal_value(_decimal(familywise_z, "familywise z", Decimal(10))))
    triplets = [_metric(prompt, policy) for prompt in evidence.prompts]
    drifts = ([abs(control) for _b, _c, control in triplets]
              if policy.name in ("entropy_residual", "pick_mismatch", "pick_excess", "token_mismatch") else
              [abs(baseline - control) for baseline, _candidate, control in triplets])
    bound = _bounds(drifts, z)[2]
    if policy.name == "worst_nll" and len(drifts) >= _TAIL_EVENT_PROMPTS:
        drifts.remove(max(drifts))
        bound = min(bound, _bounds(drifts, z)[2])
    return bound


def _mean_nll(prompts: tuple[PromptQualityEvidence, ...]) -> str:
    total = sum(prompt.candidate.teacher_nll.token_count for prompt in prompts)
    nll = _sumd([decimal_value(prompt.candidate.teacher_nll.nll_sum) for prompt in prompts])
    return _text(_ratio(nll, total), "candidate mean NLL")


def _regressions(evidence: ReferenceQualityEvidence, policy: MetricCalibration) -> list[float]:
    """How much worse than stock the candidate reads on each prompt, or on each prompt's share of all graded tokens.

    ``token_mismatch`` counts by token what ``pick_mismatch`` counts by reply. By reply alone, drafts kept past the
    first thousand tokens of the few long replies all but vanish in the mean."""

    triplets = [_metric(prompt, policy) for prompt in evidence.prompts]
    if policy.name in ("entropy_residual", "entropy_delta", "token_mismatch"):
        tokens = [prompt.candidate.teacher_nll.token_count for prompt in evidence.prompts]
        mean = statistics.fmean(tokens)
        relative = policy.name != "entropy_residual"
        return [(candidate - (baseline if relative else 0)) * count / mean
                for count, (baseline, candidate, _control) in zip(tokens, triplets, strict=True)]
    return [candidate - baseline if policy.direction == "lower" else baseline - candidate
            for baseline, candidate, _control in triplets]


def score_reference_quality(
    evidence: ReferenceQualityEvidence,
    *,
    calibration: CalibrationManifest,
    expected_context: CalibrationContext,
    kept_quality: tuple[tuple[str, str], ...] | None = None,
) -> ReferenceQualityVerdict:
    """Score a derived summary. Crown authority must first use the reopen path above."""

    if type(evidence) is not ReferenceQualityEvidence or type(calibration) is not CalibrationManifest:
        raise ReferenceQualityError("quality evidence/calibration is not typed")
    try:
        calibration.require_context(expected_context)
    except ValueError as exc:
        raise ReferenceQualityError(str(exc)) from exc
    if evidence.reference_manifest_digest != expected_context.reference_manifest_digest:
        raise ReferenceQualityError("quality evidence names another pristine reference")
    if evidence.calibration_digest != calibration.digest:
        raise ReferenceQualityError("quality evidence names another calibration")
    if any(metric.name not in _METRICS for metric in calibration.quality_metrics):
        raise ReferenceQualityError("calibration contains an unsupported quality metric")
    if not calibration.thresholds_frozen:
        return ReferenceQualityVerdict("NO_DECISION", (), ("calibration.provisional",),
                                       _mean_nll(evidence.prompts), evidence.digest, calibration.digest)

    failed, overlap, lost = set(), set(), []
    require_quality_bound = calibration.algorithm_id == "teacher-familywise-upper-bound-v1"
    z = float(decimal_value(calibration.familywise_z))
    if not math.isfinite(z) or not 0 < z <= 10:
        raise ReferenceQualityError("familywise z is nonfinite or outside (0, 10]")
    for policy in calibration.quality_metrics:
        if stock_drift_upper_bound(evidence, policy, calibration.familywise_z) > float(decimal_value(policy.stock_envelope)):
            overlap.add(f"{policy.name}.stock_drift")
            continue
        regressions = _regressions(evidence, policy)
        low, high = _bounds(regressions, z)[1:]
        limit = float(decimal_value(policy.candidate_delta))
        if policy.added_delta is not None:
            lost.append((policy.name, _text(Decimal(f"{max(0.0, statistics.fmean(regressions)):.6f}"), policy.name)))
            if kept_quality is not None:
                limit = min(limit, float(decimal_value(dict(kept_quality)[policy.name]) + decimal_value(policy.added_delta)))
        if low > limit or (require_quality_bound and high > limit):
            failed.add(policy.name)
        elif high > limit:
            overlap.add(policy.name)
        if policy.two_sided:
            clow, chigh = _bounds([-value for value in regressions], z)[1:]
            if clow > limit or (require_quality_bound and chigh > limit):
                failed.add(f"{policy.name}.lower_bound")
            elif chigh > limit:
                overlap.add(f"{policy.name}.lower_bound")
        if policy.absolute_floor is not None:
            low, high = _bounds([_metric(prompt, policy)[1] for prompt in evidence.prompts], z)[1:]
            floor = float(decimal_value(policy.absolute_floor))
            if high < floor or (require_quality_bound and low < floor):
                failed.add(f"{policy.name}.absolute_floor")
            elif low < floor:
                overlap.add(f"{policy.name}.absolute_floor")
    decision = "FAIL" if failed else ("NO_DECISION" if overlap else "PASS")
    return ReferenceQualityVerdict(decision, tuple(sorted(failed)), tuple(sorted(overlap)),
                                   _mean_nll(evidence.prompts), evidence.digest, calibration.digest, tuple(lost))


__all__ = [
    "expected_raw_binding",
    "PromptQualityEvidence",
    "QUALITY_DECISIONS", "QUALITY_POLICY_VERSION", "QUALITY_SCHEMA_VERSION",
    "RAW_QUALITY_DOMAIN", "RAW_QUALITY_MEDIA_TYPE", "RAW_QUALITY_SCHEMA",
    "RawPromptQualityEvidence", "RawRolloutEvidence", "RawTokenEvidence",
    "ReferenceQualityError", "ReferenceQualityEvidence", "ReferenceQualityRawArtifact",
    "ReferenceQualityRawBinding", "ReferenceQualityVerdict",
    "RolloutQualityEvidence", "TeacherNLLEvidence",
    "reopen_reference_quality_evidence",
    "score_reference_quality", "stock_drift_upper_bound",
    "target_nll_from_f32",
]
