"""Frozen qualification speed policy for revenue-scored replay (Policy 24 single-engine / Policy 25 PD pair)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from goldsplit.eval.goodput_runtime import CANDIDATE_BOOTS, GoodputPolicy
from goldsplit.eval.scoring import CrossoverRuntimeError
from goldsplit.stack_identity import canonical_digest, require_sha256_hex


@dataclass(frozen=True)
class ResidentSpeedPolicy:
    """Authority for precommitted reads and the speed-stage wall-clock SLA."""

    max_stage_seconds: int
    noise_multiplier: float
    max_noise: float
    calibration_digest: str
    calibration_context_digest: str
    version: int
    goodput: GoodputPolicy
    max_qualification_seconds: int = 7_200

    def __post_init__(self) -> None:
        if (
            type(self.version) is not int
            or self.version not in (24, 25)
            or type(self.max_stage_seconds) is not int
            or not 60 <= self.max_stage_seconds <= 7_200
            or type(self.max_qualification_seconds) is not int
            or not self.max_stage_seconds <= self.max_qualification_seconds <= 14_400
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in (self.noise_multiplier, self.max_noise)
            )
            or self.noise_multiplier <= 0
            or not 0 <= self.max_noise < 1
        ):
            raise CrossoverRuntimeError("resident speed policy is unsupported")
        # At a sealed speed 1% of speed moves the load, and so the revenue, by 3% to 5%.
        ceiling = 0.05 if getattr(self.goodput, "bar_tps", 0) else 0.02
        if self.max_noise > ceiling:
            raise CrossoverRuntimeError(f"resident speed policy requires max_noise <= {ceiling}")
        if (
            type(self.goodput) is not GoodputPolicy
            or self.goodput.required != 1
            or self.goodput.null_noise > self.max_noise
            or self.goodput.boot_noise > self.max_noise
        ):
            raise CrossoverRuntimeError("goodput policy differs from its frozen calibration")
        for field in ("calibration_digest", "calibration_context_digest"):
            try:
                require_sha256_hex(getattr(self, field), field=field)
            except ValueError as exc:
                raise CrossoverRuntimeError(str(exc)) from None

    @property
    def reference_boots(self) -> int:
        """Number of measured stock lifetimes sealed into this version's witness."""
        return CANDIDATE_BOOTS

    @property
    def times_pair(self) -> bool:
        """Whether this version times a prefill/decode pair (25) or a single engine (24)."""
        return self.version == 25

    @property
    def digest(self) -> str:
        gate = (
            "pooled_decode_p50_p10_and_itl_at_every_look"
            if self.goodput.itl_bound_s or self.goodput.decode_p10_floors
            else "pooled_decode_p50_at_every_look"
        )
        aggregation, arrival = "log_mean_effective_api_revenue_cost_per_boot", "closed_loop_after_cold_round"
        if self.goodput.bar_tps:
            gate = "first_of_speed_wait_p10_and_stall_to_give_way"
            aggregation, arrival = "log_api_revenue_cost_at_the_heaviest_load_held", "closed_loop_after_seeded_history"
        return canonical_digest("goldsplit.qualification.goodput-speed-policy.v1", {
            **self.to_dict(),
            "timing": "fixed_work_host_time",
            "repeat_limit": 0,
            "topology": "pd_prefill_decode_on_one_node" if self.times_pair else "one_engine_owns_the_lane",
            "reference_boots": self.reference_boots,
            "candidate_boots": CANDIDATE_BOOTS,
            "aggregation": aggregation,
            "eligibility": "alpha_spending_0.05_0.05_0.10_0.80_at_boot_boundaries",
            "continuation": "completed_stage",
            "arrival": arrival,
            "gate": gate,
            "reference_pair_boots": CANDIDATE_BOOTS,
            "reference_pair_process": "first_lifetimes_of_a_fresh_evaluator",
        })

    def to_dict(self) -> dict[str, object]:
        return {
            "calibration_context_digest": self.calibration_context_digest,
            "calibration_digest": self.calibration_digest,
            "max_noise": format(self.max_noise, ".17g"),
            "max_qualification_seconds": self.max_qualification_seconds,
            "max_stage_seconds": self.max_stage_seconds,
            "noise_multiplier": format(self.noise_multiplier, ".17g"),
            "version": self.version,
            "goodput": self.goodput.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: object) -> "ResidentSpeedPolicy":
        """Reopen the canonical decimal-string wire shape and its goodput policy."""
        fields = {
            "calibration_context_digest", "calibration_digest", "max_noise",
            "max_qualification_seconds", "max_stage_seconds",
            "noise_multiplier", "version", "goodput",
        }
        if type(value) is not dict or set(value) != fields:
            raise CrossoverRuntimeError("resident speed policy fields differ")
        decimal_fields = {"max_noise", "noise_multiplier"}
        try:
            result = cls(**{name: GoodputPolicy.from_dict(item) if name == "goodput" else
                            float(item) if name in decimal_fields else item for name, item in value.items()})
            if result.to_dict() != value:
                raise CrossoverRuntimeError("resident speed policy is noncanonical")
            return result
        except (TypeError, ValueError) as exc:
            raise CrossoverRuntimeError("resident speed policy is malformed") from exc

    @classmethod
    def from_calibration(
        cls,
        *,
        max_stage_seconds: int,
        max_qualification_seconds: int = 7_200,
        calibration: object,
        context: object,
        version: int,
        goodput: GoodputPolicy,
    ) -> "ResidentSpeedPolicy":
        from goldsplit.eval.calibration import (
            CalibrationContext,
            CalibrationManifest,
            decimal_value,
        )

        if (
            type(calibration) is not CalibrationManifest
            or type(context) is not CalibrationContext
            or not calibration.thresholds_frozen
        ):
            raise CrossoverRuntimeError("resident speed calibration is not frozen")
        try:
            calibration.require_context(context)
        except ValueError as exc:
            raise CrossoverRuntimeError(str(exc)) from None
        return cls(
            max_stage_seconds=max_stage_seconds,
            noise_multiplier=float(decimal_value(calibration.speed.noise_multiplier)),
            max_noise=float(decimal_value(calibration.speed.max_noise)),
            calibration_digest=calibration.digest,
            calibration_context_digest=context.digest,
            version=version,
            goodput=goodput,
            max_qualification_seconds=max_qualification_seconds,
        )

    @classmethod
    def rebound(
        cls, policy: "ResidentSpeedPolicy", *, calibration: object, context: object
    ) -> "ResidentSpeedPolicy":
        """Rebuild ``policy`` from its calibration so sealed evidence regrades under the arithmetic that produced it."""

        if type(policy) is not cls:
            raise CrossoverRuntimeError("resident speed policy is not exact")
        return cls.from_calibration(
            max_stage_seconds=policy.max_stage_seconds,
            max_qualification_seconds=policy.max_qualification_seconds,
            calibration=calibration,
            context=context,
            version=policy.version,
            goodput=policy.goodput,
        )
