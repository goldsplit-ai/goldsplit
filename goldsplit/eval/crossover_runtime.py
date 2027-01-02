"""Bounded production speed stage: one engine at a time owns the lane.

Stock and candidate replay the sealed session slice in whole engine lifetimes on
the same lane: a prefill/decode pair or one engine, as the speed policy's version
says (``goodput_runtime`` runs the lifetimes and ``service_capacity`` grades them
against the retained stock reference). Audit and pristine T are later stages and
must not run unless this returns PASS.
"""

from __future__ import annotations

import math
import hashlib
import time
from dataclasses import dataclass
from typing import Callable

from goldsplit.eval import pd_engine
from goldsplit.eval.resident_speed_policy import ResidentSpeedPolicy
from goldsplit.eval.goodput_runtime import GoodputReadSet, regrade_reference_speed
from goldsplit.eval.reference_protocol import ReferencePromptInput
from goldsplit.eval.qualification import SelectionEntropyReceipt
from goldsplit.eval.engine_launch import EngineLaunchSpec, TrustedLaunchBinding
from goldsplit.eval.oci_backend import (
    EngineExecutionEvidence,
    OCIEngineExecutor,
    TrustedArenaModelMountReceipt,
)
from goldsplit.eval.oci_outer_session import (
    SessionExecutionEvidence,
    SessionExecutionPlan,
)
from goldsplit.eval.oci_process import OCIQuiescenceReceipt
from goldsplit.eval.scoring import CrossoverRuntimeError, SpeedupVerdict, marginal_workload_digest
from goldsplit.eval.speed_verdict import SpeedStageDecision
from goldsplit.stack_identity import canonical_digest, require_sha256_hex


@dataclass(frozen=True)
class ResidentArmPlan:
    launch: EngineLaunchSpec
    binding: TrustedLaunchBinding
    session_plan: SessionExecutionPlan
    executor_namespace_digest: str
    runtime_resource_policy_digest: str
    device_configuration_digest: str

    def __post_init__(self) -> None:
        if (
            type(self.launch) is not EngineLaunchSpec
            or type(self.binding) is not TrustedLaunchBinding
            or type(self.session_plan) is not SessionExecutionPlan
            or self.session_plan.launch_digest != self.launch.digest
            or self.session_plan.expected_engine_config_digest
            != self.launch.engine_config_digest
            or self.session_plan.audit_policy is not None
            or self.session_plan.engine_config.disable_cuda_graph
        ):
            raise CrossoverRuntimeError(
                "resident speed arm must be one exact graph-on, audit-free launch"
            )
        for field in (
            "executor_namespace_digest",
            "runtime_resource_policy_digest",
            "device_configuration_digest",
        ):
            try:
                require_sha256_hex(getattr(self, field), field=field)
            except ValueError as exc:
                raise CrossoverRuntimeError(str(exc)) from None


def _workload(plan: SessionExecutionPlan) -> tuple[object, ...]:
    return (
        plan.engine_config,
        plan.prompt_batches,
        plan.warmup_count,
        plan.conditioning_count,
        plan.max_new_tokens,
        plan.top_logprobs_num,
        plan.temperature,
        plan.batch_max_new_tokens,
        plan.batch_expected_prompt_tokens,
        plan.measure_phase_latency,
        plan.engine_files,
        None if plan.replay is None else plan.replay.workload_identity(),
    )


@dataclass(frozen=True)
class ResidentCrossoverPlan:
    selected_delta_digest: str
    baseline: ResidentArmPlan
    candidate: ResidentArmPlan
    policy: ResidentSpeedPolicy

    def __post_init__(self) -> None:
        try:
            selected = require_sha256_hex(
                self.selected_delta_digest, field="selected_delta_digest"
            )
        except ValueError as exc:
            raise CrossoverRuntimeError(str(exc)) from None
        object.__setattr__(self, "selected_delta_digest", selected)
        if (
            type(self.baseline) is not ResidentArmPlan
            or type(self.candidate) is not ResidentArmPlan
            or type(self.policy) is not ResidentSpeedPolicy
            or _workload(self.baseline.session_plan)
            != _workload(self.candidate.session_plan)
        ):
            raise CrossoverRuntimeError("resident crossover plan is inconsistent")
        replay = self.baseline.session_plan.replay
        if (replay is None or replay.contract != self.policy.goodput.contract
                or set(dict(self.policy.goodput.decode_floors) or replay.loads) != set(replay.loads)):
            raise CrossoverRuntimeError("goodput plan requires its sealed loads, their floors and its service contract")
        if replay.seed_turns != bool(self.policy.goodput.bar_tps):
            raise CrossoverRuntimeError("a speed bar needs seeded histories, and seeded histories a speed bar")
        span = self.policy.goodput.steady_span if self.policy.goodput.drain_ratio else 0
        if float(replay.slice.rules.get("stream_credit_share", 0)) != span:
            raise CrossoverRuntimeError("replay stream cutoff differs from the sealed speed policy")
        allowed_differences = {
            "stack_digest",
            "tree_digest",
            "native_build_spec_digest",
            "resource_policy_digest",
        }
        common = set(self.baseline.launch.__dataclass_fields__) - allowed_differences
        if any(
            getattr(self.baseline.launch, field)
            != getattr(self.candidate.launch, field)
            for field in common
        ):
            raise CrossoverRuntimeError("resident arms differ outside contribution identity")
        hardware = self.candidate.launch.hardware
        # A policy version times one lane shape, a prefill/decode pair or one engine; nothing else may run under it.
        kwargs = dict(self.candidate.session_plan.engine_config.engine_kwargs)
        if (pd_engine.is_pair(kwargs) != self.policy.times_pair
                or hardware.visible_gpu_count != pd_engine.lane_width(hardware.tp_size, kwargs)
                or _expected_lane_digest(self.baseline) != _expected_lane_digest(self.candidate)):
            raise CrossoverRuntimeError("stock and candidate do not share one whole lane")

    @property
    def digest(self) -> str:
        def arm(value: ResidentArmPlan) -> dict[str, object]:
            physical = value.binding.physical_hardware
            return {
                "device_policy": physical.device_policy_digest,
                "device_configuration": value.device_configuration_digest,
                "executor_namespace": value.executor_namespace_digest,
                "launch": value.launch.digest,
                "physical_gpu_ids": list(physical.physical_gpu_ids),
                "runtime_resource_policy": value.runtime_resource_policy_digest,
                "session_workload": marginal_workload_digest(value.session_plan),
                "topology": physical.topology_digest,
            }

        return canonical_digest(
            "goldsplit.qualification.resident-crossover-plan",
            {
                "baseline": arm(self.baseline),
                "candidate": arm(self.candidate),
                "policy": self.policy.digest,
                "selected_delta": self.selected_delta_digest,
            },
        )

    @property
    def baseline_lane_digest(self) -> str:
        return _expected_lane_digest(self.baseline)

    @property
    def candidate_lane_digest(self) -> str:
        return _expected_lane_digest(self.candidate)


def _expected_lane_digest(arm: ResidentArmPlan) -> str:
    physical = arm.binding.physical_hardware
    return canonical_digest(
        "goldsplit.qualification.resident-lane",
        {
            "configuration": arm.device_configuration_digest,
            "namespace": arm.executor_namespace_digest,
            "physical_gpu_ids": list(physical.physical_gpu_ids),
            "policy": physical.device_policy_digest,
            "launch_resource_policy": arm.launch.resource_policy_digest,
            "runtime_policy": arm.runtime_resource_policy_digest,
            "topology": arm.launch.hardware.topology_digest,
        },
    )


def _lane_digest(executor: OCIEngineExecutor, arm: ResidentArmPlan) -> str:
    policy = executor.device_policy
    physical = arm.binding.physical_hardware
    if (
        policy.policy_sha256 != arm.launch.hardware.device_policy_digest
        or physical.device_policy_digest != policy.policy_sha256
        or tuple(map(str, policy.physical_gpu_ids)) != physical.physical_gpu_ids
        or executor.manager.namespace_digest != arm.executor_namespace_digest
        or executor.config.prebuild.policy.resource_policy_digest
        != arm.launch.resource_policy_digest
        or executor.config.runtime.digest != arm.runtime_resource_policy_digest
        or policy.configuration_sha256 != arm.device_configuration_digest
    ):
        raise CrossoverRuntimeError("executor and resident lane binding differ")
    return _expected_lane_digest(arm)



def _execution_digest(value: EngineExecutionEvidence) -> str:
    return canonical_digest(
        "goldsplit.qualification.resident-engine-execution",
        {
            "argv": value.runtime_argv_sha256,
            "batches": [
                [
                    row.batch_index,
                    row.request_id,
                    row.nonce,
                    format(row.request_started_at, ".17g"),
                    format(row.response_completed_at, ".17g"),
                    row.token_numerator,
                ] + ([[format(first, ".17g"), format(last, ".17g")]
                      for first, last in row.prompt_latencies]
                     if row.prompt_latencies else []) + ([list(row.input_ids_sha256)] if row.input_ids_sha256 else [])
                for row in value.session.batches
            ],
            "devices": [
                [row.launch_id, row.sequence, list(row.selected_physical_gpu_ids)]
                for row in value.device_receipts
            ],
            "launch": value.launch_digest,
            "native": value.native_publication_digest,
            "resource_policy": value.resource_policy_digest,
            "schema": value.schema,
            "session": value.session.session_id,
        },
    )


def _validate_execution_binding(execution: EngineExecutionEvidence, arm: ResidentArmPlan) -> None:
    """Bind one engine lifetime to its sealed launch and physical lane."""
    session, plan = execution.session, arm.session_plan
    if (
        execution.schema != "goldsplit.oci-resident-engine-execution.v1"
        or execution.launch_digest != arm.launch.digest
        or execution.resource_policy_digest != arm.runtime_resource_policy_digest
        or type(session) is not SessionExecutionEvidence
        or session.launch_digest != arm.launch.digest
        or session.preflight != plan.expected_preflight
        or session.warmup_count != plan.warmup_count
        or session.conditioning_count != plan.conditioning_count
    ):
        raise CrossoverRuntimeError("resident execution differs from its sealed arm")
    receipts = execution.device_receipts
    physical = arm.binding.physical_hardware.physical_gpu_ids
    if type(receipts) is not tuple or len(receipts) != 3:
        raise CrossoverRuntimeError("resident execution lacks device receipt coverage")
    if all(value.isdecimal() for value in physical) and any(
        tuple(row.selected_physical_gpu_ids) != tuple(map(int, physical))
        for row in receipts
    ):
        raise CrossoverRuntimeError("resident execution ran on another physical lane")
    if any(
        getattr(row, "policy_sha256", arm.launch.hardware.device_policy_digest)
        != arm.launch.hardware.device_policy_digest
        or getattr(row, "configuration_sha256", arm.device_configuration_digest)
        != arm.device_configuration_digest
        for row in receipts
    ):
        raise CrossoverRuntimeError("resident execution changed device authority")


@dataclass(frozen=True)
class ResidentCrossoverEvidence:
    """One speed stage on one lane.

    ``prior_executions`` holds the stock reference lifetimes, then every candidate lifetime before the last.
    """

    plan_digest: str
    selected_delta_digest: str
    policy: ResidentSpeedPolicy
    workload_digest: str
    lane_digest: str
    candidate_execution: EngineExecutionEvidence
    quiescence: OCIQuiescenceReceipt
    verdict: SpeedupVerdict
    decision: SpeedStageDecision
    exit_reason: str
    started_monotonic_s: float
    completed_monotonic_s: float
    goodput: GoodputReadSet
    prompt_pairs: tuple[tuple[str, int, int], ...] = ()
    reference_inputs: tuple[ReferencePromptInput, ...] = ()
    quality_entropy: SelectionEntropyReceipt | None = None
    prior_executions: tuple[EngineExecutionEvidence, ...] = ()
    reference_origin: str = ""

    def __post_init__(self) -> None:
        if (type(self.policy) is not ResidentSpeedPolicy
            or len(self.prior_executions) < self.policy.reference_boots
            or any(type(v) is not EngineExecutionEvidence for v in self.prior_executions)
            or type(self.goodput) is not GoodputReadSet or self.goodput.reference_boots != self.policy.reference_boots):
            raise CrossoverRuntimeError("speed evidence lacks its stock reference lifetimes")
        for field in (
            "plan_digest",
            "selected_delta_digest",
            "workload_digest",
            "lane_digest",
        ):
            try:
                require_sha256_hex(getattr(self, field), field=field)
            except ValueError as exc:
                raise CrossoverRuntimeError(str(exc)) from None
        if (
            type(self.candidate_execution) is not EngineExecutionEvidence
            or type(self.quiescence) is not OCIQuiescenceReceipt
            or type(self.verdict) is not SpeedupVerdict
            or type(self.decision) is not SpeedStageDecision
            or self.exit_reason != "clear_" + self.decision.value.lower()
            or not all(
                math.isfinite(value)
                for value in (
                    self.started_monotonic_s,
                    self.completed_monotonic_s,
                )
            )
            or self.completed_monotonic_s <= self.started_monotonic_s
            or self.completed_monotonic_s - self.started_monotonic_s
            > self.policy.max_stage_seconds
        ):
            raise CrossoverRuntimeError("resident crossover evidence is malformed")

    def regrade(self, plan: ResidentCrossoverPlan) -> SpeedupVerdict:
        """Recompute the grade only from the sealed plan and the retained turn records."""

        if type(plan) is not ResidentCrossoverPlan:
            raise CrossoverRuntimeError("resident evidence names another sealed plan")
        return regrade_reference_speed(self, plan)

    @property
    def digest(self) -> str:
        verdict = lambda row: {
            "confident": row.confident,
            "noise": format(row.noise, ".17g"),
            "required": format(row.required, ".17g"),
            "speedup": format(row.speedup, ".17g"),
        }
        return canonical_digest(
            "goldsplit.qualification.resident-crossover-speed",
            {
                "candidate_execution": _execution_digest(self.candidate_execution),
                "completed": format(self.completed_monotonic_s, ".17g"),
                "decision": self.decision.value,
                "goodput": self.goodput.to_dict(),
                "lane": self.lane_digest,
                "plan": self.plan_digest,
                "policy": self.policy.digest,
                "quiescence": self.quiescence.digest,
                "verdict": verdict(self.verdict),
                **({"prior_executions": [_execution_digest(row) for row in self.prior_executions]}
                   if self.prior_executions else {}),
                **({"reference_origin": self.reference_origin} if self.reference_origin else {}),
                **({"prompt_pairs": self.prompt_pairs,
                    "reference_inputs": [{"prompt": row.prompt_digest,
                                          "input": hashlib.sha256(row.input_bytes).hexdigest(),
                                          "roles": [role.output_ids for role in row.roles]}
                                         for row in self.reference_inputs],
                    "quality_entropy": None if self.quality_entropy is None else self.quality_entropy.digest}),
                "selected_delta": self.selected_delta_digest,
                "started": format(self.started_monotonic_s, ".17g"),
                "workload": self.workload_digest,
            },
        )


@dataclass(frozen=True)
class ResidentMarginalLifecycleEvidence:
    """One singleton marginal lifecycle backed by exact resident role spans."""

    prepared: object
    plan: ResidentCrossoverPlan
    crossover: ResidentCrossoverEvidence

    def __post_init__(self) -> None:
        from goldsplit.eval.marginal_runtime import PreparedMarginalRuntime

        if (
            type(self.prepared) is not PreparedMarginalRuntime
            or len(self.prepared.candidates) != 1
            or type(self.plan) is not ResidentCrossoverPlan
            or type(self.crossover) is not ResidentCrossoverEvidence
        ):
            raise CrossoverRuntimeError("resident lifecycle is not a singleton authority")
        candidate = self.prepared.candidates[0]
        if (
            candidate.arm.selected_delta_digest != self.plan.selected_delta_digest
            or candidate.launch.digest != self.plan.candidate.launch.digest
            or candidate.session_plan != self.plan.candidate.session_plan
            or candidate.binding.launch_binding != self.plan.candidate.binding
            or self.prepared.baseline_launch.stack_digest
            != self.plan.baseline.launch.stack_digest
            or self.prepared.baseline_launch.tree_digest
            != self.plan.baseline.launch.tree_digest
        ):
            raise CrossoverRuntimeError("resident lifecycle differs from its prepared arm")
        self.crossover.regrade(self.plan)

    @property
    def source(self):
        return self.prepared.source

    @property
    def candidates(self):
        return self.prepared.candidates

    @property
    def final_baseline(self) -> EngineExecutionEvidence:
        """The last engine lifetime on the lane."""
        return self.crossover.candidate_execution

    @property
    def timed_session_ids(self) -> frozenset[str]:
        return frozenset(
            row.session.session_id
            for row in (*self.crossover.prior_executions[self.crossover.policy.reference_boots:],
                        self.crossover.candidate_execution)
        )


def run_resident_crossover_speed(
    plan: ResidentCrossoverPlan,
    *,
    executor: OCIEngineExecutor,
    model_mount: TrustedArenaModelMountReceipt,
    reference: tuple[EngineExecutionEvidence, ...],
    evidence_root,
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
    quality_control=None,
    payment_bar: str = "",
    continuation=None,
) -> ResidentCrossoverEvidence:
    """Run the exact production speed stage for one candidate."""

    from goldsplit.eval.goodput_runtime import run_reference_speed

    if (
        type(plan) is not ResidentCrossoverPlan
        or type(executor) is not OCIEngineExecutor
        or type(model_mount) is not TrustedArenaModelMountReceipt
    ):
        raise CrossoverRuntimeError("resident crossover authorities are not exact")
    return run_reference_speed(
        plan, executor=executor, model_mount=model_mount, reference=reference, evidence_root=evidence_root,
        deadline=deadline, clock=clock, quality_control=quality_control, payment_bar=payment_bar,
        continuation=continuation,
    )


__all__ = [
    "CrossoverRuntimeError",
    "ResidentArmPlan",
    "ResidentCrossoverEvidence",
    "ResidentCrossoverPlan",
    "ResidentMarginalLifecycleEvidence",
    "ResidentSpeedPolicy",
    "SpeedStageDecision",
    "run_resident_crossover_speed",
]
