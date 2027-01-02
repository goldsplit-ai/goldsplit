"""Tracked single-lane qualification commissioning for one pod."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping

import goldsplit.eval.b300_deployment as b300_deployment
from goldsplit.chain.evaluation_coordinator import WorkerReadiness
from goldsplit.eval import pd_engine
from goldsplit.eval.b300_mainnet_worker import B300MainnetWorker
from goldsplit.eval.b300_qualification_deployment import (
    B300QualificationConstructionAuthority,
    B300RegisteredProfileAuthority,
    compose_b300_qualification_deployment,
)
from goldsplit.eval.b300_registered_qualification_inputs import _COMMISSION_SEAL
from goldsplit.eval.b300_registered_qualification import (
    B300RegisteredQualificationError,
    B300RegisteredQualificationInputs,
    B300RegisteredQualificationPolicy,
    build_b300_registered_qualification_factory,
)
from goldsplit.eval.b300_sealed_qualification_commission import (
    B300QualificationCapabilities,
    B300QualificationCommissionError,
    CALIBRATION_PACKAGE_SCHEMA,
    QUALIFICATION_DEADLINE_MAXIMUM_SECONDS,
    QUALIFICATION_EVIDENCE_POLICY_DIGEST,
    QUALIFICATION_STAGES,
    declared_qualification_deadline_digest,
    declared_qualification_entropy_digest,
    parse_sealed_calibration_package,
    sealed_qualification_profile_rows,
)
from goldsplit.eval.b300_qualification_declaration import QUALIFICATION_EXECUTOR_ID
from goldsplit.eval.b300_qualification_lanes import commissioned_incumbent_arm as commissioned_incumbent_arm
from goldsplit.eval.b300_remote_worker_adapter import B300RemoteQualificationCommission
from goldsplit.eval.calibration import (
    CalibrationContext,
    CalibrationEvidenceSet,
    CalibrationManifest,
    CalibrationThresholdPolicy,
    publish_calibration_evidence,
)
from goldsplit.eval.crossover_runtime import ResidentSpeedPolicy
from goldsplit.eval.oci_session_protocol import ROW_FLOOR_PPM
from goldsplit.eval.engine_launch import (
    EngineLaunchSpec,
    TrustedLaunchBinding,
)
from goldsplit.eval.marginal_runtime import MaterializedArmBinding
from goldsplit.eval.oci_backend import (
    OCIEngineExecutor,
    TrustedArenaModelMountReceipt,
    expected_runtime_preflight,
)
from goldsplit.eval.oci_outer_session import SessionExecutionPlan
from goldsplit.eval.qualification import ReferenceManifest
from goldsplit.eval.scoring import marginal_workload_digest
from goldsplit.seams import SEEDED_SAMPLING_ENV
from goldsplit.target_catalog import default_target_catalog


_STAGES = QUALIFICATION_STAGES


_TEACHER_STRIPPED_KWARGS = frozenset({
    "enable_hierarchical_cache",
    "hicache_ratio",
    "hicache_size",
    "hicache_mem_layout",
    "hicache_io_backend",
    "hicache_write_policy",
    "hicache_storage_backend",
    "hicache_storage_prefetch_policy",
    "speculative_algorithm",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
    "speculative_draft_model_path",
    "speculative_draft_attention_backend",
    "speculative_draft_kv_cache_dtype",
    "speculative_dspark_block_size",
    "speculative_dflash_block_size",
    "speculative_use_block_verification",
    "enable_linear_replayssm_spec",
    "speculative_config",
    "kv_transfer_config",
    "compilation_config",
    "use_replayssm",
    "prefill_schedule_interval",
    "scheduler_cls",
    "cuda_graph_bs",
    "cuda_graph_bs_decode",
    "cuda_graph_bs_prefill",
    "cuda_graph_max_bs_decode",
    "cuda_graph_max_bs_prefill",
    "cuda_graph_backend_prefill",
})


def _light_teacher_config(config, *, peak_context_tokens=0):
    """Strip decode graphs, speculation, and host HiCache from the prefill-only teacher T.

    Pristine T runs only ``max_new_tokens=0`` teacher-forced prefill logprobs on a handful of
    retained transcripts. Booting full serving graphs, draft workers, and 390 GB–1.4 TB HiCache
    pools added 3–6 minutes of startup and SIGKILL teardown per PASS with zero numerical change
    (H200 Inkling parity check 2026-11-27: max_abs_diff=0.0 across 2,048 tokens; 276 s -> 99 s).
    """

    stripped = pd_engine.map_options(config.engine_kwargs, lambda options: {
        key: value for key, value in options.items() if key not in _TEACHER_STRIPPED_KWARGS})
    # Kimi K3.1 specialized decode refuses enforce_eager=True; strip decode_backend for eager teacher T.
    add_cfg = stripped.get("additional_config")
    if isinstance(add_cfg, Mapping) and "decode_backend" in add_cfg:
        filtered = {k: v for k, v in add_cfg.items() if k != "decode_backend"}
        if filtered:
            stripped["additional_config"] = filtered
        else:
            stripped.pop("additional_config", None)
    # Leave CUDA driver headroom for symmetric-memory buffers (cuMemCreate) during 32K eager teacher prefill.
    # vLLM budgets weights, non-torch memory, the activation peak and KV inside its fraction: Kimi K3.1 Pro on
    # B300 needs 236.9 of 267.7 GiB a rank (0.885; stock boot log, 2026-12-10), so 0.80 leaves it no KV at all.
    cap = 0.90 if config.engine_env.get("GOLDSPLIT_ENGINE_BACKEND") == "vllm" else 0.80
    # vLLM scores the whole reply as prompt logprobs, then requests one discarded decode token.
    if peak_context_tokens and config.engine_env.get("GOLDSPLIT_ENGINE_BACKEND") == "vllm":
        key = "max_model_len" if "max_model_len" in stripped else "context_length"
        if stripped.get(key) == peak_context_tokens:
            stripped[key] += 1
    mem = min(config.mem_fraction_static, cap) if config.mem_fraction_static is not None else None
    if "gpu_memory_utilization" in stripped and isinstance(stripped["gpu_memory_utilization"], (int, float)):
        stripped["gpu_memory_utilization"] = min(float(stripped["gpu_memory_utilization"]), cap)
    return replace(config, disable_cuda_graph=True, mem_fraction_static=mem, engine_kwargs=stripped)


def _pristine_reference_authority(
    incumbent_launch: EngineLaunchSpec,
    baseline_session_plan: SessionExecutionPlan,
    runtime_preflight: object,
    *,
    pristine_tree,
    pristine_native,
) -> tuple[EngineLaunchSpec, SessionExecutionPlan]:
    """Derive pristine T on the empty stock tree.

    Pristine T stays anchored to the empty stock tree even when the incumbent
    carries crowned entries, so the quality/audit reference never moves with
    the speed baseline; at genesis the two trees coincide and T is the baseline
    launch. Candidate code reaches an engine only through its tree, so the empty
    tree is what keeps T stock.
    """

    replay = baseline_session_plan.replay
    peak = max(s.peak_context_tokens for s in replay.slice.sessions) if replay else 0
    pristine_config = _light_teacher_config(baseline_session_plan.engine_config, peak_context_tokens=peak)
    pristine_launch = replace(
        incumbent_launch,
        stack_digest=pristine_tree.stack_digest,
        tree_digest=pristine_tree.tree_digest,
        native_build_spec_digest=pristine_native.digest,
        engine_config_digest=pristine_config.digest,
    )
    pristine_session_plan = replace(
        baseline_session_plan,
        launch_digest=pristine_launch.digest,
        expected_engine_config_digest=pristine_config.digest,
        engine_config=pristine_config,
        expected_preflight=expected_runtime_preflight(
            pristine_launch, runtime_preflight
        ),
    )
    return pristine_launch, pristine_session_plan


def _tracked_deadline_provider(
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[object], float]:
    def deadline(_cohort: object) -> float:
        return float(clock()) + float(QUALIFICATION_DEADLINE_MAXIMUM_SECONDS)

    return deadline


def _require_complete_factory_profiles(
    profiles: object,
    registered_target_ids: tuple[str, ...],
) -> dict[str, B300RegisteredProfileAuthority]:
    if (
        type(profiles) is not tuple
        or any(type(row) is not B300RegisteredProfileAuthority for row in profiles)
        or tuple(row.target_id for row in profiles) != registered_target_ids
    ):
        raise B300QualificationCommissionError(
            "registered qualification factory does not cover the full catalog"
        )
    return {row.target_id: row for row in profiles}


def _private_root(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.chmod(0o700)
    return path


def _sealed_calibration(
    inputs: "b300_deployment._CommissionedInputs",
    context: CalibrationContext,
    stage: str,
) -> tuple[
    CalibrationThresholdPolicy,
    CalibrationManifest,
    CalibrationEvidenceSet,
]:
    reference = inputs.authority_refs["calibration_package"]
    try:
        path, value, sha = b300_deployment._stable_json(
            reference["path"], "calibration package"
        )
    except b300_deployment.B300DeploymentError as exc:
        raise B300QualificationCommissionError(
            f"sealed calibration package is unreadable: {exc}"
        ) from None
    if str(path) != reference["path"] or sha != reference["sha256"]:
        raise B300QualificationCommissionError(
            "sealed calibration package differs from its deployment reference"
        )
    return parse_sealed_calibration_package(value, context, stage)


@dataclass
class CommissionedB300QualificationService:
    """One worker, its single qualification lane, and the primary commission.

    Version 19 qualifies each bundle once on the whole lane; there is no
    physical role swap to reproduce, so a reproduction lease fails loudly.
    """

    worker: B300MainnetWorker
    commission: B300RemoteQualificationCommission
    _executor: OCIEngineExecutor
    _lock: object = field(default_factory=threading.RLock)
    _closed: bool = False

    def __post_init__(self) -> None:
        if (
            type(self._executor) is not OCIEngineExecutor
            or self.commission.deployment.screen_lane != "primary"
            or type(self.worker) is not B300MainnetWorker
            or self.worker.service.manifest != self.commission.deployment.manifest
            or self.worker.readiness != self.commission.readiness
        ):
            raise B300QualificationCommissionError(
                "commissioned service does not own its primary qualification lane"
            )

    def adapter_for(self, publications, continuation_store, screen_lane: str):
        with self._lock:
            if self._closed:
                raise B300QualificationCommissionError(
                    "commissioned qualification service is closed"
                )
            if screen_lane != "primary":
                raise B300QualificationCommissionError(
                    "single-lane qualification commissions no reproduction stage"
                )
            return self.commission.adapter_for(
                publications,
                continuation_store,
                worker=self.worker,
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        failure: BaseException | None = None
        closers = (self.worker.close, self._executor.manager.close)
        for closer in closers:
            try:
                closer()
            except BaseException as exc:
                if failure is None:
                    failure = exc
        if failure is not None:
            raise failure


def compose_commissioned_qualifications(
    inputs: "b300_deployment._CommissionedInputs",
    composition: "b300_deployment._Composition",
    readiness: WorkerReadiness,
    capabilities: B300QualificationCapabilities,
    *,
    calibration_loader: Callable[
        [object, CalibrationContext, str],
        tuple[CalibrationThresholdPolicy, CalibrationManifest, CalibrationEvidenceSet],
    ] = _sealed_calibration,
) -> tuple[B300RemoteQualificationCommission, OCIEngineExecutor]:
    if type(capabilities) is not B300QualificationCapabilities:
        raise B300QualificationCommissionError(
            "qualification capabilities are not exactly typed"
        )
    block = inputs.qualification_commission
    if block is None:
        raise B300QualificationCommissionError(
            "sealed authority config declares no qualification commission"
        )
    declared = inputs.declared_qualification
    manifest = composition.manifest
    if capabilities.source_resolver_digest != block["source_resolver_digest"]:
        raise B300QualificationCommissionError(
            "capability identities differ from the sealed commission block"
        )
    if inputs.authority.get("authority_role") not in _STAGES:
        raise B300QualificationCommissionError(
            "sealed authority role is not one retained qualification stage"
        )

    catalog = default_target_catalog()
    policy_block = block["policy"]
    session_block = block["session"]
    speed_block = block["resident_speed"]
    try:
        policy = B300RegisteredQualificationPolicy.seal(
            catalog,
            registered_target_ids=inputs.registered_target_ids,
            model_profile_key=inputs.model_profile_key,
            verification_policy_digest=block["verification_policy_digest"],
            nll_tail_threshold=policy_block["nll_tail_threshold"],
            tokens_per_prompt=policy_block["tokens_per_prompt"],
            select_count=policy_block["select_count"],
            audit_minimum_calls=policy_block["audit_minimum_calls"],
            audit_max_new_tokens=policy_block.get("audit_max_new_tokens", 2),
            audit_control_delta_digests=tuple(
                policy_block.get("audit_control_delta_digests", ())
            ),
            audit_row_floor_ppm=policy_block.get("audit_row_floor_ppm", ROW_FLOOR_PPM),
            audit_sample_rate_ppm=policy_block.get("audit_sample_rate_ppm", 1_000_000),
        )
    except B300RegisteredQualificationError as exc:
        raise B300QualificationCommissionError(
            f"sealed qualification policy failed to seal: {exc}"
        ) from None

    _require_replay_quality(session_block)

    executor = b300_deployment._build_executor(
        inputs.root / "qualification-lane-a",
        inputs.preflight,
        inputs.device_policy,
        executor_id=QUALIFICATION_EXECUTOR_ID,
        runtime_seed_root=inputs.runtime_seed_root, resources=inputs.authority.get("resources"),
    )
    try:
        commission = _compose_locked(
            inputs,
            manifest,
            composition,
            readiness,
            capabilities,
            block,
            policy,
            catalog,
            executor,
            declared,
            session_block,
            speed_block,
            calibration_loader,
        )
    except BaseException:
        executor.manager.close()
        raise
    return commission, executor


def _require_replay_quality(session_block) -> None:
    """Replay quality is teacher NLL of tokens decoded greedily or sampled at temperature 1."""

    if float(session_block["temperature"]) not in (0, 1):
        raise B300QualificationCommissionError("goodput replay requires greedy or temperature-1 decoding")


def _compose_locked(
    inputs,
    manifest,
    composition,
    readiness,
    capabilities,
    block,
    policy,
    catalog,
    executor,
    declared,
    session_block,
    speed_block,
    calibration_loader,
) -> B300RemoteQualificationCommission:
    screen_lane = "primary"
    snapshot = catalog.snapshot()
    target_members, context, stock, stock_tree = (
        b300_deployment._commissioned_stock_authority(
            inputs,
            manifest,
            catalog,
            snapshot,
            error=B300QualificationCommissionError,
            label="pristine reference",
        )
    )
    from goldsplit.eval.agent_replay import AgentReplayPlan
    from goldsplit.eval.goodput_runtime import GoodputPolicy
    settings = session_block["replay"]
    goodput = GoodputPolicy.from_dict(speed_block["goodput"])
    load_sessions = tuple(
        sorted(((int(k), int(v)) for k, v in settings.get("load_sessions", {}).items()), reverse=True)
    )
    replay = AgentReplayPlan(
        Path(settings["manifest_path"]),
        tuple(sorted(settings["load"], reverse=True)) if type(settings["load"]) is list else (settings["load"],),
        inputs.root / "qualification-replays" / screen_lane,
        goodput.contract, "incumbent", 1, screen_lane, windows=settings["windows"],
        max_work_seconds=settings.get("max_work_seconds", 0),
        warm_windows=settings.get("warm_windows", 0),
        pause_order=settings.get("pause_order", False),
        quality_every_load=settings.get("quality_every_load", False),
        flush_each_load=settings.get("flush_each_load", False),
        load_sessions=load_sessions,
        feedback_turns=settings.get("feedback_turns", False),
        pause_load=settings.get("pause_load", False),
        seed_turns=settings.get("seed_turns", False),
    )
    if replay.slice.digest != settings["slice_digest"]:
        raise B300QualificationCommissionError("replay slice differs from its sealed authority")
    from goldsplit.eval.qualification_trajectories import prompt_pool
    from goldsplit.eval.reference_protocol import MAX_TOKENS
    maximum = max(prompt_pool(replay).values())
    if policy.tokens_per_prompt != maximum or maximum > MAX_TOKENS:
        raise B300QualificationCommissionError(
            "reference token maximum must match the replay slice and fit the reference protocol"
        )
    incumbent, incumbent_binding, incumbent_arm = commissioned_incumbent_arm(
        inputs, manifest, executor,
        replay=replay, stock_authority=(stock, stock_tree),
    )
    # Crowned entries a candidate rides on while B, the speed reference and T's rollouts stay stock.
    parent = incumbent
    for ref in capabilities.parent_entries.values():
        parent = parent.with_contribution(ref)
    incumbent_tree = incumbent_binding.tree
    incumbent_launch = incumbent_arm.launch
    baseline_session_plan = incumbent_arm.session_plan
    baseline_physical = incumbent_arm.binding.physical_hardware
    pristine_native = b300_deployment._native_build(
        stock_tree.tree_digest,
        inputs.preflight,
        executor.config.prebuild.policy, inputs.runtime.target_architecture,
    )
    trusted_pristine = replace(
        incumbent_arm.binding, materialized_tree_root=stock_tree.root,
        native_build_spec=pristine_native,
    )
    pristine_binding = MaterializedArmBinding(stock_tree, trusted_pristine)
    pristine_launch, pristine_session_plan = _pristine_reference_authority(
        incumbent_launch,
        baseline_session_plan,
        inputs.preflight,
        pristine_tree=stock_tree,
        pristine_native=pristine_native,
    )
    workload_digest = marginal_workload_digest(baseline_session_plan)
    model_mount = TrustedArenaModelMountReceipt.capture(
        inputs.model_root,
        arena_digest=manifest.digest,
        model_revision_digest=inputs.runtime.model_revision_digest,
        model_manifest_digest=inputs.runtime.model_manifest_digest,
        model_content_digest=inputs.runtime.model_content_digest,
    )
    reference = ReferenceManifest.from_pristine(
        stock,
        pristine_launch,
        pristine_binding,
        workload_digest=workload_digest,
        tokenizer_digest=inputs.prompt_identity["tokenizer_digest"],
        selection_policy_digest=inputs.prompt_identity["selection_policy_digest"],
    )
    calibration_context = CalibrationContext(
        reference.measured_digest,
        reference.arena_digest,
        reference.runtime_digest,
        reference.base_engine_digest,
        reference.model_revision_digest,
        reference.model_manifest_digest,
        reference.model_content_digest,
        reference.logical_hardware_digest,
        reference.workload_digest,
        policy.verification_policy_digest,
    )
    threshold, calibration_manifest, calibration_evidence = calibration_loader(
        inputs, calibration_context, screen_lane
    )
    if float(session_block["temperature"]) == 1.0 and not any(
        m.name in {"mean_nll", "entropy_residual", "entropy_delta"} and m.two_sided for m in calibration_manifest.quality_metrics
    ):
        raise B300QualificationCommissionError(
            "temperature-1 replay requires two-sided mean_nll or entropy_residual or entropy_delta calibration"
        )
    # Teacher entropy travels only in the per-role frames that feedback turns select; without them the grader
    # met a metric its worker never encoded, after the GPU time was spent (two-week audit, 2026-11-28).
    if not replay.feedback_turns and any(m.name in ("entropy_residual", "entropy_delta") for m in calibration_manifest.quality_metrics):
        raise B300QualificationCommissionError("entropy_residual or entropy_delta calibration requires feedback_turns replay")
    # A seeded engine refuses a sampled request at any other temperature, and only the token replay hands the
    # teacher each request's seed: a switch without its metric grades nothing, and a metric without its switch
    # met unseeded tokens after the GPU time was spent.
    seeded = baseline_session_plan.engine_config.engine_env.get(SEEDED_SAMPLING_ENV) == "1"
    sealed = {m.name for m in calibration_manifest.quality_metrics}
    if seeded != ("pick_mismatch" in sealed) or ("pick_excess" in sealed and not seeded) or (seeded and (
            float(session_block["temperature"]) != 1.0 or replay.slice.loader != "multi_turn_tokens")):
        raise B300QualificationCommissionError(
            "seeded sampling and pick_mismatch calibration go together, on a temperature-1 token replay")
    limited = sorted(m.name for m in calibration_manifest.quality_metrics if m.added_delta is not None)
    if sorted(capabilities.parent_quality) != (limited if capabilities.parent_entries else []):
        raise B300QualificationCommissionError(
            f"parent entries come with what they lost to stock on exactly {limited}, and no parent with none of it")
    evidence_root = _private_root(inputs.root / "qualification-evidence")
    materialization_root = _private_root(inputs.root / "qualification-candidates")
    calibration_ref = publish_calibration_evidence(
        evidence_root,
        calibration_evidence,
    )
    resident_speed_policy = ResidentSpeedPolicy.from_calibration(
        max_stage_seconds=speed_block["max_stage_seconds"],
        max_qualification_seconds=speed_block["max_qualification_seconds"],
        calibration=calibration_manifest,
        context=calibration_context,
        version=speed_block.get("version", 24),
        goodput=goodput,
    )

    def bind_candidate(candidate_tree) -> TrustedLaunchBinding:
        candidate_native = b300_deployment._native_build(
            candidate_tree.tree_digest,
            inputs.preflight,
            executor.config.prebuild.policy, inputs.runtime.target_architecture,
        )
        return TrustedLaunchBinding(
            materialized_tree_root=candidate_tree.root,
            controller_distribution_digest=inputs.controller_distribution_digest,
            native_build_spec=candidate_native,
            runtime_preflight_receipt=inputs.preflight,
            physical_hardware=baseline_physical,
        )

    try:
        factory_inputs = B300RegisteredQualificationInputs(
            catalog=catalog,
            policy=policy,
            expected_context=context,
            incumbent_stack=incumbent,
            incumbent_binding=incumbent_binding,
            incumbent_launch=incumbent_launch,
            baseline_session_plan=baseline_session_plan,
            model_mount=model_mount,
            materialization_root=materialization_root,
            source_resolver_digest=capabilities.source_resolver_digest,
            source_resolver=capabilities.source_resolver,
            candidate_binding_builder_digest=block[
                "candidate_binding_builder_digest"
            ],
            candidate_binding_builder=bind_candidate,
            evidence_root=evidence_root,
            reference_manifest=reference,
            calibration_threshold_policy=threshold,
            calibration_manifest=calibration_manifest,
            calibration_context=calibration_context,
            calibration_artifact_ref=calibration_ref,
            pristine_stack=stock,
            pristine_binding=pristine_binding,
            pristine_launch=pristine_launch,
            pristine_session_plan=pristine_session_plan,
            resident_speed_policy=resident_speed_policy,
            candidate_executor_namespace_digest=executor.manager.namespace_digest,
            candidate_runtime_resource_policy_digest=executor.config.runtime.digest,
            candidate_device_configuration_digest=(
                executor.device_policy.configuration_sha256
            ),
            seal=_COMMISSION_SEAL,
            parent_stack=None if parent is incumbent else parent,
            best_quality=tuple((name, capabilities.parent_quality.get(name, "0")) for name in limited) or None,
        )
        factory = build_b300_registered_qualification_factory(factory_inputs)
    except B300RegisteredQualificationError as exc:
        raise B300QualificationCommissionError(
            f"registered qualification factory failed to compose: {exc}"
        ) from None

    factory_rows = _require_complete_factory_profiles(
        factory.profiles, inputs.registered_target_ids
    )
    profiles = tuple(
        B300RegisteredProfileAuthority(
            target_id,
            spec_digest,
            resolver_digest,
            factory_rows[target_id].resolver,
        )
        for target_id, spec_digest, resolver_digest in (
            sealed_qualification_profile_rows(
                catalog,
                registered_target_ids=inputs.registered_target_ids,
                builder_source_digest=block["builder_source_digest"],
            )
        )
    )
    construction = B300QualificationConstructionAuthority(
        catalog=catalog,
        registered_target_ids=inputs.registered_target_ids,
        profiles=profiles,
        incumbent_stack=incumbent,
        incumbent_tree_digest=incumbent_tree.tree_digest,
        pristine_stack=stock,
        pristine_tree_digest=stock_tree.tree_digest,
        evidence_root=evidence_root,
        evidence_policy_digest=QUALIFICATION_EVIDENCE_POLICY_DIGEST,
        builder_source_digest=block["builder_source_digest"],
        selection_store_digest=block["selection_store_digest"],
        secret_loader=capabilities.secret_loader,
        plan_builder=factory.plan_builder,
        entropy_provider_digest=declared_qualification_entropy_digest(
            inputs.prompt_identity["selection_policy_digest"]
        ),
        entropy_provider=capabilities.entropy_provider,
        deadline_policy_digest=declared_qualification_deadline_digest(),
        deadline_provider=_tracked_deadline_provider(),
        audit_control_delta_digests=policy.audit_control_delta_digests,
    )
    if (
        construction.qualification_policy_digest
        != declared.qualification_policy_digest
        or construction.qualification_builder_digest
        != declared.qualification_builder_digest
    ):
        raise B300QualificationCommissionError(
            "composed qualification identity differs from the sealed declaration"
        )
    deployment = compose_b300_qualification_deployment(
        manifest=manifest,
        declared=composition.authorities,
        construction=construction,
        executor=executor,
        screen_lane=screen_lane,
    )
    return B300RemoteQualificationCommission(deployment, construction, readiness)


def build_commissioned_b300_qualification_service(
    registration: dict[str, object],
    ready_receipt: dict[str, object],
    capabilities: B300QualificationCapabilities,
    *, commissioned_root: Path | None = None,
) -> CommissionedB300QualificationService:
    inputs, composition, readiness = (
        b300_deployment.replay_commissioned_composition(
            registration, ready_receipt, commissioned_root=commissioned_root
        )
    )
    executor: OCIEngineExecutor | None = None
    worker: B300MainnetWorker | None = None
    try:
        commission, executor = compose_commissioned_qualifications(
            inputs, composition, readiness, capabilities
        )
        worker = B300MainnetWorker(
            commission.deployment.manifest,
            commission.deployment.authorities,
            readiness,
        )
        return CommissionedB300QualificationService(worker, commission, executor)
    except BaseException:
        try:
            if worker is not None:
                worker.close()
        finally:
            if executor is not None:
                executor.manager.close()
        raise


__all__ = [
    "B300QualificationCapabilities",
    "B300QualificationCommissionError",
    "CALIBRATION_PACKAGE_SCHEMA",
    "CommissionedB300QualificationService",
    "build_commissioned_b300_qualification_service",
    "compose_commissioned_qualifications",
    "commissioned_incumbent_arm",
]
