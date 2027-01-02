# Codebase map

Goldsplit modules are organized by trust and authority boundary. Start from the decision you are investigating rather than following imports across trust lines.

```mermaid
flowchart LR
    M["manifest + catalog + seams"] --> D["local scan / verify / check"]
    M --> P["hermetic OCI prebuild"]
    M --> I["finalized intake + privacy"]
    I --> S["standing CPU supervisor + spool"]
    S --> Q["isolated OCI qualification (24/25 + A + T)"]
    P --> Q
    Q --> T["transactional settlement + stack"]
    T --> W["emissions + weight offer -> gateway -> follower"]
```

## Contribution contract and runtime integrations

| Area | Primary modules |
|---|---|
| Bundle manifest & content hash | [`manifest.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/manifest.py), [`bundle_hash.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/bundle_hash.py) |
| Capabilities, manifest & target catalog | [`capabilities.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/capabilities.py), [`capability_manifest.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/capability_manifest.py), [`target_catalog.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/target_catalog.py) |
| Static policy, CuTeDSL carve-out & audit gate | [`sandbox.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/sandbox.py), [`dsl_jit_policy.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/dsl_jit_policy.py), [`audit_gate.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit_gate.py) |
| `engine_files` entries: folder, `serve.json`, merge | [`engine_files.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/engine_files.py) |
| Weights file validation & SGLang loader | [`entry_weights.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/entry_weights.py), [`sglang_weights.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_weights.py) |
| Seam table, activation, dispatch & local check | [`seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py), [`seam.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seam.py), [`dispatch.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/dispatch.py), [`miner_check.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/miner_check.py) |
| SGLang scheduler gate & node binding | [`sglang_scheduler_gate.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_scheduler_gate.py), [`sglang_nodes.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_nodes.py) |
| SGLang prefix cache & model state audits | [`sglang_cache.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache.py), [`sglang_cache_state.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache_state.py), [`sglang_dsa_state.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_dsa_state.py), [`sglang_dsv4_state.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_dsv4_state.py), [`sglang_inkling_state.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_inkling_state.py) |
| SGLang queue order, engine objects & seeded | [`sglang_order.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_order.py), [`sglang_engine.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_engine.py), [`sglang_seeded.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_seeded.py), [`cute_seed.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/cute_seed.py) |
| vLLM V1 plugin, engine & scheduler | [`vllm_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py), [`vllm_engine.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_engine.py), [`vllm_scheduler.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_scheduler.py) |
| vLLM cache audit & seeded sampling | [`vllm_cache_audit.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_cache_audit.py), [`vllm_seeded.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_seeded.py) |
| Runtime and chain compatibility canaries | [`compat.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/compat.py), [`chain_canary.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain_canary.py) |

## Intake, remote spool, and qualification

| Area | Primary modules |
|---|---|
| CLI, miner publish, submit & encryption | [`cli.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/cli.py), [`chain/publish.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/publish.py), [`chain/submit.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/submit.py), [`chain/payload.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/payload.py), [`chain/bundle_privacy.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/bundle_privacy.py), [`object_store.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/object_store.py) |
| Finalized intake loop, SQLite & fetch | [`chain/intake.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py), [`chain/fetch.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/fetch.py), [`chain/validator_loop.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/validator_loop.py) |
| Copy detection, duplicate replay & pruning | [`copy_fingerprint.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/copy_fingerprint.py), [`chain/reference_copy_policy.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/reference_copy_policy.py), [`chain/duplicate_replay.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/duplicate_replay.py), [`chain/pruning_review.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/pruning_review.py) |
| Operator diagnostics, leases, journal & backups | [`chain/operator_status.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/operator_status.py), [`chain/miner_feedback.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/miner_feedback.py), [`chain/evaluation_lease_operator.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/evaluation_lease_operator.py), [`chain/audit_log.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/audit_log.py), [`chain/archive.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/archive.py), [`eval/explain.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/explain.py) |
| Standing CPU supervisor & dispatchers | [`chain/standing_cpu_supervisor.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/standing_cpu_supervisor.py), [`chain/mainnet_screen_dispatcher.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/mainnet_screen_dispatcher.py), [`chain/recoverable_qualification_dispatcher.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/recoverable_qualification_dispatcher.py) |
| Remote worker registration, SSH spool & pod service | [`chain/remote_worker_registration.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/remote_worker_registration.py), [`chain/remote_worker_spool.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/remote_worker_spool.py), [`chain/ssh_worker_transport.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/ssh_worker_transport.py), [`chain/remote_worker_pod_service.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/remote_worker_pod_service.py), [`chain/remote_worker_service.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/remote_worker_service.py) |
| Remote evidence products & crash forensics | [`chain/remote_qualification_evidence.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/remote_qualification_evidence.py), [`eval/remote_run_forensics.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/remote_run_forensics.py) |
| Arena boundary & B300 commissioning | [`arena_service.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/arena_service.py), [`eval/b300_arena_definition.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_arena_definition.py), [`eval/b300_qualification_deployment.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_qualification_deployment.py), [`eval/b300_registered_qualification.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_registered_qualification.py), [`eval/b300_registered_qualification_inputs.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_registered_qualification_inputs.py), [`eval/b300_qualification_lanes.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_qualification_lanes.py) |
| Remote GPU pod adapters | [`eval/b300_remote_worker_adapter.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_remote_worker_adapter.py), [`eval/b300_remote_qualification_adapter.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_remote_qualification_adapter.py) |
| Speed (Policy 24/25), capacity & API revenue | [`eval/goodput_runtime.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/goodput_runtime.py), [`eval/crossover_runtime.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/crossover_runtime.py), [`eval/service_capacity.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/service_capacity.py), [`eval/api_revenue.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/api_revenue.py) |
| PD pairs, finite agent & multiturn replay | [`eval/pd_engine.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/pd_engine.py), [`eval/agent_replay.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/agent_replay.py), [`eval/multiturn_replay.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/multiturn_replay.py) |
| Qualification runner & Pristine T quality | [`eval/qualification.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification.py), [`eval/qualification_runner.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_runner.py), [`eval/reference_quality.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/reference_quality.py), [`eval/reference_execution.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/reference_execution.py) |
| OCI isolation, prebuild & host preflight | [`eval/oci_backend.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_backend.py), [`eval/oci_session_protocol.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_session_protocol.py), [`eval/oci_prebuild.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_prebuild.py), [`eval/oci_cpuset.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_cpuset.py), [`eval/runtime_preflight.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/runtime_preflight.py), [`eval/tokenizer_identity.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/tokenizer_identity.py), [`eval/device_state.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/device_state.py) |

## Settlement, stacks, emissions, and weights

| Area | Primary modules |
|---|---|
| Evaluation stacks, planning & Engine tree | [`stack_manifest.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_manifest.py), [`stack_plan.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_plan.py), [`engine_tree.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/engine_tree.py), [`model_provision.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/model_provision.py) |
| Transactional settlement & reward ordering | [`settlement.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/settlement.py), [`settlement_acceptance.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/settlement_acceptance.py), [`chain/qualification_settlement.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/qualification_settlement.py), [`chain/evaluation_order.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/evaluation_order.py) |
| Baseline bands & segments | [`chain/baseline_band.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/baseline_band.py), [`chain/baseline_segments.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/baseline_segments.py) |
| Emissions math & static allocation | [`economics.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/economics.py), [`arena_allocation.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/arena_allocation.py), [`chain/arena_weight_projection.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/arena_weight_projection.py) |
| Weight offer service, HTTP share & HMAC push | [`chain/weight_offer_service.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_offer_service.py), [`chain/weight_share.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_share.py), [`chain/weight_push_auth.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_push_auth.py) |
| Weight commit-reveal journal & records | [`chain/weights.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weights.py), [`chain/weight_commit.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_commit.py), [`chain/weight_projection.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_projection.py), [`chain/weight_publication_record.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_publication_record.py) |
| Follower fallback & reveal monitoring | [`chain/follower_fallback.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/follower_fallback.py), [`chain/weight_reveal_monitor.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_reveal_monitor.py) |

## Reading paths

- **Why was a bundle rejected?**
  Read `manifest.py` (syntax/paths) → `sandbox.py` (AST/tree scan) → `target_catalog.py` (target/feature admission) → `miner_check.py` and `sglang_nodes.py` / `vllm_plugin.py` (ABI and eager audit).
- **How does a finalized reveal earn a crown?**
  Read `chain/validator_loop.py` and `chain/intake.py` (intake/publication) → `chain/standing_cpu_supervisor.py` and `eval/qualification_runner.py` (dispatch + Policy 24/25 + A + T) → `settlement.py` and `chain/qualification_settlement.py` (transactional crown).
- **How are weights built and confirmed?**
  Read `economics.py` (pure projection) → `chain/weight_offer_service.py` and `chain/weight_share.py` (HMAC push + signed GET) → `chain/weights.py` and `chain/follower_fallback.py` (commit-reveal journal).
- **What actually runs inside the worker?**
  Read `stack_manifest.py` → `engine_tree.py` (namespace rewrite under `goldsplit_c_<digest>/`) → `eval/oci_prebuild.py` and `eval/oci_backend.py` (no-egress container mounts and protocol).

## State and evidence locations

| Object | Owner | Persistence and identity rule |
|---|---|---|
| Parsed bundle | Miner / diagnostic process | SHA-256 `content_hash` over admitted bundle tree |
| Finalized publication | Intake controller | Validator-owned immutable `0555/0444` tree under `--publication-root` |
| Qualification evidence | External evidence root + sealed inputs | Typed artifacts reopened by digest; full regrade requires reconstructed `CausalQualificationInput` |
| Evaluation stack | Validator state | Canonical `EvaluationStackManifest` referencing untrusted proposals |
| Settlement & weight journal | Single-writer SQLite stores | Intake DB owns settlement; each follower owns a separate `--journal-db` |
| Recovery snapshot | Private S3-compatible bucket | Consistent SQLite online backup + DB-referenced publications/evidence + explicit `--sealed-input` roots |

Contract and end-to-end tests under [`tests/`](https://github.com/goldsplit-ai/goldsplit/tree/main/tests) mirror these boundaries (`test_validator_*.py` covers intake, untrusted input, pod faults, crowns, weight roles, and recovery).
