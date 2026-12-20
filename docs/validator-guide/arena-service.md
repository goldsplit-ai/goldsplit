# Arena service

An arena service binds immutable proposal publications to one validator-owned runtime
(SGLang or vLLM), model, workload, capacity policy, and qualification authority. A
submission selects a registered `competition.arena` and target; it cannot select
providers, commands, models, or workloads.

## Manifest identity and workload

`ArenaServiceManifest` (schema version 3) seals one immutable commission digest. Changing
the runtime, model, workload, lane width, or policy creates a new service identity.

| Section | Bound facts |
|---|---|
| Runtime | `arena_id`, runtime/base-engine/overlay/worker digests (SGLang or vLLM), model revision/content, GPU architecture, topology, GPU count, TP size |
| Workload | Prompt corpus, seed scheme, conditioning/audit cells, sealed replay slice manifest and operating loads |
| Capacity | `max_queue_depth` (`32`), `max_queue_age_blocks` (`64`), `max_active_qualifications` (`8` for new TP1; `4` for wider TP or replayed 4-lease TP1), `max_cohort_size` (`4`) |
| Authorities | Provider digest (`goldsplit.eval.b300-arena-provider.v4`), qualification policy digest, `closed_targets` |

The scored workload is a sealed agent-replay slice (`session.replay`) under speed policy
24 (single engine) or 25 (PD pair); commissions below policy 24 are refused (see
[Finite agent replay](qualification.md#finite-agent-replay)). Commissioning derives
`closed_targets` from the catalog; closed-target bundles leave as `expired`
(`NO_DECISION`, hotkey preserved, `reason=target_unavailable:<target>`) before dispatch
(see [Troubleshooting & failures](../miner-guide/diagnostics.md)).

## Admission, capacity, and provider contract

Published bundles enter qualification directly — the first scored replay window is the
only screen. Admission runs before the first claim in canonical finalized order: exact
copies of a prior `FAIL` under the same service digest inherit `FAIL`, and closed targets
exit as `expired` (`NO_DECISION`, hotkey preserved, `reason=target_unavailable:<target>`).
Crowns keep the commissioned baseline open.

| Decision | Effect |
|---|---|
| `admit` | Claims a qualification cohort within `max_active_qualifications` and `max_cohort_size` |
| `queue` | Retains work in canonical FIFO order and stops selection this pass |
| `hold` | Parks work when depth, age, or cohort limits require intervention |

`ArenaCandidateBinding` binds reservation, publication, and attempt count;
`ArenaQualificationRequest` and `ArenaQualificationWork` carry authoritative work.
`ArenaServiceProvider.build_qualification(request, state=None)` preserves claim order and
supplies the plan factory, executor, entropy, and deadline.

`B300ArenaServiceProvider` is the shared implementation (the `B300`/`b300_` prefix across
the provider, `b300_deployment`, and schema names is historical and serves H100/H200 lanes
too): commissioning seals only `B300DeclaredAuthorities` (`lane` and
`executor_policy_digest`), keeping executors and entropy private inside the GPU worker.

## Deployment composition

Materialize one sealed definition per worker and pass its output root as
`--commissioned-root` to the remote adapter (see [Commissioning a new arena](new-arena.md)):

```bash
python -m goldsplit.eval.b300_deployment materialize --out <COMMISSIONED_ROOT> ...
```

Materialization writes `deployment.json` (`goldsplit-b300-deployment-v4`),
`arena-service-manifest.json`, and `worker-readiness.json`. READY's `gpu.inventory`
describes the host; `lane.devices` must sit inside it with width `lane.tensor_parallel_size`.
One engine owns every lane GPU (`baseline_devices` is rejected; spare GPUs are never claimed).
All boots share one native publication store under the commissioned root.

| Sealed policy field | Effect |
|---|---|
| `resources.runtime` / `resources.prebuild` | Overrides OCI `cpu_millis`, `memory_bytes`, `pids_limit`, `nofile_limit`, `tmpfs_bytes`, `shm_bytes`, `cache_bytes`, `cache_inodes`, `stage_bytes`, `stage_inodes` |
| `resources.runtime.cpu_pins` | Maps each lane GPU to a vCPU list (first vCPU pins that GPU's SGLang/vLLM rank; rest join the lane pool). Boots on scheduler NUMA nodes before per-process pins apply; binds runtime digest |
| `resources.runtime.cpu_roles` | Requires `cpu_pins`; keyed by each engine's first GPU, assigns two non-scheduler vCPUs to the DP controller and frontend. Binds runtime digest |
| `qualification.policy.audit_control_delta_digests` | Sorted SHA-256 delta digests for registered wrong controls: runs Audit A even after speed failure, skips T, and grades on audit verdict (refused for unlisted deltas) |
| `qualification.policy.audit_max_new_tokens` | Overrides the 2-token eager Audit A output budget (raise for speculative-decoding arenas) |

Prove faithful, faster broken (or registered wrong), and infrastructure controls through
the production entrypoint. Hosts serving checkpoints from RAM reload them and reapply GPU
clock locks in a boot oneshot before the container runtime, then restart CPU pair units.
Retiring a pair archives its tree (excluding materialized slices and scratch) to the VM
over its pinned host key.

## Registry and CLI boundary

Run one `goldsplit chain-validate` process over the shared `intake.sqlite3` for intake
only — no CLI flag selects an arena. Bundles declare `competition.arena` in their
hash-bound manifest, resolved at publication.

Within one logical arena, queues, baselines, lineage, and recovery share one
`service_identity`. Commission disjoint SGLang or vLLM workers with identical model,
runtime, workload, incumbent, and execution policy, but distinct `owner`, READY,
registration, spool, evidence, and runtime paths:

- **Supervisor pool:** Run one `standing_cpu_supervisor` and relay per GPU worker
  (`enable_settlement=false`), plus one dedicated settlement supervisor
  (`enable_qualification=false`) so active evaluations never delay finalization. Configs
  carrying `enable_screen` or `enable_weights` are refused.
- **Concurrency bounds:** `max_active_qualifications` caps transactional claims (`8` for
  new TP1 commissions, `4` for wider TP or replayed 4-lease commissions). One worker holds
  at most one active job, one reservation holds at most one active lease, and a GPU belongs
  to one worker at a time. Recommission all workers together to change `service_identity`.
- **Completion and holds:** Completed jobs and authenticated terminal infrastructure
  `HOLD`s release the lane immediately. A terminal infrastructure `HOLD` releases economic
  priority while retaining evidence so later `PASS`es settle; `settlement_candidates`
  records `reward_eligible` once the completed arrival prefix reaches a `PASS`.

### Draining workers and reserving GPUs for inference

Maintain an explicit physical-GPU-to-worker map from READY and registration files. Spare
devices outside every worker's lane bindings can serve inference directly; evaluation
workers never expand into uncommissioned GPUs. To reclaim a commissioned allocation (1 GPU
for TP1, 4 GPUs for TP4) without aborting live work or editing the arena manifest:

```ini
# systemd unit settings for graceful qualification drain
KillMode=process
TimeoutStopSec=infinity
Restart=on-failure
```

1. **Drain the supervisor:** Stop the owning supervisor with `SIGTERM`/`SIGINT`
   (`systemctl --no-block stop UNIT`; disable to stay paused across reboot). It stops
   claiming new leases, finishes renewing and importing its active qualification, and exits.
2. **Stop transport after import:** Keep relay and pod service running until import
   finishes, then stop the relay and interrupt the idle pod service with `SIGINT` (its stop
   hook must refuse teardown while its owner holds an active lease).
3. **Verify idle and serve:** Confirm devices are idle before starting inference and keep
   the supervisor stopped for the entire serving window. Other disjoint workers continue
   unaffected.
4. **Resume in reverse order:** Stop inference, confirm devices are idle, then start pod
   service, relay, and supervisor in that order.

Never pause a worker by stopping only the relay or pod service — the supervisor would keep
claiming leases and strand work.

## Operating signals

Monitor queue depth/age, active leases, stage latency, verdicts, holds, `NO_DECISION`
rates, and reopen failures labeled by service digest, runtime/model, and lane. The relay
maintains `state/heartbeat.json` and mirrors verified SSH pod heartbeats to
`state/worker-heartbeat.json`. Adapter timeouts reap the adapter before cooldown allows a
fresh boot, retaining infrastructure diagnostics.

Next: [Qualification protocol](qualification.md).

## Source anchors

- [Arena service types and registry](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/arena_service.py)
- [B300 deployment materializer](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_deployment.py)
- [Qualification intake projection](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_intake.py)
- [End-to-end validator test](https://github.com/goldsplit-ai/goldsplit/blob/main/tests/test_validator_end_to_end.py)
