# Isolation

Production Goldsplit contains every candidate inside validator-owned, no-egress OCI
lifetimes managed by an external trusted controller—not via AST scanning or in-process
Python guards. Containment enforces two directions: keeping hostile candidate code inside
ephemeral containers, and keeping roles, clocks, workloads, quality authority, and chain
keys strictly host-owned.

## Stage separation

```mermaid
sequenceDiagram
    participant H as Trusted controller
    participant P as Native prebuild OCI
    participant L as Commissioned TP lane
    participant A as Eager audit role
    participant T as Pristine reference OCI

    H->>P: Read-only engine tree + lease-scoped staging
    P-->>H: Sealed native publication + inventory
    H->>L: Reuse or measure the stock reference boots (B)
    H->>L: Fresh candidate boots replay C
    L-->>H: Candidate turn records + sealed trajectory
    H->>H: On PASS, take the selected stock-drift controls from the stored reference
    H->>H: Prove the speed lane quiescent
    H->>A: Run registered eager, untimed audit
    A-->>H: Sampled slot × rank evidence
    H->>H: Destroy candidate lifetimes and prove cleanup
    H->>T: Candidate-free reference request
    T-->>H: Untimed quality evidence
    H->>H: Regrade and persist verdict
```

Hosted bytes enter validator-owned private storage first (after TLS, archive, decryption,
and `content_hash` validation), then materialize into a namespace-rewritten,
content-addressed engine tree. No artifact flows from prebuild to runtime without host
publication, inventory, and reopen checks, and candidate speed lifetimes are destroyed
before candidate-free pristine T scores quality.

On a single-engine lane (Policy 24), one engine owns the physical lane at a time with a
fresh process per boot. On a prefill/decode lane (Policy 25), eager Audit A runs on the
prefill GPUs while pristine T runs in its own container on the decode GPUs; audit
contention can deny `PASS`, but cannot reach T's memory.

## Prebuild vs runtime OCI controls

| Control | Native prebuild OCI | GPU runtime & pristine T OCI |
|---|---|---|
| Image & root FS | Digest-pinned local image; read-only root | Digest-pinned local image; disposable writable overlay accepted only when `GOLDSPLIT_CONTROLLER_ENGINE_WORKER_SHA256` matches installed bytes |
| Network & IPC | `network=none`, `ipc=none`, no healthcheck/logs | `network=none`, private IPC, fixed `--shm-size`, offline HF/Transformers env, no healthcheck/logs |
| Privileges & limits | `cap-drop=ALL`, `no-new-privileges`, reviewed seccomp, non-root UID/GID, CPU/memory/PID caps | Same non-root/seccomp/capability drops plus nofile/core caps and isolated Python (`-I`) flags |
| Read-only mounts | Materialized engine tree only | Sealed model (`/goldsplit/input/model`), engine tree (`/goldsplit/engine-tree`), reopened native artifacts (`/goldsplit/native-artifacts`), `oci_site` bootstrap, and SHA-256-sealed policy binds (`oci_worker_policy.py`) |
| Writable storage | Lease-scoped staging mount + private `noexec /tmp` | Private `exec /tmp` (for JIT compiles) + lease-scoped `/goldsplit/runtime-cache` tmpfs (verified writable/executable before engine start) |
| GPU & host exposure | No GPU, model, wallet, home, or Docker socket | Bound launch GPUs only; pairwise-disjoint mounts; no controller source, wallet, or Docker socket |
| Workload boundary | Parses candidate as data; invokes only registered rebuild patchers (`build_cuda_ext.py`) | Candidate boots execute bound slots; pristine T mounts a candidate-free tree and control-only native publication |

**Dynamic read-only policy binds (`oci_worker_policy.py`):** Every runtime container
bind-mounts `engine_worker.py` read-only with its digest in
`GOLDSPLIT_CONTROLLER_ENGINE_WORKER_SHA256`. When the native PD router is active, the
controller also binds `pd_engine.py` and `oci_engine_options.py`; when a bundle claims an
MTP draft layer, it binds `integrations/sglang_nodes.py` as well—each verified by SHA-256
before engine construction.

**Warm runtime cache seeding (`oci_backend.py`):** Fresh leases mount an empty
`/goldsplit/runtime-cache` tmpfs that the controller can pre-seed from a
validator-provisioned directory. A seed containing `plan/` installs read-only under
`HOME/.cache/minfer/fmha_sm100` (preventing concurrent TP-rank `.so` compile races); a
multi-family seed (`cuda`, `flashinfer`, `triton`, `torchinductor`, `torch-extensions`,
`sglang`, `huggingface`, `xdg`, `home`) installs writable so cache misses compile beside
warm content-addressed entries.

## Process roles and static scanning

- **SGLang process gate (`sglang_scheduler_gate.py`):** `.pth` bootstrap arms
  pass-through hooks in spawned children, but candidate modules load only at
  `run_scheduler_process`. Detokenizer and manager children never import candidate code,
  and active receipts must match the exact expected TP scheduler rank count.
- **vLLM V1 process roles (`vllm_plugin.py`):** Exporting `VLLM_PLUGINS=goldsplit` runs
  `register()` in the driver, `VLLM::EngineCore`, and every `VLLM::Worker_TP*`
  (`VllmWorker-*`). `_load_bundle_for_role` splits candidate imports by role: model-node
  slots load only in TP workers (`BaseModelLoader.load_model`), while `tree_cache`,
  `queue_order`, and `batch_policy` load only in `VLLM::EngineCore`
  (`SchedulerConfig.get_scheduler_cls`).
- **Defense-in-depth static scan:** Python AST scanning covers every `.py` file while
  rejecting symlinks, binaries, and `.patch`/`.diff` files. `cutlass.cute.compile(...)`
  is admitted only through a single plain absolute `cutlass.cute` import alias with no
  string/bytes arguments, shadowing, or `builtins` import (`dsl_jit_policy.py`). Declared
  `.cu`/`.cuh` files use the isolated build tier rather than Python AST scanning. An
  [`engine_files` entry](../miner-guide/engine-files.md) is not scanned. Intake reads its
  files as text without importing them, and only its container limits what they do.

## Host authority, leases, and failure behavior

The outer controller owns launch and role identities, prompt batches, token budgets,
deadlines, session framing, device-state receipts, host clocks, audit regrading, and
teardown. Every container and resource set carries a durable lease record and exact
labels: cleanup verifies ownership, recovers stale leases on startup, and waits up to
five minutes for Docker's destroy event on pending multi-GPU removals. Unproven cleanup
or device quiescence yields `NO_DECISION`, never `PASS` or `FAIL`.

| Failure | Security interpretation | Qualification action |
|---|---|---|
| Prebuild requests GPU, network, model, or extra mount | Policy violation or malformed launch | Reject before container creation |
| Native publication inventory changes before reopen | Tampering or unstable build output | Reopen fails; runtime never receives artifacts |
| Candidate misses deadline or hits resource cap | Hostile/buggy candidate or host pressure | Teardown under attribution/retry policy; infra ambiguity -> `NO_DECISION` |
| Malformed or oversized worker protocol frame | Hostile protocol output | Bound/reject frame and destroy session |
| Single collective rank fails | Peers may hold partial collective state | Abort complete candidate engine; never rank-local fallback |
| Pristine T sees candidate contribution or artifact | Compromised quality authority | Reject T; emit no quality verdict |
| Container disappears before ownership/absence proof | Lifecycle race or external interference | `NO_DECISION`; reconcile leases and inspect host |
| GPU stays busy or cannot prove quiescence | Residual process or driver hang | Drain/reset device or host before reuse |

## Operator requirements

- Pin OCI images by digest and pass local runtime preflight before commissioning.
- Keep Docker/container-runtime sockets and host root outside candidate reach.
- Run hostile GPU candidates on dedicated evaluator hosts or equivalent isolation domains.
- Patch host kernel, container runtime, GPU driver, and firmware on a tracked cadence.
- Monitor stale leases, device-drain failures, OOMs, timeouts, and host resets.
- Keep model, evidence, SQLite, and wallet roots pairwise disjoint with enforced ownership.
- Treat any seccomp, mount, image, or resource-policy edit as a new arena identity and
  recalibration trigger.

??? note "Incident response and residual limits"

    **On containment violation or ambiguous residue:** (1) stop scheduling on the
    affected lease, GPUs, and host; (2) retain host launch identity, bounded protocol
    frames, device receipts, lease records, and teardown errors; (3) record
    `NO_DECISION` unless complete authority proves a candidate fault; (4) reconcile exact
    lease labels without broad container deletion; (5) drain/reset devices and prove
    quiescence before reuse; (6) rotate any credential potentially exposed by
    misconfiguration; (7) requalify under a new identity after policy or image changes.

    **Limits:** OCI containment is not a formal security proof. GPU drivers, firmware,
    DMA/IOMMU configuration, container runtime, and host root remain trusted; severe GPU
    hangs may require a host reset. See [Threat model](threat-model.md) and
    [Evidence and replay](evidence.md).

## Source anchors

- [Engine launch identities](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/engine_launch.py)
- [OCI prebuild](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_prebuild.py)
- [OCI process leases](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_process.py)
- [OCI runtime backend](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_backend.py)
- [Dynamic worker policy binds](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_worker_policy.py)
- [Reference session](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_reference_session.py)
- [SGLang scheduler load gate](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_scheduler_gate.py)
- [vLLM V1 plugin](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py)
