# Evidence and replay

Goldsplit retains typed, content-addressed qualification attempts and referenced
artifacts instead of trusting summary scores or raw logs. Full causal regrade requires
three authorities together: SQLite (`FinalizedIntakeStore`), the content-addressed
evidence store, and deployment-owned regrade context (`CausalQualificationInput`).

```mermaid
flowchart LR
    DB["SQLite state transition<br/>ordered refs + statuses"]
    ES["Evidence store<br/>attempt + referenced bytes"]
    PA["Private expected input<br/>plan + provider + graph/calibration refs"]
    RG["Causal regrader<br/>expected input + authenticated products"]
    OUT["Reconstructed verdict<br/>PASS / FAIL / NO_DECISION"]

    DB -->|"recorded identities + disposition"| RG
    ES -->|"authenticated artifacts"| RG
    PA -->|"reconstructed CausalQualificationInput"| RG
    RG --> OUT
    OUT -. "must match retained transition" .-> DB
```

## Three-part authority

| Authority | Role and bounds |
|---|---|
| SQLite (`FinalizedIntakeStore`) | Transactional order and state machine: chain cursor, reservations, immutable publications, copy dispositions, qualification outcomes, leases, stacks, reward claims, and weight projections/journals. |
| Evidence store (`EvidenceArtifactRef`) | Content-addressed semantic bytes binding domain, SHA-256, exact length, media type, and schema. Requires owner-only canonical root, single-linked read-only files, no symlinks, fsync, and stable reopen digest (64 MiB default; 1 GiB ceiling). |
| External regrade context | `reopen_causal_qualification(..., expected=...)` requires the reconstructed `CausalQualificationInput` (prepared plan, candidate/T authorities, calibration/graph refs, resource policy, commitment), which is not embedded in SQLite or `QualificationAuthorityManifest`. |

Settlement recovery is narrower than full causal regrade: it authenticates retained
attempt bytes, verifies the audited `PASS`, and commits the stack transition without
re-running the causal grader.

## Evidence chain

| Stage | Retained identity and evidence |
|---|---|
| Intake | Finalized block/event order, payload, committed `content_hash`, reservation, immutable worker publication |
| Stack construction | Target catalog, contribution ref, incumbent/candidate manifests, materialized trees, marginal arm plans |
| Arena | Service manifest, capacity decision, candidate binding (reservation, publication, qualification attempt) |
| Launch | Runtime preflight, model mount/receipt digests, native publication, hardware/resource/seccomp identity |
| Execution | Policy 24 (single-engine) or Policy 25 (PD pair) `ResidentSpeedWitness` turn records per boot, retained stock reference (`goldsplit.qualification.stock-reference.v1`), physical lane, and complete per-rank execution coverage (witnesses `<24` are refused) |
| Slot audit | Bounded eager/untimed candidate facts, exact slot × rank/process coverage, canonical decimal receipts, and Torch-free host grade (`audit_gate.py`) |
| Graph | Member, variant, shape, capture, and replay observations |
| Selection | Pre-execution commitment, post-commit entropy, secret reveal (kept private), selected prompts, sealed trajectory digest |
| Reference (Pristine T) | Candidate-free T session/request/frame identities (`ORQ4`/`ORQ5` request frames, `ORE3` response frames carrying canonical per-role input token IDs verified by count and digest) plus referenced raw quality artifact |
| Calibration | Raw control evidence, context, frozen thresholds, and metric policy |
| Qualification | Regraded candidate report and complete cohort attempt |
| Settlement | Candidate, evidence refs, hash-chained event plan, atomic stack transition |
| Weights | Exact retained projection plus journal status, blocks, `last_update`, and reason |

## Audit authority, diagnostics, and child reaping

- **Registered slot audit (`audit.py` / `audit_gate.py`):** Sampled comparison facts run
  in a separate eager, untimed candidate role and are graded Torch-free on the host.
  `PASS` requires exact slot × rank/process coverage; malformed, duplicate, unexpected,
  or short coverage is `NO_DECISION` ([Audit outcomes](../validator-guide/fidelity.md#audit-outcomes)).
  Speed exits attach an audit witness only for listed `audit_control_delta_digests` under
  the calibration-observation domain; terminal speed exits with an audit witness (or
  observation exits without one) fail reopen.
- **Failed node-audit windows (`GOLDSPLIT-AUDIT-WINDOW`):** Emitted into retained worker
  logs with node, tensor position, rank, window, timestamp, call counts, tolerance, noise
  metrics, and row errors (including pooled calls). Capped at 4,096 rows per window and
  1 MiB per worker (`rows_omitted` and `GOLDSPLIT-AUDIT-DIAGNOSTICS-LIMIT` mark
  truncation). The audit receipt remains the verdict authority.
- **Bounded log streams:** Prebuild and runtime stdout/stderr attach to the downloadable
  worker log with an explicit truncation flag; operators retain host/VM logs separately.
- **Child-process failure attribution (`engine_worker.py`):** On SGLang, fatal child
  `SIGQUIT` unwinds through the rank-receipt reporter (at launch and after running-phase
  signal-handler installation) before teardown. On vLLM, teardown reaps `EngineCore` and
  TP workers directly by PID. Only a candidate-owned failure receipt attributes candidate
  `FAIL`; missing receipts or generic exits remain `NO_DECISION`. An `engine_files` entry
  writes no receipts, and it is charged when one of
  [its own servers exits](../validator-guide/engine-files.md#whose-failure-it-is).

## Regrading and failure treatment

Full regrade works strictly from identities: (1) reopen reservation, publication, target
catalog, stack, launch, model, and native identities; (2) authenticate every artifact by
domain, schema, size, and digest; (3) validate Policy 24/25 boot schedule, turn records,
host timing, and graph coverage under frozen calibration; (4) verify eager slot audit
coverage and Torch-free grade, selection entropy/trajectory binding, and candidate-free T
quality; (5) reopen settlement and reward claims before projecting weights.

### Reopening a disputed speed pass

1. Locate the settlement candidate and its retained qualification attempt in SQLite.
2. Regrade the exact Policy 24/25 boot schedule, reference and candidate turn records,
   stopping point, and frozen calibration.
3. Reverify eager slot audit, post-commit selection, candidate-free pristine T, and the
   live target transition. Each bundle requires one complete audited `PASS`; dashboard
   rounding and worker logs never replace the retained schema artifacts.

| Condition | Verdict / action |
|---|---|
| Complete valid authority proves candidate runtime, audit, speed, or quality fault | Candidate `FAIL` |
| Artifact digest, length, domain, media type, or schema mismatch | Authentication failure (`NO_DECISION`; do not consume) |
| Artifact belongs to another arena, stack, or attempt | Context mismatch (`NO_DECISION`) |
| Missing/incomplete witness, malformed/duplicate/short audit coverage, or generic worker crash | `NO_DECISION` (never candidate `FAIL` or `PASS`) |
| Regraded verdict differs from stored transition | Stop downstream transitions; preserve both products and investigate |
| Active crown's evidence missing or deleted | Hold weight projection; never treat deletion as retirement |

## Snapshots, retention, and scope limits

Use `goldsplit chain-snapshot` and `goldsplit chain-snapshot-verify` for off-pod recovery
(flags and restore drills in [CLI reference](../reference/cli.md)). Snapshots combine
SQLite's online backup with digest-addressed blobs for referenced publications,
`settlement_qualifications`, optional `--sealed-input` roots, and the redacted chain
journal—excluding models, OCI images, caches, wallets, and unredacted logs. Because
snapshots have no client-side encryption, private bucket policy and encryption remain
mandatory.

Retention clocks are type-specific: unresolved intake rows expire against finalized
block-height SLAs, leases recycle on expiry, and operators may invoke typed `expire` or
`chain-release-hold` transitions. The redacted chain journal records chronology, content
digests, and bounded fault classes while omitting URLs, hotkeys, exceptions, and
candidate bytes.

??? note "Explicit scope limits"

    - Content addressing proves byte integrity, not semantic correctness or policy quality.
    - Weight publication journals record status and chronology, not serialized live
      readback vectors or post-read metagraph snapshots.
    - Sampled audit authority applies only to its exact registered plan and eager role;
      it cannot be transplanted across plans or runtimes.
    - Local retention provides no cross-validator consensus and cannot defend against a
      malicious DBA or host root.

## Source anchors

- [Evidence store](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/evidence_store.py)
- [Calibration evidence](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/calibration.py)
- [Qualification model](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification.py)
- [Qualification runner and regrade](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_runner.py)
- [Slot audit](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit.py) and [Torch-free audit gate](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit_gate.py)
- [Isolated engine worker](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/engine_worker.py)
- [SQLite authority](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py)
- [Redacted chain journal](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/audit_log.py)
- [Private snapshots](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/archive.py)
