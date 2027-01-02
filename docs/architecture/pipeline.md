# Evaluation pipeline

Goldsplit separates local developer diagnostics from the production validator pipeline.
Commands like `scan`, `verify`, `check`, and `chain-*` check bundles locally
([Core concepts](../get-started/concepts.md), [CLI reference](../reference/cli.md#command-inventory)),
while only the finalized path below creates qualification, crown, settlement, and weight authority.

```mermaid
flowchart TD
    A["1. Finalized timelock reveal<br/>and .sealed HTTPS fetch"] --> B["2. Immutable publication<br/>and copy check"]
    B --> C["3. Arena and target resolution"]
    C --> D["4. Qualification queue<br/>and first-claim admission"]
    D -->|"loser copy / pruning fail"| F["Terminal FAIL"]
    D -->|"target unavailable"| P["Parked (hotkey unspent)"]
    D -->|"claimed cohort"| Q["5. Policy 24/25 speed,<br/>Audit A, and Pristine T"]
    Q -->|"FAIL"| F
    Q -->|"NO_DECISION"| N["NO_DECISION / retry or hold"]
    Q -->|"complete audited PASS"| S["6. Transactional settlement<br/>(baseline stays open)"]
    S -->|"selected winner"| W["7. Decoupled weight offer<br/>and Ingot split"]
    S -->|"not selected / stale"| H["Held (no stack change)"]
    W -. "external authorities" .-> I["8. Integration, release, serving"]
```

## 1. Finalized intake and sealed fetch

Submissions enter through native timelock commit-reveal; finalized chain order sets
priority in single-writer SQLite (`FinalizedIntakeStore`), never network arrival order.

- **Input:** Finalized reveals read by `chain-validate` (intake-only, with no wallet,
  arena injection, or settlement).
- **Gate:** Per-hotkey intake bounds, hardened HTTPS fetch into bounded validator
  storage, and X25519 `.sealed` decryption without altering the committed bundle hash.
- **Output:** Private fetched archive ready for verification
  ([Finalized intake loop](../validator-guide/chain-loop.md),
  [Evidence authority](../security/evidence.md)).

## 2. Immutable publication and copy check

Intake verifies archive integrity and fingerprints submitted deltas before any worker can
read them.

- **Input:** Decrypted archive and finalized commitment hash.
- **Gate:** Deterministic bundle hash verification plus copy fingerprinting against prior
  miner submissions and validator-reference bundles.
- **Output:** Hash-addressed immutable worker namespace reopened before every
  qualification launch; candidate workers never fetch miner URLs directly
  ([Anti-copy and attribution](../security/anti-copy.md),
  [OCI isolation](../security/isolation.md)).

## 3. Target resolution

Each commissioned arena runs as a closed `ArenaService` binding runtime, engine image,
model, topology, workload cells, queue bounds, and policy digests.

- **Input:** Published `manifest.toml` declaring one registered target in the
  [target catalog](../reference/target-catalog.md) (`forward_pass`, `prefix_cache`,
  `engine`, `engine_weights`, `engine_files`).
- **Gate:** Addresses outside declared roots, overlapping nodes, or unadmitted features
  fail closed.
- **Output:** Target-bound reservation queued for the arena
  ([Arena service](../validator-guide/arena-service.md)).

## 4. Qualification queue and admission

Published reservations wait in finalized order inside the arena queue bounded by
registered queue depth, age, active qualifications, and cohort size. First-claim admission
runs before any GPU lease is granted:

- exact byte copies of a prior `FAIL` under the same arena inherit that `FAIL` (`PASS`
  verdicts are never replayed);
- closed targets—or scheduler-only `engine` / `engine_weights` bundles with no audited
  slot on a stock baseline—park as `target_unavailable` without spending the hotkey;
- when `pruning_review_root` is configured, the operator's source review verdict must
  exist before claim (`routed_expert_pruning` or `repackaged_upstream_pr` fails
  pre-lease, and for an `engine_files` entry `drops_experts_or_layers`,
  `games_the_measurement` or `repackaged_upstream_pr`).

Crowns keep the commissioned baseline open to later commitments. Infrastructure errors
release the lease without consuming a qualification attempt; three consecutive
infrastructure releases hold the row rather than converting it into a loss. See
[Standing CPU supervisor](../validator-guide/chain-loop.md#standing-cpu-supervisor).

## 5. Policy 24/25 speed, Audit A, and Pristine T

Production version-3 qualification splits compilation from timed execution inside isolated
OCI containers.

- **Prebuild:** A disposable, GPU-free, no-egress OCI compiles native extensions and emits
  a sealed native publication.
- **Timed execution:** A runtime OCI mounts that publication read-only and gives one
  engine (Policy 24) or prefill/decode pair (Policy 25) the whole commissioned lane at a
  time; policies below 24 are refused.
- **Speed comparison:** Up to 2 fresh candidate boots are graded against 1 retained stock
  reference pair (2 boots) on API-priced revenue rate and latency gates.

| Arm | Stack | Timed? | Role |
|---|---|---:|---|
| **B** | Frozen commissioned baseline | Yes | Retained stock reference (1 pair / 2 boots) and stock-drift controls |
| **C** | Baseline or commissioned parent + candidate target delta | Yes | Candidate boots (up to 2), captured-graph coverage, sealed trajectory |
| **A** | Candidate in fresh eager lifetime | No | Sampled slot audit (or cache content audit) graded Torch-free on the host |
| **T** | Pristine candidate-free reference | No | Teacher-forced semantic quality over sealed trajectories (8 metrics) |

Audit A and Pristine T run only after speed passes (registered control deltas still run A
after speed non-PASS, never T), producing a three-way verdict:

- **`PASS` (`qualified`):** Clears speed, captured-graph coverage, Audit A, and Pristine T.
- **`FAIL`:** Attributable candidate defect under valid authority.
- **`NO_DECISION`:** Infrastructure, reference, or incomplete-evidence failure—never
  converted into a candidate loss
  ([Qualification protocol](../validator-guide/qualification.md#gates-and-three-way-decisions),
  [Speed and service scoring](../validator-guide/scoring.md),
  [Audit and pristine quality](../validator-guide/fidelity.md)).

## 6. Transactional settlement

One complete audited `PASS` produces a `SettlementCandidate`; there is no automatic second
replay.

- **Input:** Retained evidence reopened from disk and verified against authority and
  active lineage or parent bindings.
- **Gate:** Leases one same-authority cohort and selects at most one winner across
  comparable rows; non-selected rows become `conflict_lost`, `incumbent_advanced`,
  `lost_potential`, or `stale_incumbent`.
- **Output:** Atomic evaluation-stack transition for the winner while leaving the
  commissioned baseline open
  ([Settlement and weights](../validator-guide/settlement-and-weights.md)).

## 7. Decoupled weight offer and Ingot split

Weight calculation and chain signing run as separate processes that never share wallets or
databases.

- **Payability gate:** A qualified `PASS` becomes payable only when it beats the best
  prior rewarded `PASS` (or stock) by the configured reward margin.
- **Offer push:** Eval-side `weight_offer_service` projects active claims—standalone,
  static multi-arena allocation, or Joint Ingot—and pushes HMAC-signed offers to
  `serve-weights`.
- **Chain commit:** Wallet-holding `follow-weights` signers submit extrinsics using their
  own journal DB and confirm on block inclusion
  ([Joint Ingot offers](../validator-guide/settlement-and-weights.md#joint-ingot-offers),
  [Emissions policy](../reference/emissions-policy.md)).

## 8. External integration and release

A settled crown updates only the arena's `EvaluationStackManifest`. Turning crowned code
into maintained source, a signed release, and a served binary happens outside this
repository; see
[Crown and ship are different decisions](product-model.md#crown-and-ship-are-different-decisions).

## Reopenable handoff artifacts

Every production transition must be reopenable from retained artifacts rather than console
logs: finalized commitment and immutable publication; arena, catalog, and candidate
binding; lane identity, `ResidentSpeedWitness`, Audit A receipts, and Pristine T evidence;
transactional settlement event and stack digest; and signed weight offers with journaled
publication chronology.

## Source map

- [`chain/intake.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py), [`chain/validator_loop.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/validator_loop.py) — finalized intake and SQLite authority store
- [`chain/fetch.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/fetch.py), [`chain/bundle_privacy.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/bundle_privacy.py), [`bundle_hash.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/bundle_hash.py) — hardened `.sealed` fetch, hashing, and publication
- [`arena_service.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/arena_service.py), [`target_catalog.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/target_catalog.py), [`chain/arena_state.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/arena_state.py), [`chain/pruning_review.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/pruning_review.py) — resolution, queue admission, duplicate replay, and pruning review
- [`eval/qualification.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification.py), [`eval/qualification_runner.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_runner.py), [`eval/resident_audit_authority.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/resident_audit_authority.py), [`audit_gate.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit_gate.py) — Policy 24/25 speed, Audit A, and Pristine T
- [`settlement.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/settlement.py), [`chain/weight_offer_service.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_offer_service.py), [`chain/ingot.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/ingot.py), [`chain/weights.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weights.py) — transactional settlement, weight offers, Joint Ingot, and journaled publication
