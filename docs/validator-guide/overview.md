# Validator and operator guide

Run Goldsplit's decoupled validator stack to ingest finalized chain reveals, qualify
bundles on isolated SGLang or vLLM GPU lanes, settle target ownership, and publish
Bittensor weights. Integration, release signing, and serving remain separate authorities
outside this repository; see
[Crown and ship are different decisions](../architecture/product-model.md#crown-and-ship-are-different-decisions).

## Production topology

Each authority runs in its own process with isolated credentials. `intake.sqlite3` is the
exclusive single-writer join point for intake, qualification, settlement, and weight-offer
projection; chain signing runs in a separate `follow-weights` process with its own
`--journal-db`.

```mermaid
flowchart LR
    Chain["Finalized chain +<br/>Miner HTTPS"] --> Intake["chain-validate<br/>(intake only, no wallet)"]
    Intake --> Store["intake.sqlite3 +<br/>Immutable publications"]
    Store --> Sup["standing_cpu_supervisor<br/>(per-worker qual + 1 settlement)"]
    Sup --> GPU["Remote GPU workers<br/>(SGLang or vLLM: TP1 x8 / multi-GPU)"]
    GPU --> Store
    Store --> Offer["weight_offer_service<br/>(single / multi-arena / Ingot)"]
    Offer --> Gateway["serve-weights<br/>(HMAC HTTP + object store)"]
    Gateway --> Follow["follow-weights<br/>(own --journal-db signer)"]
    Follow --> Chain
    Store -. "online backup" .-> Snap["chain-snapshot<br/>(private recovery mirror)"]
```

`weight_reveal_monitor` observes chain reveals, activation status, and dashboard state
without wallet access.

## Roles and operator surfaces

| Role | Command / entrypoint | Owns | Isolation boundary |
|---|---|---|---|
| Finalized intake | `goldsplit chain-validate` | Finalized cursor, canonical priority reservations, HTTPS fetch + X25519 decrypt, immutable publication, copy reconciliation | No wallet, no `ArenaService`, no settlement; retries brief SQLite lock holds |
| Qualification supervisor | `python -m goldsplit.chain.standing_cpu_supervisor --config <JSON>` (`enable_settlement=false`) | Admission, FIFO lease claim, pinned-SSH durable spool dispatch, same-request restart recovery (one supervisor per GPU worker) | No chain signer; remote-only proxy fails closed locally |
| Settlement supervisor | `python -m goldsplit.chain.standing_cpu_supervisor --config <JSON>` (`enable_qualification=false`) | Reopens audited `PASS` evidence, commits target/stack transitions in one SQLite transaction | Clocked by finalized `settlement_network`; never opens a wallet |
| Remote GPU worker | `b300_remote_worker_adapter --serve` + CPU relay (`remote_worker_service.py`) | Policy 24 (single engine) or 25 (PD pair) replay speed, eager Audit A, candidate-free Pristine T under OCI isolation | Receives immutable publications only; no wallet or intake DB |
| Weight-offer producer | `python -m goldsplit.chain.weight_offer_service --config <JSON>` | Projects single-store, static multi-arena, or Joint Ingot offers every `max(1, refresh_blocks // 2)` blocks; HMAC PUTs to gateway | Never signs extrinsics; atomic `.rewards.json` checkpoint in standalone mode |
| Weight gateway | `goldsplit serve-weights` (+ `mint-weight-gateway`, `mint-push-credentials`) | Verifies HMAC PUTs, stores current offer in object store (`s3`/`minio`/`hippius`/`local`), serves permit-gated `/v1/current-weights` | Cheap object-backed HTTP layer; never opens `intake.sqlite3` |
| Weight signer | `goldsplit follow-weights --journal-db <DB>` | Polls gateway, signs hotkey extrinsics, confirms on `block_inclusion`; optional `--require-ingot` enforces live joint offers | Holds validator hotkey only; never opens `intake.sqlite3` |
| Reveal monitor | `python -m goldsplit.chain.weight_reveal_monitor` | Tracks weight reveals, activation, and dashboard state | Read-only, wallet-free |
| Recovery mirror | `goldsplit chain-snapshot` / `chain-snapshot-verify` | Online SQLite backup, redacted audit journal, DB-referenced publications/evidence, explicit sealed inputs | Private off-pod mirror; restores into a fresh staging root, never live state |
| Legacy direct signer | `goldsplit set-weights` | Single-host direct signing and `--burn-to-subnet-owner` / `--burn-hotkey` bootstrap before the first crown | Requires exclusive `intake.sqlite3` window; superseded by split-role weights |

Use `compat`, `chain-compat`, `chain-status`, `chain-reservation-status`,
`chain-miner-report`, and `model-provision` for compatibility, diagnostics, and checkpoint
sealing. Contributor tools (`scan`, `verify`, `check`) are local checks only; validator
qualification decides speed and quality.

## Durable state and failure ownership

`FinalizedIntakeStore` binds `intake.sqlite3` to one `(genesis_hash, netuid)` scope in WAL
mode with full synchronous writes and an exclusive filesystem lock. Immutable publications
and retained qualification evidence are consensus dependencies — deleting them breaks
reopening and reward projection.

| Failure class | Economic treatment | Operator action |
|---|---|---|
| Invalid payload, hotkey already evaluated, unsafe archive, hash mismatch, attributable qualification fault | Candidate `FAIL` | Retain reason and evidence; never auto-retry |
| DNS/TLS/storage fault, controller crash, baseline drift, missing evidence authority, pod/transport outage | `NO_DECISION`, bounded retry, or `held` | Repair infrastructure; use bounded retry or `chain-release-hold` |
| Queue depth/age or cohort limit exceeded | Queue within bounds, else `held` | Add capacity or review bounds; never reorder finalized arrival |
| Commissioned incumbent differs from durable stack, or settlement journal head changed | Refused before GPU work / aborted with no partial commit | Recommission from the crowned stack or re-plan from current authority |
| Weight readback missing or divergent | Publication `held` (auto-releases if chain never saw the attempt) | Preserve signer journal, audit chain state, release explicitly after review |

## Next steps

<div class="grid cards" markdown>

-   **Start a validator host**

    Verify contracts, runtime seams, `0700` storage, intake, snapshots, and split-role weights.

    [Deployment readiness](first-hour.md)

-   **Commission an arena**

    Bind SGLang or vLLM workers, TP1/multi-GPU pools, GPU reservations, and off-chain twin proofs.

    [Arena service](arena-service.md) · [Commission a new arena](new-arena.md)

-   **Operate intake & qualification**

    Run `chain-validate`, `standing_cpu_supervisor`, reservation diagnostics, and Policy 24/25 + A + T.

    [Finalized intake loop](chain-loop.md) · [Qualification protocol](qualification.md)

-   **Settle & publish weights**

    Configure `weight_offer_service`, `serve-weights`, `follow-weights`, Joint Ingot offers, and testnet drills.

    [Settlement and weights](settlement-and-weights.md) · [Testnet runbook](testnet.md)

</div>

## Source anchors

- [Finalized validator loop](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/validator_loop.py)
- [SQLite intake authority](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py)
- [Standing CPU supervisor](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/standing_cpu_supervisor.py)
- [Weight-offer producer](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_offer_service.py)
- [Arena service contract](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/arena_service.py)
- [Settlement planner](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/settlement.py)
