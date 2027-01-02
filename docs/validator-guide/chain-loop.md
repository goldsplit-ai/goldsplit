# The finalized chain loop

`goldsplit chain-validate` runs finalized **intake only**: it reads canonical reveal
order, fetches and decrypts submitted archives over HTTPS, fingerprints deltas, publishes
immutable worker trees, and reconciles copies into single-writer `intake.sqlite3`. It
opens no wallet, accepts no `ArenaService` injection, and never runs qualification or
settlement — those belong to the [standing CPU supervisor](#standing-cpu-supervisor).

```bash
goldsplit chain-validate \
  --netuid <NETUID> --network <WSS_ENDPOINT> \
  --intake-db chain_intake/intake.sqlite3 \
  --private-root chain_intake/private \
  --publication-root chain_intake/worker \
  --audit-log chain_intake/chain-audit.jsonl --once
```

Remove `--once` for daemon mode (`--interval` sets pass cadence). Run intake under the
arena image's Python minor version because admission parses bundle source with that
interpreter.

## One pass and storage boundaries

`run_pass(...)` opens `FinalizedIntakeStore` against `(genesis_hash, netuid)` — retrying
brief exclusive-lock collisions from peer controllers (`8 x 0.25s`) before raising — and
executes seven stages:

1. **Read finalized history** past the durable cursor in canonical
   `(block, event_index, event_subindex, hotkey, content_hash)` order. However far the
   cursor is behind, the walk stops at it and never reads older reveal storage.
2. **Reserve before transport** so slow hosting cannot reorder priority, applying
   `IntakePolicy.max_evaluated_per_hotkey` (`1`) and expiring stale queued rows.
3. **Fetch and decrypt privately** into the owner-private `0700` fetch tree (never mounted
   directly into workers).
4. **Classify and fingerprint** the submitted delta via the component parser (never the
   incumbent stack).
5. **Publish immutably** into a read-only, content-addressed worker carrier and
   independently reopen its committed hash.
6. **Reconcile copies** idempotently in finalized order across both prior miner
   submissions (`reconcile_copies`) and validator references
   (`reconcile_reference_copies`, recording `validator_reference:<ref>`).
7. **Append redacted audit JSONL** (`--audit-log`), omitting URLs, hotkeys, candidate
   bytes, raw exceptions, and secrets. SQLite remains authoritative if audit append fails.

In daemon mode, `run_validator` catches pass exceptions, backs off up to `6x` interval,
resets on success, and exits after 10 consecutive failures without rolling back
already-committed rows.

### HTTPS intake limits and X25519 decryption

Configure `GOLDSPLIT_BUNDLE_DECRYPTION_KEY` to an owner-owned mode-`0600` file holding a
32-byte X25519 private key (64 hex chars) on both intake and the dashboard before
advertising its public key, and back it up privately. Missing key provisioning records
`transport_retry` (not miner `FAIL`); plaintext archives from older clients remain
readable.

| Boundary | Enforced limit |
|---|---|
| Chain payload & transport | Canonical JSON `<= 1024` UTF-8 bytes; HTTPS + TLS >= 1.2 only; globally routable DNS + SNI/hostname checks on every hop (`<= 5` redirects); bounded transfer deadline (`file://` test helpers only; HTTP rejected) |
| Archive size & structure | Raw gzip/tar preflight before `tarfile` materialization: `64 MiB` download, `256 MiB` extracted, `4096` members, `16 MiB`/file, `8 MiB`/inspectable source, `32 MiB` aggregate inspectable |
| Tar headers & safety | `64 KiB` per PAX/GNU extension header, `1 MiB` aggregate extension payload; zero symlinks, hardlinks, special files, duplicate paths, or traversal |

## Reservation state machine and policy bounds

```mermaid
stateDiagram-v2
    [*] --> reserved
    [*] --> deferred: pending queue full (256)
    deferred --> reserved: FIFO capacity opens
    reserved --> fetching
    fetching --> transport_retry: transient fetch / storage fault
    transport_retry --> fetching: bounded retry
    fetching --> published: hash + manifest + publication pass
    published --> qualifying: first claim admits
    qualifying --> qualified: complete audited PASS
    qualifying --> published: primary NO_DECISION requeue
    qualifying --> no_decision: terminal NO_DECISION (no retry plan)
    reserved --> failed
    fetching --> failed
    published --> failed
    qualifying --> failed
    published --> held
    qualifying --> held
    held --> published: reviewed release (with publication)
    no_decision --> published: reviewed release
    published --> expired: target_unavailable or SLA expiry
    reserved --> expired: SLA expiry
```

`qualified` means an audited `PASS` is retained; settlement tracks its own
`pending -> leased -> crowned / held` transition. Terminal `failed` also covers later copy
demotions, and `expired` covers closed-target disposals and SLA-aged inactive rows
(`deferred`, `reserved`, `transport_retry`, `published`, `held`, `no_decision`).

| `IntakePolicy` bound | Default | Effect |
|---|---:|---|
| Epoch / cutoff | `360` / `30` blocks | Cutoff-tail arrivals enter the next epoch |
| Pending queue | `256` | Valid arrivals beyond the bound enter `status="deferred"` (`reason="pending_queue_deferred"`) and auto-promote FIFO as active capacity opens |
| Evaluated per hotkey | `1` | Rejects further reveals as `hotkey_already_evaluated` after a finalized `PASS` or candidate `FAIL`; infrastructure faults never spend the hotkey |
| Per target / epoch | `64` | Enforced after target resolution from submitted bytes |
| Transport / qual attempts | `3` / `3` | Exhaustion transitions to `held` rather than looping |
| Controller cohort | `8` | Bounds fetch selection per pass (`ArenaCapacityPolicy` adds manifest-bound queue/cohort limits) |
| Finalized-block expiry SLA | `500,000` blocks | ~69-day last-resort stale-state bound on `deferred`, `reserved`, `transport_retry`, `published`, `held`, `no_decision` (never ages out active `fetching`/`qualifying`) |

**Duplicate FAIL replay:** Before claiming a lease, any bundle whose exact content hash
already reached terminal `FAIL` under the current arena service digest inherits `FAIL`
(`duplicate_of:<reservation>:<reason>`). Prior `PASS`es are never replayed.

**Systemic infrastructure release cap:** Ordinary qualification infrastructure failures
are capped at three releases since the reservation's last completed lease, then transition
to `held` (`systemic_release_cap:<count>`). `operator` dispositions, verified new worker
epochs, and distinct checkpoint retirements (`checkpoints/retired/`) are exempt so spot
losses do not exhaust the budget; a completed job resets the count.

## Operator reservation diagnostics

Inspect any retained submission read-only without stopping intake or opening a second
writable controller:

```bash
goldsplit chain-reservation-status \
  --intake-db /srv/goldsplit/state/intake.sqlite3 \
  --audit-log /srv/goldsplit/state/chain-audit.jsonl \
  --reservation-id <64-HEX-RESERVATION-ID>
```

Use `--content-hash` or `--miner-hotkey` only when unambiguous (`--json` emits the same
privacy-safe record without URLs, private paths, or raw exceptions). Read fields in order:

1. `arrival_authority` — canonical finalized order key.
2. `queue` / `evaluation_lease` — FIFO rank for waiting rows; leased rows carry stage,
   generation, cohort position, and expiry block with no queue rank.
3. Persisted `PASS`/`FAIL`/`NO_DECISION` decision, reason code, and report or failure
   digest.
4. Attribution comes only from a persisted typed decision; a `failed` row without one
   stays `unattributed`.
5. `evidence_limitations` — e.g. `qualification_failure_retained_by_digest_only` indicates
   a historical validator `NO_DECISION` lacking a reopenable artifact; quote the digest
   without guessing.

For per-miner timelines, retained candidate load/invocation failures, and hash-verified
`worker_log` forensics (shared with the read-only submissions dashboard), run
[`goldsplit chain-miner-report`](../reference/cli.md#chain-miner-report):

```bash
goldsplit chain-miner-report --intake-db /srv/goldsplit/state/intake.sqlite3 \
  --miner-hotkey <HOTKEY> --evidence-root /srv/goldsplit/evidence \
  --remote-spool-root /srv/goldsplit/spool
```

### Leases, hold release, and recovery snapshots

`FinalizedIntakeStore` owns all durable lease state (never mutate SQLite rows directly):

| Operation | Surface | Notes |
|---|---|---|
| Preview / claim / readmit expired cohort | [`goldsplit chain-evaluation-lease`](../reference/cli.md#chain-evaluation-lease) | `requeue-expired --authority <SEALED_JSON>` readmits exact `validator_worker_unavailable` rows retaining publications with a fresh SLA |
| Release a `held` row | [`goldsplit chain-release-hold`](../reference/cli.md#chain-release-hold) | Requires `--reason`; appends audit record and requeues from retained publication state without erasing attempt history |
| Off-pod recovery backup & verify | `goldsplit chain-snapshot` / `chain-snapshot-verify` | Restore the intake DB, audit journal, publications, settlement and recovered reward attempts, and explicit `--sealed-input` roots into a fresh `--restore-root`. Include the separate follower journal and raw grading evidence in the controller backup. |

## Remote worker transport

Leased qualifications run over a host-key-pinned SSH spool
(`remote_worker_registration.py`, `remote_worker_spool.py`, `ssh_worker_transport.py`,
`remote_worker_pod_service.py`, `recoverable_qualification_dispatcher.py`). The pod adapter
(`python -m goldsplit.eval.b300_remote_worker_adapter --serve`) requires a digest-exact
`--qualification-capabilities` factory and pins `incumbent_stack_digest` + `incumbent_tree_digest`.

After each completed qualification the adapter retires itself so the next job boots clean,
and parks the epoch on command-level failure rather than continuing on unproven state. Each
request carries `payment_bar` (`+1.5%` over the best earlier rewarded `PASS` on the same
arena and incumbent stack, or stock); a speed `PASS` below it fails as `below_payment_bar`
before quality controls, Audit A, and T. Drain active leases before changing service identity.

## Standing CPU supervisor

`python -m goldsplit.chain.standing_cpu_supervisor --config <path>` composes qualification
and settlement over `intake.sqlite3` using a closed, owner-controlled JSON config
(`goldsplit-standing-supervisor-config-v1`):

- **Qualification stage (`enable_qualification=true`):** Names `screen_dispatcher_config`
  (`chain/mainnet_screen_dispatcher.py`), reopens intake's cursor read-only, runs admission,
  claims one lease at a time, and dispatches through a remote-only proxy (local execution
  fails closed). On bounded wait timeout with healthy heartbeats and carrier, it reports
  `qualification` / `waiting` and resumes the same request across restarts (canceling DB lock retries on waiter exit).
- **Optional pruning review (`pruning_review_root`):** Owner-private `0700` directory
  holding `<reservation_id>.json` (`goldsplit-pruning-review-v1`: `reservation_id`,
  `content_hash`, `verdict` of `pass`/`fail`, optional `fail_reason`). Admission fails
  `fail` verdicts (`repackaged_upstream_pr` or default `routed_expert_pruning`; for an
  `engine_files` entry `games_the_measurement`, `repackaged_upstream_pr` or default `drops_experts_or_layers`), holds
  unreviewed first claims, and halts on mismatched bindings and on a reason that belongs to
  another target (`chain/pruning_review.py`).
- **Settlement stage (`enable_settlement=true`):** Clocks lease and commit from finalized
  `settlement_network` without wallet access (enabling with an empty endpoint is refused).
- **Multi-worker pools:** Run one supervisor per GPU worker (`enable_settlement=false`,
  distinct `owner` and worker paths) plus one dedicated settlement supervisor
  (`enable_qualification=false`). Configs carrying `enable_screen` or `enable_weights` are
  refused; see [Registry and CLI boundary](arena-service.md#registry-and-cli-boundary).

Weight-offer production runs outside the supervisor in
`python -m goldsplit.chain.weight_offer_service --config <path>`
(`goldsplit-standing-weights-config-v2`); see
[Shared current weights endpoint](settlement-and-weights.md#shared-current-weights-endpoint)
and [Joint Ingot offers](settlement-and-weights.md#joint-ingot-offers).

## Static allocation configuration

To split Goldsplit emissions across multiple arena intake stores, set
`confirmation_journal` (owner-only signer journal path) and optional
`arena_allocation_path` in `goldsplit-standing-weights-config-v2` for
`weight_offer_service`. Static allocation is **mutually exclusive** with `ingot`
([Joint Ingot offers](settlement-and-weights.md#joint-ingot-offers)).

```json
{
  "activation_block": 200,
  "burn_hotkey": "REGISTERED_BURN_HOTKEY",
  "sources": {
    "primary": "/config/primary-dispatcher.json",
    "secondary": "/config/secondary-dispatcher.json",
    "third": "/config/third-dispatcher.json"
  },
  "history": [
    {"from_block": 0, "weights_ppm": {"primary": 1000000, "secondary": 0, "third": 0}},
    {"from_block": 200, "weights_ppm": {"primary": 600000, "secondary": 400000, "third": 0}, "stall_bonus_ppm": 250000}
  ]
}
```

- **Sources & activation:** Each source names a sealed `screen_dispatcher_config` with a
  distinct SQLite DB (exactly one matching the primary store), sharing one chain scope.
  Register with a successful projection before `activation_block` and before intake
  reaches it; the block-zero row keeps primary at `1000000`. Removing an activated config
  cannot revert to single-store mode.
- **Append-only updates:** Atomically replace the file with the complete accepted history
  plus a new row whose `from_block` is strictly ahead of current intake and projection
  blocks. Existing rows, sources, and `burn_hotkey` are immutable. Add a new arena with
  `0` weight in every prior row and a nonzero weight only in the new future row.
- **Stall bonus & accounting:** `stall_bonus_ppm` applies by finalized arrival block
  (omitting it means full strength `1000000`, not inheritance — repeat `250000` in later
  updates to keep reduced strength). Allocation reports live under
  `weight-allocation-evidence` beside the primary DB (back them up with evidence); only
  the source holding a reservation's `PASS` owns its reward (duplicate `PASS` across
  sources is rejected). See [Emissions policy](../reference/emissions-policy.md).

## Recovery, retries, and incident playbook

On restart, in-flight `fetching` and `qualifying` rows become `held` (`NO_DECISION`) and
`leased` settlement candidates return to `pending` with an incremented generation.
Qualification attempt counters persist across restarts.

| Condition / alert | Stored disposition | Containment & safe recovery |
|---|---|---|
| Invalid payload, `hotkey_already_evaluated`, unsafe archive, hash mismatch, malformed proposal | `failed` / `FAIL` | Terminal; no retry |
| Transient HTTPS/DNS or publication storage fault | `transport_retry` / `NO_DECISION` -> `held` at limit | Fix origin/storage; bounded retry or `chain-release-hold` |
| Cohort-wide qualification infrastructure fault | `NO_DECISION` + persisted bisection plan | Preserve failure digest; bisection isolates poisoning under frozen authority |
| Checkpoint request returns `qualification_runner` with no attempt report | `post_publication_no_decision` on the recovery | Preserve the lease, priority and attempt. Repair the reader and transfer the saved stages before releasing the retired worker. |
| Completed remote HOLD | `held` (no reward) | The lane and priority are released. Later passes can settle. |
| Finalized cursor regression or hash change | Controller halts | Stop controller; preserve DB/endpoint logs; never overwrite cursor |
| Exclusive DB lock collision outlasting retries | Pass fails loudly | Identify active owner; never delete `.lock` |
| Evidence root unavailable | Blocks settlement & weights | Restore exact referenced artifacts via `chain-snapshot-verify`; never fabricate JSON |
| Repeated pass exceptions (10 consecutive) | Daemon exits | Fix root cause; confirm one `--once` pass before restarting daemon |

Continue with [Arena service](arena-service.md) and
[Settlement and weights](settlement-and-weights.md).

## Source anchors

- [Validator loop](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/validator_loop.py) · [Finalized intake store](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py) · [Finalized reveal reader](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/__init__.py)
- [Payload schema](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/payload.py) · [HTTPS fetcher](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/fetch.py) · [Immutable publication](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/publication.py)
- [Standing CPU supervisor](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/standing_cpu_supervisor.py) · [Evaluation-lease operator](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/evaluation_lease_operator.py)
- [Redacted chain journal](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/audit_log.py) · [Private validator archive](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/archive.py)
- [Hostile intake tests](https://github.com/goldsplit-ai/goldsplit/blob/main/tests/test_validator_hostile_intake.py) · [Snapshot & restore tests](https://github.com/goldsplit-ai/goldsplit/blob/main/tests/test_validator_operator.py)
