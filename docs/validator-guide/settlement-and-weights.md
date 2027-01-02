# Settlement and weights

Settlement updates the validator's evaluation stack in SQLite; weight publication
projects settled reward claims onto Bittensor. The two authorities stay strictly
separated: `goldsplit chain-validate` is **intake-only**, **`standing_cpu_supervisor`**
runs wallet-free settlement, and a split-role pipeline publishes weights without
exposing the eval host to chain signing keys.

*(Miners looking for reward math and worked examples should read
[How rewards work](../miner-guide/incentives.md) and
[Emissions policy](../reference/emissions-policy.md).)*

## Transactional settlement (`standing_cpu_supervisor`)

One complete audited `PASS` creates a `SettlementCandidate` (`v5`, evidence `v2`) inside
intake. The record of an [`engine_files` entry](engine-files.md#what-it-leaves-out) has
three null audit fields, because that target isn't audited.
A dedicated supervisor (`python -m goldsplit.chain.standing_cpu_supervisor
--config <JSON>` with `enable_settlement=true`, `enable_qualification=false`, clocked by
`settlement_network`) drains pending settlement atomically:

```mermaid
flowchart LR
    P["Audited PASS<br/>SettlementCandidate"] --> Q{"Earlier arena<br/>blockers clear?"}
    Q -- yes --> L["Lease (30 blocks)<br/>fresh finalized head"]
    L --> R["Reopen evidence +<br/>compose stack tree"]
    R --> C{"Atomic SQLite commit<br/>re-plan + recheck head"}
    C --> E["Hash-chained events +<br/>claims + stack gen +1"]
```

- **Queue blocking and leases:** The store leases the oldest economically unblocked
  group per qualification authority (default 30 blocks). Earlier unfinished reservations
  in the same arena block settlement until completed, explicitly disposed
  (`release_hold` / `expire`), or expired by finalized-block SLA. Expired leases return
  to `pending` at a higher lease generation.
- **Atomic verification:** The supervisor reads finalized height before leasing and
  again before committing (refusing clock regression). Inside one SQLite transaction,
  the store re-verifies lease validity, journal/stack heads, blockers, byte-identical
  evidence, and an identical recomputed plan; any mismatch rolls back cleanly.
- **Lineage and winner:** A crown leaves the commissioned baseline open until explicit
  recommission; highest slower-boot speedup wins (finalized arrival breaks ties).
  `target_lineage_tips` requires an ancestor-baseline candidate to strictly beat the edge
  product `(B/A) * (C/B)` (`qualified_ancestor_win`), else `lost_potential`. Non-winning
  rows record `conflict_lost`, `incumbent_advanced`, or `stale_incumbent` with PASS kept.

| Journal event | Effect |
|---|---|
| `CROWN` | Recognizes the winning contribution and creates an active reward claim |
| `RETIREMENT` | Deactivates the prior claim on the same target |
| `ADOPTION` / `STACK_TRANSITION` | Records the new `EvaluationStackManifest` + validator-materialized composed tree and increments generation |
| `HOLD` | Records non-winning or stale rows without mutating the stack |

If a missing publication or incomplete `engine-trees/composed-<digest>` blocks
settlement, stop the supervisor, restore exact content-addressed bytes (or move the
incomplete directory aside as evidence), and restart; lease recovery reopens retained
evidence without re-running GPU qualification.

Reward projection pays only complete `PASS` records beating the prior rewarded `PASS` on
the same arena and stack by at least **1.5%** (`V17_REWARD_MARGIN`), applying marginal
log credit, submission-block stall bonus, and half-life decay from confirmed publication
(`block_inclusion` uses `confirmed_block`). Static multi-arena splits are configured
separately ([Static allocation configuration](chain-loop.md#static-allocation-configuration)).

## Production split-role weight pipeline

Production validators separate projection, storage/HTTP serving, on-chain signing, and
reveal monitoring across four independent processes so the eval host never holds a
signing wallet and signers never open `intake.sqlite3`:

```mermaid
flowchart LR
    DB[("intake.sqlite3<br/>(eval host)")] --> PROJ["weight_offer_service<br/>wallet-free · HMAC PUT<br/>(.rewards.json standalone fallback)"]
    ING[("Ingot DB<br/>(optional joint)")] -. read-only .venv .-> PROJ
    PROJ -- "PUT /v1/current-weights" --> GW["serve-weights<br/>HTTP gateway + S3/MinIO/Hippius/local"]
    GW -- "permit-gated GET" --> FOL["follow-weights<br/>independent --journal-db<br/>block_inclusion confirm"]
    FOL --> CHAIN["Bittensor chain"]
    FOL -. read-only journal .-> MON["weight_reveal_monitor<br/>Discord alerts"]
```

=== "Gateway"

    ```bash
    # One-time: mint dedicated HTTP authority + rotatable push credentials
    goldsplit mint-weight-gateway --wallet-path /var/lib/goldsplit/wallets \
      --wallet gateway --hotkey authority --push-credentials /secret/push-credentials.json

    # Object-store-backed HTTP server (hippius|s3|minio|local)
    goldsplit serve-weights --object-store-provider hippius --object-store-bucket goldsplit-weights \
      --object-store-prefix sn307 --push-credentials /secret/push-credentials.json \
      --netuid <NETUID> --network <WSS_URL> --wallet gateway --hotkey authority \
      --wallet-path /var/lib/goldsplit/wallets --host 0.0.0.0 --port 8080
    ```

=== "Eval producer"

    ```bash
    # Standalone offer producer (never signs chain extrinsics)
    python -m goldsplit.chain.weight_offer_service --config /path/to/weight-offer-service.json
    ```

=== "Signer"

    ```bash
    # Permit-authenticated follower with its own journal DB
    goldsplit follow-weights --url http://weights-gateway:8080 \
      --journal-db chain_intake/follow_weights.sqlite3 --netuid <NETUID> --network <WSS_URL> \
      --wallet default --hotkey follower --refresh-blocks <BLOCKS> \
      --expected-authority <GATEWAY_HOTKEY> --watch
    ```

=== "Monitor"

    ```bash
    # Wallet-free reveal-deadline, activation, and dashboard alerts
    python -m goldsplit.chain.weight_reveal_monitor --journal-db /abs/path/follow_weights.sqlite3 \
      --state /abs/path/reveal-monitor.json --webhook-file /abs/path/discord-webhook.txt \
      --dashboard-url https://dash.goldsplit.ai --network finney --deadline-blocks 600 --interval 60
    ```

- **Eval producer (`weight_offer_service`):** Uses `goldsplit-standing-weights-config-v2`
  (v1 refused), requiring owner-controlled `confirmation_journal` to advance reward decay
  clocks. Refreshes every `max(1, refresh_blocks // 2)` blocks regardless of intake
  progress. Standalone mode writes `<config-stem>.rewards.json` (`goldsplit.reward-checkpoint.v1`,
  `0600`) to recompute at the live metagraph if the DB is locked or unavailable (never
  discovering new settlements; fails closed on policy change or invalid evidence).
- **Gateway storage and key rotation:** Rotate push secrets via
  `goldsplit mint-push-credentials --retire-active`. Eval push secret precedence:
  `--push-credentials` -> `GOLDSPLIT_WEIGHT_PUSH_CREDENTIALS` ->
  `GOLDSPLIT_WEIGHT_PUSH_KEY` (optional `GOLDSPLIT_WEIGHT_PUSH_CREDENTIAL_ID`). Swap
  storage via `--object-store-provider s3|minio|local|hippius` or
  `GOLDSPLIT_OBJECT_STORE_*` (`pip install -e ".[object-store]"`).
- **Follower (`follow-weights`) and 12h fallback:** Keeps its own `--journal-db`, pins
  `--expected-authority` (defaulting to subnet-owner hotkey), and requires offers within
  `--refresh-blocks`. While the chain's rate limit applies, `status=rate_limited`
  skips signing and writes no attempt. The next tick checks the latest offer again.
  The finalized receipt's inclusion height starts reward decay. An accepted submission
  without an inclusion height raises an error and leaves the intent unconfirmed.
  Failed commits retry on the next tick. Without `--require-ingot`, gateway outage/staleness falls
  back to last accepted weights (`mode=retained`) for up to **12 hours** (never reset on
  restart); if the window expires—or if *any* recipient in the retained offer leaves the
  metagraph—`follower_fallback.py` drops the retained offer and switches to 100%
  subnet-owner burn (`mode=burn`).
- **Reveal monitor (`weight_reveal_monitor`):** Opens the signer journal read-only,
  alerts once per missed reveal past `--deadline-blocks` and on recovery, announces
  newly active hotkeys, and optionally posts `--dashboard-url` evaluation results.
  Reveal or webhook failures never hold or control the publisher.

## Joint Ingot offers

To publish Ingot quantization kings and Goldsplit optimization rewards through one joint
signer while keeping both queues independent, add `ingot` and `burn_hotkey` alongside the
standard v2 `weight_offer_service` fields (`network`, `fallback_endpoint`, `push_url`,
`push_credentials`, `half_life_blocks`, `refresh_blocks`). The JSON block below is an
excerpt showing the joint-mode fields:

```json
{
  "schema": "goldsplit-standing-weights-config-v2",
  "attribution_hotkey": "<SOLE_SIGNER_SS58>",
  "burn_hotkey": "<INGOT_UID_0_SS58>",
  "confirmation_journal": "/abs/path/follow_weights.sqlite3",
  "ingot": {
    "checkout": "/abs/path/ingot",
    "rules": "/abs/path/ingot-rules-export",
    "activation_block": 6500000,
    "goldsplit_ppm": 500000
  }
}
```

| Field | Requirement |
|---|---|
| `checkout` | Absolute Ingot root holding its `.venv` and private database settings |
| `rules` | Owner-controlled export of 6 files: `chain.toml` and `src/common/{__init__,config,db,reign,states}.py` |
| `activation_block` | First finalized block at which payable non-burn Goldsplit credit may activate the split |
| `goldsplit_ppm` | Goldsplit's integer pool share in `1..999_999` (Ingot receives `1_000_000 - goldsplit_ppm`) |

- **Strict configuration and isolation:** Set `burn_hotkey` to Ingot's UID 0 hotkey and
  `attribution_hotkey` to the sole signer; `ingot` is **mutually exclusive with
  `arena_allocation_path`**. On every refresh, `chain/ingot.py` checks all 6 rule files
  byte-for-byte against `checkout` and queries Ingot's `.venv/bin/python -I -B` inside
  `BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY` (`5s` timeout) using Goldsplit's
  exact finalized UID map.
- **Permanent activation latch:** Before `activation_block`, or with no payable non-burn
  Goldsplit credit, Ingot receives `1,000,000` ppm. The first offer at/after
  `activation_block` with payable non-burn credit latches the split permanently in
  `metadata.ingot_allocation` (changing split or regressing blocks fails closed). Later
  ticks without payable Goldsplit credit route `goldsplit_ppm` to `burn_hotkey`.
- **Pool rounding and evidence:** Each pool rounds independently to integer ppm,
  overlapping hotkeys sum across both competitions, and unregistered/validator Goldsplit
  shares route to `burn_hotkey` (never `validator_hotkey`). The producer writes
  `goldsplit.ingot-allocation.v1` in `weight-allocation-evidence/` and starts a
  submission's decay clock only after the follower confirms a publication carrying
  positive ppm for it.
- **No silent fallbacks:** Joint mode **refuses `.rewards.json` checkpoint fallback**
  (both sources must reopen live on every tick). Run the signer with
  `follow-weights --require-ingot` — disabling 12-hour retained and burn fallbacks — and
  keep any standalone legacy setter stopped.

## Shared current-weights endpoint

`serve-weights` exposes two authenticated routes on `/v1/current-weights`:

- **`PUT /v1/current-weights` (eval push):** Requires an active HMAC push credential
  (`weight_push_auth.py`). The server enforces monotonic `effective_block` (rejecting
  rollback or same-block equivocation), persists the offer inside a
  `goldsplit.authenticated-weight-offer.v1` HMAC envelope binding `(credential_id,
  offer_digest)`, and returns a fresh HMAC-signed acknowledgement over timestamp,
  credential, offer, and projection digests.
- **`GET /v1/current-weights` (follower pull):** The caller signs `(hotkey, "GET",
  netuid, "/v1/current-weights", timestamp)` within `±60s` clock skew. The server
  verifies live `validator_permit` on the metagraph and the stored HMAC envelope before
  returning an authority-signed canonical JSON body:

| Surface | Fields / headers |
|---|---|
| **JSON response body** | `authority_hotkey`, `netuid`, `timestamp`, `offer` (`{schema: "goldsplit.current-weight-offer.v2", projection, projection_digest}`) |
| **Response auth headers** | `X-Goldsplit-Authority-Hotkey`, `X-Goldsplit-Netuid`, `X-Goldsplit-Timestamp`, `X-Goldsplit-Signature`, `X-Goldsplit-Body-Digest` |

Running `serve-weights` without `--push-credentials` treats storage bytes as
operator-trusted and cannot prove eval provenance.

## Direct signer and bootstrap (`set-weights`)

Legacy single-host signers and uncrowned bootstraps can still run `goldsplit set-weights`
against `intake.sqlite3`. Because `intake.sqlite3` is single-writer, pause intake and
settlement while direct `set-weights` owns the database (never delete lock files).

```bash
goldsplit set-weights --intake-db chain_intake/intake.sqlite3 \
  --netuid <NETUID> --network <WSS_URL> --wallet default --hotkey validator \
  --half-life-blocks <BLOCKS> --refresh-blocks <BLOCKS> \
  --burn-to-subnet-owner --dry-run
```

- **Bootstrap flags:** `--burn-to-subnet-owner` resolves the owner UID from finalized
  metagraph RuntimeAPI and publishes `{owner_hotkey: 1.0}` through the full journal
  (stopping `--watch` non-retryably at the first `CROWN`). `--burn-hotkey <SS58>`
  targets an explicit registered hotkey. Both refuse the moment any crown or standing
  claim exists.
- **Watch and hold release:** Pass `--watch --interval <S>` for continuous signing
  (rejects `--dry-run`, `--reconcile-only`, `--release-hold`). To clear a manual hold
  without submitting, run with `--release-hold "reviewed reason"`, then re-run normally
  so the reconciler refreshes all live authority.

### Publication journal and recovery

```mermaid
stateDiagram-v2
    [*] --> intent: fresh submission required
    intent --> pending: SDK submit attempted
    pending --> confirmed: readback within 2e-5 (or block_inclusion)
    pending --> held: deadline, divergence, or readback error
    confirmed --> held: confirmed vector later differs on chain
    held --> released: --release-hold or absent-from-chain proof
    released --> intent: next fresh pass submits if needed
```

| State / failure | Behavior and operator action |
|---|---|
| `intent` / `pending` | Persisted before SDK call (`submitted` checked explicitly). Non-dry runs always resume in-flight projections before adopting new offers. |
| `held` (auto-release) | Self-releases (`attempt_absent_from_finalized_chain`) only when never confirmed, past deadline, `last_update < submit_block`, and no timelocked commit exists; all other holds wait for `--release-hold`. |
| Absent active claimant | Standalone routes share to `validator_hotkey`; Ingot routes to `burn_hotkey`. Resumes automatically on re-registration. |
| Recipient UID reassigned | Submission aborts or post-submit readback holds; reopen fresh finalized metagraph before retrying. |
| Weight rate limit hit | Retryable error naming first eligible block; journal remains unchanged. |
| Corrupt evidence or SQLite | Fail closed; restore exact content-addressed bytes or SQLite-aware backup (never hand-edit rows). |

!!! warning "Operational invariants"
    Run one offer producer per intake DB and one signer per journal DB; coordinate
    `half_life_blocks` and `refresh_blocks` across validators; protect wallet keys outside
    evaluator containers; and alert on `pending` age, `held` state, readback divergence,
    and UID churn without bypassing holds.

## Source anchors

- [Standing CPU supervisor](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/standing_cpu_supervisor.py), [settlement planner](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/settlement.py), and [transactional store](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py)
- [Weight offer service](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_offer_service.py), [reward checkpoint](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/reward_checkpoint.py), and [Joint Ingot allocator](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/ingot.py)
- [Shared weights gateway](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_share.py), [push auth](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_push_auth.py), and [object store](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/object_store.py)
- [Follower fallback](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/follower_fallback.py), [reveal monitor](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_reveal_monitor.py), and [weight reconciler](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weights.py)
- [Emissions projection](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/economics.py) and [qualification settlement](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/qualification_settlement.py)
