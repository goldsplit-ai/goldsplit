# Testnet runbook

Exercise native Bittensor timelock submission, finalized intake, restart recovery, and weight projection dry runs on testnet before commissioning mainnet infrastructure. Keep explicit endpoint variables rather than mutable SDK aliases:

```bash
export GOLDSPLIT_NET="wss://test.chain.opentensor.ai:443"
export GOLDSPLIT_NETUID="307"
goldsplit chain-compat
```

| Plane | Exercised on testnet | Still supplied off chain |
|---|---|---|
| Submission & intake | Registration, timelock commit/reveal, canonical finalized order, HTTPS fetch, re-hash, immutable publication, restart | Stable HTTPS archive origin, validator `0700` storage |
| Arena & qualification | Queue/settlement joins when a commissioned supervisor runs | Production provider, SGLang/vLLM worker fleet, prompts, calibration, OCI execution |
| Weights | Finalized metagraph readback, bootstrap burn and split-role dry runs | Genuine crowns, gateway/push credentials, signer operations |

## 1. Register, package, and submit

Keep coldkeys off validator hosts (only registration uses coldkey authorization). For payload rules, X25519 encryption, and HTTPS limits, see [Submit on-chain](../miner-guide/submitting.md) and [Finalized intake loop](chain-loop.md).

```bash
goldsplit chain-register \
  --netuid "$GOLDSPLIT_NETUID" --network "$GOLDSPLIT_NET" \
  --wallet default --hotkey miner

goldsplit chain-package ./my_bundle --out ./hosted/my_bundle.sealed
# Upload ./hosted/my_bundle.sealed unchanged to an HTTPS origin, then dry-run before signing:
goldsplit chain-submit ./my_bundle \
  --url https://bundles.example.org/my_bundle.sealed \
  --netuid "$GOLDSPLIT_NETUID" --network "$GOLDSPLIT_NET" \
  --wallet default --hotkey miner --dry-run

goldsplit chain-submit ./my_bundle \
  --url https://bundles.example.org/my_bundle.sealed \
  --netuid "$GOLDSPLIT_NETUID" --network "$GOLDSPLIT_NET" \
  --wallet default --hotkey miner --blocks-until-reveal 10

goldsplit chain-status \
  --netuid "$GOLDSPLIT_NETUID" --network "$GOLDSPLIT_NET" \
  --wallet default --hotkey miner
```

Wait for the reveal to finalize before expecting intake to reserve it (one evaluated submission per registered hotkey; infrastructure faults do not spend it).

## 2. Run finalized intake and restart drills

`goldsplit chain-validate` runs **intake only** — it accepts no arena flags, injects no provider, and never runs qualification or settlement:

```bash
goldsplit chain-validate \
  --netuid "$GOLDSPLIT_NETUID" --network "$GOLDSPLIT_NET" \
  --intake-db chain_intake/intake.sqlite3 \
  --private-root chain_intake/private \
  --publication-root chain_intake/worker --once
```

Run the identical command a second time and verify no reveal is refetched or republished. Retain both `PassResult` summaries, the SQLite scope, publication receipt, and finalized event coordinates, then run four disposable restart drills:

1. Stop between reservation and fetch — the row remains pending in finalized order.
2. Interrupt an active fetch — restart records `NO_DECISION`/`held`, never candidate `FAIL`.
3. Stop between publication and copy reconciliation — the next pass demotes later copies idempotently.
4. Launch a second controller against the same DB — fails on exclusive lock ownership rather than running concurrently.

Full qualification and settlement run separately in `python -m goldsplit.chain.standing_cpu_supervisor --config <SEALED_CONFIG>` over the same store with a commissioned `ArenaService`; see [Arena service](arena-service.md) and [Qualification protocol](qualification.md).

## 3. Verify weights (bootstrap and split-role)

Exercise weight projections with `--dry-run` before enabling live signing (`status=dry_run`, `submitted=False`, no journal intent created). See [Shared current weights endpoint](settlement-and-weights.md#shared-current-weights-endpoint) and [Emissions policy](../reference/emissions-policy.md).

=== "Split-role production path"

    Start `python -m goldsplit.chain.weight_offer_service --config <SEALED_CONFIG>` and `goldsplit serve-weights`, then dry-run the separate signer against the gateway base URL (`weight_share.py` appends `/v1/current-weights` automatically) and its own `--journal-db` (never opening `intake.sqlite3`):

    ```bash
    goldsplit follow-weights \
      --url https://<GATEWAY_HOST> \
      --journal-db signer/weights-journal.sqlite3 \
      --netuid "$GOLDSPLIT_NETUID" --network "$GOLDSPLIT_NET" \
      --wallet default --hotkey validator \
      --refresh-blocks <BLOCKS> --dry-run
    ```

    Add `--require-ingot` when verifying a [Joint Ingot offer](settlement-and-weights.md#joint-ingot-offers) (refuses fallback/burn).

=== "All-uncrowned bootstrap"

    Before the first crown exists, test subnet-owner burn (or `--burn-hotkey <REGISTERED_HOTKEY>`) during an exclusive SQLite window while `chain-validate` is paused:

    ```bash
    goldsplit set-weights \
      --intake-db chain_intake/intake.sqlite3 \
      --netuid "$GOLDSPLIT_NETUID" --network "$GOLDSPLIT_NET" \
      --wallet default --hotkey validator \
      --half-life-blocks <BLOCKS> --refresh-blocks <BLOCKS> \
      --burn-to-subnet-owner --dry-run
    ```

    Removing `--dry-run` with `--watch` runs through the durable journal and stops automatically at the first crown.

## Testnet exit criteria

Require retained, reopened evidence for all of the following before mainnet commissioning:

- Chain scope (`genesis_hash`, `netuid`), finality, HTTPS limits, publication reopen, copy ordering, and all four restart drills.
- Commissioned arena manifest/provider identity, queue capacity, faithful/broken/infrastructure controls, and one complete Policy 24/25 + Audit A + Pristine T qualification without duplicate evaluation.
- Settlement lease expiry, atomic commit, stale-incumbent refusal, and `chain-snapshot-verify` restore into a fresh root.
- Split-role `weight_offer_service` -> `serve-weights` -> `follow-weights` dry run and journal/readback verification under approved emissions policy.

## Failure triage

| Symptom | Check |
|---|---|
| Payload refused before signing | HTTPS URL, lowercase 64-hex SHA-256, `<= 1024` UTF-8 bytes |
| Reveal missing from intake | Timelock height, chain finality, endpoint/netuid, hotkey registration |
| Fetch rejected | Global DNS routing, TLS >= 1.2, `<= 5` redirects, archive limits, committed hash |
| Reservation `held` | Store `reason`, retry count, controller restart, arena capacity, or `pruning_review_root` |
| No qualification runs | `standing_cpu_supervisor` stopped or missing sealed worker config |
| Weight projection or burn refused | No genuine crown (or claim already exists for burn), stale metagraph, or held journal |
| Exclusive DB lock error | Another controller or direct `set-weights` owns `intake.sqlite3`; coordinate, never delete `.lock` |
| Weight publication `pending` / `held` | Wait for retry block and inspect chain readback; preserve journal and release only after review |

## Source anchors

- [Chain submission helper](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/submit.py)
- [Payload contract](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/payload.py)
- [Validator loop](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/validator_loop.py)
- [Finalized intake store](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py)
- [Weight-offer service](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_offer_service.py)
