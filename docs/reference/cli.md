# CLI reference

Run every Goldsplit contributor, submission, and validator command through `python -m goldsplit.cli` (or the installed `goldsplit` script). Use module invocation on GPU hosts so spawned SGLang and vLLM worker processes inherit the entry guard.

```bash
python -m goldsplit.cli <command> [options]
python -m goldsplit.cli <command> --help
```

## Command inventory

| Command | Audience | Authority | Purpose |
|---|---|---|---|
| `compat` | operator | diagnostic | Check installed SGLang or vLLM (`vllm:<ver>`) seams against the exact pin |
| `chain-compat` | operator | diagnostic | Check the installed Bittensor SDK API without connecting to chain |
| `scan` | miner | local gate | Validate `manifest.toml`, static Python/tree policy, Triton heuristic, and `weights` tensors |
| `verify` | miner | local gate | Run `scan` plus fresh-process import and signature smoke checks |
| `check` | miner | GPU diagnostic | Run production binder, eager audit, and CUDA-graph capture in the arena image |
| `explain` | all | read-only | Render an evaluation product, worker log, or failed run directory in plain language |
| `chain-package` | miner | packaging | Build a canonical NaCl-encrypted `.sealed` archive and print its tree `content_hash` |
| `chain-publish` | miner | object-store mutation | Encrypt, upload to miner S3-compatible storage, and verify exact ciphertext over HTTPS |
| `chain-submit` | miner | chain mutation | Commit bundle `content_hash` and HTTPS URL on-chain via timelock reveal |
| `chain-status` | all | read-only | Inspect public subnet block, registrations, permits, and revealed submissions |
| `chain-register` | operator / miner | chain mutation | Run `burned_register` for a hotkey and execute SDK preflight |
| `chain-reservation-status` | validator | read-only diagnostics | Inspect one durable reservation without taking the intake write lock |
| `chain-miner-report` | validator | read-only diagnostics | Report every retained submission for one miner hotkey with outcomes and causes |
| `chain-evaluation-lease` | validator | one-shot lease op | Preview, claim, or requeue FIFO evaluation leases from a sealed JSON config |
| `chain-validate` | validator | production intake | Finalized reveal intake, private fetch/decryption, publication, and copy checks |
| `chain-snapshot` | validator | private backup | Publish a consistent online SQLite, evidence, and publication snapshot to S3 |
| `chain-snapshot-verify` | validator | recovery check | Download and semantically reopen one snapshot, optionally into fresh staging |
| `chain-release-hold` | validator | durable state op | Return one `held` or `no_decision` reservation to its queue with a stated reason |
| `set-weights` | signer | weight publication | Reconcile journaled V1 weights, including journaled all-uncrowned burn bootstrap |
| `mint-push-credentials` | operator | push auth | Create or rotate HMAC credentials for `weight_offer_service` → `serve-weights` |
| `mint-weight-gateway` | operator | gateway setup | Create a dedicated HTTP signing hotkey (and optional push credentials) for `serve-weights` |
| `serve-weights` | gateway | weight distribution | Serve permit-gated signed weight offers over HTTP from a swappable object store |
| `follow-weights` | signer | peer weight publication | Fetch signed current weights and publish via the commit-reveal reconciler |
| `model-provision` | validator | arena artifact | Seal an exact model directory into a content-addressed tree and receipt |

## Miner development

### `scan`

```bash
python -m goldsplit.cli scan path/to/bundle
```

Parses `manifest.toml` as data, recursively scans `.py` sources and tree allowlist rules (rejecting symlinks, binaries, `.patch`/`.diff`), validates declared `weights` `.safetensors` files (`entry_weights.check`), and runs an advisory Triton `@triton.jit` check (exits `2` on known host-only helpers inside a kernel). Local check only; see [Bundle & manifest schema](manifest-schema.md).

For an [`engine_files` entry](../miner-guide/engine-files.md) it checks the folder and `serve.json` as intake does, without scanning any Python, and prints the entry's digest and servers. It exits `2` on the first thing an entry may not hold.

### `verify`

```bash
python -m goldsplit.cli verify examples/miner_node_identity
```

Runs `scan`, then spawns a fresh child process to import declared modules and check `entry` / optional `prepare` signatures. Runs no model or forward math; use `check` for numerics and CUDA graphs. An `engine_files` entry declares no module to import, and for one of those `verify` is `scan`.

### `check`

```bash
python -m goldsplit.cli check /bundles/my_bundle \
  --model /model --engine-config /arena/engine-config.json \
  --requests /arena/development-requests.json --output /work/check-001
```

Runs inside the published arena image for either SGLang or vLLM (`engine_env.GOLDSPLIT_ENGINE_BACKEND=vllm`). Executes an eager audit pass first (early-stopping on gross mismatch) and then a fresh graphs-on pass verifying captured execution on every claimed node and rank. Exit codes: `0` pass, `2` fail/error, `3` incomplete (`NO_DECISION`). It compares declared slots with stock and refuses an `engine_files` entry, which has none.

| Option | Default | Notes |
|---|---|---|
| `--model`, `--engine-config`, `--requests`, `--output` | required | Local model dir, published engine options JSON, `Engine.generate` JSON array, new output dir |
| `--audit-row-floor-ppm` | `20000` | Arena's sealed node-audit row floor (`150000` for Qwen4 35B on H100) |
| `--minimum-audit-windows` | `4` | Minimum audit windows per claimed address and rank |
| `--seed` / `--timeout-seconds` | `7` / `1800` | Shared audit seed; per-engine wall bound including load |

Local check only; validator qualification decides speed and quality. See [Your first kernel](../miner-guide/your-first-kernel.md) and [Qwen4 & example kits](../miner-guide/examples.md#qwen4-on-a-single-h100).

### `explain`

```bash
python -m goldsplit.cli explain qualification-product.json
python -m goldsplit.cli explain collected-result.json --log worker-stderr.log
python -m goldsplit.cli explain --evidence-dir retained-failed-run/
```

Prints a plain-language verdict for a qualification product or collected result, stating any disqualifying fact before numbers. Pass `--log` for per-shape kernel traces from retained worker stderr, or `--evidence-dir` to diagnose failed runs that emitted no product. See [Troubleshooting & failures](../miner-guide/diagnostics.md).

## On-chain submission

### `chain-package`

```bash
python -m goldsplit.cli chain-package path/to/bundle --out bundle.sealed
```

Builds the canonical archive, prints the plaintext tree `content_hash`, and **always encrypts** the archive with NaCl `SealedBox` (`goldsplit-sealed-v1\0`) so public hosting never exposes plaintext source. Never falls back to plaintext.

| Option / Env | Default | Notes |
|---|---|---|
| `--out` | `<bundle>.tar.gz` | Output path for the encrypted `.sealed` wire bytes |
| `--encrypt-for` | published key | Validator X25519 hex public key; falls back to `GOLDSPLIT_BUNDLE_PUBLIC_KEY` or HTTPS `GOLDSPLIT_BUNDLE_KEY_URL` (`https://dash.goldsplit.ai/api/bundle-encryption-key`) |

### `chain-publish`

```bash
python -m pip install -e ".[object-store]"
python -m goldsplit.cli chain-publish path/to/bundle --out bundle.sealed
```

Packages, encrypts with NaCl `SealedBox`, uploads to miner-owned S3-compatible storage at `<prefix>/<content_hash>/<ciphertext_sha256>.sealed`, makes the object publicly readable, and verifies exact ciphertext bytes anonymously over HTTPS using the production fetcher.

| Option / Env | Default | Notes |
|---|---|---|
| `--encrypt-for` | published key | Same validator recipient key resolution as `chain-package` |
| `--object-store-bucket` / `GOLDSPLIT_OBJECT_STORE_BUCKET` | required | Miner-owned bucket (`--create-bucket` creates if absent) |
| `--object-store-prefix` | `goldsplit/miner-bundles/sha256` | Content-addressed object prefix |
| `--object-store-provider` / `--object-store-endpoint` / `--object-store-region` / `--object-store-addressing` | `s3` / unset / unset / `auto` | Presets: `s3`, `hippius`, `minio`; env `GOLDSPLIT_OBJECT_STORE_{PROVIDER,ENDPOINT_URL,REGION,ADDRESSING_STYLE}`; custom endpoint selects any S3-compatible host |
| `--object-store-access-key` / `--object-store-secret-key` | env | Reads `GOLDSPLIT_OBJECT_STORE_ACCESS_KEY_ID` / `_SECRET_ACCESS_KEY`, falling back to `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` |
| `--public-base-url` | derived from bucket/endpoint | Optional canonical HTTPS bucket or CDN base URL |
| `--verify-timeout` / `--dry-run` | `60`s / off | Anonymous HTTPS verification bound (`(0, 600]`); `--dry-run` prints planned key/URL without uploading |

### `chain-submit`, `chain-status`, and `chain-register`

```bash
python -m goldsplit.cli chain-submit path/to/bundle \
  --url https://bucket.example/.../<ciphertext_sha256>.sealed \
  --network <network> --netuid <netuid> --wallet <wallet> --hotkey <miner> \
  --blocks-until-reveal 10 [--dry-run]

python -m goldsplit.cli chain-status --network <network> --netuid <netuid> [--wallet <w> --hotkey <h>]
python -m goldsplit.cli chain-register --network <network> --netuid <netuid> [--wallet <w> --hotkey <h>]
```

`chain-submit` re-hashes the local tree and commits the canonical 1,024-byte v1 JSON payload (`--dry-run` prints without signing). `chain-status` reads public subnet registrations, permits, and revealed commitments. `chain-register` executes `burned_register` and SDK preflight. See [Submit on-chain](../miner-guide/submitting.md).

## Validator intake and diagnostics

### `chain-validate`

```bash
python -m goldsplit.cli chain-validate \
  --network <network> --netuid <netuid> \
  --intake-db chain_intake/intake.sqlite3 [--interval 12 | --once]
```

Intake-only loop (holds no wallet and runs no qualification or settlement): reads finalized reveals, reserves canonical arrival order (`max_evaluated_per_hotkey = 1`), fetches and decrypts `.sealed` archives into `--private-root`, publishes immutable worker trees under `--publication-root`, reconciles miner and `validator_reference` copies, and appends redacted records to `--audit-log`. Qualification and settlement run in `python -m goldsplit.chain.standing_cpu_supervisor`; see [Standing CPU supervisor](../validator-guide/chain-loop.md#standing-cpu-supervisor).

### `chain-reservation-status`

```bash
python -m goldsplit.cli chain-reservation-status \
  --intake-db /srv/goldsplit/state/intake.sqlite3 \
  --reservation-id <64-HEX-ID> [--audit-log chain-audit.jsonl] [--json]
```

Opens SQLite read-only without taking the intake write lock. Selectors: `--reservation-id`, `--content-hash`, or `--miner-hotkey` (exact match; refuses ambiguous multi-row matches). Redacts URLs, private paths, and raw exceptions. See [Operator reservation diagnostics](../validator-guide/chain-loop.md#operator-reservation-diagnostics).

### `chain-miner-report`

```bash
python -m goldsplit.cli chain-miner-report \
  --intake-db /srv/goldsplit/state/intake.sqlite3 \
  --miner-hotkey <SS58> \
  --evidence-root /srv/goldsplit/evidence \
  --remote-spool-root /srv/goldsplit/remote-worker [--json]
```

Lists every retained submission for `--miner-hotkey` with its typed outcome, reason code, stated cause, and next step (reading the same read-only snapshot helpers as `chain-reservation-status`). Repeatable `--evidence-root` reopens `qualification.execution` artifacts showing per-rank load, call counts, CUDA-graph capture, and stock routing across both SGLang and vLLM; repeatable `--remote-spool-root` joins lease/transport history and request-scoped `worker_log` crash diagnostics.

### `chain-evaluation-lease`

```bash
python -m goldsplit.cli chain-evaluation-lease \
  --config /srv/goldsplit/sealed/evaluation-lease.json preview
```

One-shot store operator driven solely by `--config <ABS_JSON>` (no env fallbacks or path defaults):

| Subcommand | Behavior |
|---|---|
| `preview` | Read the next canonical FIFO member IDs without mutating the store |
| `claim` | Claim the next canonical FIFO lease (not idempotent across output crashes — inspect store before retrying) |
| `requeue-expired --authority <JSON>` | Restore an exact expired cohort carrying worker publications under `goldsplit-validator-downtime-requeue-authority-v1` (`reason = validator_worker_unavailable`); repeat refresh requires `allow_repeat_refresh` |

### `chain-release-hold`

```bash
python -m goldsplit.cli chain-release-hold \
  --network <network> --netuid <netuid> --intake-db chain_intake/intake.sqlite3 \
  --reservation-id <64-HEX-ID> --reason "lane repaired; rerun"
```

Returns one `held` or `no_decision` reservation to `published` (if a worker publication exists) or `transport_retry`, persisting `--reason`. Never signs, settles, crowns, or modifies evidence.

### `chain-snapshot` and `chain-snapshot-verify`

```bash
python -m goldsplit.cli chain-snapshot \
  --intake-db chain_intake/intake.sqlite3 --audit-log chain_intake/chain-audit.jsonl \
  --object-store-bucket <PRIVATE_BUCKET> --sealed-input inputs=/srv/goldsplit/sealed-inputs

python -m goldsplit.cli chain-snapshot-verify \
  --manifest-key <MANIFEST_KEY> --object-store-bucket <PRIVATE_BUCKET> \
  [--restore-root /fresh/private/staging]
```

`chain-snapshot` uploads a consistent SQLite online backup, redacted audit journal, DB-referenced worker publications and settlement evidence, plus explicit repeatable `--sealed-input NAME=PATH` roots (never models, OCI images, wallets, or caches). Default prefix: `goldsplit/validator-archive/v1` (`GOLDSPLIT_VALIDATOR_ARCHIVE_PREFIX`); supports `--object-store-*` and `GOLDSPLIT_OBJECT_STORE_*` / `AWS_*` keys. `chain-snapshot-verify` semantically reopens the snapshot (or stages a verified restore plus `restore-map.json` into a nonexistent `--restore-root` without touching live state). See [Finalized intake loop](../validator-guide/chain-loop.md).

## Weight publication and distribution

Production deployments split weight production (`python -m goldsplit.chain.weight_offer_service`), HTTP distribution (`serve-weights`), and chain signing (`follow-weights`). Direct `set-weights` remains for single-host reconciliation and all-uncrowned bootstrap.

### `set-weights`

```bash
python -m goldsplit.cli set-weights \
  --intake-db chain_intake/intake.sqlite3 --network <network> --netuid <netuid> \
  --half-life-blocks <blocks> --refresh-blocks <blocks> [--dry-run | --watch --interval 60]
```

| Option | Behavior |
|---|---|
| `--half-life-blocks`, `--refresh-blocks` | Required V1 emissions half-life and refresh cadence |
| `--dry-run` | Compute projection and print digest/status without journaling or signing |
| `--reconcile-only --validator-hotkey <SS58>` | Confirm pending publications from readback without loading a signer (exit `3` if stale refresh due) |
| `--release-hold <REASON>` | Append an audited release of a held publication without submitting |
| `--burn-hotkey <SS58>` | All-uncrowned bootstrap: project full pool to a registered burn hotkey; refuses once any crown or active claim exists |
| `--burn-to-subnet-owner` | Chain-resolved all-uncrowned bootstrap: resolves subnet owner from finalized metagraph and publishes through the durable intent/pending/confirmed journal (`require_current_crown=False`); refuses on any crown, active claim, activated composition, or foreign in-flight head; does not publish shared offers |
| `--wallet`, `--hotkey`, `--wallet-path` | Signer wallet and optional Bittensor wallets root (`bt.Wallet(path=...)`) |
| `--watch --interval <S>` / `--fallback-endpoint <WSS>` | Continuous loop (stops on nonretryable refusal); repeatable failover/archive `wss://` endpoints |
| `--weight-offer-path` / `--object-store-*` | Write publishable offer locally (`<intake-db>.current_weights.json`) and synchronously to an object store (`hippius|s3|minio|local|none`) |

Every live submission stamps `max(WeightsVersionKey, pinned_floor)` (refusing to sign if the chain hyperparameter is unreadable) and prints one `SET-WEIGHTS-PAYLOAD` line with the exact UID/weight vector.

### `mint-weight-gateway`, `mint-push-credentials`, `serve-weights`, and `follow-weights`

```bash
python -m goldsplit.cli mint-weight-gateway \
  --wallet-path /var/lib/goldsplit/wallets --wallet gateway --hotkey authority \
  --push-credentials /secret/push-credentials.json

python -m goldsplit.cli mint-push-credentials --path /secret/push-credentials.json [--retire-active]

python -m goldsplit.cli serve-weights \
  --object-store-provider hippius --object-store-bucket goldsplit-weights \
  --push-credentials /secret/push-credentials.json \
  --network <network> --netuid <netuid> --wallet gateway --hotkey authority \
  --wallet-path /var/lib/goldsplit/wallets --host 0.0.0.0 --port 8080

python -m goldsplit.cli follow-weights \
  --url http://weights-gateway:8080 --journal-db /var/lib/goldsplit/follower.sqlite3 \
  --network <network> --netuid <netuid> --wallet default --hotkey follower \
  --refresh-blocks <blocks> --expected-authority <authority-ss58> [--require-ingot] --watch
```

- **`mint-weight-gateway`**: writes mode-0600 secrets (**hotkey mnemonic only**; coldkey is disposable and not written) plus `AUTHORITY.json`; prints `authority_ss58` without printing mnemonics. `--force` overwrites and rotates active push secrets.
- **`mint-push-credentials`**: creates or rotates mode-0600 HMAC credentials (`--credential-id`, `--retire-active`). Resolved from `--push-credentials`, else `GOLDSPLIT_WEIGHT_PUSH_CREDENTIALS`, else `GOLDSPLIT_WEIGHT_PUSH_KEY`.
- **`serve-weights`**: exposes permit-gated signed `GET /v1/current-weights` and optional HMAC `PUT /v1/current-weights` backed by `--object-store-provider` (`hippius|s3|minio|local|none`, `--object-store-key` default `current_weights.json`, `--object-store-root` for `local`, `--max-skew-seconds` default `60`).
- **`follow-weights`**: keeps its own `--journal-db` (never opens the intake DB), pins `--expected-authority` (default: on-chain subnet owner), accepts repeatable `--fallback-endpoint`, and falls back to the last authenticated offer for up to 12 hours before burning to the subnet owner — unless `--require-ingot` is set, which requires a fresh joint Ingot offer and refuses cached or burn fallback.

See [Shared current-weights endpoint](../validator-guide/settlement-and-weights.md#shared-current-weights-endpoint) and [Joint Ingot offers](../validator-guide/settlement-and-weights.md#joint-ingot-offers).

## Environment checks and model provisioning

```bash
python -m goldsplit.cli compat [--sglang-version <ver | vllm:<ver>>]
python -m goldsplit.cli chain-compat
python -m goldsplit.cli model-provision /srv/models/model /srv/goldsplit/model-pub \
  [--expected-content-digest <sha256>] [--workers <n>]
```

`compat` verifies installed SGLang seams against the pinned version or runs vLLM seam checks when `--sglang-version vllm:<ver>` is supplied. `chain-compat` validates the installed Bittensor SDK API offline. `model-provision` seals a clean model tree into a content-addressed publication and receipt for OCI arena mounts. See [Runtime compatibility](../dev/sglang-tracking.md) and [Model provisioning](../engine/model-provision.md).

## Exit behavior

Non-zero exit codes indicate parser errors, explicit refusals, or failed local checks (`check` also uses `3` for incomplete `NO_DECISION`; `set-weights --reconcile-only` uses `3` when stale refresh is due). Exit `0` means the command completed, not necessarily terminal on-chain confirmation — automation must inspect typed JSON output, receipts, or durable journal records.

Source: [`goldsplit/cli.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/cli.py).
