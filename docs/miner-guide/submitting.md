# Submit a proposal on-chain

Submitting a bundle commits its plaintext tree hash and an anonymous HTTPS URL to its encrypted `.sealed` archive via a hotkey-signed timelock commit-reveal. There is no TAO submission fee; intake admits one evaluated submission per registered hotkey (`max_evaluated_per_hotkey = 1`).

!!! success "Opens on Monday, 4 January 2027: DeepSeek V4.1 Flash 1214 on eight B300s, Bittensor SN97"
    - Submissions count from the opening block, which will be named here. Commit anything you sent earlier again.
    - `NET=finney`, `NETUID=97`, target `engine_files` ([how to write one](engine-files.md)), and
      `arena = "dsv41flash1214-b300-node-v1"` in the bundle's `[competition]` table. A bundle without that arena name is
      never graded and blocks its hotkey.
    - Stock and every entry run in the public image `docker.io/primarchlion/goldsplit-dsv41flash:1214` (27 GB). Its digest
      is on [the arena's page](https://github.com/goldsplit-ai/goldsplit/blob/main/examples/arena_inputs/dsv41flash/README.md).
    - The arena takes **100%** of SN97's miner weight. Until its first rewarded winner that weight is burned.
    - An entry is paid if it earns **4%** more per node-hour than the best paid entry, or than stock if there is none.
    - Registering a hotkey burns SN97's current registration cost. Each hotkey gets one graded submission in this arena,
      also if it has been graded in an earlier one.
    - The Qwen 4 35B arena closes when this one opens, and its winners are paid until then.
    - Follow your submission on the [dashboard](https://dash.goldsplit.ai/). `chain-status` does not work on SN97 yet.

```bash
# Fast path (after registering your hotkey and passing local scan/verify/check):
python -m goldsplit.cli chain-publish my_bundle --out dist/my_bundle.sealed
python -m goldsplit.cli chain-submit my_bundle --url "<PRINTED_HTTPS_URL>" \
  --netuid "$NETUID" --network "$NET" --wallet "$WALLET" --hotkey "$HOTKEY" --dry-run
python -m goldsplit.cli chain-submit my_bundle --url "<PRINTED_HTTPS_URL>" \
  --netuid "$NETUID" --network "$NET" --wallet "$WALLET" --hotkey "$HOTKEY"
```

## Mandatory encryption and disclosure window

`chain-package` and `chain-publish` **always** encrypt the gzipped tar archive using X25519 `SealedBox` (header `goldsplit-sealed-v1\0`) to the validator's public key before anything touches public storage. The validator decrypts inside private intake before verifying archive limits and `content_hash`.

Recipient key resolution order (fails closed — never falls back to plaintext):

1. `--encrypt-for <HEX>` CLI flag
2. `GOLDSPLIT_BUNDLE_PUBLIC_KEY` environment variable
3. `GOLDSPLIT_BUNDLE_KEY_URL` environment variable (HTTPS)
4. Default: `https://dash.goldsplit.ai/api/bundle-encryption-key`

!!! info "8-hour post-result disclosure delay"
    The dashboard withholds decrypted bundle source and raw logs until **8 hours after the final evaluation result**. Queue, running, and hold time do not count; scores and verdicts remain visible immediately. An arena can keep raw logs closed until its hidden test is retired. The submission page says so, and after 8 hours it shows the first 4 KB of your run's summary.

## Step-by-step commands

Confirm the operator's current announcement before signing: `NET`, `NETUID`, active `arena`, open `target`, opening block, and the designated [submission terms](../legal/submission-terms.md).

### 1. Prepare an isolated signing environment

Keep wallet keys off GPU hosts. From the repository root, create a Python 3.12 environment and check chain compatibility:

```bash
python3.12 -m venv "$HOME/.venvs/goldsplit-chain"
source "$HOME/.venvs/goldsplit-chain/bin/activate"
python -m pip install -e . bittensor==10.3.2
python -m goldsplit.cli chain-compat
```

Set your submission variables once and freeze the bundle directory (editing `my_bundle` after packaging changes `content_hash` and causes a validator hash mismatch):

```bash
NET="<NETWORK>"
NETUID="<NETUID>"
WALLET="<WALLET>"
HOTKEY="<HOTKEY>"
BUNDLE=my_bundle
BLOCKS=10
```

### 2. Register your hotkey (once per netuid)

Skip this step if the hotkey is already registered. Registration executes `burned_register` and requires coldkey authorization:

```bash
python -m goldsplit.cli chain-register \
  --netuid "$NETUID" --network "$NET" \
  --wallet "$WALLET" --hotkey "$HOTKEY"
```

### 3. Run local checks on the frozen bundle

```bash
python -m goldsplit.cli scan "$BUNDLE"
python -m goldsplit.cli verify "$BUNDLE"
```

`scan` and `verify` are local checks only; run `goldsplit check` in the arena container ([Your first kernel](your-first-kernel.md)) for live numerical and CUDA-graph verification. An `engine_files` entry skips `check`, which refuses that target ([Check it at home](engine-files.md#check-it-at-home)). See [Troubleshooting and failures](diagnostics.md) if any check reports violations.

### 4. Encrypt and host the `.sealed` archive

=== "S3-compatible bucket (recommended: chain-publish)"

    You own and pay for your bucket; the validator never receives your credentials and fetches only over anonymous HTTPS. Install the optional S3 client and configure your credentials in a private `.env` file:

    ```bash
    python -m pip install -e ".[object-store]"
    ```

    ```dotenv
    GOLDSPLIT_OBJECT_STORE_BUCKET=my-goldsplit-bundles
    GOLDSPLIT_OBJECT_STORE_ACCESS_KEY_ID=...      # falls back to AWS_ACCESS_KEY_ID
    GOLDSPLIT_OBJECT_STORE_SECRET_ACCESS_KEY=...  # falls back to AWS_SECRET_ACCESS_KEY

    # Optional for non-AWS S3-compatible services (custom endpoints default to path-style):
    GOLDSPLIT_OBJECT_STORE_ENDPOINT_URL=https://objects.example
    GOLDSPLIT_OBJECT_STORE_REGION=us-east-1
    # GOLDSPLIT_OBJECT_STORE_ADDRESSING_STYLE=virtual  # only if required by provider
    # GOLDSPLIT_OBJECT_STORE_PROVIDER=hippius          # preset: hippius | minio
    ```

    Publish and verify the encrypted archive:

    ```bash
    set -a && source .env && set +a
    python -m goldsplit.cli chain-publish "$BUNDLE" --out dist/my_bundle.sealed
    ```

    - **Object key:** `<prefix>/<content_hash>/<archive_sha256>.sealed` (default prefix `goldsplit/miner-bundles/sha256`).
    - **Automatic verification:** `chain-publish` encrypts locally, uploads with anonymous read access, re-reads stored bytes, and verifies **exact ciphertext byte equality over anonymous HTTPS**. Re-running never overwrites a conflicting key.
    - **Useful flags:** `--create-bucket` (new bucket), `--public-base-url https://cdn.example` (CDN/gateway origin), `--dry-run` (build locally and print planned key/URL without uploading).

=== "Self-hosted HTTPS (chain-package)"

    Package and encrypt locally for any public HTTPS host you control:

    ```bash
    python -m goldsplit.cli chain-package "$BUNDLE" --out dist/my_bundle.sealed
    ```

    Upload `dist/my_bundle.sealed` to a stable canonical HTTPS URL (`https://downloads.example.org/goldsplit/my_bundle.sealed`) that remains live through reveal, intake, and transport retries:

    - **URL requirements:** Public-routable host, TLS 1.2+ with valid hostname verification, no credentials, no fragment, no private/loopback IP, and no short-lived signed URLs (the revealed URL is public chain data).
    - **Verify hosting without decrypting:** Download the hosted URL anonymously and confirm its SHA-256 matches your local `dist/my_bundle.sealed` bytes. Never attempt to extract `.sealed` as a `.tar.gz` — it is validator-key ciphertext.

Copy the printed `content_hash` and `url`, and export `URL="<HTTPS_URL>"`.

### 5. Dry-run and submit on-chain

Always verify the exact commitment payload before signing:

```bash
python -m goldsplit.cli chain-submit "$BUNDLE" \
  --url "$URL" \
  --netuid "$NETUID" --network "$NET" \
  --wallet "$WALLET" --hotkey "$HOTKEY" \
  --blocks-until-reveal "$BLOCKS" \
  --dry-run
```

Confirm the printed `content_hash` matches step 4 and the canonical JSON payload fits within 1,024 bytes:

```json
{"v":1,"h":"<64-lowercase-hex>","u":"https://.../my_bundle.sealed"}
```

Submit for real by dropping `--dry-run`:

```bash
python -m goldsplit.cli chain-submit "$BUNDLE" \
  --url "$URL" \
  --netuid "$NETUID" --network "$NET" \
  --wallet "$WALLET" --hotkey "$HOTKEY" \
  --blocks-until-reveal "$BLOCKS"
```

The SDK encrypts the commitment for automatic reveal after `--blocks-until-reveal` blocks (default `10`). Finalized reveal position sets intake arrival order.

### 6. Inspect public chain state

```bash
python -m goldsplit.cli chain-status \
  --netuid "$NETUID" --network "$NET" \
  --wallet "$WALLET" --hotkey "$HOTKEY"
```

`chain-status` shows subnet block, UID/permit, and revealed commitments only. For private validator intake, qualification verdicts, and failure causes, check the [dashboard](https://dash.goldsplit.ai/) or follow [Troubleshooting and failures](diagnostics.md).

## Limits and intake rules

| Rule | Limit / behavior |
|---|---|
| Evaluated submissions per hotkey | `max_evaluated_per_hotkey = 1` (spent only on finalized `PASS` or candidate-fault `FAIL`; `NO_DECISION` and `target_unavailable:*` preserve the hotkey) |
| Queue capacity | `max_pending = 256` (overflow enters `deferred` and activates FIFO as capacity opens) |
| Entries per target and arena | 64 in 360 blocks, about 72 minutes. A later one closes as `target_epoch_admission_limit` and keeps its hotkey, so commit it again |
| Queue SLA expiry | `expiry_blocks = 500,000` finalized blocks (~69 days at 12 s/block) |
| On-chain payload | 1,024 bytes max, canonical JSON `{"v":1,"h":...,"u":...}`, canonical HTTPS URL |
| Archive size | 64 MiB max (`goldsplit-sealed-v1\0` recipient-encrypted gzip tar) |
| Extracted tree bounds | 256 MiB total, 4,096 files/members, 16 MiB per regular file, 8 MiB per inspectable source/config file, 32 MiB across all inspectable files |
| HTTP transport | 5 redirects max, 60 s absolute DNS/TLS/transfer/extraction deadline |
| Dashboard disclosure | Decrypted bundle and raw logs published 8 hours after final evaluation result; raw logs wait for the hidden test to retire where the arena keeps them closed |

Implementation references: [submit.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/submit.py), [publish.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/publish.py), [payload.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/payload.py), and [fetch.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/fetch.py). For credit and weight timing after a `PASS`, see [How rewards work](incentives.md).
