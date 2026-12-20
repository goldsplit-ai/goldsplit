# Deployment readiness

Bring a validator host from a fresh checkout to a verified intake pass, private recovery snapshot, commissioned arena supervisor, and split-role weight pipeline. Record `git rev-parse HEAD`, `python --version`, `python -m pip freeze`, and command outputs at each step as commissioning evidence.

## 1. Install and run contract checks

Goldsplit requires Python 3.10+. On a CPU validator host, install the CPU/dev extras and run the contract suite:

```bash
git clone https://github.com/goldsplit-ai/goldsplit.git && cd goldsplit
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && python -m pip install -e ".[cpu,dev]"
pytest -q && git rev-parse HEAD && python --version && python -m pip freeze
```

On a GPU worker host, install your reviewed CUDA-matched PyTorch and vLLM or SGLang stack first, then install Goldsplit without replacing them (see [GPU setup](../dev/gpu-setup.md)).

## 2. Check runtime and chain compatibility

Run the static seam canary matching your arena runtime, plus the offline Bittensor SDK canary:

=== "vLLM"

    ```bash
    python -m goldsplit.cli compat --sglang-version vllm:<PINNED_VLLM_VERSION>
    python -m goldsplit.cli chain-compat
    ```

=== "SGLang"

    ```bash
    python -m goldsplit.cli compat
    python -m goldsplit.cli chain-compat
    ```

`compat` exits nonzero on a version mismatch or broken seam. Before treating a runtime build as arena-qualified, verify the empirical gates in [Runtime compatibility](../dev/sglang-tracking.md).

## 3. Local vs validator checks

Verify a known bundle locally before touching live chain state:

```bash
python -m goldsplit.cli scan examples/miner_node_identity
python -m goldsplit.cli verify examples/miner_node_identity
```

`scan` and `verify` check manifest routing, imports, and signatures on CPU; `python -m goldsplit.cli check` inside the published vLLM or SGLang arena image adds the first numerical check against stock. All three are local diagnostics only — validator qualification decides speed and quality. See [GPU setup](../dev/gpu-setup.md) and [Qwen4 & example kits](../miner-guide/examples.md) for local GPU workflows.

## 4. Prepare owner-private state directories

Keep `intake.sqlite3`, the private fetch root, and the immutable worker publication root separate under a validator-owned `0700` parent directory (no shared paths or symlinks):

```bash
umask 077
install -d -m 0700 chain_intake chain_intake/private
```

Production code checks directory owner, `0700` mode, regular file/WAL sidecars, and content identity; fix filesystem permissions rather than bypassing checks.

## 5. Exercise finalized intake

Run one intake-only pass against your finalized WebSocket endpoint and netuid, then run the exact command a second time to verify cursor and publication idempotency:

```bash
python -m goldsplit.cli chain-validate \
  --netuid <NETUID> --network <WSS_ENDPOINT> \
  --intake-db chain_intake/intake.sqlite3 \
  --private-root chain_intake/private \
  --publication-root chain_intake/worker \
  --audit-log chain_intake/chain-audit.jsonl --once
```

`chain-validate` needs no wallet; qualification and settlement run separately in `standing_cpu_supervisor`. Intake enforces one evaluated submission per registered hotkey (infrastructure faults do not spend the hotkey). Each pass prints `PassResult` counters:

| Counter | Meaning |
|---|---|
| `seen` | Newly read finalized reveals, including invalid payload dispositions |
| `reserved` | New rows persisted in canonical finalized priority order |
| `published` | New hash-verified immutable worker publications |
| `copies` | Later submitted-delta copies demoted against an earlier miner or `validator_reference` |
| `rejected` | Terminal attributable intake failures |
| `held` | Work awaiting operator review or bounded retry |

## 6. Exercise private recovery snapshots

Install object-store support, upload one online SQLite + evidence snapshot to a private bucket, and verify a temporary restore plus a retained staging restore:

```bash
python -m pip install -e ".[object-store]"
python -m goldsplit.cli chain-snapshot \
  --intake-db chain_intake/intake.sqlite3 --audit-log chain_intake/chain-audit.jsonl \
  --object-store-bucket <PRIVATE_BUCKET> --object-store-endpoint <S3_ENDPOINT> --object-store-region <REGION>
python -m goldsplit.cli chain-snapshot-verify --manifest-key <MANIFEST_KEY> \
  --object-store-bucket <PRIVATE_BUCKET> --object-store-endpoint <S3_ENDPOINT> --object-store-region <REGION>
python -m goldsplit.cli chain-snapshot-verify --manifest-key <MANIFEST_KEY> --restore-root /srv/goldsplit/restore-drill-001 \
  --object-store-bucket <PRIVATE_BUCKET> --object-store-endpoint <S3_ENDPOINT> --object-store-region <REGION>
```

Confirm anonymous reads are denied and never upload wallets, models, OCI images, or caches. Restore drills always stage into a fresh directory.

## 7. Commission the arena and standing supervisor

Freeze the arena's service identity — runtime/engine/model digests, GPU topology and lane width, sealed replay slice and workload policy, capacity bounds, provider digest, and OCI resource policy — then render and launch via [Commissioning a new arena](new-arena.md).

Start `python -m goldsplit.chain.standing_cpu_supervisor --config <SEALED_CONFIG>` beside `chain-validate` over the same `intake.sqlite3`: run one qualification supervisor per worker (`enable_settlement=false`) plus one settlement supervisor (`enable_qualification=false`). See [Standing CPU supervisor](chain-loop.md#standing-cpu-supervisor).

## 8. Observe one complete reservation lifecycle

Before enabling daemon mode, retain evidence for controlled off-chain twin and live runs covering:

```text
reserved -> fetching -> published -> qualifying -> qualified -> leased settlement -> crowned / held
```

Verify four outcomes before enabling live intake:

- A faithful candidate earns one audited `PASS` and reopens without scheduling a second run.
- A faster corrupted control fails Audit A.
- An induced validator outage becomes retryable or `NO_DECISION`/`held` (never candidate `FAIL`).
- The lane measures and reuses its 2-boot stock reference while proving quiescence before Audit A and Pristine T.

## 9. Commission the split-role weight pipeline

Production weights separate projection, HTTP distribution, and chain signing so the hotkey signer never opens `intake.sqlite3`:

1. **Bootstrap before the first crown (optional):** run `python -m goldsplit.cli set-weights --burn-to-subnet-owner --watch` (or `--burn-hotkey <HOTKEY>`) in an all-uncrowned database; `--burn-to-subnet-owner` runs through the durable journal and stops at the first crown.
2. **Mint gateway and push credentials:** provision the HTTP gateway wallet/manifest with `python -m goldsplit.cli mint-weight-gateway` and HMAC push keys with `python -m goldsplit.cli mint-push-credentials`.
3. **Run the eval-side offer producer:** start `python -m goldsplit.chain.weight_offer_service --config <SEALED_CONFIG>` (single-store, static multi-arena, or Joint Ingot mode). It pushes signed offers to `serve-weights` and never signs chain extrinsics.
4. **Run the gateway and separate signer:** start `python -m goldsplit.cli serve-weights` backed by your object store, then exercise `python -m goldsplit.cli follow-weights --url <OFFER_URL> --journal-db <SIGNER_DB> --netuid <NETUID> --network <WSS_ENDPOINT> --refresh-blocks <BLOCKS> --dry-run` (add `--require-ingot` for joint Ingot offers) before enabling `--watch`.

See [Shared current weights endpoint](settlement-and-weights.md#shared-current-weights-endpoint) and [Emissions policy](../reference/emissions-policy.md).

## Production-readiness checklist

- Digest-pinned OCI runtime, seccomp policy, sealed model receipts, and verified GPU host CPU pins.
- Sealed `ArenaServiceProvider`, standing supervisor configs, evidence retention root, and scheduled `chain-snapshot-verify` drills.
- Monitoring on queue depth/age, `held`/`NO_DECISION` rates, worker heartbeats, disk/inode headroom, and `weight_reveal_monitor`.
- Written incident procedures preserving SQLite and evidence rows (never deleting rows to recover).

## Source anchors

- [Package metadata](https://github.com/goldsplit-ai/goldsplit/blob/main/pyproject.toml)
- [CLI parser](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/cli.py)
- [Private validator archive](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/archive.py)
- [Compatibility canary](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/compat.py)
- [Chain SDK canary](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain_canary.py)
