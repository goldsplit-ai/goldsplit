# Troubleshooting and failure reference

Diagnose any local check error or on-chain rejection from its exact tool output, durable lifecycle status, and typed reason code.

## Diagnostic tools

Use `explain` on any published qualification product, worker stderr log, or retained evidence directory, and `chain-miner-report` to list every retained submission for a hotkey:

```bash
# Plain-English verdict, failure cause, and per-rank kernel execution:
python -m goldsplit.cli explain qualification-product.json --log worker.stderr
python -m goldsplit.cli explain --evidence-dir retained-run/

# Every retained submission for one hotkey (operator-run or on a retained intake DB):
python -m goldsplit.cli chain-miner-report \
  --intake-db chain_intake/intake.sqlite3 \
  --miner-hotkey <SS58_HOTKEY> \
  --evidence-root /path/to/evidence-store  # optional, repeatable; add --json or --remote-spool-root
```

The [dashboard](https://dash.goldsplit.ai) says why a submission failed as soon as its result lands. For a crash it shows the error, what the error means, and the file and line where it surfaced. The GPU reports a kernel fault late, so that line can come after the kernel at fault. The full log opens eight hours after the result, unless the arena keeps raw logs closed until its hidden test is retired. The first 4 KB of the run's summary opens then either way.

### Local CLI exit codes and output layers

Use the point where local output stops to pinpoint the failing layer before running a full GPU check:

| Command / output | Exit | What happened | Next step |
|---|---:|---|---|
| `scan`: TOML or path error before summary | `2` | Manifest syntax, invalid `abi_version` / `mode`, missing file, or traversal/symlink. | Fix bundle-relative paths and manifest fields ([Bundle and manifest schema](../reference/manifest-schema.md)). |
| `scan`: `[VIOLATIONS]` | `2` | Static policy failed (banned import, undeclared binary/artifact, invalid `.safetensors`). | Fix every reported file/line and remove non-source artifacts. |
| `scan`: `[BROKEN KERNEL]` | `2` | Static Triton `@triton.jit` compilability defect (e.g. `triton.next_power_of_2` inside kernel). | Move host computations outside `@triton.jit` as `tl.constexpr`. |
| `verify`: registration or signature error | `2` | Variant domains overlap/conflict, entry failed to import, or callable signature mismatches the slot ABI. | Fix overlapping domains or entry signature ([Slots, targets, and ABIs](slots.md)). |
| `verify`: `[INTERFACE OK]` | `0` | Entrypoints imported and passed signature smoke test (no GPU math or graph run). | Run GPU `goldsplit check` in the published arena image. |
| `check`: audit + graph pass | `0` | Every claimed address and rank passed eager audit and captured graph execution. | Profile full-engine throughput against baseline. |
| `check`: candidate fail or `Early stop: gross numerical audit violation` | `2` | Numerical mismatch (`< bar - 0.03` early-stops before graph phase), capture failure, or exception. | Inspect retained receipts and logs under `--output`. |
| `check`: incomplete / `NO_DECISION` | `3` | Too few audit windows or missing coverage — not a candidate math failure. | Run with the arena's full `development-requests.json`. |

`check` prints one row per claimed slot and rank after each phase (`audit`, then `graph`):

```text
NODE ADDRESS | RANK | AUDIT WINDOWS | VIOLATIONS | WORST PASS | CAPTURED
model.layers.* | 0 | 24 | 0 | 1.0 | True
```

Inspect `AUDIT WINDOWS` (must meet `--minimum-audit-windows`, default `4`), `VIOLATIONS` (must be `0`), `WORST PASS` (lowest passing-row fraction across 256-row windows, bar `0.75`), and `CAPTURED` (`True` on the `graph` phase for every captured slot).

## Verdicts and lifecycle states

```mermaid
flowchart LR
    I["Intake<br/>fetch & decrypt"] --> Q["Published<br/>queue"]
    Q --> S["Speed<br/>Policy 24/25"]
    S --> A["Audit A<br/>eager + KV"]
    A --> T["Pristine T<br/>8 metrics"]
    T --> P["qualified<br/>(hotkey spent)"]
    S -. "below bar / slower" .-> F["failed<br/>(hotkey spent)"]
    A -. "audit_not_covered" .-> N["no_decision<br/>(hotkey preserved)"]
    T -. "stock_drift" .-> N
```

| Verdict | Meaning | Hotkey spent? | Miner action |
|---|---|---:|---|
| `PASS` | Speed, service, audit, graph, and Pristine T gates all passed | Yes | Enters `qualified`; settlement and reward credit run separately. |
| `FAIL` | Candidate code, packaging, speed, audit, or quality violated a requirement | Yes | Fix source, package a new `content_hash`, and submit from a fresh hotkey. For an `engine_files` entry a new `serve.json` alone isn't enough ([copies](engine-files.md#copies-and-review)). |
| `NO_DECISION` | Validator infrastructure, coverage, or stock-drift uncertainty | **No** | Preserve the proposal identity; wait for operator retry or resubmit. |

### Submission lifecycle states

All 11 durable states in [intake.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py) (`chain-status` shows public reveals only, not this private state machine):

| Status | Meaning |
|---|---|
| `deferred` | Queue reached `max_pending = 256`; waits in FIFO order and activates automatically as capacity opens. |
| `reserved` | Finalized reveal admitted and waiting for a fetch lease. |
| `fetching` | Validator is downloading, decrypting `.sealed`, extracting, and verifying `content_hash`. |
| `transport_retry` | Transient DNS, timeout, or 5xx fetch error; eligible for automatic retry under the same hash. |
| `published` | Immutable worker tree and fingerprint exist; waiting in the arena qualification queue. |
| `qualifying` | Policy 24/25 speed boots against retained stock reference, then eager Audit Role A and Pristine T. |
| `qualified` | Complete audited `PASS` retained; eligible for settlement and v1.7 credit. |
| `no_decision` | Retryable infrastructure, coverage, or stock-drift uncertainty; hotkey preserved. |
| `held` | Automatic progress paused by retry, capacity, or safety policy; requires operator release. |
| `failed` | Terminal candidate rejection or qualification `FAIL`. |
| `expired` | Terminal finalized-block SLA expiry (`500,000` blocks) or closed-target park before claim; hotkey preserved. |

## Failure mode and fix playbook

### Intake, packaging, and target rejections

| Code / symptom | Verdict & hotkey | Cause & fix |
|---|---|---|
| `fetch` (URL / TLS / timeout) | `FAIL` (spent) | Non-canonical HTTPS, private/loopback IP, credentials/fragment in URL, > 5 redirects, or > 60 s DNS/TLS/transfer deadline. Use `chain-publish` or verify anonymous HTTPS reachability ([Submit on-chain](submitting.md)). |
| `fetch` (decryption / hash / bounds) | `FAIL` (spent) | `.sealed` encrypted with wrong key, bundle edited after packaging, or limits exceeded (64 MiB archive, 256 MiB extracted, 4,096 files, 16 MiB file, 8 MiB inspectable, 32 MiB total). Freeze the tree and re-run `chain-publish`. |
| `manifest` / `candidate_kernel_does_not_compile` | `FAIL` (spent) | Unsupported `abi_version`, `mode != "slot"`, overlapping parent/child addresses, duplicate slots without unique `variant`, `num_tokens`/`max_num_tokens` on `forward_pass` roots, or untraceable `@triton.jit`. Run `scan` and `verify`. |
| `target_unavailable:<target>` | Parked (**not** spent) | **Scheduler-only intake gate:** an `engine` or `engine_weights` bundle claimed only unaudited scheduler slots (`queue_order`, `batch_policy`, `sglang.*`) on a stock baseline with no crowned model/cache (for example `target_unavailable:engine` or `target_unavailable:engine_weights`). Pair scheduler slots with a model node or `tree_cache` ([Slots, targets, and ABIs](slots.md)). |
| `copy_of:<id>` (`miner_copy`) | `FAIL` (spent) | Containment-based copy check matched an earlier miner submission over the import closure. Renaming or reformatting does not bypass fingerprinting ([Anti-copy](../security/anti-copy.md)). An `engine_files` entry is [compared whole](engine-files.md#copies-and-review). |
| `copy_of:validator_reference:<name>` (`validator_reference`) / `duplicate_of` | `FAIL` (spent) | Matched a published validator example bundle or a byte-identical prior loser. Submit original optimization code, not repackaged controls. |
| `hotkey_already_evaluated` | Rejected (already spent) | Hotkey already reached a finalized `PASS` or candidate `FAIL` (`max_evaluated_per_hotkey = 1`). Register a new hotkey. (`NO_DECISION`, `target_unavailable:*`, and `finalized_block_sla_expired` preserve the hotkey.) |

### Speed and service gates

Qualification runs up to 2 fresh candidate boots on the same physical lane as the retained 2-boot stock reference and grades the **slower** candidate boot:

| Reason code | Cause & fix |
|---|---|
| `below_payment_bar` | Slower-boot speedup fell below the arena's margin (`1.015x` unless its kit names another) over the best paid `PASS` (or stock), or boot 1 tripped the futility margin. Audit A and Pristine T are skipped; submit a larger gain. |
| `speed_threshold_not_met` | Statistical lower bound `exp(estimate - z * se)` stayed inside the noise band (`<= 1.0`). Increase real serving gain or reduce boot-to-boot variance. |
| `candidate_slower` | Timed windows measured candidate slower than baseline beyond the noise band. Profile on the exact arena hardware and workload. |
| `service_floor_not_met` / `service_tail_floor_not_met` | Pooled per-user decode throughput dropped below the sealed p50 floor (`service_floor_not_met`) or p10 tail floor (`service_tail_floor_not_met`). |
| `service_ttft_not_met` / `service_itl_not_met` | Exceeded sealed TTFT p95 or streaming ITL p99 ceiling at a sealed load. |
| `service_speed_bar_not_met` / `bar_first_token_not_met` / `bar_slowest_tenth_not_met` / `bar_stall_not_met` | In an arena scored at a per-user speed: the middle reply's speed, the wait for a first token, the slowest tenth's speed or the longest stall's p99 missed its limit even at the lightest load. At heavier loads a missed limit doesn't fail an entry, it only sets where the entry is scored. One pause of the whole engine longer than the stall limit misses it at that load, because more than 1% of the replies are being written at any moment. |
| `service_contract_not_met` / `load_regression` | Pooled service attainment regressed (`service_contract_not_met`) or a single load's upper bound regressed beyond its margin (`load_regression`). |
| `service_revenue_zero` | Effective API-priced revenue under the sealed service promise was zero. Check that replies finish within contract. |
| `service_drain_regression` / `service_long_turns` | **Qwen4 streamed-output gates:** full-replay through-drain throughput dropped below `97%` of stock (`service_drain_regression`), or replies over `2,000` tokens missed the promise (`service_long_turns`). Balance `batch_policy` concurrency against long-turn completion. |
| `lost_potential` *(not a failure)* | Evaluation passed (`PASS`), but speedup did not clear the arena's reward margin (`1.5%` unless its kit names another) over the best earlier paid `PASS` in the reward group ([How rewards work](incentives.md)). |

### Audit Role A, prefix cache, and CUDA graphs

| Code / symptom | Verdict & hotkey | Cause & fix |
|---|---|---|
| `slot_audit_failed` | `FAIL` (spent) | **Zero-tolerance:** any single 256-row window with `< 75%` passing rows fails. Row tolerance is `clamp(max(row_floor, 3 * twin_p90), row_floor, 0.40)`. vLLM has no `forward_native` twin (runs stock twice) and relies on the arena's `row_floor_ppm` (e.g. `150000` = 15% on Qwen4); its engine start-up steps are not graded. Match stock formula, scaling, mask, dtype, and KV/state writes at live shapes. |
| `audit_not_covered` | `NO_DECISION` (**not** spent) | Too few audited calls/windows ran to grade the slot. Validator re-evaluates; locally, use the arena's full development requests. |
| `completed(captured=false)` / `never invoked inside a CUDA-graph capture` | `FAIL` (spent) | Claimed node ran only eagerly on at least one rank. Remove shape filters that exclude captured batches and fix capture blockers ([CUDA graph safety](graph-safety.md)). |
| `candidate_never_executed` | `FAIL` (spent) | Every rank loaded the slot, but no call routed to your candidate (or `tree_cache` returned `None` on every engine). Ensure node domains only constrain `dtype`, `last_dim`, `architecture` (`sm90`/`sm103`), or `graph_mode`, and `tree_cache` declares no filters. |
| `tree_cache` KV content or handoff error | `FAIL` (spent) | Served stale/reused KV bytes, retained pages across flush, moved a request's own slots, used non-whole-page lengths, or replaced a protected handoff on the instance/class. Override methods in the subclass returned by `entry(cache)`. (`state validation is unavailable for this hybrid pool` is validator-side `NO_DECISION`; `this hybrid runtime disables prefix caching` means `tree_cache` is unavailable on that arena.) |
| `VLLM_ENGINE_READY_TIMEOUT_S` / `candidate_exception` | `FAIL` (spent) | Candidate raised at load/run time or exceeded vLLM's startup timeout (commonly from slow cold JIT/compilation). Inspect worker stderr via `goldsplit explain --log`. For an `engine_files` entry, a server or the router ended, wasn't healthy in time or gave an answer that [fails the entry](engine-files.md#how-the-validator-runs-it). The text ends with the last 4 KB the servers printed. |

??? note "Capability routing checklist (`CallDescriptor`)"
    If a claimed node loads but never executes (`candidate_never_executed` or zero audit windows in `check`), inspect its declared routing filters:

    - Live node routing populates **only** `dtype`, `last_dim`, `architecture`, and `graph_mode`.
    - Constraining any other key (such as `model`, `phase`, `head_dim`, or `tp_size`) fails closed and leaves stock serving every call; remove it.
    - Use canonical GPU architecture names (`sm90`, `sm103`), not marketing names.
    - Check that manifest `dtypes` and `metadata` JSON intersections are non-empty.
    - `tree_cache` binds once with an empty descriptor and must declare no `dtypes`, `architectures`, or `metadata`.

??? note "Exact `tree_cache` error strings"
    - `tree_cache entry ... must be callable with only the runtime cache`: define a synchronous `entry(cache)` returning `type(cache)`, a concrete subclass, or `None`; omit `prepare`.
    - `tree_cache: the cache served a page that does not hold the KV the engine computed for its prefix`: stale/reused slot, page retained across flush, missing host-tier restore, or cross-namespace page (`FAIL`).
    - `tree_cache: it replaced match_prefix on the instance ...` / `... on its class, which skips the check`: never monkey-patch or delete guarded handoffs after binding; override them in the returned subclass (`FAIL`).
    - `tree_cache: state validation is unavailable for this hybrid pool`: validator lacks coverage for that hybrid/recurrent layout (`NO_DECISION`, hotkey preserved).
    - `tree_cache: this hybrid runtime disables prefix caching`: arena engine config disables radix caching; `tree_cache` is not an open target on that arena.

### Pristine T quality

After the timed engine tears down, Pristine T scores paired rollouts against the pristine reference across up to 9 calibrated metrics:

| Metric family | Exact metrics | What it catches |
|---|---|---|
| Paired entropy & residual | `entropy_delta`, `entropy_residual` | Distribution shift or logit sharpening (two-sided `±0.009` on Qwen4 `entropy_delta`). |
| Negative log-likelihood | `mean_nll`, `worst_nll` | Average and worst-prompt log-likelihood degradation. |
| Tail behavior | `tail_excess_nll`, `tail_rate` | Rare catastrophic token-level errors masked by the mean. |
| Seeded token match | `pick_mismatch`, `pick_excess`, `token_mismatch` | Token-selection divergence on seeded temperature-1 replays. |

- **`quality_regression` (`FAIL`, terminal, no retry):** A candidate metric interval breached its calibrated bound (or cumulative `added_delta` on weight-bearing bundles). Check numerical precision, quantization scales, and graph-replay staleness.
- **`<metric>.stock_drift` (`NO_DECISION`, hotkey preserved):** The stock reference itself drifted beyond `stock_envelope`. Never attributed to your bundle ([Quality decisions](../validator-guide/fidelity.md#quality-decisions)).

### Optional arena bundle review

**Applies only on arenas whose operator enables `pruning_review_root`.** Before a bundle's first GPU claim on those arenas, an operator source review can reject with:

- `routed_expert_pruning`: served code drops routed experts that stock keeps (fails even when numerical audit tolerances pass).
- `repackaged_upstream_pr`: submission repackages an existing upstream runtime PR instead of original work.

An [`engine_files` entry](engine-files.md#copies-and-review) can fail with `repackaged_upstream_pr` too, and has two reasons of its own in place of the first, `drops_experts_or_layers` and `games_the_measurement`.

Unreviewed bundles wait in queue without failing until the review verdict is recorded.

## Reporting an issue to an operator

Include your `content_hash`, target ID, arena/stack digest, last durable status, reason code, and receipt or product digest — never wallet secrets or private bucket credentials. Reference implementations: [miner_feedback.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/miner_feedback.py) and [explain.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/explain.py).
