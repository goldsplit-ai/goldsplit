# Audit and pristine quality

Goldsplit enforces correctness through untimed **Audit Role A**, **prefix-cache content
checks**, and candidate-free **Pristine T** teacher scoring. Local `verify` and `check`
runs provide developer feedback only; validator qualification holds crown authority.

| Layer | Where it runs | What it checks | Crown authority |
|---|---|---|---|
| `verify` / `check` | Miner container | Entry signatures, local node audit, and graph capture on public prompts | No |
| **Prefix-cache content check** | Candidate engine (timed and/or Audit A) | Reused KV pages match hashes of engine-computed pages for their prefix | Defense in depth |
| **Audit Role A** | Fresh eager OCI container (`disable_cuda_graph=True`) | Exact slot x TP-rank live-call numerical comparison vs stock | Yes |
| **Pristine T** | Candidate-free OCI container (empty stack) | Per-token teacher NLL, entropy, tail, and seeded-pick metrics on timed text | Yes |

## Registered Audit Role A

When an arena seals a `SlotAuditPolicy`, qualification launches a fresh, untimed, eager
container (`disable_cuda_graph=True`, including prefill graphs) after a speed `PASS`.
Validator controls listed in `audit_control_delta_digests` also run Audit Role A after a
speed non-`PASS` (never Pristine T) so wrong-output controls can be verified end to end.

- **8 GB host KV cap:** `_audit_engine_config` caps host KV to **8 GB** on both runtimes
  (`hicache_size` on SGLang; `kv_transfer_config` `cpu_bytes_to_use[_per_rank]` on vLLM),
  avoiding multi-minute host allocation while exercising host eviction and reload.
- **Shape-preserving batches:** Replays 1 warmup plus the first charged batch of each
  distinct `(concurrency, request_geometry)` shape (`audit_toplogprobs_num = 0`),
  preserving DP padding and collectives.
- **Process controls:** Maps `SlotAuditPolicy` to `GOLDSPLIT_SLOT_AUDIT`,
  `GOLDSPLIT_SLOT_AUDIT_SEED` (shared across ranks so collectives stay lockstep), and
  `GOLDSPLIT_SLOT_AUDIT_FLOOR_PPM` (default `20_000` = 2%, max `400_000`; Qwen4 uses
  `150_000`). Timed sessions leave audit env vars empty; an audit receipt there is an error.
- **Pre-GPU pruning gate:** When `pruning_review_root` is configured, `pruning_review.py`
  reads optional operator-written verdict JSON files (`goldsplit-pruning-review-v1`)
  before first GPU claim—holding unreviewed claims and failing negative verdicts as
  `routed_expert_pruning` or `repackaged_upstream_pr`, and those of an `engine_files` entry as
  `drops_experts_or_layers`, `games_the_measurement` or `repackaged_upstream_pr`
  ([Pipeline](../architecture/pipeline.md#4-qualification-queue-and-admission)).

```text
row_tol = clamp(max(row_floor, 3.0 * twin_p90), row_floor, 0.40)
PASS    when passing_rows / 256 >= 0.75 on every compared call (zero violations)
```

=== "vLLM"

    `integrations/vllm_plugin.py` has no `forward_native` twin: it snapshots mutated
    inputs/state, runs stock **twice** to measure stock variance, restores state, runs
    the candidate, and grades outputs + live state rows under the `0.75` bar. Deterministic
    ops therefore rely on the sealed `row_floor_ppm` (e.g. `150_000` on Qwen4). Engine
    start-up steps are not graded: the audit begins once `compile_or_warm_up_model` returns.

    A fully sampled vLLM Gated DeltaNet audit tracks **validator-owned stock state**
    across speculative decode steps without coupling to any candidate scratch format.
    Interior speculative scratch pages within a Mamba block may use any private layout
    (full matrices, rank-one logs, deferred flushes, or side storage); both stock calls
    seed from stock history on continuing requests while the candidate keeps its own
    bytes. Layer outputs, convolution state, prefill/non-speculative rows, exported
    checkpoints, and active block-boundary slots are compared physically against stock.
    Speculative arenas seal `audit_max_new_tokens > 2` to exercise multi-step carry-over.
    The timing and pristine teacher roles do not load the audit overlay.

=== "SGLang"

    `integrations/sglang_nodes.py` grades candidate outputs and state rows against stock
    plus `BaseFusedOp.forward_native` under the same `0.75` bar and `[row_floor, 0.40]`
    clamp. MoE audits run stock first on original inputs, copy stock outputs before
    candidate writes, and exclude unused DP padding.

??? note "Production audit canary"
    Before activating an arena, retain four controls on the production image/model/policy:
    honest `PASS` with clean reopen; wrong-output control (`audit_control_delta_digests`
    when speed fails) exiting `slot_audit_failed`; timed sessions with empty audit env and
    no audit receipt; and mutated copies rejected on reopen.

## Audit outcomes

The trusted host grades canonicalized decimal receipts without importing PyTorch
(`goldsplit/audit_gate.py`):

| Outcome | Reason | Condition |
|---|---|---|
| `PASS` | — | Exact slot x TP-rank/PID matrix present, every member meets minimum calls, 0 comparison errors, every compared call `>= 0.75` |
| `FAIL` | `slot_audit_failed` | Any compared call scores below its bar, or a candidate output is uncomparable (terminal; graded before coverage) |
| `NO_DECISION` | `audit_not_covered` | Missing, malformed, duplicate-PID, or under-minimum receipts; requeues the bundle as an audit-role shortfall |

No near-miss tolerance applies: one call below its bar fails the bundle. A stock
baseline exception logs `baseline_refused` (lowering coverage, never failing the
candidate). Composed incumbent slots require rank coverage but are excluded from the
candidate delta's grade.

## Prefix-cache content check

A `tree_cache` bundle can skip prefill by returning fake hits whose KV blocks were never
computed for the served prefix. Both runtimes hash KV pages/blocks bound to their token
prefix on request finish and require served blocks to match a recorded pair:

- **SGLang (`sglang_cache.py`, `sglang_cache_state.py`):** Verifies full-attention KV on
  timed roles and sliding-window/recurrent state in Audit Role A; host-memory tiers that
  restore exact bytes pass.
- **vLLM (`vllm_cache_audit.py`):** Wraps `GPUModelRunner.finish_requests` (record) and
  `update_requests` (check) on every TP worker across MLA, indexer, DSpark, and
  Mamba-family state groups, folding `matched_ratio` into Audit A receipts.
- **Audit-only mode (`GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1`):** Moves GPU page hashing
  out of timed speed roles into untimed Audit Role A (used on Qwen4) while keeping cache
  handoff guards and completion receipts on timed runs.

A content mismatch stops the engine and is receipted to the candidate. Because the check
runs inside the candidate process, it is defense in depth; Pristine T is the semantic
gate ([The prefix cache](../architecture/slot-contract.md#the-prefix-cache)).

## Quality decisions

After candidate lifetimes are quiescent, **Pristine T** launches a candidate-free engine
on an empty stack and teacher-forces the retained output tokens of the last candidate
boot alongside `executions[0]` (stock rollout) and `executions[1]` (independent stock
control) of the **1 stored stock pair**.

Timed replay enforces `top_logprobs_num == 0`; top-k log-probability metrics are
retired. `reference_quality.py` grades strictly over **9 per-token teacher metrics**:

| Metric | Definition | What it catches |
|---|---|---|
| `mean_nll` | Mean per-token teacher NLL across a turn | Broad semantic or numerical degradation |
| `worst_nll` | Maximum single-token NLL in a turn | Isolated token corruption (from `>= 4` prompts, stock-drift bound may drop its 1 most extreme prompt) |
| `tail_rate` | Share of tokens with `target_nll > nll_tail_threshold` | Sparse corruption and (when `two_sided`) missing tail from sharpening |
| `tail_excess_nll` | `sum(max(0, nll - nll_tail_threshold)) / token_count` | Severity of high-loss outliers; also `two_sided` against sharpening |
| `entropy_residual` | `mean_nll - mean(H*_t)`, token-weighted across prompts (`H*_t` = teacher entropy over served top-p nucleus) | Distribution shift and greedy/logit-sharpening cheats under temperature-1 sampling |
| `entropy_delta` | Token-weighted paired change in `entropy_residual` vs stock per turn (e.g., Qwen4 `±0.009` two-sided) | Sharpening or degradation relative to stock even inside absolute bounds |
| `pick_mismatch` | Share of tokens disagreeing with T's seeded pick (`GOLDSPLIT_SEEDED_SAMPLING=1`, wire `ORQ5`) | Non-seeded or substituted sampling; stock's own rate is bounded outright |
| `pick_excess` | Per-turn misses beyond `0.5 * sum(1 - p_t(y_t))` (half a fresh draw's expected misses) | Isolated unseeded or pre-computed turns hidden inside a low mean |
| `token_mismatch` | `pick_mismatch` counted over all graded tokens instead of reply by reply | Drafts kept late in long replies, which barely move a mean over replies |

Grading binds a frozen `CalibrationManifest` (reference, arena, runtime, model,
hardware, workload, `familywise_z`, per-metric bounds) and applies four rules:

- **Stock-drift control:** If `stock_drift_upper_bound > stock_envelope`
  (`<metric>.stock_drift`) or `thresholds_frozen` is false (`calibration.provisional`),
  the verdict is `NO_DECISION`, never candidate `FAIL`.
- **Two-sided and floors:** `two_sided=True` tests both regression and `.lower_bound`,
  catching logit sharpening that lowers teacher NLL to inflate draft acceptance.
  `absolute_floor` enforces the candidate's absolute interval (`.absolute_floor`).
- **Cumulative weight cap:** On [`engine_weights`](../reference/target-catalog.md)
  arenas, `candidate_delta` caps total drift from stock while `added_delta` bounds extra
  loss over the parent's `quality_lost`: `min(candidate_delta, kept_quality + added_delta)`.
- **Boundary rule:** `teacher-familywise-upper-bound-v1` fails any interval overlap
  terminally (`FAIL` / `quality_regression`); `teacher-familywise-v1` returns
  `NO_DECISION` on candidate overlap. Passing closes the graph proof against stale
  capture-time replays.

## Source anchors

- [Audit authority](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/resident_audit_authority.py), [rolling receipts](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit.py), and [Torch-free audit gate](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit_gate.py)
- [SGLang node audit](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_nodes.py) and [vLLM plugin audit](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py)
- [SGLang cache check](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache.py), [state audit](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache_state.py), and [vLLM cache check](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_cache_audit.py)
- [Pristine quality scorer](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/reference_quality.py), [wire protocol](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/reference_protocol.py), [prefix-sorted teacher executor](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/reference_execution.py), and [calibration](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/calibration.py)
