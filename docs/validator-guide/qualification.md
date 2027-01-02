# Qualification protocol

Version-3 qualification measures whether one submitted bundle improves one frozen
evaluation stack on a commissioned physical lane at acceptable quality. A trusted host
controller runs isolated OCI containers for **SGLang** and **vLLM**, owns every clock
and prompt, and seals a reopenable evidence package.

```mermaid
sequenceDiagram
    participant H as Trusted host
    participant L as Commissioned lane
    participant A as Audit Role A
    participant T as Pristine T
    opt no current stock reference
        loop 1 stock pair (2 fresh boots)
            H->>L: boot stock, condition, flush, replay N windows
        end
        H->>H: publish stock-reference.v1, end NO_DECISION
    end
    H->>H: start qualification and speed-stage clocks
    H->>L: candidate boot 1 (fresh process lifetime 1)
    H->>H: grade boot 1 (sealed futility margin may FAIL)
    H->>L: candidate boot 2 (fresh process lifetime 2)
    H->>H: grade speed + payment bar (below bar skips A and T)
    H->>H: select quality turns from stock boots 0 and 1 + candidate boot 2
    par PD lane (single-engine lanes run A then T)
        H->>A: eager audit on prefill GPUs
        A-->>H: slot x rank witness
    and
        H->>T: candidate-free teacher scoring on decode GPUs
        T-->>H: pristine quality evidence
    end
    H->>H: verify final quiescence and regrade
```

## Identities and speed policies

Before executing candidate code, the host binds three nested content-addressed
identities. Moving a publication or evidence store never changes these digests;
rebuilding equivalent source with new bytes does.

| Identity | What it fixes | Purpose |
|---|---|---|
| **Reservation** | Finalized arrival, hotkey, publication, target members, submitted delta | Keeps later bundles or miners from inheriting an attempt |
| **Qualification authority** | Frozen plan, candidate order, selection commitment, arena/calibration/runtime digests | Prevents mid-run experiment changes after admission |
| **Contribution identity** | Arena, target, delta, hotkey, exact incumbent and candidate stack/tree digests | Binds the retained measured result for settlement |

Every timed engine lifetime owns the entire commissioned lane alone. Speed policies
below version 24 served retired arenas and are refused on both fresh runs and reopens.

| Speed policy | Lane ownership | Timed reads | Scoring contract |
|---|---|---|---|
| **v24** | One engine owns all lane GPUs | Up to 2 fresh candidate boots vs 1 stock pair (2 boots) | API-priced revenue rate or streamed output + service gates ([Scoring](scoring.md)) |
| **v25** | One prefill/decode pair owns the lane | Same 2 candidate boots vs 1 stock pair | Same scoring and streaming-tail gates for disaggregated PD arenas ([Scoring](scoring.md)) |

## Execution timeline

1. **Stock reference (1 pair, 2 fresh boots).** When no reference exists for
   `(lane, stock launch, preflight SHA-256, workload, boot schedule)`, the controller
   runs one stock pair (`CANDIDATE_BOOTS = 2`, `reference_boots = 2`) as lifetimes 1–2
   of its evaluator process, publishes `goldsplit.qualification.stock-reference.v1` at
   `<evidence_root>/.stock-references/<identity>.json`, and exits `NO_DECISION` without
   reading the candidate ([New arena](new-arena.md#6-prove-then-connect)).
   - Stock and candidate both run as lifetimes 1–2 of a fresh evaluator process because
     replay rates degrade across later lifetimes inside one process and recover in a new
     process ([Reference position](../results/deepseek-v41-flash-pd.md#reference-position)).
   - Explicit reference import binds a retained stock publication to a replacement launch
     only after verifying unchanged runtime and timing-client code; never auto-substituted.
2. **Candidate boots (up to 2).** Replaces one registered target on the frozen incumbent.
   Boot 1 can exit early only on `FAIL` via `futility_margin` (or `below_payment_bar`
   with `bar_futility=1`). Passing requires both boots and a point estimate `>= payment_bar`
   (`1.015x` prior best rewarded PASS or stock); a pass below bar exits as terminal `FAIL`
   (`below_payment_bar`) and skips A and T ([Scoring](scoring.md)).
3. **Quality controls (no extra stock boots).** After a speed `PASS` and candidate
   quiescence, the controller binds selection entropy to the quiescence receipt and picks
   quality turns from the last candidate boot alongside `executions[0]` (stock rollout)
   and `executions[1]` (independent stock control) of the **1 stored stock pair**.
   Selection draws from the highest load's first timed window (or every load's first
   window when `quality_every_load` is sealed).
4. **Audit Role A and Pristine T.** Both roles are untimed and consume artifacts sealed
   by the speed stage. On a Policy 25 PD lane, Audit Role A runs on the prefill GPUs
   concurrently with Pristine T on the decode GPUs (each role drains and attests only
   its own GPU half; an audit `FAIL` or `NO_DECISION` discards T). Single-engine lanes
   run A, tear it down, then run T.
   - Ordinary speed non-`PASS` runs emit a durable stage-exit and skip A and T. A
     validator control listed in `audit_control_delta_digests` still runs Audit Role A
     after a speed non-`PASS` (never T) so wrong-output controls can be verified end to
     end. See [Audit and pristine quality](fidelity.md).

### Dual-runtime OCI isolation and host timing

Native extensions compile inside a GPU-free, no-egress **prebuild** OCI container before
any GPU runtime container starts. Both runtimes share one request-addressed host pipe
exchange with no HTTP listener or container network access: ordinary generation requests
may overlap and complete out of order while conditioning and eager audits stay serial.
An `engine_files` entry has nothing to prebuild. Its servers run in a container of their
own, and the session worker reaches them over loopback HTTP from a second one
([Engine file lifetimes](engine-files.md)).

=== "vLLM"

    Arenas setting `GOLDSPLIT_ENGINE_BACKEND=vllm` launch `VllmEngineAdapter` with
    `VLLM_PLUGINS=goldsplit` and `VLLM_WORKER_MULTIPROC_METHOD=spawn`. Preflight
    validates `vllm` package metadata and `goldsplit.compat.run_vllm_checks`. For eager
    Audit Role A and Pristine T, the worker disables CUDA graphs and strips incompatible
    `decode_backend` and cudagraph settings from `additional_config`.

=== "SGLang"

    Default SGLang arenas inject via `.pth` (`import goldsplit.bootstrap`) into the
    persistent async engine loop. Intermediate streaming rows may share a growing
    token-ID list with an earlier usage snapshot; the adapter accepts that shape within
    the requested budget and verifies final token IDs and exact usage at completion.

Every replay request streams first-token and final-token boundaries over the pipe. The
controller stamps arrival on its monotonic clock (`clock.json`), checks request/token IDs
against binary evidence, and rejects worker timestamps. Missing or inconsistent boundaries
yield `NO_DECISION`, never a candidate speed loss; `session.measure_phase_latency: true`
streams conditioning boundaries too (`>= 2` output tokens).

## Finite agent replay

`SessionExecutionPlan.replay` selects `AgentReplayPlan`, driven directly by
`eval/multiturn_replay.py` over the isolated session pipes for `multi_turn_tokens`
slices without an external HTTP client. Before each lifetime's warmup, the controller
runs `gc.freeze` so every engine lifetime begins from an identical host heap.

| Sealed replay field | Behavior |
|---|---|
| `manifest_path`, `slice_digest` | Fixed trace pool verified in sealed order (longest session first to shorten tail drain) |
| `load`, `windows` (`N`) | Concurrency (or list replayed highest first) and timed windows per boot; lower loads replay a proportional prefix (`load_roots`) |
| `warm_windows` *(1 or 2)* | Untimed full-window warmups at highest load after cache flushes so stock JIT settles off the clock |
| `flush_each_load` | Requires an acknowledged device + host KV flush before every load (always runs before each boot) |
| `load_sessions` | Maps concurrency `L` to resident sessions `S >= L` using disjoint consecutive slices so no prefix repeats across loads |
| `pause_order`, `pause_load` | Orders freed slots by trace `think_time` without sleeps; `pause_load` varies in-flight count from the trace timeline |
| `feedback_turns` | Appends actual generated output tokens into turn `t + 1` so finish-time cache shortcuts cannot skip continuations |
| `seed_turns` | Makes every session's first turn an untimed one-token seed. The last seed ends before any timed turn leaves, and the next turn goes to the GPU with the fewest open requests |
| `salt_at` *(in a trace's opening turn)* | Position where 16 tokens picked at run time go in, so an engine can't have read the conversation beforehand; the reference rebuilds them from the retained nonce |
| `max_work_seconds` | Bounds each boot's replay work; expiry aborts without grading partial work |

Conditioning runs first (`<= load` per batch, 16 output tokens). Each timed window opens
with a lockstep cold round in session-key order (must fill within 120 s); after that,
every session sends its next turn immediately on completion (`closed-loop-after-cold-round`),
passing canonical token IDs (avoiding re-tokenization/extra BOS) with sticky DP-rank
affinity.

- **Disaggregated PD (Policy 25):** `engine_kwargs.pd_prefill` (`servers`, `tp_size`)
  and `pd_decode` fill the lane with a sealed `disaggregation_transfer_backend`. Turns
  route either to a session-pinned prefill server plus bootstrap room/DP rank, or
  through SGLang's native loopback PD router when `pd_prefill.routing_policy` is sealed.
  Prefill servers capture no decode graph, so their completions count without capture.
- **Pristine T wire (`ORQ4` / `ORQ5`):** T scores three per-role prompts per turn
  (`ORQ4`, or `ORQ5` with `sampling_seed` for `GOLDSPLIT_SEEDED_SAMPLING=1`) under 1M
  limits (`4 MiB` prompt, `256 MB` total, `384 MiB` request). `reference_execution.py`
  deduplicates identical calls and sorts by `(input_ids[:64], len(input_ids))` for
  prefix-cache reuse.

Each load directory retains `turns.jsonl`, `read.json`, and `window.json`, and session
evidence stores typed `LoadRead` records. Full scoring math, service gates, and the
Qwen4 streamed-output profile live in [Speed and service scoring](scoring.md); Audit
Role A and Pristine T's 8 metrics live in [Audit and pristine quality](fidelity.md).

## Gates and three-way decisions

A candidate qualifies only when five independent evidence products are complete, bound,
and green:

| Gate | Requirement | Attributable breach | Incomplete / infra fault |
|---|---|---|---|
| **Execution** | Expected roles, launch, device state, and dispatcher completion receipts on every rank | `FAIL` (`candidate_never_executed`) when 0 completions or only outside capture on a graphs-on slot | `NO_DECISION` / HOLD on partial rank coverage or launch mismatch |
| **Speed** | Clears statistical bound `> 1`, `payment_bar`, and all hard service gates ([Scoring](scoring.md)) | `FAIL` (`candidate_slower`, `speed_threshold_not_met`, `below_payment_bar`, or `service_*`) | `NO_DECISION` on clock, boundary, or stock fault |
| **Audit Role A** | Exact slot x TP-rank/PID matrix with 0 violations ([Audit outcomes](fidelity.md#audit-outcomes)) | `FAIL` (`slot_audit_failed`) | `NO_DECISION` (`audit_not_covered`) |
| **Pristine T** | Passes all calibrated quality metrics ([Quality decisions](fidelity.md#quality-decisions)) | `FAIL` (`quality_regression`) | `NO_DECISION` on stock drift or missing evidence |
| **Stack identity** | Report matches frozen incumbent, target, delta, and materialized tree digests | — | `NO_DECISION` (never converts to `FAIL`) |

An `engine_files` entry has no dispatcher receipts and no Audit Role A, and the other
four products decide it ([What it leaves out](engine-files.md#what-it-leaves-out)).

Report schema `goldsplit.qualification.candidate-report.v3` has no offline graph stage.
CUDA-graph proof combines three products: timed dispatcher receipts prove execution
inside capture on every rank, Audit Role A validates each slot against stock, and
Pristine T catches stale captured replays. Legacy graph-HOLD codes remain readable only
to reopen pre-v3 rows.

### Execution evidence and cohort isolation

Registration is not execution: every scheduler or worker rank must activate the same
slot set and complete every bound slot (inside a CUDA-graph capture for graph-captured
slots; see [CUDA graph safety](../miner-guide/graph-safety.md)):

| Dispatcher receipt observation | Decision |
|---|---|
| Ranks activate different slot sets | Launch fails; infrastructure HOLD unless rank receipts bind the candidate's own load/invocation fault |
| Zero completions, or completions only outside capture on a graphs-on slot | `FAIL` (`candidate_never_executed`) under single-target attribution |
| Some ranks or slots complete and others do not | Infrastructure HOLD (`NO_DECISION`) |
| Every rank completes every registered slot | Speed evidence may be graded |

When a cohort `C1..Ck` runs under one frozen incumbent, a typed worker error bound by
rank receipts to one candidate fails only that candidate. Recognized cohort-level
runner, raw-speed, or OCI failures emit `NO_DECISION` for affected reservations plus a
persisted bisection plan that halves the cohort on retry without altering arrival order.

### Acceptance, reopen, and regrade

One complete audited `PASS` becomes `qualified` and creates a `SettlementCandidate`
(`goldsplit.settlement.candidate.v5`, evidence `goldsplit.settlement.evidence.v2`) in the
same intake transaction — no second qualification runs.

Full regrade reconstructs `CausalQualificationInput` (plans, authorities, calibration,
runtime policy, commitment) and recomputes verdicts from `ResidentSpeedWitness` (`>= 24`),
audit receipts, and raw Pristine T artifacts — never from raw frames or summaries.
Settlement restart authenticates attempt bytes and stored `PASS` dispositions without
re-running full regrade ([Evidence authority](../security/evidence.md)).

## Remote workers, pools, and stage checkpoints

Production qualification runs through `eval/b300_remote_worker_adapter.py --serve`,
composed by `build_commissioned_b300_qualification_service` (`b300_qualification_deployment.py`,
`b300_registered_qualification.py`). The `b300_` prefix is historical; the same worker
adapter and deployment modules serve H100, H200, and B300 lanes.

The worker refuses to start without a digest-exact capabilities factory and a matching
READY receipt (`lane.devices`, `lane_digest`, `tensor_parallel_size`; receipts carrying
retired `lane.baseline_devices` are rejected).

- **Independent TP1 pools:** New single-GPU commissions (`tensor_parallel_size == 1`)
  allow up to **8 concurrent active qualifications** (`max_active_qualifications = 8`,
  `max_queue_depth = 32`, `max_queue_age_blocks = 64`, `max_cohort_size = 4`); wider TP
  or replayed legacy TP1 commissions cap at `4`. Disjoint TP1 workers on an 8-GPU host
  share one `service_identity` while keeping separate READY, registration, owner, spool,
  evidence, and runtime paths.
- **Remote SSH spool (protocol v4):** The CPU relay (`remote_worker_service.py cpu-serve`)
  shuttles HMAC-authenticated requests, `RemoteQualificationProduct` (v2) results, and
  stage checkpoints over pinned SSH (`checkpoint-status --request-id ID`).
  `commit_remote_qualification_result` rehashes artifacts on import and pins the
  incumbent stack and tree per arena atomically.
- **Local `speed_first` continuation:** If the replay client fails between candidate
  boots on the same worker, a completed boot 1 is saved locally under the speed-plan
  digest (bound to host boot ID, time namespace, and stock session IDs) so retry runs
  only boot 2 as lifetime 1 of a fresh evaluator process. `speed_first` never enters a
  relay checkpoint.
- **Durable stage checkpoints (speed, audit, T):** On stage completion, the worker emits
  a compressed checkpoint copied and fsynced to independent CPU `checkpoints/` storage
  (never published). A replacement worker resumes missing stages without re-running
  completed ones, excluding downtime from budgets. Changed code, image, model, workload,
  or grading rules trigger `checkpoint_computation_changed` before GPU launch, retiring
  the checkpoint to `checkpoints/retired/` and restarting with zero retry charge.
  If the validator cannot reopen a restored qualification, preserve the signed response
  and CPU checkpoint. A `qualification_runner` error without a report parks that request
  across restarts. Verify the index and bytes on every replacement lane before releasing
  the old worker. The original attempt number identifies the saved work.
- **Crowned parents (`parent_entries`):** After a crown, re-render the operator packet
  with `python scripts/arena/render_operator.py --crown-db /path/to/intake.sqlite3
  --quality-controls ...` so candidates assemble on crowned parents while the stock
  reference and Pristine T remain anchored to stock (carrying `parent_quality` whenever
  `added_delta` is sealed).

??? note "Bootstrapping a fresh Ubuntu worker, recovery drill, and incident table"

    Copy the selected Goldsplit source tree and retained model receipt onto a host with
    Docker, NVIDIA runtime, and Python 3.12, keeping the model token owner-only outside
    images, checkpoints, and logs:

    ```bash
    python3 scripts/bootstrap_worker.py \
      --root /srv/goldsplit/bootstrap \
      --model-repo <MODEL_REPOSITORY> --model-revision <MODEL_COMMIT> \
      --model-dir /srv/models/commissioned-model \
      --model-receipt /srv/goldsplit/inputs/model-provision.json \
      --token-file /srv/goldsplit/credentials/model-token \
      --image <REGISTRY/WORKER_IMAGE@sha256:DIGEST>
    ```

    Pass `--ram-model` (root, `>= 2x` model RAM) to download into tmpfs without disk
    contention. Register non-root SSH logins with `make-registration --pod-user USER`.
    Verify recovery by interrupting the controller once after the speed checkpoint is
    durable (resuming only audit + T) and once mid-boot (re-running speed).

    | Incident | Disposition |
    |---|---|
    | Worker, Docker, GPU, driver, or transport fault | HOLD with original cause; automatic retry only if resident execution never began |
    | Speed executor survives quiescence proof | Abort authority; never launch Audit A or Pristine T |
    | Evidence-store publish failure mid-pass | Abort pass; recovery holds as `controller_restart_during_qualifying` |
    | Partial CPU result move before mark | Hold as `transport_hold:result_partial` (may contain finished work) |
    | Accepted `PASS` evidence root lost | No settlement; restore exact content-addressed bytes or retain HOLD |

Next: [Speed and service scoring](scoring.md) | [Audit and pristine quality](fidelity.md) | [Settlement and weights](settlement-and-weights.md).

## Source anchors

- [Qualification model](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification.py) and [causal runner](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_runner.py)
- [Goodput runtime](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/goodput_runtime.py), [crossover types](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/crossover_runtime.py), and [multi-turn replay](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/multiturn_replay.py)
- [Deployment composition](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_deployment.py), [qualification deployment](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_qualification_deployment.py), and [remote worker adapter](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/b300_remote_worker_adapter.py)
- [Trajectory selection](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_trajectories.py) and [pristine reference session](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_reference_session.py)
- [Worker bootstrap script](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/bootstrap_worker.py) and [operator renderer](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/arena/render_operator.py)
- [Qualification fault tests](https://github.com/goldsplit-ai/goldsplit/blob/main/tests/test_validator_qualification_faults.py)
