# Fidelity and quality authority

Goldsplit uses different quality checks at different stages. Confusing them creates a major
security error: a useful development diagnostic is not necessarily safe as a grading
oracle.

## The quality layers

| Layer | Purpose | Crown authority? |
|---|---|---|
| `verify` and `check` | Interface smoke; audit against stock and captured execution on public requests | No |
| Contributor-controlled model A/B or in-engine audit | Development feedback and integration diagnosis | No |
| Prefix-cache content check | Sampled served cache pages hold the KV the engine computed for their prefix | No; a refusal fails the candidate, but the check runs in the candidate's process and is not tamper-proof |
| Registered audit-only role | Exact slot × TP-rank live-call evidence graded by the trusted host | Yes, when the arena policy requires it |
| Pristine T over sealed timed trajectories | Candidate-free, retained production quality evidence | Yes, as one required part of qualification |

## Local checks

There is no hand-written reference math and no standalone slot verifier. `verify`
checks target resolution, imports and entry signatures only. `check` runs the node audit
described below in a real engine on the arena's public requests, then a graphs-on engine
that must complete every bound address inside a capture on every rank. Both catch broken
bundles cheaply, but they sample finite public work and cannot establish end-to-end model
behavior or serving quality.

## Development quality evidence

Engine developers may compare aligned rollout distributions, task behavior, and sampled
dispatcher calls while integrating a contribution. KL-like measurements are interpretable
only when stock-vs-stock variation is within the setup's calibration; launch
nondeterminism can otherwise dominate the signal. Tail and argmax-disagreement measures
help expose sparse corruption that a mean alone can hide.

An in-engine audit samples live candidate calls and compares them with a stock
calculation. It is valuable for debugging nondeterministic stacks, but the candidate
process contains the audit machinery and cannot grade a hostile engine. Framework-mode
token matching has the same limitation. These checks are engineering tools, not a
registered target or crown authority.

## Prefix-cache content check

A cache contribution does not change the model's arithmetic, but it can fake a hit:
serve a prefix whose slots do not hold what the engine computed for it, skipping
prefill and returning wrong tokens quickly. In every engine that serves a candidate's
cache, the validator records a hash of each page the engine computed, bound to the
page's prefix, and requires sampled served pages to match a recorded pair; a
host-memory tier that restores the exact bytes passes. Timed roles check
full-attention KV. Sliding-window and recurrent state, which a forward pass can
overwrite, is checked only in the untimed audit role. A refusal stops the engine and
is receipted as the candidate's. SGLang serves the cache outside CUDA graphs, so it is
an eager slot whose completions count without a capture.

The check is defense in depth, not the quality gate. It runs in the candidate's
process, where the bundle's own code can switch it off, and an entry that declines can
first alter the stock cache it leaves unchecked. Pristine T, which teacher-forces the
timed trajectories in a candidate-free engine, is the gate that binds a cache's output
quality. Mechanics, residuals and the timed-role gap are in
[The prefix cache](../architecture/slot-contract.md#the-prefix-cache).

## Registered audit-only role

An arena may require a sealed audit plan after the resident speed stage. The audit
normally runs only after a speed `PASS`; for a validator-registered control delta listed
in the sealed policy's `audit_control_delta_digests` it also runs after a speed non-PASS,
and pristine T then never runs. This is not the
candidate-side mechanism above. The audit role has its own plan and runtime identity,
executes outside the charged, versioned speed reads, and emits an exact slot × TP-rank/PID
witness. Trusted-host regrading checks expected rank coverage, unique processes, minimum
call counts, and retained violations or protocol errors without importing PyTorch.

The durable witness canonicalizes live floating-point facts into stable decimal strings
before computing receipt identity. A missing rank, duplicate/reused process, insufficient
coverage, tampered decimal fact, or unreopenable audit artifact cannot be waived by a
candidate-side report.

### Worker controls and comparator margin

The sealed `SlotAuditPolicy` owns the sampling rate, validator seed, expected slots,
expected TP member count, and minimum calls. For the separate audit-only candidate
session, the isolated engine worker maps that authority into two process-local controls:

- `GOLDSPLIT_SLOT_AUDIT` is the policy's integer parts-per-million sampling rate converted
  to a fraction in `[0, 1]`.
- `GOLDSPLIT_SLOT_AUDIT_SEED` is the policy's validator seed converted to an integer. Every
  rank receives the same seed so a sampled collective baseline is entered by all ranks
  rather than deadlocking on rank-divergent sampling.

The worker leaves both values empty when no audit policy is present. Charged
Timed speed sessions therefore have no audit sampling or audit receipt and retain
their sealed graph configuration. The audit-only session is eager and untimed; the
worker disables every CUDA graph for that role, `cuda_graph_backend_prefill` included. An unexpected audit receipt in a charged
candidate session is a protocol error.

The tensor comparison still occurs inside the candidate engine. The node adapter,
[`goldsplit/integrations/sglang_nodes.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_nodes.py),
grades each row of the candidate's result and engine-state rows against stock's on the
same call, under the tolerance and 75% window bar the
[slot contract](../architecture/slot-contract.md) defines, and hands
[`goldsplit/audit.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit.py)
the fraction it measured for the rolling receipt. Both operands are the engine's own
low-precision results, so the tolerance is measured on an honest twin rather than
declared, above a per-row floor the arena seals as `row_floor_ppm` in its audit policy
(2% when absent; the worker passes it as `GOLDSPLIT_SLOT_AUDIT_FLOOR_PPM`). The audit is
attribution and control, not the quality judge: it must pass an honest lossy control
(validator-built FP8 block-scaled projections on GLM-5.3-Flash) and fail the wrong
control, and pristine T decides output quality. Changing the floor, the ceiling or the
bar requires fresh honest-lossy and wrong control evidence and review.

The environment variables and rolling receipt are only worker instrumentation. Running
that instrumentation during development does not create crown authority. Authority
requires the independently sealed audit-only plan, a distinct session from every timed
role, bounded transport out of the worker, and Torch-free host regrading through
[`goldsplit/audit_gate.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit_gate.py).

### Audit outcomes

The host grades the receipts into one of three outcomes. A verdict about the kernel
requires compared calls; an audit that compared too little says nothing about the kernel.

| Outcome | Reason | Condition |
| --- | --- | --- |
| `PASS` | — | The exact slot × TP-rank/PID matrix is present, every member meets the per-member minimum, no candidate output was uncomparable, and no compared call scored under its bar. |
| `FAIL` | `slot_audit_failed` | A compared call scored under its recorded bar, or a candidate output could not be compared. Terminal for the bundle. |
| `NO_DECISION` | `audit_not_covered` | Receipts are missing, malformed, or under the per-member minimum. The audit role's shortfall; the bundle takes the ordinary requeue path and is not failed. |

There is no near-miss allowance: a call under its bar by any margin fails. Node rows record
a `0.75` bar; under the retired per-operation audit, honest receipts sat within `0.004` of a
`0.985` bar and wrong kernels scored `0.18` or lower. Kernel faults are graded before coverage,
so a wrong kernel on a thinly covered run still fails. The timed role has already proved the
candidate executes, which is why an under-covered audit is attributed to the audit role.

A stock baseline that raises inside the audit is counted as `baseline_refused`, not as a
comparison error: no candidate output was compared, so it can reduce coverage but cannot
fail a kernel. An error while comparing a candidate output remains a comparison error.

### Routed-expert pruning

A bundle that drops routed experts beyond stock saves work by computing less of
the model rather than computing it faster. Routed-expert pruning is enforced
before GPU claim by the
[pruning review](../architecture/pipeline.md#4-qualification-queue-and-admission)
(`pruning_review.py`), which reads each published bundle's source and fails a
pruner as `routed_expert_pruning`, backed by the node row bar and Pristine T
quality gates.

### Production audit canary

Before audit evidence can satisfy a production activation gate, run the complete current
qualification path on the exact production image, model, topology, target set, audit
policy, and runtime identities. Retain the following controls:

1. Run an honest candidate through one complete qualification. Every registered slot
   on every TP rank must meet the sealed minimum call count and grade `PASS` with zero
   comparison errors, and the retained attempt must reopen independently.
2. Run the registered residual-drop sabotage candidate through the same audit path. Its
   typed audit witness must make the aggregate qualification a nonretryable failure.
   A wrong-output control that cannot pass the speed gate is listed by selected delta
   digest in the sealed `audit_control_delta_digests`; its audit then runs after the
   speed failure and must exit as `slot_audit_failed`. A speed stage-exit that carries a
   passing audit witness means the audit did not reject the control.
3. Inspect every charged speed session. Both audit environment values must be
   empty, no audit receipt may appear, and the charged result must retain the graph mode
   sealed by its speed plan.
4. In copies of the retained artifacts, remove or alter one slot/rank receipt and alter
   one audit-policy or request binding. Reopen and downstream settlement validation must
   reject every mutation rather than accepting an auditless or mismatched report.

The retained canary receipt is evidence only for those exact identities. Passing these
controls does not close in-process tampering, audit-role fingerprinting, timed-workload
fingerprinting, or other accepted residual risks; activation binds the canary separately
from its residual-risk acceptance.

## Pristine T

Production qualification launches a separate candidate-free reference session after the
resident speed executors are quiescent and the required audit stage completes. T:

- reopens an empty evaluation stack with no proposal contributions;
- binds the same runtime/model/reference identity and frozen calibration;
- receives sealed timed-read prompt and trajectory identities from the trusted controller;
- teacher-forces those trajectories; and
- emits bounded token-level teacher evidence.

The controller then regrades raw evidence under the frozen metric policy. Candidate C
does not choose prompts, support tokens, or thresholds. The incumbent
engine is also untrusted and is never substituted for T. The baseline and control
rollouts T scores beside the candidate's are the stored stock pair: a commission whose
incumbent declares any entry is refused, so a bundle that stacks crowned pieces is still
graded against stock and drift cannot compound.

## Calibration

A crown-authoritative `CalibrationManifest` is content-addressed and frozen. It binds:

- pristine reference manifest;
- arena, runtime, base engine, model, logical hardware, and workload;
- verification policy and controller distribution;
- raw calibration evidence and seeds;
- speed margin, noise multiplier, and maximum noise; and
- metric envelopes, candidate deltas, and any absolute floors.

Controls include expected stock/positive passes and negative failure. A provisional,
stale, incomplete, or context-mismatched calibration is not usable for a crown.

## Quality decisions

The registered policy can grade metrics such as argmax disagreement, support coverage,
teacher NLL, KL-derived measures, tail rate, excess loss and task score. For
`tail_excess_nll`, each turn contributes the sum of token loss above the sealed
tail threshold divided by the total tokens in that turn. The grader compares
the paired turn values across selected prompts. Exact metrics depend on the
frozen arena calibration; documentation must not present one universal threshold as the
Goldsplit quality contract.

Missing teacher coverage, wrong prompt/trajectory identity, tampered evidence, or
unreopenable calibration yields `NO_DECISION`. A measured candidate regression yields
`FAIL`. Quality `PASS` is still only one prerequisite alongside execution, speed, audit,
and identity evidence. It is also the leg of the graph proof that catches a stale replay:
a candidate that is captured but returns its capture-time answer passes the execution
check and fails here.

The sealed calibration algorithm determines how a candidate interval at the quality
boundary is graded. `teacher-familywise-upper-bound-v1`, used by the DeepSeek arena,
requires the entire candidate regression interval to meet every delta limit and the
entire absolute-score interval to meet every floor. Any overlap is terminal `FAIL`
(`quality_regression`), with no retry. `teacher-familywise-v1` retains `NO_DECISION`
for candidate overlap. Both algorithms retain `NO_DECISION` for stock-reference drift
or provisional calibration; an infrastructure failure does not become candidate failure.

An arena that opens [`engine_weights`](../reference/target-catalog.md#registered-targets)
can hold a metric to two limits, both measured against stock. `candidate_delta` bounds
every candidate, so stacked wins never drift further than that from the original model.
`added_delta` bounds a candidate that serves the current best's weights: it may read at
most that much worse than the best itself did when it won. Only a candidate that brings
other weights can spend the whole of `candidate_delta`. A code-only entry returning to stock
weights starts its `added_delta` allowance at zero. The report records what each
candidate lost on such a metric as `quality_lost`, and `goldsplit explain` prints it.

## Honest limits

- Finite prompts cannot rule out all shape or workload overfitting.
- A pristine implementation can contain bugs; it is an independent authority, not a
  mathematical proof.
- Calibration is specific to the registered runtime, model, hardware, and workload and
  must be redone when those identities change.
- Contributor-controlled KL, task, or audit output is useful evidence for engineers but
  has no settlement effect.
- Passing fidelity does not establish license, security review, or release readiness.

See [Evidence and replay](../security/evidence.md) for how raw quality products are
retained and reopened.

## Source anchors

- [Node audit against stock](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_nodes.py)
- [Prefix-cache content check](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache.py) and [state audit](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache_state.py)
- [Qualification quality model](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification.py)
- [Torch-free audit gate](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/audit_gate.py)
- [Pristine wire protocol](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/reference_protocol.py) and [prefix-sorted teacher execution](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/reference_execution.py)
- [Calibration authority](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/calibration.py)
