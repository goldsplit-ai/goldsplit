# Miner guide

Goldsplit accepts source proposals that make a validator-owned inference engine
faster without changing its required behavior. A miner contributes one
registered delta, the validator evaluates that delta inside the exact incumbent
stack, and only fully qualified wins can become a crown.

This is not a contest for self-reported microbenchmarks. The validator owns the
model, runtime, prompts, reference behavior, build, launch policy, measurements,
and final decision.

## Why participate

A miner has an opportunity to earn a share of validator weight by becoming the
independently verified performance frontier in one published evaluation arena.
Submission itself earns nothing. A proposal earns credit when one complete audited
qualification passes and its speedup beats the best earlier rewarded PASS against
the same arena and incumbent by the required margin. The validator later combines
eligible credit into a weight vector and publishes it on-chain.

```text
proposal -> one complete audited PASS -> reward comparison -> credit -> confirmed weights
```

[Read how miner rewards work in plain English →](incentives.md)

## The job in one sentence

Find one validator-registered boundary that matters to the published workload,
implement exactly that boundary, and show that substituting only your delta into the
current incumbent produces a reproducible end-to-end improvement without weakening
behavior.

The speed comparison includes dispatch, synchronization, graph replay and
downstream work. Measure the effect on the entire engine.

## Choose your path before writing code

Use one registered target per bundle. For [Qwen4 on an H100](examples.md#qwen4-on-a-single-h100)
that target is `engine`. You can combine disjoint model nodes, `tree_cache`,
`queue_order` and `batch_policy` in one measurement. Include a model node or
`tree_cache` for the stock baseline. Other arenas may open separate targets.

- **Model kernels (`forward_pass`).** Name one supported module or several
  disjoint modules in the served model. The bundle replaces each module's
  `forward`, accepts its stock arguments and returns its result structure. Use an
  enclosing module when the optimization crosses internal calls.
- **Prefix cache (`prefix_cache`).** Name `tree_cache`, the scheduler's prefix
  cache. The factory `entry(cache)` returns a subclass of the runtime cache's type.
  The candidate runs the incumbent kernels with your cache against the incumbent
  kernels with the incumbent cache (stock SGLang's until a cache is commissioned),
  and the validator checks the bytes behind every prefix your cache serves. The
  cache runs outside CUDA graphs. It applies only to arenas that serve with prefix
  caching. See [the prefix cache](slots.md#the-prefix-cache).

Only a declared scheduler slot can change the corresponding scheduling decision.
Sampling and unrelated engine settings remain under validator control.

## The three identities to keep separate

The **arena** identifies the commissioned model/runtime and workload. A **slot**
identifies an execution boundary: a node address such as `model.layers.*.mlp`, or
`tree_cache`. The registered **target** admits the bundle's declared slots and ties
them to evaluation and reward policy.

```toml
[competition]
target = "engine"
mode = "slot"
arena = "qwen435b-h100-node-v1"
```

The manifest requests an existing target; it does not grant new authority. See
[Slots and targets](slots.md) and [Kernel ABI](kernel-abi.md).

`verify` is scanning plus import/signature smoke. Use
[`check` in the published image](your-first-kernel.md#6-move-to-the-matching-gpu-environment)
for the live model binder, audit and captured execution.

## What happens to a submission

Goldsplit keeps two objects distinct, and keeps both away from serving:

1. A **proposal** is the source archive you publish and commit on-chain. It is
   untrusted input, not an engine dependency.
2. A **crown** is a fully qualified marginal win for one registered
   target in one evaluation stack. It is measurement evidence; reward credit
   comes from the PASS's reward comparison, and a crown is not required for it.

Nothing after a crown is automatic. Integrating crowned source into maintained code and
any release are maintainer decisions outside this repository; a crown is not permission to
ship miner code.

That separation is part of the product contract, not release ceremony. Read
the full [product model](../architecture/product-model.md)
before working on an advanced target.

## How qualification works

For a registered target, the validator constructs an exact marginal comparison:

- **B**: the exact incumbent, measured once per lane as a retained stock
  reference under speed policy 24 (single engine) or 25 (PD pair);
- **C**: the one-target-transition candidate, replaying the same workload in
  up to two fresh boots on the same lane;
- **A**: a registered eager, untimed audit role for the candidate delta; and
- **T**: a candidate-free pristine reference used once the timed candidate boots
  are torn down, beside A on a prefill/decode lane.

Each boot replays the sealed workload on the same lane. The lower confidence
bound on the speedup must exceed one and the arena's service gates must pass.
Qwen4 scores streamed output per second with 96 sessions offered and requires
at least 97% of stock throughput through the final reply. A slow first boot
can end qualification early. See [scoring](../validator-guide/scoring.md).

After a speed PASS the quality gate takes its stock-drift controls from the
retained stock reference. Then A supplies the registered sampled slot regrade,
and T prevents “fast because behavior changed” from becoming a win.

One complete audited PASS qualifies a proposal for settlement. After the
complete audited attempt, the durable intake state is
`qualified`; settlement and confirmed weights remain separate.

The evaluation design and evidence objects live in
[qualification.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification.py),
[qualification_runner.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_runner.py),
and [arena_service.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/arena_service.py).

## How rewards work

Reward details depend on the policy announced by the operator; a local speedup is
never enough to estimate income. Read [How miners earn rewards](incentives.md).

## Your development loop

The local CLI provides static and component diagnostics:

```bash
python -m goldsplit.cli scan my_bundle
python -m goldsplit.cli verify my_bundle
```

`scan` checks the manifest and source. `verify` adds registration, import and
signature checks. `goldsplit check` runs the audit and graph checks in the
arena image. Only the validator can qualify a bundle on the sealed workload.

Use the technical guide in this order:

1. [Slots and targets](slots.md)
2. [Bundle format](bundle-format.md)
3. [Kernel ABI](kernel-abi.md)
4. [Your first kernel](your-first-kernel.md)
5. [Finding a win](finding-a-win.md)
6. [Submitting](submitting.md) — copy-paste chain-submit sequence and admission rules
7. [Diagnostics](diagnostics.md)

Before reveal, verify the arena, source files, audit coverage and graph receipts
for every claimed address and rank. Revealed bytes cannot be repaired in place.
