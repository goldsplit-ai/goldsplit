# Core concepts

Goldsplit is an inference-optimization competition for **vLLM** and **SGLang**.
Miners submit target-scoped GPU and scheduler bundles, validators evaluate them
in isolated containers on real workloads, and product maintainers decide
separately what ever ships to production.

```mermaid
flowchart LR
    B["Local bundle<br/>scan · verify · check"] --> E["Encrypted .sealed<br/>X25519 + chain commit"]
    E --> S["Speed (Policy 24/25)<br/>single lane vs baseline"]
    S --> A["Audit Role A<br/>eager + KV check"]
    A --> T["Pristine T<br/>candidate-free quality"]
    T --> W["Settlement & weights<br/>credit + crown"]
```

## Targets and slots

A **slot** is the runtime hook a bundle replaces; a **target** assigns economic
identity in the arena catalog. Each bundle modifies only its declared slots, and
unrouted calls execute stock runtime code.

| Target | Registered slot families | Runtimes |
|---|---|---|
| `forward_pass` | `model`, `model.*` (incl. draft/MTP layers), `logits_processor` | vLLM, SGLang |
| `prefix_cache` | `tree_cache` (`KVCacheManager` on vLLM; `BasePrefixCache` on SGLang) | vLLM, SGLang |
| `engine` | All `forward_pass` and `prefix_cache` slots, plus `queue_order`, `batch_policy` (vLLM), and `sglang.*` (SGLang) | vLLM, SGLang |
| `engine_weights` | All `engine` slots plus `weights` (bundle-supplied weight tensors) | SGLang (weights refused on vLLM) |
| `engine_files` | None; the entry replaces SGLang's own source files and launch settings | SGLang |

See [Slots, targets & ABIs](../miner-guide/slots.md) for exact slot signatures,
runtime differences, and scheduler-slot pairing rules, and
[Engine file entries](../miner-guide/engine-files.md) for the one target without slots.

## Proposal lifecycle

1. **Local checks:** Run `scan` and `verify` on CPU, then `goldsplit check` in
   the arena container to verify numerical accuracy against stock and CUDA-graph
   capture on every claimed node and rank.
2. **Encrypted submission:** `chain-package` and `chain-publish` encrypt the
   archive with X25519 (`SealedBox`) to the validator's public key as a
   `.sealed` object (`chain-package`/`chain-publish` refuse plaintext;
   validator intake can still read legacy plaintext archives). `chain-submit`
   commits the content hash and HTTPS URL on-chain with a timelock.
3. **Single-lane speed (Policy 24 / 25):** After reveal, the validator decrypts
   and verifies the bundle, then runs fresh candidate boots on the entire
   commissioned lane—one engine (Policy 24) or one prefill/decode pair (Policy
   25)—against a retained stock baseline measured on that lane.
4. **Audit Role A and Pristine T:** A registered eager, untimed audit role
   (**A**) checks per-node outputs and KV cache content. After timed boots exit,
   a candidate-free pristine reference (**T**) grades output quality so no
   optimization ever acts as its own quality oracle.
5. **Settlement and weight credit:** One complete audited PASS qualifies for
   settlement, which reopens retained evidence to establish a **crown**.
   Independently of the crown, a PASS earns validator weight credit when it
   beats the best earlier rewarded PASS on that arena and incumbent by the
   required margin; see [How rewards work](../miner-guide/incentives.md).

## Proposals, crowns, and stacks

This repository tracks two objects: a **proposal** (one target-scoped bundle
delta) and a **crown** (retained measurement evidence from one complete audited
PASS). Integration into maintained source and serving releases are separate
authorities outside this repository; see the
[product model](../architecture/product-model.md).

During evaluation, the validator builds the candidate engine from a **candidate
evaluation stack** (the active incumbent plus the candidate delta, run only
inside isolation) while keeping the **pristine reference stack** strictly
candidate-free; see [Stack manifests](../reference/stack-manifests.md).

## Authority levels

Local commands share code with the harness, but authority comes from the
validator's sealed identities, no-egress isolation, and retained evidence:

| Command / stage | Where it runs | What it proves | Creates crown or weight? |
|---|---|---|---|
| `goldsplit scan` | Local CPU (no import) | Valid `manifest.toml`, static policy clean, advisory Triton/weights checks | No |
| `goldsplit verify` | Local CPU (child process) | Entrypoints import cleanly and match slot call signatures | No |
| `goldsplit check` | Arena GPU container | Per-node numerical audit against stock and CUDA-graph capture | No |
| Validator qualification | Validator no-egress OCI lane | End-to-end speed (Policy 24/25), Audit A, Pristine T, retained evidence | Yes (via settlement) |

## Read next

- [Local quickstart](quickstart.md) — install on CPU and run `scan`, `verify`, and `pytest`
- [How rewards work](../miner-guide/incentives.md) — credit formula, margins, and weight pools
- [Slots, targets & ABIs](../miner-guide/slots.md) — exact signatures for vLLM and SGLang slots
- [Evaluation pipeline](../architecture/pipeline.md) — full state transitions from reveal to settlement
