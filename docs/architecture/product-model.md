# Product model

Goldsplit Engine is a chain-independent, open inference-acceleration distribution built on
pinned **SGLang** and **vLLM V1** runtimes. The Bittensor subnet acts as a discovery and
attribution market around that engine: it measures and rewards data-plane deltas without
shipping mutable miner bundles or reading live chain state at serving time.

```mermaid
flowchart LR
    P["Proposal<br/>(untrusted miner delta)"] --> Q["Single-lane qualification<br/>Policy 24/25 + Audit A + Pristine T"]
    Q -->|"complete audited PASS<br/>+ settlement"| C["Crown<br/>(EvaluationStackManifest)"]
    C -. "external product review" .-> I["Integrated source"]
    I --> R["Signed release"]
    R --> S["Serving"]
```

Arrows between market, product, and deployment authorities are evidence-bearing handoffs,
not automatic promotions. One implementation can be a valid crown, an unreviewed
integration candidate, and absent from the current release at the same time.

## Two objects, two authorities

| Object | Contents | Authority | May enter production? |
|---|---|---|---|
| **Proposal** | Miner-supplied delta for one registered target | Untrusted input bound by finalized intake and content digests | No |
| **Crown** | Reopened evidence that a proposal improved one arena and target | Complete audited qualification and transactional settlement | Not by itself |

There is no third object in this repository. Integrating crowned code into maintained
source, signing releases, and operating serving fleets are separate external authorities.

## Crown and ship are different decisions

A crown answers one economic question: **did this exact attributable delta improve the
frozen evaluation baseline under the registered arena policy?** Emissions follow reward
comparisons over qualified `PASS`es, not raw crown records.

Shipping is a separate product decision made outside this repository. Deciding whether
crowned code belongs in maintained, served software requires independent reproduction,
correctness, security, license, provenance, compatibility, packaging, and attribution
review.

## Marginal contribution, complete execution

Goldsplit separates **execution identity** from **reward identity** so untrusted code runs
in a complete isolated engine without collapsing attribution into whole-engine ownership.

- **Execution unit:** a complete engine owning one commissioned physical lane at a time
  under speed policy 24 (single engine) or 25 (prefill/decode pair). Fresh candidate boots
  replay the sealed workload against a retained stock reference measured on that lane,
  followed by eager untimed Audit A and candidate-free Pristine T.
- **Reward unit:** one registered target delta. The validator materializes each candidate
  stack by substituting only the submitted target onto the commissioned baseline or
  declared **parent** stack.
- **Composability:** crowns leave the commissioned baseline open to later commitments.
  When an arena commissions crowned entries as a candidate's **parent** against a stock
  baseline, earlier winners stay attributed to their own entries while the candidate
  replaces only its target. Settlement crowns a parented row only while that parent stays
  current; otherwise the row is held as `stale_incumbent`.

| Manifest | Role | Contains candidate code? | Modified by crowns? |
|---|---|---|---|
| `EvaluationStackManifest` | Per-arena economic hill-climb state | Yes (isolated workers only) | Yes, transactionally |
| `ReferenceManifest` | Validator-owned semantic authority for Pristine T | Never | Never |

See [Stack manifests](../reference/stack-manifests.md) for the canonical JSON schema,
digest formulas, and validation rules.

## Registered targets and scope

The validator-owned [target catalog](../reference/target-catalog.md) defines five
registered targets. Packaging and manifest row order never mint new reward titles.

| Target | Registered roots | Attribution scope |
|---|---|---|
| `forward_pass` | `model`, `logits_processor` | Served model modules (and supported draft layers) up to logits |
| `prefix_cache` | `tree_cache` | Scheduler prefix cache (`BasePrefixCache` on SGLang; `KVCacheManager` on vLLM) |
| `engine` | `model`, `logits_processor`, `tree_cache`, `queue_order`, `batch_policy`, 11 `sglang.*` objects | Joint data-plane, cache, and bounded scheduling optimization timed as one engine |
| `engine_weights` | All `engine` roots plus `weights` | Joint engine optimization with checkpoint weight or NVFP4 scale substitution |
| `engine_files` | None | SGLang's own source files and launch settings, credited as one engine ([format](../miner-guide/engine-files.md)) |

### Data plane vs. control plane

| Plane | Scope | Owner |
|---|---|---|
| **Inference data plane** | Fused ops, quantized GEMMs, attention/sparse-attention, MoE, collectives/overlap, KV-cache layouts, graph-safe fused blocks, bounded scheduling/batch policies, checkpoint weight rewrites | Registered miner targets |
| **Service control plane** | HTTP/API semantics, auth, tokenization, external request admission, fleet orchestration, autoscaling, observability, deployment lifecycle | Upstream runtime and operator |

Cross-cutting work outside registered roots, engine-wide `setup` hooks, and dependency
patches are refused. Only an `engine_files` entry may change SGLang wherever it likes, and
it is then judged by what it serves. Expanding attribution scope or rebuild capabilities requires a
reviewed validator-side catalog change followed by fresh qualification.

## Product boundary invariants

| Boundary | Required invariant |
|---|---|
| Chain independence | Rebuilding, verifying, and serving a signed release never requires Bittensor, wallets, live chain rows, miner URLs, or validator databases. |
| Controller isolation | The trusted controller never imports candidate code; untrusted code runs only inside complete isolated evaluation engines. |
| Marginal attribution | The validator assembles surrounding incumbent or parent entries; miners never redistribute other contributors' bundles. |
| Separate transitions | Updating an arena's evaluation stack and publishing a signed release are independent, explicitly authorized decisions. |

## Source map

- [`stack_manifest.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_manifest.py) — contribution references, evaluation-stack identity, and reference manifests
- [`target_catalog.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/target_catalog.py) — registered targets, roots, contracts, and admitted features
- [`stack_plan.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_plan.py) — marginal candidate assembly and parent-stack transitions
- [`engine_tree.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/engine_tree.py) — deterministic proposal materialization into sealed namespaces
