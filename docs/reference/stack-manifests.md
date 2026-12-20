# Stack manifests

Goldsplit tracks the arena incumbent and the candidate-free quality reference as two distinct, canonical JSON manifests. Neither manifest is a serving release; see [Crown and ship are different decisions](../architecture/product-model.md#crown-and-ship-are-different-decisions).

## Two manifest roles

| Property | `EvaluationStackManifest` | `ReferenceManifest` |
|---|---|---|
| Question answered | Which complete engine stack does this arena evaluate? | Which pristine candidate-free engine grades sealed trajectories? |
| Untrusted proposal entries | Allowed (`ProposalContributionRef`) inside OCI isolation | Forbidden (empty stack only) |
| Scope | One runtime, base engine, arena, and catalog snapshot | Above plus controller/worker dists, model bytes, hardware, tokenizer, workload, selection policy |
| Timed | Stock reference B / candidate C under Policy 24/25 | Never (untimed Pristine T) |
| Updates | Immutable; `with_contribution()` derives a new digest on crown | Immutable per quality authority |

## Single-lane execution and marginal substitution

Under speed policies 24 (single engine) and 25 (prefill/decode pair), one physical lane runs one engine at a time: a retained stock reference pair **B** (measured once per lane, 2 fresh boots), then up to 2 fresh candidate boots **C**, followed by eager untimed Audit **A** and candidate-free Pristine **T** (A and T run concurrently on PD prefill/decode splits, otherwise sequentially).

```mermaid
flowchart LR
    E["Incumbent / Parent Stack<br/>(EvaluationStackManifest)"] --> C["Materialize C<br/>(1 target transition)"]
    B["Retained Stock Ref B<br/>(2 boots on lane)"] --> L["Single Physical Lane<br/>Policy 24 / 25"]
    C --> L
    L -->|"slower-boot speed<br/>+ sealed trajectories"| A["Audit Role A<br/>(fresh eager, untimed)"]
    A --> T["Pristine T<br/>(ReferenceManifest)"]
    T --> V["Qualification Verdict<br/>-> Transactional Crown"]
```

`MarginalArmPlan` separates two stacks when planning a candidate arm:

- **`incumbent`** is the commissioned baseline that **B** runs and **C** is graded against (the stock reference on stock-graded arenas).
- **`parent`** (optional) is the stack **C** is assembled on when crowned entries ride underneath the candidate while **B**, the speed reference, and **T** remain stock (`stack_plan.py`).

Replacing a target swaps only that target's entry in `entries`; disjoint targets (for example `prefix_cache` during a `forward_pass` transition) remain byte-identical, and the prior manifest digest stays retained for audit and rollback.

## Three distinct identities

| Identity | Binds | Changes when |
|---|---|---|
| Stack manifest digest | Selected `ProposalContributionRef` entries + runtime, base engine, arena, and catalog snapshot | Any entry, context digest, or catalog snapshot changes |
| Engine-tree digest | Deterministic materialized files under `goldsplit_c_<digest>/` and rebuild plan | Selected source closure, namespace rewrite, or emitted file set changes |
| Launch identity | Complete running engine: tree, native publication, image, model, tokenizer, topology, flags, workload | Any runtime launch input changes (equal stack digests do not imply equal launches) |

## Schema and canonical digests

### `EvaluationStackManifest`

```json
{
  "type": "evaluation_stack",
  "schema_version": 1,
  "stack_policy_version": "...",
  "runtime_digest": "<sha256>",
  "base_engine_digest": "<sha256>",
  "arena_digest": "<sha256>",
  "catalog_digest": "<sha256>",
  "catalog_snapshot": {},
  "entries": {
    "forward_pass": { "type": "proposal", "...": "..." }
  }
}
```

Each `ProposalContributionRef` separates the whole archive (`artifact_digest`), the selected payload (`selected_payload_digest`), the bound target spec (`target_spec_digest`), and attribution (`attribution_digest`), deriving the economic delta identity:

```text
selected_delta_digest = H(target_id, target_spec_digest, selected_payload_digest)
```

Padding or re-attributing an archive changes `artifact_digest` without altering `selected_delta_digest`.

### `ReferenceManifest`

`ReferenceManifest` binds an empty, candidate-free stack plus materialized tree, launch spec, runtime, base engine, arena, catalog, controller/worker distributions, sealed model bytes, logical hardware, tokenizer identity, workload, and selection policy. Because Pristine T scores per-token teacher NLL and entropy over every response position (`top_logprobs_num = 0`), it disables DeepSeek-V4.1's bounded decoder SWA replay (which refuses prompt logprobs).

## Canonical rules and rejection cases

Manifests serialize with canonical JSON and domain-separated SHA-256 digests (`stack_identity.py`). Parsing fails closed on schema, digest, or catalog mismatches; never hand-edit digests to force a reopen.

| Failure condition | Meaning / resulting authority |
|---|---|
| Unknown or mistyped field | Object violates exact schema; reopen refused |
| `catalog_digest` ≠ `catalog_snapshot` | Inconsistent or forged catalog binding; refused |
| `entries` key ≠ `ref.target_id` | Attempt to relabel a contribution across targets; refused |
| `target_spec_digest` mismatch | Evidence bound to a different semantic contract; refused |
| Overlapping active targets | Catalog displacement/conflict rules violated; refused |
| Runtime, base engine, or arena mismatch | Stack reopened under a different environment; refused |
| Incumbent advanced before settlement | Stale transition cannot overwrite live stack; must replan/revalidate |

## Transactional updates and API boundaries

Passing qualification does not directly mutate the incumbent stack. Settlement reopens one complete audited PASS for the measured contribution identity, revalidates the target transition against the current incumbent, and commits the updated `EvaluationStackManifest` transactionally in SQLite — preserving the prior manifest digest as an immutable rollback point.

- Construct `EvaluationStackContext` from validator-owned arena policy and call `validate_against()` before planning speed arms.
- Call `with_contribution()` only for catalog-valid transitions; it returns a new manifest without modifying the old one.
- Construct and reopen `ReferenceManifest` independently of candidate engines; never derive Pristine T from the current evaluation stack.

Source: [`stack_manifest.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_manifest.py), [`stack_identity.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_identity.py), [`stack_plan.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_plan.py), [`engine_tree.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/engine_tree.py), [`settlement.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/settlement.py), and [`eval/qualification.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification.py).
