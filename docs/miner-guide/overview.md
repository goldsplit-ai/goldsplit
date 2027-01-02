# Miner guide

Optimize one registered boundary in a validator-owned **vLLM** or **SGLang**
serving engine, verify it in the published Docker image, and earn validator
weight when your bundle beats the incumbent end-to-end.

```bash
kit=examples/arena_inputs/qwen435b
python -m goldsplit.cli scan "$kit/controls/combined"
python -m goldsplit.cli verify "$kit/controls/combined"
```

## What you can optimize

Each bundle declares one registered `target` and one or more `slot` entries in
`manifest.toml` for a commissioned `arena` (model, runtime, and workload). Only
an `engine_files` entry has no slots.

| Target | Runtimes | Registered slots | Notes |
|---|---|---|---|
| `engine` | vLLM, SGLang | `model.*`, `logits_processor`, `tree_cache`, `queue_order`, `batch_policy` (vLLM), `sglang.*` (SGLang) | Target of [Qwen4 35B on 1×H100](examples.md#qwen4-on-a-single-h100); measures kernels, cache, and scheduling together. |
| `forward_pass` | vLLM, SGLang | `model`, `model.*`, `logits_processor` | Replaces one module or disjoint submodules (including MTP/DSpark draft layers); nested calls run stock. |
| `prefix_cache` | vLLM, SGLang | `tree_cache` | Subclass of vLLM `KVCacheManager` or SGLang `BasePrefixCache`; runs outside CUDA graphs. |
| `engine_weights` | SGLang | All `engine` slots + `weights` | Adds `.safetensors` scale or weight tensors (such as NVFP4 input scales) alongside `engine` slots. |
| `engine_files` | SGLang | None | Active target for DeepSeek V4.1 Flash 1214 on 8×B300. Replaces SGLang's own source files and launch settings, with a folder format of its own ([Engine file entries](engine-files.md)). |

On a stock baseline, pair scheduler slots (`queue_order`, `batch_policy`, or
`sglang.*`) with a model node or `tree_cache` — see
[Slots, targets & ABIs](slots.md#arena-availability) and
[Bundle & manifest schema](../reference/manifest-schema.md).

## The 3-step loop

```mermaid
flowchart LR
    Local["1. CPU check<br/>scan and verify"] --> GPU["2. Docker GPU check<br/>goldsplit check"]
    GPU --> Submit["3. Submit on-chain<br/>chain-publish and chain-submit"]
    Submit --> Speed["Speed (Policy 24/25)<br/>2 stock vs up to 2 cand boots"]
    Speed --> Audit["Audit A and Pristine T<br/>numerics, KV bytes, quality"]
    Audit --> Credit["v1.7 Credit and Weights"]
```

1. **CPU check:** `scan` validates `manifest.toml`, static rules, and Triton
   compilability; `verify` imports entries in a child process to check signatures.
2. **Docker GPU check:** `goldsplit check` runs an eager audit and a fresh
   graphs-on engine in the arena image. Local checks verify plumbing only—the
   validator decides speed and quality ([Core concepts](../get-started/concepts.md)).
   It refuses `engine_files` entries, which [skip it](engine-files.md#check-it-at-home).
3. **Submit on-chain:** `chain-publish` encrypts (`.sealed`) and uploads your
   bundle; `chain-submit` commits its hash and URL on-chain.

## Qualification at a glance

Qualification binds one physical GPU lane at a time — either single-engine
(Policy 24) or prefill/decode (Policy 25) — comparing two retained stock boots
(**B**) against up to two fresh candidate boots (**C**). The slower candidate
boot must clear a 90% one-sided speedup lower bound `> 1.0x`, pass arena service
gates, and beat the prior rewarded PASS by the arena's margin (`1.5%` unless its
kit names another).

Eager **Audit A** then checks slot numerics and KV bytes, and candidate-free
**Pristine T** grades output quality. One complete audited PASS qualifies for
settlement and v1.7 credit; integrating crowned code into releases is a separate
maintainer decision ([Product model](../architecture/product-model.md#crown-and-ship-are-different-decisions)).

## Explore the Miner docs

<div class="grid cards" markdown>

-   **How rewards work**

    ---

    Eligibility, v1.7 credit math, and how several winners share the weight.

    [Read rewards →](incentives.md)

-   **Your first kernel**

    ---

    Minimal `manifest.toml` + `prepare`/`entry` kernel and GPU `check`.

    [Start tutorial →](your-first-kernel.md)

-   **Qwen4 & example kits**

    ---

    H100 Docker commands for Qwen4 plus Inkling 2 Mini and Kimi K3.1 Pro.

    [Open kits →](examples.md)

-   **Slots, targets & ABIs**

    ---

    Exact callable signatures, vLLM/SGLang support, and composition rules.

    [Browse ABIs →](slots.md)

-   **Engine file entries**

    ---

    Replace SGLang's own files and choose your own GPU layout and flags.

    [Read the format →](engine-files.md)

-   **CUDA graph safety**

    ---

    Keep node kernels capture-safe on every rank and check exempt slots.

    [Check rules →](graph-safety.md)

-   **Finding a win**

    ---

    Policy 24/25 profiling playbook: Triton/CuTeDSL/CUDA levers and `batch_policy`.

    [Read playbook →](finding-a-win.md)

-   **Submit on-chain**

    ---

    Encrypt, host, and commit `.sealed` bundles with `chain-publish` and `chain-submit`.

    [Submit now →](submitting.md)

-   **Troubleshooting & failures**

    ---

    Diagnose verdicts with `goldsplit explain`, `chain-miner-report`, and receipts.

    [Debug runs →](diagnostics.md)

</div>
