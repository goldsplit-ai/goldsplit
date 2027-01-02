# Runtime injection seam

The runtime injection seam connects Goldsplit's contribution targets to version-pinned
**SGLang** and **vLLM V1** internals without ever importing candidate code into the
trusted controller, host timer, or detokenizer.

```mermaid
flowchart LR
    H["Trusted host / controller<br/>launch identity + timer<br/>(no candidate import)"]

    subgraph SG["SGLang (.pth -> goldsplit.bootstrap)"]
        SD["Driver + detokenizer<br/>pass-through only"]
        SR["TP scheduler ranks<br/>(scheduler_gate -> load bundle)<br/>nodes, cache, order, engine, weights"]
    end

    subgraph VL["vLLM V1 (VLLM_PLUGINS=goldsplit, spawn)"]
        VD["Driver process<br/>pass-through only"]
        VE["VLLM::EngineCore<br/>tree_cache, queue_order, batch_policy"]
        VW["VllmWorker-* (TP ranks)<br/>model.*, logits_processor, cache audit"]
    end

    H -->|"bounded OCI protocol"| SD
    SD -->|"spawn"| SR
    H -->|"bounded OCI protocol"| VD
    VD -->|"spawn"| VE
    VD -->|"spawn"| VW
    SR -. "seam receipts" .-> H
    VE -. "seam receipts" .-> H
    VW -. "seam receipts" .-> H
```

## Adapter registries

### SGLang adapters (`SEAM_ADAPTERS`)

[`seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py) is
the single source of truth for SGLang: `.pth` bootstrap watchlists, `seam.activate()`, and
compatibility canaries all derive from its seven rows.

| Adapter | Watched module | Chokepoint | Role |
|---|---|---|---|
| `scheduler_gate` | `sglang.srt.managers.scheduler` | `run_scheduler_process` | Positive role gate; calls `load_candidate_bundle()` only in scheduler ranks |
| `nodes` | `sglang.srt.model_executor.model_runner` | `ModelRunner.load_model` | Binds named [node addresses](slot-contract.md#node-addresses) after weight load |
| `cache` | `sglang.srt.mem_cache.registry` | `create_tree_cache` | Binds [`tree_cache`](slot-contract.md#the-prefix-cache) and installs KV content checks |
| `order` | `sglang.srt.managers.schedule_policies.planner` | `SchedulePlanner.calc_priority` | Enforces [`queue_order`](slot-contract.md#the-queue-order) permutation |
| `engine` | `sglang.srt.managers.scheduler` | `attr:Scheduler` | Binds listed [`sglang.*`](slot-contract.md#engine-objects) objects at scheduler entry |
| `weights` | `sglang.srt.model_loader.loader` | `DefaultModelLoader._get_weights_iterator` | Swaps [`weights`](slot-contract.md#a-bundles-own-weights) tensors before sharding |
| `weights_format` | `sglang.srt.model_loader.loader` | `_get_quantization_config` | Enables NVFP4 4-bit-input expert build when `input_scale` tensors are present |

### vLLM V1 plugin hooks

When `GOLDSPLIT_ENGINE_BACKEND=vllm`, launchers set `VLLM_PLUGINS=goldsplit` and
`VLLM_WORKER_MULTIPROC_METHOD=spawn`. vLLM invokes `vllm_plugin.register()` across
processes, splitting candidate loading by process role (`_load_bundle_for_role`).

| Module | Hook / Entry point | Process role | Responsibility |
|---|---|---|---|
| [`vllm_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py) | `vllm.general_plugins` (`BaseModelLoader.load_model`) | `VllmWorker-*` | Loads node slots, binds `model.*` & `logits_processor`, reconciles `specialized_decode`, installs teacher entropy hook |
| [`vllm_scheduler.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_scheduler.py) | `SchedulerConfig.get_scheduler_cls` | `VLLM::EngineCore` | Subclasses `Scheduler` / `AsyncScheduler` to serve `tree_cache`, `queue_order`, and `batch_policy` |
| [`vllm_cache_audit.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_cache_audit.py) | V2 runner request bookkeeping | `VllmWorker-*` | Hashes GPU and host-restored KV blocks per rank when `tree_cache` is active |
| [`cute_seed.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/cute_seed.py) | `.pth` bootstrap (`GOLDSPLIT_CUTE_SEED`) | All GPU workers | Persists CuTeDSL `cute.compile` NVVM artifacts deterministically across boots |

## Process roles and sealed namespaces

| Process role | Runtime | Pass-through hooks | Loads candidate bundle? | Emits `active`? |
|---|---|---|---|---|
| Host controller / driver | Both | Yes (registry disabled) | Never | Never |
| Detokenizer / non-worker child | SGLang | May install (registry disabled) | Never | Never |
| TP scheduler rank | SGLang | Yes (`run_scheduler_process` gate) | All bundle slots | Yes (1 per TP rank) |
| `VLLM::EngineCore` | vLLM V1 | Yes (`get_scheduler_cls`) | `tree_cache`, `queue_order`, `batch_policy` | Yes (when scheduler slots exist) |
| `VllmWorker-*` | vLLM V1 | Yes (`BaseModelLoader.load_model`) | `model.*`, `logits_processor` (+ cache audit) | Yes (1 per TP rank with node slots) |

- **Import-light bootstrap:** A `.pth` file runs `import goldsplit.bootstrap` at startup
  without importing Torch or the engine. On SGLang it watches `SEAM_ADAPTERS` modules and
  calls idempotent `seam.activate()` (keeping the registry disabled until
  `scheduler_gate`); on both runtimes it arms `cute_seed` when `GOLDSPLIT_CUTE_SEED` is
  set. SGLang also ships an optional
  [`sglang_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_plugin.py)
  shim. The servers of an
  [`engine_files` lifetime](../validator-guide/engine-files.md#who-sets-what) never call
  `seam.activate()`, and seeded sampling goes only into the modules that the entry didn't
  replace.
- **Closed activation and sealed namespaces:** Launchers emit the complete fixed seam
  environment while pristine T runs with no candidate activation.
  [`engine_tree.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/engine_tree.py)
  materializes each bundle under a deterministic `goldsplit_c_<sha256>` package at
  `/goldsplit/engine-tree` rather than adding miner directories to `PYTHONPATH`.
  `seam.py` exposes that namespace only after verifying worker role, concrete mount path,
  tree/stack digests, and (for signed serving) release digest.

## Dispatch and graph capture

The node dispatcher ([`sglang_nodes.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_nodes.py)
and [`vllm_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py))
serves stock while Dynamo traces (`@torch.compiler.disable` on vLLM), while FlashInfer
profiles tactics, while another candidate is already executing, or while the registry is
disabled. Otherwise it builds a 4-field call descriptor (`dtype`, `last_dim`,
`architecture`, `graph_mode`), resolves an eligible variant, runs `prepare(module)` once
per bound module, runs eager audit comparisons when sampled, and calls `entry`.

Pre-selection ineligibility routes cleanly to stock; any failure after selection writes a
`failed` receipt and aborts the engine. Because binding happens immediately after
`load_model`, prefill and decode graph runners capture bound model nodes at every width
([Graph safety](../miner-guide/graph-safety.md)).

## Receipts and triage

Execution ranks write process-local JSON receipts to the sealed receipt directory. Read
them in lifecycle order rather than assuming a responsive server ran candidate code:

| Receipt | Emitted when | Gate & key fields | Triage action |
|---|---|---|---|
| `active` | Sealed tree opened and slots registered in a valid worker role | Exact count must match expected rank/role roster (too few = missed rank; extra = role leak) | If missing, check runtime pin, `VLLM_PLUGINS`/`.pth` bootstrap, worker role, and tree/stack digests |
| `not_selected` | Variant declined (`out_of_domain` / `ambiguous`) or `tree_cache` returned `None` (`declined`) | Logged once per distinct `(outcome, fields)` reason from `KernelRegistry.select` | Compare failing `fields` and expected domain against the sealed arena workload |
| `completed` (`captured: false`) | Candidate ran eagerly (`calls > 0`) but never inside CUDA graph capture | Fails graphs-on coverage for captured model nodes; allowed for graph-exempt slots and PD prefill | Inspect capture reachability and variant domains against captured shapes ([Graph safety](../miner-guide/graph-safety.md)) |
| `failed` | Candidate raised or violated ABI/contract after selection | Immediately invalidates candidate execution and aborts the engine | Inspect `error_type`, `phase`, and worker stderr; never retried as stock |
| `load_failed` | Bundle load, manifest parse, namespace check, or slot bind failed | Fails startup closed; tags `failure_owner: validator_runtime` on host-side pin faults | Check bundle manifest, refused cross-runtime slots, and prebuilt native artifacts |

On `engine` / `engine_weights` bundles, `queue_order` and `sglang.*` are auto-covered from
`active` binding receipts, whereas `batch_policy` explicitly requires a real `completed`
receipt. Receipts provide positive execution accounting only—never standalone crown
authority, which comes from host-owned OCI lifetimes, timing, Audit A, Pristine T, and
reopened evidence ([Evidence authority](../security/evidence.md),
[Prefix-cache content check](../validator-guide/fidelity.md#prefix-cache-content-check)).

## Compatibility and upgrades

Moving a pinned SGLang or vLLM version requires updating
[`compat.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/compat.py),
running the compatibility canary (`goldsplit compat` or
`goldsplit compat --sglang-version vllm:<ver>`), verifying every chokepoint, rerunning
slot/graph/failure tests, and recalibrating affected arena baselines.

!!! warning "Canary boundary"
    A passing chokepoint canary confirms symbols exist on the new pin; it does not prove
    captured execution or preserved performance. Follow the full upgrade ladder in
    [Runtime compatibility](../dev/sglang-tracking.md).

## Source map

- [`seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py), [`bootstrap.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/bootstrap.py), [`seam.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seam.py) — adapter table, `.pth` bootstrap, and sealed namespace loader
- [`dispatch.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/dispatch.py), [`registry.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/registry.py), [`receipts.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/receipts.py) — capture/tracing probes, variant selection, and receipt accounting
- [`integrations/`](https://github.com/goldsplit-ai/goldsplit/tree/main/goldsplit/integrations) — SGLang adapters (`sglang_*.py`), vLLM V1 hooks (`vllm_*.py`), and [`cute_seed.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/cute_seed.py)
- [`compat.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/compat.py), [`eval/oci_session_protocol.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_session_protocol.py), [`eval/qualification_runner.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_runner.py) — runtime pin canaries and host-owned execution authority
