# Target catalog

The target catalog maps a bundle's declared slots to one validator-registered reward unit. A complete isolated engine is the execution unit; one resolved target is the reward unit.

Target definitions are validator-owned. A bundle requests a `target` and `mode = "slot"` in `manifest.toml`, but cannot redefine roots, admitted features, or correctness contracts.

## What a `TargetSpec` freezes

| Binding | Role |
|---|---|
| `node_roots` | Top-level module or scheduler roots that a bundle targeting this ID may replace |
| `allowed_features` | Admitted observed bundle features (`entry`, `variants`, `prepare`, `cuda_sources`, `rebuild:build_cuda_ext`) |
| `contract_ref` | Input/output ABI IDs, reference and verification profile IDs, binding family, correctness ratio, and tolerances |
| `target_spec_digest` | Canonical SHA-256 identity carried across proposals, stacks, qualification evidence, and standing claims |

## Registered targets

| Target | Registered roots | Replaces | Runtimes |
|---|---|---|---|
| `forward_pass` | `logits_processor`, `model` | One or more disjoint model modules (`model`, `model.*`, `logits_processor`) | SGLang, vLLM |
| `prefix_cache` | `tree_cache` | The scheduler's prefix cache object (`BasePrefixCache` / `KVCacheManager`) | SGLang, vLLM |
| `engine` | `forward_pass` + `prefix_cache` roots, `queue_order`, `batch_policy`, 11 `sglang.*` objects | Any disjoint combination of model nodes, prefix cache, queue order, and backend scheduler decisions in one bundle | SGLang (`sglang.*`), vLLM (`batch_policy`), both (`model.*`, `logits_processor`, `tree_cache`, `queue_order`) |
| `engine_weights` | All `engine` roots + `weights` | Everything `engine` covers plus checkpoint tensors named in a `.safetensors` file | SGLang (`weights` refused on vLLM) |
| `engine_files` | None | SGLang's own source files, and the arguments, environment and GPU layout it is launched with | SGLang |

- **`forward_pass`** resolves when every declared slot is a [node address](../architecture/slot-contract.md#node-addresses) under `model` or `logits_processor` (on both SGLang and vLLM). Addresses within one bundle may not nest, and copy detection treats all `forward_pass` bundles as one namespace.
- **`prefix_cache`** owns only [`tree_cache`](../architecture/slot-contract.md#the-prefix-cache). Its roots are disjoint from `forward_pass`, so updating a cache preserves the incumbent `forward_pass` entry byte-for-byte.
- **`engine`** times model nodes, prefix cache, [`queue_order`](../architecture/slot-contract.md#the-queue-order), vLLM [`batch_policy`](../architecture/slot-contract.md#vllm-batch-policy), and SGLang [`ENGINE_OBJECTS`](../architecture/slot-contract.md#engine-objects) together as one engine entry against one arena record.
- **`engine_weights`** adds [`weights`](../architecture/slot-contract.md#a-bundles-own-weights) for arenas that permit checkpoint tensor replacement (including DeepSeek-V4 NVFP4 input scales). An arena opens either `engine` or `engine_weights`; bundles on an `engine_weights` arena that omit weights must still declare `target = "engine_weights"` explicitly.

An `engine_files` entry has no slots, so its one member is the target's own name. Its selected payload digest is the digest [`engine_files.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/engine_files.py) takes over its files and its normalized `serve.json`. The miner's folder, the published bundle and the assembled tree all have that digest. Because an entry is a whole engine, a stack that holds one can hold nothing else. The folder is described in [Engine file entries](../miner-guide/engine-files.md).

### Scheduler-only intake gate

Scheduler slots (`queue_order`, `batch_policy`, `sglang.*`) have no per-call numerical check and are judged at the engine boundary alongside audited model/cache slots. An `engine` or `engine_weights` submission that names **no audited slot** (`model.*`, `logits_processor`, `tree_cache`, or `weights`) against a stock baseline with no crowned `forward_pass` or `prefix_cache` entry closes at intake as `target_unavailable:<target>` (`target_unavailable:engine` or `target_unavailable:engine_weights`) without spending the miner's hotkey. Pair scheduler slots with a model node or `tree_cache`.

### Allowed SGLang `ENGINE_OBJECTS`

The 11 dotted paths admitted under `sglang.*` (exact classes, methods, or functions in [`goldsplit/seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py); wildcards and every other SGLang symbol are refused):

```text
sglang.srt.managers.schedule_batch.ScheduleBatch.check_decode_mem
sglang.srt.managers.schedule_batch.decode_retraction_order
sglang.srt.managers.schedule_batch.retract_decode
sglang.srt.managers.schedule_policies.planner.SchedulePlanner.chunked_req_limit
sglang.srt.managers.scheduler.Scheduler._should_defer_prefill
sglang.srt.managers.scheduler.Scheduler.get_num_allocatable_reqs
sglang.srt.managers.scheduler_components.new_token_ratio_tracker.NewTokenRatioTracker
sglang.srt.managers.scheduler_components.prefill_admission.PrefillAdder
sglang.srt.mem_cache.prefill_budget.ChainPrefillBudget
sglang.srt.mem_cache.prefill_budget.PrefillBudget
sglang.srt.mem_cache.prefill_budget.SWAPrefillBudget
```

## Resolution and admitted features

Declare `[competition]` explicitly in `manifest.toml` (`mode = "slot"` is the sole accepted mode):

```toml
[competition]
target = "engine"
mode = "slot"
arena = "<published-arena-id>"
```

If `[competition]` is omitted, intake infers the narrowest target whose roots contain every declared slot. Inference never creates a target or widens admitted features. An `engine_files` entry has no slots to infer from and must name its target.

Every target with roots admits the same 5 observed bundle features: `entry`, `variants`, `prepare`, `cuda_sources`, and `rebuild:build_cuda_ext`. `engine_files` admits only `entry`. Intake independently observes all files and op keys; unknown op keys are recorded as `op_extra:<key>` and fail target resolution. Check [Slots, targets & ABIs](../miner-guide/slots.md) for which target each live arena opens.

## Catalog versioning and identity

Every [`EvaluationStackManifest`](stack-manifests.md) embeds the complete target-catalog snapshot alongside its `catalog_digest`, and every `TargetSpec` binds a `target_spec_digest` and contract digest. Historical qualifications and standing reward claims reopen strictly against the catalog snapshot sealed with their stack, so installing an updated catalog never reinterprets or invalidates earlier evidence.

Source: [`goldsplit/target_catalog.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/target_catalog.py) and [`goldsplit/seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py).
