# Slots, targets, and ABIs

Every Goldsplit contribution targets one registered slot family in the serving engine. Pick the smallest module or scheduler hook enclosing your optimization, declare its target in `manifest.toml`, and match the exact runtime ABI below. The exception is an [`engine_files` entry](engine-files.md), which has no slots and replaces SGLang's own source files.

## Master optimization surface

| Slot / pattern | Admitted targets | SGLang | vLLM | Exact ABI | Audited | Graph-captured | Example |
|---|---|---|---|---|---|---|---|
| `model`, `model.*` (incl. draft/MTP layers e.g. `model.layers.<depth>`, Qwen4 `model.layers.40.mlp`, and on vLLM the drafter's output head `model.mtp.logits_processor`) | `forward_pass`, `engine`, `engine_weights` | Yes | Yes | Optional `prepare(module) -> prepared`; `entry(prepared, *args, **kwargs)` | Yes (per-node eager) | Yes (except PD prefill `eager_members`) | [miner_node_identity](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_identity) |
| `logits_processor` | `forward_pass`, `engine`, `engine_weights` | Yes | Yes | Same node ABI; vLLM runs in `GPUModelRunner.sample` after graph replay | Yes | SGLang: Yes; **vLLM: No** | [qwen435b/controls/combined](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b/controls/combined) |
| `tree_cache` | `prefix_cache`, `engine`, `engine_weights` | Yes | Yes | `entry(cache) -> ConcreteSubclass \| type(cache) \| None`; no `prepare` | Yes (KV content) | No | [qwen435b/controls/combined](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b/controls/combined) |
| `queue_order` | `engine`, `engine_weights` | Yes | Yes | `entry(view) -> perm` (`0..N-1` over waiting requests); no `prepare` | No | No (auto-covered on bind) | [miner_prefill_scheduler](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_prefill_scheduler) |
| `batch_policy` | `engine`, `engine_weights` | No | Yes | `entry(view) -> dict` (running order, admission, budgets, retraction); no `prepare` | No | No (requires real `completed` receipt) | [qwen435b/controls/combined](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b/controls/combined) |
| `sglang.<path>` (11 listed `ENGINE_OBJECTS` or their methods) | `engine`, `engine_weights` | Yes | No | `entry(stock) -> subclass \| callable \| None`; no `*`, no `prepare` | No | No (auto-covered on bind) | [slot-contract.md](../architecture/slot-contract.md#engine-objects) |
| `weights` | `engine_weights` | Yes | No | Data only (`slot` + `source` `.safetensors`, no `entry`/`prepare`) | Yes (per-value) | No | [slot-contract.md](../architecture/slot-contract.md#a-bundles-own-weights) |

In node addresses, `*` matches exactly one dotted segment (for example `model.layers.*.mlp`). A bundle may claim multiple disjoint modules, but overlapping parent/child claims (such as `model.layers.*` and `model.layers.*.mlp`) and unknown targets fail closed at intake.

## Arena availability

Declare `target`, `mode = "slot"`, and `arena` explicitly in `[competition]`. All four targets in the table admit `entry`, `variants`, `prepare`, `cuda_sources`, and `rebuild:build_cuda_ext` ([target_catalog.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/target_catalog.py)).

!!! warning "Scheduler-only intake gate"
    An `engine` or `engine_weights` submission that claims **only** unaudited scheduler slots (`queue_order`, `batch_policy`, `sglang.*`) on a stock baseline (no crowned `forward_pass` or `prefix_cache`) parks as `target_unavailable:<target>` (for example `target_unavailable:engine` or `target_unavailable:engine_weights`) without spending your hotkey. Pair scheduler policies with a model node or `tree_cache`, as in the Qwen4 combined control.

### Current availability

Use the active arena's exact development kit, model revision, and container image — checks against a different arena do not prove live node coverage:

- **Qwen4 35B on 1x H100 (vLLM, `engine`):** [Qwen4 on a single H100](examples.md#qwen4-on-a-single-h100) and [examples/arena_inputs/qwen435b](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b). Combines disjoint `model.layers.*` (incl. MTP draft `model.layers.40.mlp`), `logits_processor`, `tree_cache`, `queue_order`, and `batch_policy`.
- **DeepSeek V4.1 Flash 1214 on 8x B300 (SGLang, `engine_files`):** [examples/arena_inputs/dsv41flash](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/dsv41flash), which takes [changed SGLang files](engine-files.md) and no slots. It is a development kit until [dash.goldsplit.ai](https://dash.goldsplit.ai) shows the arena.
- **Inkling 2 Mini (SGLang):** [examples/arena_inputs/inkling2mini](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/inkling2mini).
- **Kimi K3.1 Pro (vLLM):** [examples/arena_inputs/kimik31pro](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/kimik31pro).

## Slot ABI recipes

Every slot's full normative rules live in [Slot contract](../architecture/slot-contract.md). Use these minimal patterns to bootstrap a bundle.

=== "Model node (prepare + entry)"

    ```toml
    [competition]
    arena = "<published-arena-id>"
    target = "forward_pass"  # or "engine"
    mode = "slot"

    [[ops]]
    slot = "model.layers.*.mlp"
    source = "kernels/mlp.py"
    prepare = "prepare"      # optional: runs once per bound module at load time
    entry = "forward"
    ```

    ```python
    def prepare(module):
        # Pack weights or allocate fixed scratch here, never during capture.
        return {"module": module, "w": module.gate_up_proj.weight}

    def forward(state, *args, **kwargs):
        # Nested calls to state["module"].forward(...) run stock without re-entering.
        return state["module"].forward(*args, **kwargs)
    ```

    - **Nested stock calls:** Inside `entry`, calling `module.forward(...)` invokes the original stock implementation rather than recursing into your candidate.
    - **DP & collectives:** Every rank in a TP/DP/EP group must execute the same collective sequence in the same order. Never swallow an exception before a peer collective, and never create or destroy process groups inside `entry`.
    - **Routing fields:** The live node `CallDescriptor` populates only `dtype`, `last_dim`, `architecture`, and `graph_mode`. Constraining any other field makes the variant never match; `num_tokens`, `min_num_tokens`, and `max_num_tokens` are rejected at registration.

=== "Prefix cache (tree_cache)"

    ```toml
    [competition]
    arena = "<published-arena-id>"
    target = "prefix_cache"  # or "engine"
    mode = "slot"

    [[ops]]
    slot = "tree_cache"
    source = "cache/policy.py"
    entry = "build"
    ```

    ```python
    def build(cache):
        # Return a concrete subclass of type(cache), type(cache) itself,
        # or None to leave an engine (e.g. a decode server without host tier) stock.
        class CustomCache(type(cache)):
            pass
        return CustomCache
    ```

    - Declare **no** `prepare`, `dtypes`, `architectures`, or `metadata` — `tree_cache` binds once per scheduler with an empty descriptor, so capability filters prevent selection.
    - Returning `None` skips that engine; at least one engine must bind, or qualification fails with `candidate_never_executed`.

=== "Queue & batch policy (vLLM)"

    ```toml
    [competition]
    arena = "qwen435b-h100-node-v1"
    target = "engine"
    mode = "slot"

    [[ops]]
    slot = "queue_order"
    source = "engine/sched.py"
    entry = "order"

    [[ops]]
    slot = "batch_policy"
    source = "engine/sched.py"
    entry = "plan"
    ```

    ```python
    def order(view):
        # view: tuple[(remaining_prefill, cached_or_computed, processed_since_arrival), ...]
        # Token IDs, request IDs, and max_tokens are hidden. Return a permutation of 0..N-1.
        return sorted(range(len(view)), key=lambda i: view[i][0] - view[i][2])

    def plan(view):
        # Optional keys: order, max_active (1..slot_capacity), tokens (1..token_capacity),
        # chunk (1..token_capacity), reserve_blocks (0..block_capacity), retract.
        rows = view["running"]
        return {
            "order": sorted(range(len(rows)), key=lambda i: rows[i][1] < rows[i][0]),
            "max_active": view["slot_capacity"],
            "chunk": view["token_capacity"] if not rows else min(1024, view["tokens"]),
        }
    ```

    - Neither `queue_order` nor `batch_policy` accepts `prepare`, `dtypes`, `architectures`, `metadata`, or non-default `variant`.
    - On Qwen4 H100, stock defaults to `max_active = 64` and `tokens = 4096` for 96 offered sessions; `batch_policy` can raise `max_active` up to `slot_capacity = 160` and tune `tokens`/`chunk` up to `token_capacity = 4096`. See [vLLM batch policy](../architecture/slot-contract.md#vllm-batch-policy).

=== "Engine objects (SGLang)"

    ```toml
    [competition]
    arena = "<sglang-arena-id>"
    target = "engine"
    mode = "slot"

    [[ops]]
    slot = "sglang.srt.managers.scheduler.Scheduler._should_defer_prefill"
    source = "engine/policy.py"
    entry = "make_hook"
    ```

    ```python
    def make_hook(stock):
        def _should_defer_prefill(self, *args, **kwargs):
            return stock(self, *args, **kwargs)
        return _should_defer_prefill
    ```

    - Must name one of the 11 listed `ENGINE_OBJECTS` in [seams.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py) (or a method on a listed class) with no `*` wildcards and no `prepare` or domain filters.
    - Bound once at scheduler start; mutating `sampling_params` (`temperature`, `top_p`, `top_k`, `min_p`, `ignore_eos`, `sampling_seed`) fails the run.

=== "NVFP4 weights"

    ```toml
    [competition]
    arena = "<sglang-weights-arena-id>"
    target = "engine_weights"
    mode = "slot"

    [[ops]]
    slot = "weights"
    source = "weights/scales.safetensors"
    ```

    - Data-only row: `[[ops]]` must contain **only** `slot` and `source` (no `entry`, `prepare`, or metadata).
    - `.safetensors` must be gapless with finite values, header <= 8 MiB, and no `gate`/`router` tensor segments. Providing positive FP32 scalar `layers.<n>.ffn.experts.<e>.w<k>.input_scale` for all target routed experts activates SGLang's DeepSeek-V4 NVFP4 input rewrite.

## The prefix cache

`tree_cache` replaces methods on the scheduler's live cache object while keeping its allocator, request pool, and host tier intact. Content validation verifies that every prefix served from cache returns the exact KV bytes the engine computed for that prefix, drops all pages on flush, preserves whole-page lengths, and never swaps protected handoff methods after binding ([Prefix-cache content check](../validator-guide/fidelity.md#prefix-cache-content-check)).

### vLLM vs SGLang differences

| Surface | SGLang | vLLM V1 |
|---|---|---|
| `tree_cache` base & audit | `BasePrefixCache` subclass (6 guarded handoffs). | `KVCacheManager` subclass (13 guarded handoffs); requests arrive wrapped in `_CacheRequest` hiding `max_tokens`. KV pages are hashed in TP workers; `GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1` restricts GPU KV hashing to untimed Audit Role A. |
| `logits_processor` | Runs inside CUDA graphs. | Runs outside CUDA graphs (`GPUModelRunner.sample`); warmup/dummy calls stay stock. |
| `batch_policy` | Refused at bind. | Supported in `EngineCore.schedule` after `queue_order`. |
| `sglang.*` and `weights` | Supported. | Refused at load. |
| Node audit tolerance | Compares against stock and its unfused native reference (`BaseFusedOp.forward_native`). | No unfused native reference (runs stock twice); deterministic ops rely on the arena's sealed `row_floor_ppm` (e.g. `150000` on Qwen4). |

On arenas whose engine configuration disables prefix caching, `tree_cache` fails with `this hybrid runtime disables prefix caching`.

## Authoring Triton, CuTeDSL, and CUDA C++20

Bundles execute inside a no-egress disposable container with writable `/tmp` and `/goldsplit/runtime-cache` (`TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `FLASHINFER_WORKSPACE_BASE`, `GOLDSPLIT_CUTE_SEED`). There is no library allowlist; only egress, process spawning, deserialization, reflection, and control-plane imports are blocked.

- **Triton (`@triton.jit`):** Supported natively. Keep host-only helpers like `triton.next_power_of_2` outside the `@triton.jit` body (`goldsplit scan` flags them statically).
- **CuTeDSL (`cutlass.cute.compile`):** Sole allowlisted tracing-JIT carve-out. Import with a single plain absolute import (e.g. `from cutlass import cute`), pass a `@cute.jit` callable with no string arguments, and avoid in-file reflection or wildcard imports. Compiles persist via `GOLDSPLIT_CUTE_SEED`.
- **CUDA C++20 (`cuda_sources` / `rebuild.json`):** Declare `.cu`/`.cuh` files in `cuda_sources` for runtime JIT (load them via `Path(__file__).resolve().parent`), or prebuild in a GPU-free container with `rebuild.json` pointing to `goldsplit/patchers/build_cuda_ext.py` (`nvcc -O3 --use_fast_math --std=c++20 -Xcompiler=-fPIC -shared`).
- **Module namespace:** Candidate Python loads under `goldsplit_c_<digest>`. Resolve sibling files from `__file__` and compare module names against `__name__`, never hardcoded top-level package strings.

See [Bundle and manifest schema](../reference/manifest-schema.md) for all manifest fields and archive bounds, and [Slot contract](../architecture/slot-contract.md) for the full normative specification.
