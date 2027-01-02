# Slot contract

The slot contract is Goldsplit's validator-owned boundary between untrusted miner code and
pinned **SGLang** and **vLLM V1** engines. Every bundle declares one registered target and
replaces only its named slots under the invariants and ABIs below. This page does not cover
the [`engine_files`](../miner-guide/engine-files.md) target, whose entries have no slots.

| Slot / Pattern | Target(s) | SGLang | vLLM | Exact ABI | Audited? | Graph-captured? |
|---|---|---:|---:|---|---|---|
| `model`, `model.*` (incl. draft layers) | `forward_pass`, `engine`, `engine_weights` | Yes | Yes | Optional `prepare(module)`; `entry(prepared, *args, **kwargs) -> stock_result` | Per-node eager audit | Yes (except PD prefill) |
| `logits_processor` | `forward_pass`, `engine`, `engine_weights` | Yes | Yes | Same node ABI; vLLM runs live projection after graph replay | Per-node eager audit | SGLang: Yes; vLLM: No |
| `tree_cache` | `prefix_cache`, `engine`, `engine_weights` | Yes | Yes | `entry(cache) -> ConcreteSubclass \| type(cache) \| None` | Content hash check | No |
| `queue_order` | `engine`, `engine_weights` | Yes | Yes | `entry(view) -> perm` (`0..N-1`); no `prepare` or filters | No | No (auto-covered on bind) |
| `batch_policy` | `engine`, `engine_weights` | Refused | Yes | `entry(view) -> dict`; no `prepare` or filters | No | No (requires `completed`) |
| `sglang.<path>` (11 `ENGINE_OBJECTS`) | `engine`, `engine_weights` | Yes | Refused | `entry(stock) -> subclass \| callable \| None`; no `prepare` or filters | No | No (auto-covered on bind) |
| `weights` | `engine_weights` | Yes | Refused | Data-only `.safetensors` (`slot` + `source`, no `entry`) | 1 unit per value | No |

## Core invariants

1. **Validator owns the boundary:** The validator owns the engine, model, call site,
   arguments, and result checks; engine-wide `setup` hooks and dependency patches are refused.
2. **Sampling stays validator-owned:** Contributions accelerate up to logits, never
   sampling, token selection, or speculative acceptance. Seeded arenas recompute sampled
   tokens from logits plus request-seed noise and enforce `pick_mismatch`
   ([scoring](../validator-guide/scoring.md)).
3. **Truth is stock in the running engine:** Audits grade candidate outputs or served KV
   bytes against stock on the same live call; Pristine T grades sealed trajectories
   candidate-free.
4. **Host owns timing and evidence:** Performance, verdicts, and receipts come from
   host-owned evaluation; candidate logs and self-reported metrics carry zero authority.
5. **Target closure keys on target name only:** Closing a target parks submissions for
   that target without spending the hotkey; implementing equivalent work inside an open
   target's boundary remains valid and is judged solely by that target's contract.

Production qualification runs graphs-on with no separate graph stage or manifest flag
([Graph safety](../miner-guide/graph-safety.md),
[Qualification](../validator-guide/qualification.md#gates-and-three-way-decisions)):

- **Graph coverage:** Proven by `captured: true` completions in the timed run plus Audit A
  and Pristine T.
- **Variant filters:** Node variants may filter only on disjoint live capability fields
  (`dtype`, `last_dim`, `architecture`, `graph_mode`); unknown, overlapping, or
  token-count filters (`num_tokens`, `min_num_tokens`, `max_num_tokens`) reject at
  registration so DP ranks never desynchronize collectives
  ([Manifest schema](../reference/manifest-schema.md)).

## Node addresses

Any slot whose root is not one of the five non-node roots in
[`seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py)
(`tree_cache`, `queue_order`, `batch_policy`, `sglang`, `weights`) is a **node address**:
a dotted module path where `*` matches one segment (`model.layers.*.mlp`, `model.layers.3`,
`model`). Each module binds once; addresses must not overlap or contain one another and
must match at least one live module.

```python
def prepare(module):               # (1)!
    return module

def entry(prepared, *args, **kwargs):
    return prepared(*args, **kwargs)  # (2)!
```

1. Optional; runs once per bound module before graph capture (`module` passed if omitted).
2. Receives stock's arguments and returns stock's structure; nested child modules run stock.

### Runtime invariants

- **Method sealing:** All callables on bound modules and classes are sealed before
  candidate code runs and checked before each audited reference. Rebinding `forward` or a
  native path raises as candidate failure; lazy empty targets (SGLang fused ops, Muse
  Spark post-expert norms) may fill only with a recorded own method or owned child module.
- **DP collectives & vLLM `logits_processor`:** Audit draws and reference passes precede
  eligibility checks so ranks stay collective-synced. On vLLM, `logits_processor` runs
  outside CUDA graphs in `GPUModelRunner.sample` after replay (warmups earn no coverage).

=== "SGLang audit"

    1. Stock runs first on a sampled eager call; outputs, written KV/recurrent state rows,
       and changed layer-boundary residuals are saved, then arguments and state are restored.
    2. An **honest twin** (stock with supported `BaseFusedOp.forward_native` paths) runs on
       the same restored inputs to measure natural rounding, then restores state again.
    3. Candidate rows are graded against stock within `clamp(max(floor, 3 * twin_p90), floor, 0.40)`
       (larger of current and recent `twin_p90` per concrete node), pooled into 256-row
       windows per node and tensor with a 75% passing-row bar (`floor = 0.02` /
       `row_floor_ppm = 20000` by default).

=== "vLLM audit"

    1. vLLM has no `forward_native` twin; [`vllm_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py)
       runs stock **twice** (restoring inputs and state between runs) to measure stock variance.
    2. Because deterministic vLLM kernels yield zero twin error, row tolerance relies on
       the arena's sealed `row_floor_ppm` (for example, `150000` ppm = 15% on Qwen4),
       capped at `0.40`, with the same 256-row window and 75% passing-row bar.
    3. Grading starts when the worker's `compile_or_warm_up_model` returns. vLLM's own
       start-up steps feed copies of one padding row and answer no client, so they are not
       graded; every request after that can be, including the validator's warmup requests.

Discrete integer or boolean tensors (expert IDs, token indices, masks) use positional
mismatch fraction under the same tolerance and 75% bar. Router weights remain paired with
expert ID order; DSA selected-token indices compare by multiset membership and
multiplicity (ignoring permutation while flagging missing, duplicated, or padding rows).

??? note "Draft layers, vLLM specialized_decode reconciliation, and model-specific state"
    - **Draft layers:** Under MTP/DSpark, draft layers bind only on the draft worker via
      target-depth offsets: `model.layers.<num_hidden_layers>` on SGLang (e.g.
      `model.layers.45.mlp` on GLM-5.3-Flash) and `model.layers.<num_hidden_layers + k>` on
      vLLM (e.g. Qwen4 `model.layers.40.mlp`). `model.mtp.logits_processor` is the vLLM
      drafter's own output head, called once per draft step inside the draft graph;
      `logits_processor` is the target's alone. Wildcards (`model.layers.*.mlp`) match
      target layers alone; explicit SGLang MTP claims mount the controller's node adapter
      read-only bound by SHA-256.
    - **vLLM Kimi K3.1 `specialized_decode`:** [`vllm_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py)
      keeps specialized decode from bypassing bound modules: MoE `experts` and
      `routed_output_transform` stay inside `TpSharedMoe` (unless `fold` is active);
      `self_attn`, whole MoE `mlp`, and dense `mlp` run module calls inside the captured
      hybrid step; `model`, whole decoder layers, dense-MLP children, or other modules make
      `sd.plan` decline to the stock module loop while preserving `decode.normalize`.
    - **Model-specific state decoding:** SGLang node audit decodes packed DSA MLA records
      (FP8 latents + FP32 scales + BF16 rotary + raw index pages), DeepSeek-V4 packed
      E4M3/UE8M0 and E2M1/E4M3 pages, TRT-LLM uniform-FP8 pages (512 contiguous E4M3, unit
      scale), DeepSeek-V4 mHC residuals and Engram n-gram history, Inkling 2 per-visit
      conv/residual/loop state (incl. DSpark verify scratch), and KDA ReplaySSM draft rings.
      Unrecognized packed or unsupported recurrent layouts (GDN native MTP, other ReplaySSM)
      fail closed.

## The prefix cache

The address `tree_cache` (`prefix_cache`, `engine`, `engine_weights`) has no sub-addresses
or `prepare`. `entry(cache)` receives the initialized runtime cache and returns a concrete
subclass of `type(cache)`, `type(cache)`, or `None`.

Selection uses an empty descriptor (declaring `dtypes`, `architectures`, or `metadata`
fails as `candidate_never_executed`). Returning `None` leaves that scheduler stock with a
`not_selected` (`outcome: declined`) receipt, covering that rank only if another scheduler
serves the address.

=== "SGLang (`BasePrefixCache`)"

    - [`sglang_cache.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache.py)
      binds returned methods onto the live cache, keeping KV allocator, request pool, and
      host-transfer references intact; six handoffs (`match_prefix`, `checkpoint`,
      `prefix_device_indices`, `on_release`, `ready_to_load_host_cache`, `reset`) may be
      overridden in the class but never rebound later.
    - A 16 MB device table on the scheduler stream hashes up to 64 sampled served pages
      across four drawn layers per buffer kind against prefix digests (`extra_key`,
      `cache_salt`, tokens, post-page EAGLE token). Timed arms check full-attention KV;
      sliding-window and recurrent checkpoints run in untimed Audit A.

=== "vLLM (`KVCacheManager`)"

    - [`vllm_scheduler.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_scheduler.py)
      swaps `KVCacheManager` in `VLLM::EngineCore`, wraps requests in `_CacheRequest`
      (hiding `max_tokens`), and guards 13 cache handoffs.
    - [`vllm_cache_audit.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_cache_audit.py)
      hashes served GPU and host-restored KV blocks in every TP worker before each
      request's first forward against prefix hashes recorded by prior forwards on that rank.

Sealing `GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1` in `engine_env` moves per-page GPU KV
hashing to untimed Audit A while keeping structural handoff guards in timed arms. Content
mismatches fail the candidate, while Pristine T remains the independent quality authority.
`tree_cache` runs outside CUDA graphs.

??? note "Supported KV, sliding-window, and recurrent handoff states"
    Validation covers full-attention KV, sliding-window KV/index state, compressed
    KV/index pages, DeepSeek-V4 pending-pair rings, and folded KDA ReplaySSM
    (`enable_linear_replayssm_spec=True`, `replayssm_spec_fold=True`,
    `replayssm_request_ring=False`). Request-local rings never enter the tree, cache
    flushes clear recorded fingerprints, and int8 recurrent checkpoints or
    unfolded/request-ring ReplaySSM layouts are refused before the factory runs.

## The queue order

`queue_order` (`engine`, `engine_weights`) reorders waiting prefill admissions with no
sub-addresses, `prepare`, variants, or filters.

- **ABI:** `entry(view)` receives a tuple of 3-tuples
  `(remaining_prefill, cached_or_computed, processed_since_arrival)` in stock
  order—omitting token IDs, request IDs, and output lengths—and returns a permutation of
  `0..len(view)-1` (non-permutations fail closed).
- **Runtime hooks:** [`sglang_order.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_order.py)
  wraps `SchedulePlanner.calc_priority` (requiring identical permutations across TP
  ranks); [`vllm_scheduler.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_scheduler.py)
  runs `queue_order` in `EngineCore` whenever `len(waiting) > 1`.
- **Coverage:** Unaudited per call, runs outside CUDA graphs, and auto-covered once bound
  (`active`).

## vLLM batch policy

`batch_policy` (`engine`, `engine_weights`) runs on **vLLM V1 only** (refused on SGLang),
taking no sub-addresses, `prepare`, variants, or filters. `EngineCore.schedule` calls
`entry(view)` after `queue_order` on every nonempty step. Unlike `queue_order` and
`sglang.*` (auto-covered on bind), `batch_policy` requires a real `completed` receipt
([`engine_worker.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/engine_worker.py)).

The 11-key `view` omits request IDs, token contents, and remaining generation length:

| `view` key | Type | Meaning |
|---|---|---|
| `running` | `tuple[(int, int), ...]` | Running requests as `(num_prompt_tokens, num_computed_tokens)` |
| `waiting` | `tuple[(int, int), ...]` | Waiting requests as `(num_prompt_tokens, num_computed_tokens)` |
| `max_active` | `int` | Current per-step active request cap (`max_num_active_reqs`) |
| `tokens` | `int` | Current step scheduling token budget (`max_num_scheduled_tokens`) |
| `chunk` | `int` | Current `long_prefill_token_threshold` (`0` = no fixed threshold) |
| `slot_capacity` | `int` | Profiled runner ceiling (`max_num_running_reqs`) |
| `token_capacity` | `int` | Profiled runner ceiling (`max_num_batched_tokens`) |
| `free_blocks` | `int` | Currently free GPU KV blocks in `block_pool` |
| `block_capacity` | `int` | Total GPU KV blocks in `block_pool` |
| `reserve_blocks` | `int` | Current `watermark_blocks` gating waiting admissions |
| `last_scheduled` | `int` | Total tokens scheduled on the previous step |

Return a `dict` with any subset of six optional keys (omitted keys keep stock behavior;
unknown or out-of-range values fail closed):

| Return key | Valid domain | Decision for this step |
|---|---|---|
| `order` | Permutation of `0..len(running)-1` | Reorders `running` (FCFS visits head first, preempts from tail) |
| `max_active` | `int` in `1..slot_capacity` | Admission cap (already-running requests may finish above it) |
| `tokens` | `int` in `1..token_capacity` | Total step scheduling budget (vLLM still budgets draft input space) |
| `chunk` | `int` in `1..token_capacity` | Sets `long_prefill_token_threshold` for vLLM chunked prefill |
| `reserve_blocks` | `int` in `0..block_capacity` | Sets `watermark_blocks` for waiting admissions while work runs |
| `retract` | `int` in `0..max(0, len(running)-1)` | Preempts tail via native preemption (`>= 1` stays running; refused if KV delivery pending; clamps `max_active <= len(running)`) |

Engine configs separate stock defaults (`max_active`, `tokens`) from profiled ceilings
(`slot_capacity`, `token_capacity`) so policies safely use headroom without reallocating
runner tables:

- **Profiled headroom:** For example, Qwen4 on H100 defaults to `64` active requests with
  `slot_capacity = 160` and `token_capacity = 4096`.
- **Per-step restore:** [`vllm_scheduler.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_scheduler.py)
  restores `max_num_scheduled_tokens`, `max_num_active_reqs`, `scheduler_config`, and
  `watermark_blocks` in `finally` after every step (including on error); `running` order
  persists into the next step.
- **Mixed bundles:** Combining `batch_policy` with declared model nodes or `tree_cache`
  still owes full audit and graph coverage on those slots.

## Engine objects

`sglang.<path>` (`engine`, `engine_weights`) runs on **SGLang only** (refused on vLLM) and
names one of the 11 validator-listed classes, methods, or functions in `ENGINE_OBJECTS`
([`seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py),
[Target catalog](../reference/target-catalog.md)), or a method on a listed class.

- **ABI & hooks:** No `*`, `prepare`, variants, or filters.
  [`sglang_engine.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_engine.py)
  calls `entry(stock)` once per scheduler rank before `Scheduler` construction, expecting
  a callable, subclass, or `None` (leave stock).
- **Rank & safety rules:** Every TP rank must make identical decisions, and mutating
  `sampling_params` fails closed. Engine objects are unaudited per call, run outside CUDA
  graphs, and are auto-covered on bind (`active`).
- **Audited-slot gate:** Any `engine` or `engine_weights` submission with no audited slot
  (`model.*`, `logits_processor`, `tree_cache`, `weights`) on a stock baseline parks as
  `target_unavailable:<target>` (`target_unavailable:engine` or
  `target_unavailable:engine_weights`) at first claim without spending the hotkey.

## A bundle's own weights

`weights` (`engine_weights`) runs on **SGLang only** (refused on vLLM) via a data-only
manifest row (`slot = "weights"`, `.safetensors` `source`, no `entry` or other fields).

- **Load hook:** [`sglang_weights.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_weights.py)
  replaces checkpoint tensors inside `DefaultModelLoader._get_weights_iterator` before
  sharding using exact whole-checkpoint names, dtypes, and shapes.
- **Intake limits:** Refuses `gate` or `router` name segments, non-finite values, trailing
  bytes, headers over 8 MiB, and files over 16 MiB.
- **Grading:** Pristine T and speed judge weights; Audit A counts one unit per tensor
  placed.

??? note "DeepSeek-V4 NVFP4 input_scale format rewrite"
    Supplying positive F32 scalar `layers.<n>.ffn.experts.<e>.w<k>.input_scale` tensors
    for **every** routed target-model expert activates exact 4-bit-input (NVFP4) expert
    loading via `weights_format` without changing launch options. Partial sets raise at
    load, block scales rewrite losslessly (or raise), and the drafter keeps checkpoint format.

## Failure behavior by phase

| Phase | Example | Required behavior |
|---|---|---|
| Manifest resolution | Unknown root, overlapping nodes, ambiguous variant, `gate`/`router` weight | Reject before candidate execution |
| Pre-selection routing | Live shape/dtype outside declared variants | Serve stock when allowed; do not count completion |
| Selected execution | Raise, wrong return structure, invalid `batch_policy`/`queue_order` | Fail closed with candidate receipt; abort run |
| Eager audit (A) | Node rows exceed tolerance or cache KV hash mismatches | Candidate `FAIL` |
| Graph replay | Captured candidate returns stale warmup values | Fail Pristine T quality gate |
| End-to-end quality (T) | Node audits pass but sealed trajectory regresses | Candidate `FAIL` under Pristine T |
| Infrastructure | Worker crash, device error, incomplete evidence | `NO_DECISION` (never candidate `FAIL`) |

## Source map

- [`seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py), [`target_catalog.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/target_catalog.py), [`eval/engine_worker.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/engine_worker.py) — non-node roots, target catalog, and execution/capture gates
- [`sglang_nodes.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_nodes.py), [`sglang_cache.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_cache.py), [`sglang_order.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_order.py), [`sglang_engine.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_engine.py), [`sglang_weights.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_weights.py) — SGLang adapters
- [`vllm_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py), [`vllm_scheduler.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_scheduler.py), [`vllm_cache_audit.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_cache_audit.py), [`vllm_engine.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_engine.py) — vLLM V1 plugin, scheduler, worker cache audit, and engine adapter
