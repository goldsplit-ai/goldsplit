# Finding a win

A winning bundle beats the complete incumbent serving engine on the validator's
sealed workload—not just an isolated microbenchmark. Tuned vLLM and SGLang stacks
already capture obvious local wins, so credible improvements come from measured
critical-path bottlenecks: kernel fusion, load-time weight repacking, draft-layer
speedups, or coordinated scheduling headroom.

## How Policy 24 and 25 measure speed

Production qualification runs Policy 24 (single engine) or Policy 25
(prefill/decode pair) on one physical lane at a time:

```text
Retained Stock Reference (B) : 2 fresh stock boots measured once per lane
Candidate (C)                : up to 2 fresh boots on the same lane
Decision                     : slower candidate boot vs mean stock log cost
                               lower bound > 1.0  AND  point estimate >= 1.015x prior best
Follow-up                    : eager Audit Role A -> candidate-free Pristine T
```

- **Slower-boot grading:** A fast first boot can be undercut by a noisy second
  boot; boot 1 also applies futility early-stopping if the bundle cannot clear
  the payment bar.
- **Qwen4 35B (1×H100 RL rollout):** Scores host-delivered streamed output
  tokens/sec during the busy interval (including unfinished replies and MTP
  bursts), while enforcing 100% completion, `>= 97%` full-replay drain throughput
  vs stock, and `> 2,000`-token long-turn attainment.
- **API-priced arenas (Inkling 2 Mini, Kimi K3.1 Pro, DeepSeek PD):** Grades span
  seconds per ideal-cached API list USD alongside hard decode p50/p10, TTFT p95,
  and ITL p99 service floors.

See [`stack_plan.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/stack_plan.py),
[`goodput_runtime.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/goodput_runtime.py),
[`service_capacity.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/service_capacity.py),
and [`api_revenue.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/api_revenue.py)
for the exact scoring code.

## Estimate critical-path materiality first

Trace the full incumbent engine on the arena workload and measure critical-path
wall time—never sum overlapping CUDA kernels across streams. For a slot holding
critical-path fraction `f` sped up by `k`:

```text
end_to_end_speedup <= 1 / ((1 - f) + f / k)
```

At `f = 8%` and `k = 2x`, the idealized ceiling is `4.17%`—worth prototyping. At
`f = 0.5%`, even deleting the kernel cannot clear the `1.5%` reward bar or ~1%
boot-to-boot variance. Before writing code, fill out a quick plan:

| Check | Example answer |
|---|---|
| **Target & slot** | `engine` · `model.layers.*.mlp` + `batch_policy` on `qwen435b-h100-node-v1` |
| **Critical-path share `f`** | 8% in graphs-on decode at 96 offered sessions |
| **Mechanism** | Fuse activation/multiply in Triton + repack scales in `prepare(module)` |
| **Routing domain** | `bfloat16`, `sm90`; branch on decode vs prefill batch sizes inside `entry` |
| **Falsifier** | End-to-end gain inside ~1% boot spread, drain ratio `< 97%`, or Pristine T drift |

## Optimization levers

=== "Model kernels"

    - **Choose the right kernel toolchain:** Write **Triton** (`@triton.jit`),
      **CuTeDSL** (`from cutlass import cute; cute.compile(...)`, persisted
      across boots via `GOLDSPLIT_CUTE_SEED`), or **CUDA C++20** (runtime JIT
      over declared `cuda_sources`, or prebuilt via `rebuild.json` +
      `goldsplit/patchers/build_cuda_ext.py`).
    - **Move setup into `prepare(module)`:** Repack FP8/FP4 weights, swizzle
      tiles, and precompute scale tables once at engine load instead of repeating
      layout transforms on every forward pass.
    - **Fuse across an enclosing module:** Claim `model.layers.*` or
      `model.layers.*.mlp` to fuse activation/multiply, overlap router + expert
      GEMM + weighted combine, or eliminate memory round-trips inside epilogues.
    - **Target MTP draft overhead:** On Qwen4, `model.layers.40.mlp` isolates
      the 3-token MTP draft head's MoE block without touching all 40 main layers.
    - **Keep routing honest:** Live `CallDescriptor` routing checks only `dtype`,
      `last_dim`, `architecture`, and `graph_mode` (token-count metadata keys
      are rejected at registration). Specialize batch shapes inside `entry`.

=== "Combined vLLM engine"

    - **Combine slots in one `engine` bundle:** Pair `model.*` or
      `logits_processor` with `tree_cache`, `queue_order`, and `batch_policy`
      (see [scheduler-slot pairing rules](slots.md#arena-availability)).
    - **Use profiled `batch_policy` headroom:** Qwen4 offers 96 RL sessions while
      stock admits `64` active sequences and `4,096` tokens/step
      ([vLLM batch policy](../architecture/slot-contract.md#vllm-batch-policy)):

    | Return key | Qwen4 bounds | Optimization lever |
    |---|---|---|
    | `max_active` | `1..160` (stock `64`) | Raise concurrency to saturate H100 compute under RL rollouts |
    | `tokens`, `chunk` | `1..4096` | Bound prefill chunks so decode steps stay tight and steady |
    | `order` | perm of `running` | Keep near-finished decode rows ahead of long prefills |
    | `reserve_blocks`, `retract` | KV watermark / tail preemption | Avoid KV thrashing while protecting `>= 97%` drain throughput and `> 2,000`-tok turns |

=== "Prefix cache"

    - **Win on scheduler latency and eviction:** When stock already achieves near-
      maximal hit rate, speed up lookup on the scheduler critical path, reduce
      eviction churn under memory pressure, and optimize host-tier movement.
    - **Content is verified:** Every reused KV block undergoes byte verification
      (in Audit Role A when `GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1`). Faking a
      hit fails immediately.

## Profiling workflow

1. **Match the arena contract:** Pin the exact image, checkpoint revision, TP/EP
   topology, graph mode, and `engine-config.json`. Never benchmark a TP2/TP8
   collective change on one GPU.
2. **Clear the check ladder early:** Run `scan` -> `verify` -> Docker
   `goldsplit check` before micro-tuning so audit coverage and graph capture are
   verified on every rank.
3. **Separate boot-time from steady-state costs:** Compilation and `prepare`
   repacking count against the engine startup timeout, while Policy 24/25 grades
   steady-state replay throughput after warmup. Prebuild CUDA C++20 via
   `rebuild.json` or seed CuTeDSL compiles to avoid boot timeouts.
4. **Measure CUDA graph replay overhead:** Profile with Nsight Systems (`nsys`)
   under graphs-on serving—watch for unexpected CUDA graph capture splits,
   extra host syncs, or eager fallbacks that inflate per-step launch overhead.
5. **Run matched fresh-boot A/B runs:** Alternate fresh stock and candidate
   boots on the same physical device with caches flushed between runs, and clear
   both the ~1% boot spread and the `1.5%` reward margin before submitting.

## Common regressions to avoid

| Symptom | Usual cause | Fix |
|---|---|---|
| Fast microbenchmark, flat serving TPS | Slot is off critical path, or dispatch/sync erased gain | Re-check critical-path share `f` in a graphs-on `nsys` trace |
| Passes eager audit, fails or slows under graphs | Host sync (`.item()`), dynamic alloc, or graph break | Follow [CUDA graph safety](graph-safety.md) and static buffers |
| Boot 1 wins, Boot 2 loses | Noise within ~1% spread or uncached JIT stall | Measure multiple fresh boots; prebuild via `rebuild.json` |
| High streamed tokens, `service_drain_regression` | `batch_policy` starved long turns past 97% drain floor | Cap prefill starvation and test full-replay completion |
| Speed passes, Pristine T `FAIL` | Logit sharpening or drift exceeding `entropy_delta` (`±0.009`) | Keep `fp32` reductions and re-verify in Audit Role A |

Once your change wins reproducibly across fresh boots and passes `goldsplit check`,
follow [Submit on-chain](submitting.md).
