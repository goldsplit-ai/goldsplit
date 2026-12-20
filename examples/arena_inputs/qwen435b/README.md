# Qwen4 35B on one H100

Use one 80 GB H100. All entries in one `engine` submission are measured together.
See the [setup and GPU check](https://goldsplit.ai/docs/miner-guide/examples/#qwen4-on-a-single-h100)
and [intake status](https://dash.goldsplit.ai/). The validator owns the workload,
checkpoint, timing, sampler, draft count and hardware configuration.

Use the local `Qwen/Qwen4-35B-A3B-FP8` checkpoint at revision
`96ea0a8503cae69ab63ba4710bce595e50d2998e`. The private worker uses vLLM
`0.35.0rc1.dev267+g937ab3837`, Python 3.12 and the Goldsplit distribution
installed beside the engine. The distribution registers the vLLM plugin.
The worker also installs a `.pth` containing `import goldsplit.bootstrap`.
The engine uses the checkpoint's own MTP head with three draft tokens, BF16
recurrent state, prefix caching and CPU offload for Engram.

The operator enables `GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1` for this profile.
The untimed audit checks the content of reused KV blocks. Timed workers keep
the cache handoff guards and completion receipts. A separate pristine engine
checks the quality of the timed outputs. This keeps the GPU cost of hashing
pages out of the speed comparison.

Build the development image from the repository root on Linux x86-64.
The recipe installs the exact vLLM commit with Qwen4 support, the CUDA
13.0 toolchain, and the other pinned runtime packages. Use a fresh output
directory writable by your container user.

```bash
kit=examples/arena_inputs/qwen435b
docker build --platform linux/amd64 -f "$kit/Dockerfile" -t goldsplit-qwen4-dev .
docker run --rm -it --gpus device=0 --network none --shm-size=16g \
  --user "$(id -u):$(id -g)" -v "$MODEL:/model:ro" -v "$OUT:/out" \
  -e MODEL=/model -e OUT=/out goldsplit-qwen4-dev bash
```

Inside the disposable worker, `MODEL` points to the read-only model
directory and `OUT` to a writable parent. Each invocation needs a new output
directory. The development batches exercise prefix reuse and graph coverage.
The validator has its own sealed multi-turn workload.

The RL rollout profile offers 96 concurrent sessions to one GPU. Optimize
aggregate output tokens per second. The host counts deliveries during the
busy interval, including output from unfinished replies. An MTP burst counts
when the host receives it. Warmup uses separate prompts.

Every reply must finish. Throughput measured through the last reply must
reach at least 97% of stock. First-token delay, streaming gaps and individual
decode speeds are diagnostic only. Long replies have the same rules as short
ones. Pristine T compares the sampled distribution with stock in both
directions, including changes from sharpening the output logits.

```bash
kit=examples/arena_inputs/qwen435b
python -m goldsplit.cli verify "$kit/controls/combined"
python -m goldsplit.cli check "$kit/controls/combined" \
  --model "$MODEL" --engine-config "$kit/engine-config.json" \
  --requests "$kit/development-requests.json" \
  --audit-row-floor-ppm 150000 --output "$OUT/combined"
```

| Address | Miner implementation |
|---|---|
| `model.layers.*` | Replace the whole decoder layer, including residual mixing, attention and routed experts. |
| `model.layers.*.linear_attn` | Replace recurrent attention. The audit restores and compares state as well as outputs. |
| `model.layers.*.self_attn` | Replace sparse attention. The audit includes K/V and raw and compressed index keys. |
| `model.layers.*.mlp` | Replace MoE blocks, respecting the routed output structure. |
| `model.layers.40.mlp` | Target the built-in MTP draft head's MoE block alone. |
| `logits_processor` | Project sampled hidden states into logits before the stock sampler. This runs after graph replay. |
| `tree_cache` | Supply a subclass of the running vLLM KV cache manager. Reused blocks undergo a content check. |
| `queue_order` | Return a permutation of waiting requests. |
| `batch_policy` | Adjust scheduling within the profiled limits, reserve KV blocks, order and retract requests. |

Use a whole layer or its children. The wildcard MLP and explicit draft MoE
addresses overlap too. Pair scheduler changes with a model node or `tree_cache`.
On stock, scheduler-only bundles close without evaluation or spending the hotkey.
See the [batch policy contract](../../../docs/architecture/slot-contract.md#vllm-batch-policy).
The `combined` example uses stock layer, projection and cache implementations.
Stock admits up to 64 of the 96 offered sessions at once. The engine
allocates and schedules up to 4,096 tokens per step. Miners can raise the
active limit to 160, adjust prefill chunks and lower the step budget.
Draft slots and memory availability can reduce actual scheduled work.
Check each slot's receipts. A startup error leaves correctness unresolved.

For an independent MoE check use `controls/identity` and `controls/wrong`.
The latter deliberately corrupts routed outputs. Use `sg-engine-config.json`
with those two controls in a separate SGLang environment. SGLang's named
scheduler objects and the vLLM batch policy are backend-specific.

Keep `arena = "qwen435b-h100-node-v1"` in the existing `[competition]`
section of your own bundle. A control exercises the interface and contains
no original submission. To test transport without submitting, run
`python -m goldsplit.cli chain-package "$BUNDLE" --out "$OUT/bundle.sealed"`
on a connected development machine. Packaging fetches the validator's public
key. To package offline, pass that key with `--encrypt-for`. Wait for the
operator to open intake before submitting.
