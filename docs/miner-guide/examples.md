# Example bundles

Examples are development controls, not crowns or performance claims.

## Node controls

| Example | Expected behavior |
|---|---|
| [miner_node_identity](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_identity) | Returns the original MLP result; import smoke passes and engine audit should match stock. |
| [miner_node_wrong](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_wrong) | Scales the MLP result by 1.5 (a tensor, or the routed rows Inkling 2's MoE returns on small verify calls); import smoke passes and engine audit should fail. |

Both name `model.layers.*.mlp`. Use them only where that node exists and is
supported. Set the actual `competition.arena` before submitting; the examples
omit it so local checks do not invent an arena identity.

Follow [Your first bundle](your-first-kernel.md) to copy, scan, smoke-test and
run the real engine check. Keep results and compiler caches outside the bundle.

## Arena development inputs

The tracked arena input kits —
[Inkling 2 Mini](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/inkling2mini)
and
[Kimi K3.1 Pro](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/kimik31pro)
— provide image recipes, engine settings, development requests, and the node
addresses that execute on each model. They do not change the qualification
workload.

## Qwen4 on a single H100

The [Qwen4 development kit](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b)
includes a Linux x86-64 Dockerfile, runtime pins and three controls.
Keep `arena = "qwen435b-h100-node-v1"` in the bundle's `[competition]`
section to select this arena. Build the image from the repository root.
For the Qwen4 RL profile, optimize aggregate decoded tokens per GPU-second
with 96 sessions offered. The engine can admit fewer at once. The validator
counts streamed output during the busy interval and requires at least 97%
of stock throughput through the final reply. Per-stream latency is diagnostic.
Pristine T checks sampling quality against stock in both directions.

The operator selects vLLM with `GOLDSPLIT_ENGINE_BACKEND`. The same
`goldsplit check` command also accepts the SGLang development configuration
in its own environment. Each environment needs the installed Goldsplit
distribution and the process bootstrap used by its worker image.

Use a disposable development host with a local Qwen4-35B-A3B-FP8 checkpoint.
Run these commands from the repository root. Set `MODEL` to the checkpoint
directory and `OUT` to a new path outside the bundle.

```bash
kit=examples/arena_inputs/qwen435b
python -m goldsplit.cli verify "$kit/controls/identity"
python -m goldsplit.cli check "$kit/controls/identity" \
  --model "$MODEL" --engine-config "$kit/engine-config.json" \
  --requests "$kit/development-requests.json" --audit-row-floor-ppm 150000 --output "$OUT"
```

The identity control exercises `model.layers.*.mlp` on the `engine` target.
Check the eager audit for comparisons and the graph report for a completed,
captured invocation. Repeat with `controls/wrong` and a fresh output path.
Scaling the routed output should cause a numerical violation. An engine
exception or a missing receipt leaves this check unresolved.

For vLLM, `controls/combined` puts the decoder layers, output projection, `tree_cache`, `queue_order` and
[`batch_policy`](../architecture/slot-contract.md#vllm-batch-policy) in one
submission. Use it in place of `controls/identity` with a fresh output path.
The policy raises the prefill budget when the engine is empty and prioritizes
decode as the batch fills. vLLM allocates KV pages and checks admission. The validator measures
the combined engine on the same replay. Changing an engine configuration in
the local kit does not change the validator's configuration.

For SGLang use `sg-engine-config.json` on the trusted pinned checkpoint.
The small development requests test dispatch and capture. Qualification uses
a separate sealed multi-turn workload. Zero input weights give credit only
for completed output tokens. The validator still charges time spent on new
inputs and tool results. Per-stream decode rates and latency are diagnostics
for this profile.

No registered target permits an engine-wide setup hook. A candidate optimizes only
its declared node, not unrelated model-serving policy.
