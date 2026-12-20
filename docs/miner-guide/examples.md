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

## Qwen4 on a single H100

Check the [arena dashboard](https://dash.goldsplit.ai/qwen435b) for intake status.
Use the [Qwen4 development kit](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b)
and keep its `[competition]` settings in your own bundle.

```toml
[competition]
arena = "qwen435b-h100-node-v1"
target = "engine"
mode = "slot"
```

### Prepare on CPU

Run the following with Python 3.12. The combined control exercises five interfaces.
Even the deliberately incorrect `wrong` control passes `verify`, which checks imports
and signatures. Use the GPU check below for numerical and graph coverage.

```bash
git clone https://github.com/goldsplit-ai/goldsplit.git
cd goldsplit
kit=examples/arena_inputs/qwen435b
python -m goldsplit.cli scan "$kit/controls/combined"
python -m goldsplit.cli verify "$kit/controls/combined"
```

### Choose the slots

- Choose whole layers or disjoint submodules. For example, `model.layers.*.mlp`
  overlaps `model.layers.40.mlp`. Use the latter on its own for the MTP draft MoE.
- Pair `queue_order` or [`batch_policy`](../architecture/slot-contract.md#vllm-batch-policy)
  with a model node or `tree_cache`. On this stock baseline, a scheduler-only
  proposal closes as `target_unavailable:engine` without evaluation. It consumes
  no hotkey allowance. The combined example shows how to retain stock cache behavior.
- Stock admits 64 of 96 offered sessions. The admission cap can rise to 160.
  The step budget can decrease from 4,096 tokens. This allocation is the ceiling.
  The validator controls sampling, three-token MTP, weights and workload.

### Check the bundle on an H100

Use a Linux x86-64 host with Docker GPU access, one H100 80 GB and the
Hugging Face CLI. Allow space for the [60.2 GB checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e),
the image and compilation caches. From the repository root, set `BUNDLE` to
your own source directory to test edits. Keep the output directory writable.

```bash
kit=examples/arena_inputs/qwen435b
MODEL="$HOME/models/qwen435b-96ea0a8"
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$MODEL" \
  --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
docker build --platform linux/amd64 -f "$kit/Dockerfile" -t goldsplit-qwen4-dev .
BUNDLE="$PWD/$kit/controls/combined"
OUT=$(mktemp -d)
docker run --rm --gpus device=0 --network none --shm-size=16g \
  --user "$(id -u):$(id -g)" -v "$MODEL:/model:ro" \
  -v "$BUNDLE:/bundle:ro" -v "$OUT:/out" goldsplit-qwen4-dev \
  python -m goldsplit.cli check /bundle --model /model \
  --engine-config "$kit/engine-config.json" --requests "$kit/development-requests.json" \
  --audit-row-floor-ppm 150000 --output /out/check
```

Inspect `$OUT/check/audit/result.json` and `$OUT/check/graph/result.json`. Use
a fresh `OUT` per run. Expect `controls/identity` to match stock and
`controls/wrong` to trigger a numerical violation. Startup errors leave the
comparison unresolved. Only the validator runs the sealed speed and quality tests.

### How the validator scores a bundle

The [score](../validator-guide/scoring.md) counts output tokens received by
the host during the busy interval, including partial replies. Prefill takes
time but earns no tokens. The slower of two candidate runs must show a
statistically significant gain. Every reply must finish and full-replay
throughput must reach 97% of stock. Individual latency is diagnostic.
The eager audit compares numerical results and reused KV content. Pristine T
checks the entropy delta against ±0.009 and applies two-sided tail NLL and rate bounds.

Read [reward eligibility](incentives.md#how-v1-standing-rewards-work) and
[submission instructions](submitting.md) before committing. Submit original
work only. The examples are controls.

## Other arena inputs

[Inkling 2 Mini](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/inkling2mini)
and [Kimi K3.1 Pro](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/kimik31pro)
have their own engine settings and development requests.
