# Qwen4 & example kits

Use the repository's arena development kits and control bundles to test slot
interfaces, verify your container toolchain, and run local GPU checks before
writing original code. Controls verify plumbing only—submit original work.

## Qwen4 on a single H100

Check [dash.goldsplit.ai/qwen435b](https://dash.goldsplit.ai/qwen435b) for live
intake status, and keep the `[competition]` block (`arena = "qwen435b-h100-node-v1"`,
`target = "engine"`, `mode = "slot"`) from
[`examples/arena_inputs/qwen435b`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b).

| Arena parameter | Value |
|---|---|
| **Hardware & model** | 1× 80 GB H100 · [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e) rev `96ea0a8503cae69ab63ba4710bce595e50d2998e` (60.2 GB) |
| **Runtime** | vLLM `0.35.0rc1.dev267+g937ab3837`, Python 3.12, CUDA 13.0, 3-token MTP, BF16 recurrent state, prefix caching, Engram CPU offload |
| **Cache audit mode** | `GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1` — KV page hashing runs only in untimed Audit Role A |
| **Scheduling bounds** | 96 offered RL sessions; stock admits `64` active seqs / `4,096` tokens per step; `batch_policy` can raise `max_active` up to `160` and tune chunks/tokens (`<= 4,096` ceiling) |
| **Speed & quality gates** | Streamed host-delivered output tokens/sec (incl. unfinished replies & MTP bursts), 100% completion, `>= 97%` full-replay drain floor vs stock, `> 2,000`-tok long turns, `--audit-row-floor-ppm 150000`, Pristine T `entropy_delta` `±0.009` + two-sided tail NLL/rate bounds |

=== "CPU scan & verify"

    Run on Python >= 3.10 from the repository root (the GPU arena image uses
    Python 3.12; `controls/combined` exercises all five Qwen4 interfaces, while
    `controls/identity` and `controls/wrong` target `model.layers.*.mlp` alone):

    ```bash
    kit=examples/arena_inputs/qwen435b
    python -m goldsplit.cli scan "$kit/controls/combined"
    python -m goldsplit.cli verify "$kit/controls/combined"
    ```

    `verify` checks manifest structure, imports, and call signatures—even
    `controls/wrong` passes `verify` and fails only in the GPU audit below.

=== "1×H100 Docker check"

    Run on a Linux x86-64 host with one 80 GB H100 and Docker GPU access. Point
    `BUNDLE` at your own bundle directory and use a fresh `OUT` directory per run:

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
      --engine-config "$kit/engine-config.json" \
      --requests "$kit/development-requests.json" \
      --audit-row-floor-ppm 150000 --output /out/check
    ```

    Inspect `$OUT/check/audit/result.json` and `$OUT/check/graph/result.json`.
    `controls/identity` matches stock; `controls/wrong` triggers a numerical
    violation.

=== "Qwen4 slots"

    | Slot | Scope |
    |---|---|
    | `model.layers.*` | Whole decoder layer (residual mixing, attention, routed experts). Do not overlap with child addresses below. |
    | `model.layers.*.linear_attn` | Recurrent attention (audit restores and compares recurrent state + outputs). |
    | `model.layers.*.self_attn` | Sparse attention (audit checks K/V plus raw and compressed index keys). |
    | `model.layers.*.mlp` | Routed MoE blocks across all layers (overlaps `model.layers.40.mlp`). |
    | `model.layers.40.mlp` | Built-in MTP draft head's MoE block alone. |
    | `logits_processor` | Projects sampled hidden states to logits before the stock sampler (runs after graph replay). |
    | `tree_cache` | Subclass of vLLM `KVCacheManager`; reused blocks undergo KV content checks in Audit A. |
    | `queue_order` | Returns a permutation of waiting requests. |
    | `batch_policy` | Adjusts running order, `max_active` (`<= 160`), `chunk`/`tokens` (`<= 4,096`), `reserve_blocks`, and `retract` ([contract](../architecture/slot-contract.md#vllm-batch-policy)). |

    On a stock baseline, pair `queue_order` or `batch_policy` with at least one
    model node or `tree_cache` ([scheduler-slot pairing rules](slots.md#arena-availability)).
    Use `sg-engine-config.json` only with `controls/identity` or `controls/wrong` in
    a separate SGLang environment.

Before committing a bundle, review [How rewards work](incentives.md) and
[Submit on-chain](submitting.md).

## Reference bundles

| Bundle | Target & slots | What it demonstrates |
|---|---|---|
| [`examples/miner_node_identity`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_identity) | `forward_pass` · `model.layers.*.mlp` | Stock pass-through node control; passes `verify` and GPU audit. |
| [`examples/miner_node_wrong`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_wrong) | `forward_pass` · `model.layers.*.mlp` | Scales routed MLP outputs by `1.5x`; passes `verify`, fails GPU audit. |
| [`examples/miner_prefill_scheduler`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_prefill_scheduler) | `engine` · `queue_order` | Prioritizes cheap returning prefills while aging long prompts (`AGED = 65536`); see [scheduler-slot pairing rules](slots.md#arena-availability). |
| [`examples/arena_inputs/qwen435b/controls`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b/controls) | `engine` · `combined`, `identity`, `wrong` | Five-slot Qwen4 template (`model.layers.*`, `logits_processor`, `tree_cache`, `queue_order`, `batch_policy`) plus MoE controls. |

Top-level examples omit `competition.arena`; set the published arena ID in
`manifest.toml` before submitting.

## Other arena kits

| Arena kit | Runtime & topology | Open targets & notes |
|---|---|---|
| [`examples/arena_inputs/inkling2mini`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/inkling2mini) | SGLang `0.0.0.dev1+inkling2` · 2×H200 (TP2/EP2 + DSpark) | `forward_pass` (`model.*`), `prefix_cache`, `engine`; seeded sampling (`pick_mismatch`/`pick_excess`), 1× host KV tier. See [Inkling 2 Mini results](../results/inkling-2-mini-h200.md). |
| [`examples/arena_inputs/kimik31pro`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/kimik31pro) | vLLM `kimi-k31-cbadf19` · 8×B300 (TP8/EP8 + DSpark) | `GOLDSPLIT_ENGINE_BACKEND=vllm`, `specialized_decode` full decode graphs, 1.2 TB host KV tier, seeded sampling, CuTeDSL seed cache (`GOLDSPLIT_CUTE_SEED`). |

=== "Inkling 2 Mini (2×H200, SGLang)"

    ```bash
    build_dir=$(mktemp -d) && mkdir "$build_dir/src"
    git archive HEAD | tar -x -C "$build_dir/src"
    docker build -t goldsplit-inkling2mini -f examples/arena_inputs/inkling2mini/Dockerfile "$build_dir"
    docker run --rm --gpus '"device=0,1"' --ipc=host --shm-size 32g \
      -v "$MODEL:/model:ro" -v "$PWD/examples/arena_inputs/inkling2mini:/arena:ro" \
      -v "$BUNDLES:/bundles:ro" -v "$OUT:/work" goldsplit-inkling2mini \
      /usr/bin/python3.12 -m goldsplit.cli check /bundles/my_bundle --model /model \
      --engine-config /arena/engine-config.json --requests /arena/development-requests.json \
      --output /work/my_bundle --timeout-seconds 5400
    ```

=== "Kimi K3.1 Pro (8×B300, vLLM)"

    ```bash
    build_dir=$(mktemp -d) && mkdir "$build_dir/src"
    git archive HEAD | tar -x -C "$build_dir/src"
    docker build -t goldsplit-kimik31pro -f examples/arena_inputs/kimik31pro/Dockerfile "$build_dir"
    docker run --rm --gpus all --ipc=host --shm-size 64g \
      -v "$MODEL:/goldsplit/input/model:ro" -v "$PWD/examples/arena_inputs/kimik31pro:/arena:ro" \
      -v "$BUNDLES:/bundles:ro" -v "$OUT:/work" goldsplit-kimik31pro \
      python3 -m goldsplit.cli check /bundles/my_bundle --model /goldsplit/input/model \
      --engine-config /arena/engine-config.json --requests /arena/development-requests.json \
      --output /work/my_bundle --timeout-seconds 5400
    ```
