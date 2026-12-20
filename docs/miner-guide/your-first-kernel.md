# Your first kernel

Build a minimal node bundle, verify its interface on CPU, and run the live
numerical audit and CUDA-graph check inside the published arena image. If you
have not installed the local CLI yet, finish the CPU setup in
[Local quickstart](../get-started/quickstart.md) first.

## 1. Create a minimal bundle

A bundle is a directory containing `manifest.toml` and Python (plus optional
`.cu`/`.cuh`) sources. Start from
[`examples/miner_node_identity`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_identity)
or create these two files:

```toml title="my_bundle/manifest.toml"
bundle_id = "my-first-mlp"          # (1)!
abi_version = "goldsplit-op-abi-v0"

[competition]
arena = "qwen435b-h100-node-v1"     # (2)!
target = "engine"                   # (3)!
mode = "slot"

[[ops]]
slot = "model.layers.*.mlp"         # (4)!
source = "kernels/mlp.py"
prepare = "prepare"
entry = "forward"
```

1. Unique bundle identifier matching `[0-9A-Za-z._-]+`.
2. Published arena ID from the operator announcement or [dashboard](https://dash.goldsplit.ai/).
3. Registered target (`engine` for Qwen4 H100; `forward_pass` on node-only arenas).
4. Wildcard module address binding every layer's MLP; nested calls inside `forward` execute stock.

```python title="my_bundle/kernels/mlp.py"
def prepare(module):  # (1)!
    return {"module": module, "gate_up": module.gate_up_proj}

def forward(prepared, *args, **kwargs):  # (2)!
    # Replace with your Triton, CuTeDSL, or CUDA C++20 implementation.
    return prepared["module"].forward(*args, **kwargs)
```

1. Optional: runs **once per bound module** at engine load to repack weights or
   precompute scales. Omit `prepare` to receive the stock `module` directly as
   the first argument to `forward`.
2. Runs on every matching invocation. Must accept the stock arguments and return
   the exact stock output structure (tensor or tuple/routed output).

## 2. Scan and verify on CPU

```bash
python -m goldsplit.cli scan my_bundle
python -m goldsplit.cli verify my_bundle
```

`scan` validates `manifest.toml`, static safety rules, and Triton compilability.
`verify` imports each entry in a fresh child process to confirm its call
signature (`INTERFACE OK`); CUDA-dependent imports need the arena container.

## 3. Run the GPU audit and graph check

`goldsplit check` runs an eager **audit** engine (early-stopping on gross
mismatches), then boots a fresh **graphs-on** engine to verify captured execution
on every claimed address and rank. Local checks carry no qualification authority.

=== "Qwen4 35B (1×H100, vLLM)"

    Build the pinned vLLM image once from the repository root, then run `check`
    with the arena's `150000` ppm (15%) audit row floor:

    ```bash
    kit=examples/arena_inputs/qwen435b
    MODEL="$HOME/models/qwen435b-96ea0a8"
    hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir "$MODEL" \
      --revision 96ea0a8503cae69ab63ba4710bce595e50d2998e
    docker build --platform linux/amd64 -f "$kit/Dockerfile" -t goldsplit-qwen4-dev .
    OUT=$(mktemp -d)
    docker run --rm --gpus device=0 --network none --shm-size=16g \
      --user "$(id -u):$(id -g)" -v "$MODEL:/model:ro" \
      -v "$PWD/my_bundle:/bundle:ro" -v "$OUT:/out" goldsplit-qwen4-dev \
      python -m goldsplit.cli check /bundle --model /model \
      --engine-config "$kit/engine-config.json" \
      --requests "$kit/development-requests.json" \
      --audit-row-floor-ppm 150000 --output /out/check
    ```

    To combine model kernels with cache and scheduling (`tree_cache`,
    `queue_order`, `batch_policy`), start from
    `examples/arena_inputs/qwen435b/controls/combined` (see
    [scheduler-slot pairing rules](slots.md#arena-availability)).

=== "SGLang Arenas"

    Inside the arena's published container with the model at `/model`, arena
    inputs at `/arena`, and a writable `/work` directory:

    ```bash
    python -m goldsplit.cli check /bundles/my_bundle \
      --model /model \
      --engine-config /arena/engine-config.json \
      --requests /arena/development-requests.json \
      --output /work/check-001
    ```

    `engine-config.json` sets the published engine options and `engine_env`.
    Each entry in `development-requests.json` is an `Engine.generate` kwargs
    object (`prompt` or `input_ids`, plus `sampling_params`). Use the arena's
    real development batches (such as [Inkling 2 Mini](examples.md#other-arena-kits))
    so prefill, decode, and prefix reuse cover all required audit windows.

A passing run prints one row per claimed address and rank (wildcards aggregate
their bound modules) and retains logs and raw receipts under `--output`:

```text
NODE ADDRESS | RANK | AUDIT WINDOWS | VIOLATIONS | WORST PASS | CAPTURED
model.layers.*.mlp | 0 | 4 | 0 | 1.0 | True
```

| Exit code | Meaning | Where to look |
|---|---|---|
| `0` | Eager audit passed with 0 violations and graph capture succeeded on every rank | `$OUT/check/{audit,graph}/result.json` |
| `2` | Numerical audit violation, early gross-mismatch stop, crash, or capture failure | `$OUT/check/{audit,graph}/engine.log` |
| `3` | `NO_DECISION` — fewer than `--minimum-audit-windows` (default 4) or stock raised | Increase prompt coverage or inspect `receipts/` |

Always pass a fresh `--output` directory outside your bundle. Test
[`examples/miner_node_wrong`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_wrong)
(scales MLP outputs by `1.5x`) to verify your environment catches an audit failure.

## What you can touch vs what stays stock

| Surface | You control (through declared slots) | Stays validator-owned |
|---|---|---|
| **Model nodes** (`model.*`, `logits_processor`) | PyTorch, Triton, CuTeDSL, or CUDA C++20 kernels; load-time `prepare(module)` repacking | Checkpoint weights (except `engine_weights`), sampling params, MTP/DSpark draft counts |
| **Prefix cache** (`tree_cache`) | Subclass of vLLM `KVCacheManager` or SGLang `BasePrefixCache`; eviction and lookup logic | KV page bytes (verified by validator), prefix-cache enablement |
| **Scheduler** (`queue_order`, `batch_policy`, `sglang.*`) | Waiting queue order; on vLLM, `max_active` (up to `160` on Qwen4), `chunk`/`tokens` (`<= 4,096`), `reserve_blocks`, `retract` | Profiled ceilings, sealed prompts, workload concurrency, timing, and scoring |

## Prefix-cache bundles and next steps

For `prefix_cache` (`tree_cache`), supply `entry(cache)` returning a subclass of
the runtime cache, omit `prepare`, and leave `dtypes`/`architectures`/`metadata`
unset; it runs outside CUDA graphs ([The prefix cache](../architecture/slot-contract.md#the-prefix-cache)).
Next: [Qwen4 & example kits](examples.md#qwen4-on-a-single-h100),
[CUDA graph safety](graph-safety.md), and [Finding a win](finding-a-win.md).
