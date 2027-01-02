# Bundle and manifest schema

Every Goldsplit contribution is a source-only directory rooted at `manifest.toml`. The validator parses `manifest.toml` as data before importing any candidate code and binds proposal identity to the canonical SHA-256 hash of the extracted bundle tree.

This page covers bundles with `[[ops]]` rows. An entry for `target = "engine_files"` has no such rows and a folder layout of its own, described with its `serve.json` in [Engine file entries](../miner-guide/engine-files.md). The archive limits and the content hash at the end of this page apply to it too.

## Directory layout and tree allowlist

```text
my_bundle/
  manifest.toml          # ABI, target request, [[ops]] rows
  kernels/
    forward.py           # Python / Triton / CuTeDSL sources
    mlp_sm90.cu          # Optional declared CUDA C++20 sources (.cu/.cuh)
  metadata/
    forward.json         # Optional capability routing predicates
  rebuild.json           # Optional validator-owned native prebuild plan
  weights.safetensors    # Optional tensors for a `weights` op row
  README.md              # Optional human notes (still part of content hash)
```

Only `.py` files, declared `cuda_sources` (`.cu`/`.cuh`), declared `weights` (`.safetensors`), and metadata files (`manifest.toml`, `rebuild.json`, `metadata/*.json`, `.gitignore`, `README*`, `LICENSE*`) are admitted. Intake rejects symlinks, path traversal, `.patch`/`.diff` files, and compiled/binary artifacts (`.so`, `.o`, `.a`, `.dylib`, `.bin`, `.pyc` outside `__pycache__`).

## Example manifests

=== "Node (`forward_pass`)"

    ```toml
    bundle_id = "example-mlp-v1"           # (1)!
    abi_version = "goldsplit-op-abi-v0"    # (2)!

    [competition]
    target = "forward_pass"                # (3)!
    mode = "slot"                          # (4)!
    arena = "inkling2mini-h200-node-v1"    # (5)!

    [[ops]]
    slot = "model.layers.*.mlp"            # (6)!
    source = "kernels/forward.py"
    entry = "forward"
    prepare = "prepare"                    # (7)!
    dtypes = ["bfloat16"]
    architectures = ["sm90"]
    ```

    1. Display label only (`[0-9A-Za-z._-]+`); proposal identity is the tree's SHA-256 `content_hash`.
    2. Sole accepted ABI version string.
    3. Requested registered target from the [target catalog](target-catalog.md).
    4. `slot` is the only valid competition mode.
    5. Exact logical arena ID (`[a-z0-9][a-z0-9._-]{0,255}`); omit only for a default-arena deployment.
    6. Disjoint slot address (`*` matches one module segment).
    7. Optional one-time `prepare(module) -> state` hook for node slots.

=== "Combined vLLM (`engine`)"

    ```toml
    bundle_id = "qwen4-decoder-cache-admission"
    abi_version = "goldsplit-op-abi-v0"

    [competition]
    arena = "qwen435b-h100-node-v1"
    target = "engine"
    mode = "slot"

    [[ops]]
    slot = "model.layers.*"
    source = "kernels/combined.py"
    entry = "forward"

    [[ops]]
    slot = "logits_processor"
    source = "kernels/combined.py"
    entry = "forward"

    [[ops]]
    slot = "tree_cache"
    source = "kernels/combined.py"
    entry = "cache"

    [[ops]]
    slot = "queue_order"
    source = "kernels/combined.py"
    entry = "order"

    [[ops]]
    slot = "batch_policy"
    source = "kernels/combined.py"
    entry = "plan"
    ```

=== "Custom weights (`engine_weights`)"

    ```toml
    bundle_id = "dsv4-nvfp4-scales-v1"
    abi_version = "goldsplit-op-abi-v0"

    [competition]
    arena = "<published-arena-id>"
    target = "engine_weights"
    mode = "slot"

    [[ops]]
    slot = "model.layers.*.mlp"
    source = "kernels/moe.py"
    entry = "forward"

    [[ops]]
    slot = "weights"
    source = "weights/expert_scales.safetensors"
    ```

## `[[ops]]` schema by slot family

All declared paths are relative regular files inside the bundle. Unknown op keys become `op_extra:<key>` and fail target resolution.

| Field | Node (`model.*`, `logits_processor`) | `tree_cache` | `queue_order`, `batch_policy`, `sglang.<path>` | `weights` |
|---|---|---|---|---|
| `slot` | Required (`NODE_ADDRESS`, 1–128 chars, `*` = 1 segment) | Required (`"tree_cache"`) | Required (no `*`; dotted path for `sglang.*`) | Required (`"weights"`) |
| `source` | Required (`.py`) | Required (`.py`) | Required (`.py`) | Required (`.safetensors`) |
| `entry` | Required (`entry(prepared, *args, **kwargs)`) | Required (`entry(cache)`) | Required (`entry(view)` or `entry(stock)`) | **Omitted** (`set(op) == {"slot", "source"}`) |
| `prepare` | Optional (`prepare(module)`) | Forbidden | Forbidden | Forbidden |
| `variant` | Default `"default"`; unique required if slot repeats | Default `"default"` | Forbidden (must stay default) | Forbidden |
| `dtypes`, `architectures`, `metadata` | Optional capability routing | Allowed by parser, but live descriptor is empty — declaring any constraint makes it never select | Forbidden | Forbidden |
| `cuda_sources` | Optional `.cu`/`.cuh` list | Optional `.cu`/`.cuh` list | Optional `.cu`/`.cuh` list | Forbidden |

## Capability routing and variants

`metadata` points to a JSON file containing a `"capabilities"` object whose predicates accept scalar (`exact`), list (`one_of`), or range (`{"min": ..., "max": ...}`) constraints. If both `manifest.toml` (`dtypes`, `architectures`) and `metadata` constrain a field, their canonical intersection is used; an empty intersection fails at load time.

- **Live node descriptor fields**: The live node `CallDescriptor` populates only four fields — `dtype`, `last_dim`, `architecture`, and `graph_mode`. Constraining any other supported field fails closed (never selects).
- **Token-count predicates rejected**: `num_tokens`, `min_num_tokens`, and `max_num_tokens` are rejected at registration on `forward_pass` roots so data-parallel ranks cannot route to different collective implementations; branch on token count inside `entry`.
- **Disjoint variants**: Multiple rows for the same slot require unique `variant` names and provably disjoint capability domains (e.g., `architectures = ["sm90"]` vs `["sm103"]`). Manifest order never sets priority; gaps fall back to stock.

```json
{
  "capabilities": {
    "dtype": "bfloat16",
    "last_dim": { "exact": 4096 },
    "architecture": ["sm90", "sm103"],
    "graph_mode": "cuda_graph"
  }
}
```

```toml
[[ops]]
slot = "model.layers.*.mlp"
variant = "hopper"
source = "kernels/mlp_sm90.py"
entry = "forward"
architectures = ["sm90"]

[[ops]]
slot = "model.layers.*.mlp"
variant = "blackwell"
source = "kernels/mlp_sm103.py"
entry = "forward"
architectures = ["sm103"]
```

## Native builds (`rebuild.json`), JIT, and CuTeDSL

| Mechanism | Declaration | Contract and constraints |
|---|---|---|
| Native prebuild (`rebuild.json`) | `{"steps": [{"type": "repo_python", "path": "goldsplit/patchers/build_cuda_ext.py"}]}` + `cuda_sources` | Sole registered patcher (`bundle_python` removed). Compiles in a GPU-free, no-network prebuild OCI with `nvcc -O3 --use_fast_math --std=c++20 -Xcompiler=-fPIC -shared` and verified static `#include` closure; runtime workers mount the output read-only. |
| Runtime JIT (`cuda_sources`) | `cuda_sources = ["kernels/op.cu"]` (no `rebuild.json` needed) | Installed libraries compile declared `.cu`/`.cuh` inside the disposable worker. Materialization keeps `.cu`/`.cuh` beside namespaced Python under `goldsplit_c_<digest>/`, preserving paths relative to `__file__`. Do not hardcode module names like `fn.__module__ == "kernels.mlp"` — compare against `__name__`. |
| CuTeDSL tracing JIT | `from cutlass import cute` (or `import cutlass.cute as cute`) + `cute.compile(<@cute.jit fn>, ...)` | Sole allowlisted `.compile` carve-out (`dsl_jit_policy.py`): requires a single plain absolute import alias, non-string first positional arg, no string/bytes kwargs, no local shadowing, and no wildcard import or namespace reflection in the file. |

## Content hash and archive limits

`content_hash` walks all regular identity-bearing files in sorted POSIX relative-path order and SHA-256 hashes length-prefixed path and content bytes, excluding `.git`, `__pycache__`, `.pyc`, `.pyo`, and AppleDouble `._*` files. Editing any file (including `README.md`) or renaming a path produces a new proposal hash.

| Limit | Maximum | Scope |
|---|---:|---|
| `MAX_ARCHIVE_BYTES` | `64 MiB` | Compressed or `.sealed` wire archive |
| `MAX_EXTRACTED_BYTES` | `256 MiB` | Total extracted bundle tree |
| `MAX_MEMBERS` | `4,096` | Archive member entries |
| `MAX_FILE_BYTES` | `16 MiB` | Any single extracted file |
| `MAX_INSPECTABLE_FILE_BYTES` / `MAX_INSPECTABLE_BYTES` | `8 MiB` / `32 MiB` | Single / total scanned source & metadata files |
| `.safetensors` header | `8 MiB` | `weights` header; finite values, gapless layout, no `gate`/`router` tensors |

See [Slots, targets & ABIs](../miner-guide/slots.md) and [Troubleshooting & failures](../miner-guide/diagnostics.md) for ABI signatures and load-error triage.

Source: [`manifest.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/manifest.py), [`capabilities.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/capabilities.py), [`registry.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/registry.py), [`rebuild.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/rebuild.py), [`dsl_jit_policy.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/dsl_jit_policy.py), [`build_cuda_ext.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/patchers/build_cuda_ext.py), [`bundle_hash.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/bundle_hash.py), and [`chain/fetch.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/fetch.py).
