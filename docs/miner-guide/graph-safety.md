# CUDA graph safety

CUDA graphs are part of the scored serving contract. There is no graph metadata key to declare in `manifest.toml` — every captured seam routes your candidate during capture and replay, and fails loudly if capture breaks or if your slot only ran eagerly.

Verify eager audit and captured execution together in the arena's container image before submitting (`verify` runs no model):

```bash
python -m goldsplit.cli check my_bundle --model <MODEL> \
  --engine-config examples/arena_inputs/qwen435b/engine-config.json \
  --requests examples/arena_inputs/qwen435b/development-requests.json \
  --audit-row-floor-ppm 150000 --output /tmp/check-out
```

## Which slots require graph capture

Graph capture is a validator-owned property of each seam, never a bundle flag. Model nodes capture on every rank, while scheduler, cache, and weight slots always run outside CUDA graphs:

| Slot | Captured required? | Seam behavior |
|---|---|---|
| `model`, `model.*` | **Yes** (except PD prefill `eager_members`) | Served inside model CUDA graphs on every rank (vLLM wraps node dispatchers with `@torch.compiler.disable`). |
| `logits_processor` | **SGLang: Yes · vLLM: No** | On vLLM, runs in `GPUModelRunner.sample` after graph replay. |
| `tree_cache` | **No** | Scheduler prefix cache runs outside CUDA graphs. |
| `queue_order`, `sglang.<path>` | **No** | Scheduler hooks run outside graphs (auto-covered on bind). |
| `batch_policy` | **No** | vLLM scheduler hook runs outside graphs (requires a real `completed` receipt). |
| `weights` | **No** | Load-time tensor replacement; no per-step invocation. |

## Graph-safe patterns (Do / Don't)

CUDA graphs freeze launch structure and buffer addresses while replaying fresh tensor contents every step.

=== "Host sync & branching"

    ```python
    # DON'T: .item() / .cpu() syncs the capture stream and freezes a data-dependent branch.
    def forward(state, x):
        return fast_path(x) if x.sum().item() > 0 else slow_path(x)

    # DO: branch only on static shapes/dtypes, or predicate on-device with torch.where.
    def forward(state, x):
        return decode_kernel(x, state["w"]) if x.shape[0] <= 16 else prefill_kernel(x, state["w"])
    ```

=== "Workspace allocation"

    ```python
    # DON'T: allocating scratch or compiling during capture breaks capture/replay.
    def forward(module, x):
        return run_kernel(x, module.weight, torch.empty((4096, x.shape[-1]), device=x.device, dtype=x.dtype))

    # DO: preallocate persistent scratch and pack weights once in prepare(module).
    def prepare(module):
        w = module.weight
        return {"w": w, "scratch": torch.empty((4096, w.shape[0]), device=w.device, dtype=w.dtype)}

    def forward(state, x):
        return run_kernel(x, state["w"], state["scratch"])
    ```

=== "Shape routing"

    ```python
    # DON'T: set "max_num_tokens": 16 in metadata/op.json (referenced via metadata = "metadata/op.json" in manifest.toml) — rejected at registration.
    # DO: route all graph shapes to one entry and branch on x.shape[0] inside Python.
    def forward(state, x):
        return small_batch_kernel(x, state["w"]) if x.shape[0] <= 16 else large_batch_kernel(x, state["w"])
    ```

=== "Triton constexpr"

    ```python
    # DON'T: calling host-only triton.next_power_of_2 inside @triton.jit fails compilation.
    @triton.jit
    def bad_kernel(x_ptr, n):
        block = triton.next_power_of_2(n)  # Flagged statically by goldsplit scan

    # DO: compute power-of-2 sizes on the host and pass them as tl.constexpr.
    @triton.jit
    def good_kernel(x_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)

    def forward(state, x):
        good_kernel[(x.shape[0],)](x, x.shape[-1], BLOCK=triton.next_power_of_2(x.shape[-1]))
    ```

Additional capture invariants:

- **Treat dynamic inputs as live device data:** Sequence lengths, routing IDs, and tensor values change on every replay even at fixed buffer addresses.
- **Never cache first-call outputs:** Do not memoize outputs from capture time or assume capture-time tensor values persist across replays.
- **Keep collective order identical across ranks:** Every TP/DP/EP rank must execute the same collective sequence in the same order.
- **Stay on the engine's stream and process groups:** Avoid untracked CUDA streams or process-group creation/destruction inside `entry`.

## How qualification verifies capture

Qualification verifies graph execution directly during the timed graphs-on run ([engine_worker.py](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/engine_worker.py)):

- **Captured receipts:** The dispatcher tags every `completed` receipt with `captured=true|false`. Every required slot on every rank must record `captured=true`; running only eagerly ends as `completed(captured=false)` (`never invoked inside a CUDA-graph capture` -> `FAIL`).
- **Exceptions & stale replay:** Raising during capture stops the run with your candidate's original exception; capturing cleanly but replaying stale capture-time data fails Pristine T quality. Never disable graphs locally to benchmark production speed. See [Troubleshooting and failures](diagnostics.md).
