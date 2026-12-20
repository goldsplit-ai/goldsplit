# Local quickstart

Install Goldsplit on CPU, validate sample **vLLM** and **SGLang** bundles with
`scan` and `verify`, and run the contract test suite in five minutes.

## Install

Requires Git and **Python >= 3.10** (CI runs 3.11; GPU arena images use 3.12).

```bash
git clone https://github.com/goldsplit-ai/goldsplit.git
cd goldsplit
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[cpu,dev]"
```

## Scan and verify a bundle

`scan` parses `manifest.toml` and applies static policy without importing
candidate code. `verify` repeats the scan, then imports each entry in a fresh
child process to validate slot signatures.

=== "vLLM (Qwen4 `engine`)"

    ```bash
    python -m goldsplit.cli scan examples/arena_inputs/qwen435b/controls/combined
    python -m goldsplit.cli verify examples/arena_inputs/qwen435b/controls/combined
    ```

    ```text
    bundle: qwen4-decoder-cache-admission  abi: goldsplit-op-abi-v0  ops: 5
      [clean] model.layers.* <- kernels/combined.py
      [clean] logits_processor <- kernels/combined.py
      [clean] tree_cache <- kernels/combined.py
      [clean] queue_order <- kernels/combined.py
      [clean] batch_policy <- kernels/combined.py
      [INTERFACE OK] model.layers.* variant='default' entry(module, *args, **kwargs)
      [INTERFACE OK] logits_processor variant='default' entry(module, *args, **kwargs)
      [INTERFACE OK] tree_cache variant='default' entry(manager)
      [INTERFACE OK] queue_order variant='default' entry(view)
      [INTERFACE OK] batch_policy variant='default' entry(view)
    Scan and import/signature smoke passed. Forward math, preparation and graphs require goldsplit check in the arena image.
    ```

=== "SGLang (`forward_pass` node)"

    ```bash
    python -m goldsplit.cli scan examples/miner_node_identity
    python -m goldsplit.cli verify examples/miner_node_identity
    ```

    ```text
    bundle: node-identity-control  abi: goldsplit-op-abi-v0  ops: 1
      [clean] model.layers.*.mlp <- kernels/forward.py
      [INTERFACE OK] model.layers.*.mlp variant='default' entry(module, *args, **kwargs)
    Scan and import/signature smoke passed. Forward math, preparation and graphs require goldsplit check in the arena image.
    ```

Even `examples/miner_node_wrong` (which scales MLP output by `1.5`) passes
`verify`: numerical truth is the stock module inside the running engine, tested
by `goldsplit check` in the published arena image. Choose your arena target from
the [target catalog](../reference/target-catalog.md).

## Run the CPU test suite

```bash
python -m pytest -q tests
```

The suite tests manifests, target resolution, stack assembly, OCI policy,
qualification evidence, settlement, and economics. GPU-only tests skip
automatically when CUDA and the inference runtime are absent.

!!! tip "Local checks vs. validator qualification"
    `scan` and `verify` are local checks only; validator qualification decides
    end-to-end speed, CUDA-graph compliance, and quality. See
    [Core concepts](concepts.md#authority-levels) for the full authority table.

## Where to go next

<div class="grid cards" markdown>

-   **Run Qwen4 on 1×H100 (vLLM)**

    ---

    Build the arena container and run `goldsplit check`.

    [Qwen4 & example kits →](../miner-guide/examples.md#qwen4-on-a-single-h100)

-   **Write your first kernel**

    ---

    Author a model node, prefix cache, or scheduler bundle.

    [Your first kernel →](../miner-guide/your-first-kernel.md)

-   **Prepare a GPU box**

    ---

    Set up Docker arena kits or bare-metal vLLM/SGLang.

    [GPU setup →](../dev/gpu-setup.md)

-   **Operate a validator**

    ---

    Review deployment prerequisites and intake setup.

    [Deployment readiness →](../validator-guide/first-hour.md)

</div>
