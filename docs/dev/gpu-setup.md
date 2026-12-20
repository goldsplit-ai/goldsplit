# GPU setup

Build the published Docker image for your target arena to run `goldsplit check` against
the exact pinned runtime, model, and tensor-parallel width. Goldsplit supports Python
`>=3.10` locally (CI tests on `3.11`; published GPU arena images ship Python `3.12`),
while production qualification runs inside validator-owned OCI containers
([validator first hour](../validator-guide/first-hour.md)).

## Arena-kit workflow

Select your target arena to build its exact image and run `verify` and `check` on a
Linux GPU host:

=== "Qwen4 35B (1×H100, vLLM)"

    Uses [`examples/arena_inputs/qwen435b`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/qwen435b)
    (Python 3.12, CUDA 13.0, Torch 2.14.0, vLLM `0.35.0rc1.dev267+g937ab3837`,
    `VLLM_PLUGINS=goldsplit`, `GOLDSPLIT_ENGINE_BACKEND=vllm`). See
    [Qwen4 on a single H100](../miner-guide/examples.md#qwen4-on-a-single-h100).

    ```bash
    kit=examples/arena_inputs/qwen435b
    docker build --platform linux/amd64 -f "$kit/Dockerfile" -t goldsplit-qwen4-dev .
    docker run --rm -it --gpus device=0 --network none --shm-size=16g \
      --user "$(id -u):$(id -g)" -v "$MODEL:/model:ro" -v "$OUT:/out" \
      -e kit="$kit" -e MODEL=/model -e OUT=/out goldsplit-qwen4-dev bash

    # Inside the container (each invocation needs a fresh output directory):
    python -m goldsplit.cli verify "$kit/controls/combined"
    python -m goldsplit.cli check "$kit/controls/combined" \
      --model "$MODEL" --engine-config "$kit/engine-config.json" \
      --requests "$kit/development-requests.json" \
      --audit-row-floor-ppm 150000 --output "$OUT/combined"
    ```

=== "Kimi K3.1 Pro (8×B300, vLLM)"

    Uses [`examples/arena_inputs/kimik31pro`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/kimik31pro)
    built on `vllm/vllm-openai:kimi-k31-cbadf19` with `GOLDSPLIT_ENGINE_BACKEND=vllm`
    in `engine-config.json` and `VLLM_PLUGINS=goldsplit`.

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

=== "Inkling 2 Mini (H200, SGLang)"

    Uses [`examples/arena_inputs/inkling2mini`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/inkling2mini)
    built on `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`
    (SGLang `0.0.0.dev1+inkling2`, Python 3.12, TP2 on 2×H200).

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

=== "Bare-metal SGLang / vLLM"

    Torch is unpinned in Goldsplit so your host CUDA build stays intact. Install the
    pinned engine first, then install Goldsplit editable without replacing Torch:

    ```bash
    python3 -m venv .venv && source .venv/bin/activate && python -m pip install --upgrade pip uv
    # SGLang default pin (on CUDA 13 hosts add: --prerelease=allow --torch-backend=cu130)
    uv pip install "sglang==0.5.20" ninja datasets && uv pip install -e ".[dev]"
    python -m goldsplit.cli compat
    # vLLM V1 (after installing your arena's exact vLLM wheel + torch)
    pip install --no-deps -e . && export GOLDSPLIT_ENGINE_BACKEND=vllm VLLM_PLUGINS=goldsplit
    python -m goldsplit.cli compat --sglang-version "vllm:<version>"
    ```

    Export `CUDA_HOME=/usr/local/cuda` and prepend `$CUDA_HOME/bin` to `PATH` if `nvcc`
    is not discovered automatically. See [Runtime compatibility](sglang-tracking.md) and
    [manifest schema](../reference/manifest-schema.md).

## Preflight and local profiling

Verify device visibility and runtime seams before loading a checkpoint:

```bash
nvidia-smi && nvcc --version && python3 --version
python -m goldsplit.cli compat                             # SGLang default pin
python -m goldsplit.cli compat --sglang-version vllm:<ver> # vLLM arena image
python -m goldsplit.cli chain-compat                       # optional Bittensor SDK check
```

**Local performance development:** Goldsplit exposes no local qualification command. To
benchmark a candidate on a disposable GPU host, hold the image digest, checkpoint
revision, engine config, TP width, graph mode, cache sizing, and prompt batch fixed. Run
stock and candidate one engine at a time on the same GPU set as fresh boots—mirroring
Policy 24/25's fresh-boot discipline—and distrust any gain smaller than boot-to-boot
variance. Record GPU model, driver/CUDA, Torch, engine version, image digest, and
topology beside every timing.

`verify`, `check`, and local A/B runs are development diagnostics only; validator OCI
qualification decides speed, quality, and settlement
([concepts](../get-started/concepts.md)).

## Common failures

| Symptom | Check |
|---|---|
| Torch cannot see CUDA | Verify host driver, Torch wheel CUDA suffix, and `--gpus` Docker flags |
| `nvcc` missing during native build | Mount/install matching CUDA toolkit and export `CUDA_HOME` |
| `compat` reports `DIFFERS from pin` or moved seam | Match the commissioned arena image or follow [Runtime compatibility](sglang-tracking.md) |
| Spawned worker cannot import `goldsplit` | Use `python -m goldsplit.cli ...` and confirm `goldsplit.pth` is in site-packages |
| Collective hang across TP/EP ranks | Check `CUDA_VISIBLE_DEVICES`, rank world size, `--shm-size`, and stale GPU processes |
| CUDA graph capture fails | Remove host syncs or data-dependent Python branches on the capture stream ([graph safety](../miner-guide/graph-safety.md)) |
| Unstable local timings | Check GPU thermals, power/clock limits, competing processes, and cold vs warm compile caches |

Source: [`goldsplit/compat.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/compat.py) and
[`goldsplit/miner_check.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/miner_check.py).
