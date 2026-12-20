# Development environment

Goldsplit separates a fast CPU contract loop from GPU runtime verification (vLLM or
SGLang) and isolated validator OCI qualification. The package requires Python `>=3.10`;
CI tests on Python `3.11`, and published GPU arena images ship Python `3.12`.

## CPU setup and quick loop

```bash
git clone https://github.com/goldsplit-ai/goldsplit.git
cd goldsplit
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[cpu,dev]"          # (1)!

python -m goldsplit.cli scan examples/miner_node_identity
python -m goldsplit.cli verify examples/miner_node_identity
python -m pytest -q tests
```

1. On Linux without a GPU, run
   `pip install torch --index-url https://download.pytorch.org/whl/cpu` first to avoid
   downloading CUDA wheels.

`scan` checks bundle policy statically without importing candidate code; `verify` imports
entries in a spawned child and checks signatures. `examples/miner_node_wrong` passes the
CPU loop and fails numerical audit under `goldsplit check` in the arena image.

## Package extras (`pyproject.toml`)

| Extra | Packages | Used for |
|---|---|---|
| `cpu` | `torch`, `numpy` | CPU unit tests, `verify`, and local tensor tooling (core omits `torch` so GPU hosts keep their CUDA wheel) |
| `dev` | `pytest>=7`, `ruff==0.12.7`, `httpx>=0.24` | Contract test suite, correctness lint floor (`F`, `E9`), and HTTP client tests |
| `dashboard` | `fastapi`, `uvicorn`, `Pillow` | Read-only submissions dashboard (`tests.yml` installs `.[cpu,dev,dashboard]`) |
| `replay` | `aiohttp`, `transformers>=4.51` | Multi-turn replay client and tokenizer identity checks |
| `object-store` | `boto3>=1.34` | S3-compatible bundle publishing, recovery snapshots, and shared-weight storage |

GPU engines (`vllm`, `sglang`, CUDA `torch`) and the Bittensor chain SDK are installed
outside `pyproject.toml` extras so each host or Docker arena image pins its exact CUDA
and runtime build ([GPU setup](gpu-setup.md)).

## Environment and test matrix

Use the narrowest environment that can falsify your change, then widen:

| Scope / change | Environment | Focused commands and tests | What green proves |
|---|---|---|---|
| Manifest, scanner, target catalog, bundle hash | CPU (`[cpu,dev]`) | `scan`, `verify`, `pytest -q tests/test_validator_hostile_intake.py tests/test_validator_second_target.py` | Schema, capability routing, static policy, and entry signatures |
| Intake, leases, settlement, or weight publication | CPU (`[cpu,dev]`) | `pytest -q tests/test_chain_intake.py tests/test_weight_publication.py tests/test_validator_end_to_end.py` | Durable SQLite state, copy reconciliation, and reopen checks |
| Node numerics, cache audit, or CUDA graphs (vLLM / SGLang) | Arena Docker image (Python 3.12 + GPU) | `compat` (or `compat --sglang-version vllm:<ver>`), `check`, negative control (`examples/miner_node_wrong`) | Seams intact, stock audit, and graph replay at full TP width |
| OCI isolation or end-to-end qualification | Commissioned validator host | `pytest -q tests/test_validator_qualification_faults.py tests/test_oci_live_container.py`, isolated OCI lane | Reopenable Policy 24/25 speed, Audit A, and pristine T verdicts |

GPU tests skip on CPU hosts; a CPU pass does not replace hardware verification, and
`verify`/`check` remain local diagnostics rather than qualification authority
([concepts](../get-started/concepts.md)).

## Working conventions

- **Module invocation:** Run GPU commands as `python -m goldsplit.cli ...` so spawned
  vLLM and SGLang child processes resolve the same installed package and `.pth` bootstrap.
- **Contract discipline:** Treat `goldsplit/seams.py`, `goldsplit/target_catalog.py`,
  stack manifests, and qualification schemas as versioned contracts; update positive
  tests, negative reopen tests, and docs in the same diff.
- **Isolation hygiene:** Run intake, model, and native tests in temporary directories,
  never against durable SQLite state. Never execute an untrusted bundle on a workstation
  or control-plane host (`scan` is defense in depth, not a sandbox).
- **Credential hygiene:** Keep signing keys out of the repository, virtual environments,
  shell history, and test fixtures; use ephemeral keys in tests.
- **Before opening a PR:** Run focused tests, the full CPU suite (`pytest -q tests`),
  `ruff check .` (correctness floor `F` and `E9`), and repo hygiene checks
  (`scripts/check_islands.py`, `scripts/check_loc_ratchet.py`,
  `scripts/check_assert_ratchet.py`, `scripts/surface_snapshot.py --check`). Re-run
  `compat` and `chain-compat` when runtime or chain adapters change, and record exact
  hardware, runtime, image digest, and topology beside any GPU measurement.

## Source anchors

- [Codebase map](../reference/codebase-map.md)
- [GPU setup](gpu-setup.md)
- [Runtime compatibility](sglang-tracking.md)
- [`pyproject.toml`](https://github.com/goldsplit-ai/goldsplit/blob/main/pyproject.toml)
