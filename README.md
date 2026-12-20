# Goldsplit

Goldsplit is an inference-speed competition for **vLLM** and **SGLang** on
Bittensor. Miners optimize model modules, prefix caching, or scheduling within
an arena's registered slots; validators measure end-to-end speed and output
quality in isolated GPU containers.

This repository ([`goldsplit-ai/goldsplit`](https://github.com/goldsplit-ai/goldsplit))
contains the miner SDK, example kits, validator/chain control plane, evaluation
runtime, and settlement and weight-publication machinery.

> [!IMPORTANT]
> Goldsplit is pre-release software; code, schemas, and tests take precedence
> over prose. See [Deployment readiness](docs/validator-guide/first-hour.md)
> for validator prerequisites.

## Start here

[Qwen4 on one H100](https://goldsplit.ai/docs/miner-guide/examples/#qwen4-on-a-single-h100) · [Miner kit](examples/arena_inputs/qwen435b/) · [Arena dashboard](https://dash.goldsplit.ai/)

| Goal | Documentation |
|---|---|
| Understand the system | [Core concepts](docs/get-started/concepts.md) and [Product model](docs/architecture/product-model.md) |
| Run the 5-minute CPU quickstart | [Local quickstart](docs/get-started/quickstart.md) |
| Learn how miners earn rewards | [How rewards work](docs/miner-guide/incentives.md) |
| Build and submit a bundle | [Miner guide](docs/miner-guide/overview.md) |
| Operate a validator | [Validator guide](docs/validator-guide/overview.md) |
| Review trust boundaries | [Threat model](docs/security/threat-model.md) |
| Contribute to this repository | [Contributing](CONTRIBUTING.md) |

Canonical docs live in [`docs/`](docs/) and render at [goldsplit.ai/docs](https://goldsplit.ai/docs/).

## Local correctness loop

Requires **Python >= 3.10** (CI runs 3.11; GPU arena images use 3.12).

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[cpu,dev]"

python -m goldsplit.cli scan examples/miner_node_identity
python -m goldsplit.cli verify examples/miner_node_identity
```

For the active vLLM Qwen4 `engine` kit, pass
`examples/arena_inputs/qwen435b/controls/combined` instead. `scan` and `verify`
are local checks only; numerical audits, CUDA graphs, and speed scoring run
under `goldsplit check` in the arena image and validator qualification.

## Design boundaries

- The validator owns the model, workload, references, timing, outputs, and
  reward policy; a miner bundle owns only its declared slots.
- Candidate build and execution run in validator-owned, no-egress OCI
  containers; wallet and chain signing stay outside candidate lifetimes.
- One complete audited PASS qualifies for settlement, which reopens retained
  evidence before recording a crown.
- Qualification and serving are separate authorities; nothing here promotes a
  crown into a serving release. See the [product model](docs/architecture/product-model.md)
  and [slot contract](docs/architecture/slot-contract.md).

## Tests

```bash
python -m pytest -q tests
```

Documentation and hygiene checks are listed in [Contributing](CONTRIBUTING.md#documentation).

## License

Licensed under [Apache-2.0](LICENSE). Miner submissions are governed separately
by the [draft submission terms](docs/legal/submission-terms.md), which require
legal review before production use.
