# Contributing to Goldsplit

Goldsplit combines miner contribution tooling, isolated GPU evaluation, chain
intake, settlement, and weight publication. Because small changes can cross a
trust or authority boundary, keep pull requests narrow, testable, and explicit
about the contracts they touch.

## Development setup

Goldsplit supports **Python >= 3.10** (CI runs 3.11; GPU arena images use 3.12).
The `cpu` extra installs unpinned PyTorch for local contract tests; on GPU
hosts, install the CUDA/PyTorch and vLLM or SGLang runtime first.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[cpu,dev]"
```

Run focused tests while iterating, then the full CPU suite before opening a PR:

```bash
python -m pytest -q tests/test_validator_end_to_end.py
python -m pytest -q tests
```

See the [local environment guide](docs/dev/environment.md) for optional extras
(`dashboard`, `replay`, `object-store`) and GPU runtime rules.

## Change discipline

- Scope each pull request to one coherent behavior or contract.
- Reuse existing typed authorities instead of introducing parallel paths.
- Preserve fail-closed behavior at candidate, evidence, settlement, and weight
  signing boundaries, and add negative tests for refusals.
- Keep local tests, synthetic checks, GPU runs, and production claims distinct.
- Never commit credentials, wallets, private hosts, machine-local paths, runtime
  state, or generated `site/` output.

## Hygiene and code-volume checks

Every production module must be reachable from a real entrypoint, registered
seam, packaging metadata, repo tool, or `goldsplit/capability_manifest.py`.
Run the CI hygiene suite before requesting review:

```bash
python scripts/check_islands.py
python scripts/check_loc_ratchet.py
python scripts/check_assert_ratchet.py
python scripts/surface_snapshot.py --check
python -m ruff check .
python -m build --sdist --wheel --outdir dist && python scripts/check_wheel_inventory.py dist/*.tar.gz dist/*.whl
```

- `check_islands.py` enforces module reachability against `scripts/island_baseline.txt` and rejects `_part<N>` test splits.
- `check_loc_ratchet.py` enforces per-directory ceilings (`scripts/loc_baseline.txt`) and per-file ceilings for files >= 900 lines (`scripts/file_ceilings.txt`).
- `check_assert_ratchet.py` enforces per-test-file assertion floors (`scripts/assert_baseline.json`).
- `surface_snapshot.py --check` freezes identity-bearing surfaces (CLI help, seams, DDL, digests, exports, codec keys) in `scripts/surface_baseline/`; intentional changes run `--write` and explain each section with a `surface-change:` line in the PR body.
- `ruff check .` runs a correctness-only floor (`select = ["F", "E9"]` in `pyproject.toml`, excluding `examples/`).
- `check_wheel_inventory.py` checks built sdist and wheel contents for packaging hygiene.

Prefer diffs that delete, state net line impact in the PR description, and split
changes above roughly +1,500 net production lines.

## Documentation

Update docs in the same PR whenever a change affects commands, schemas, slot or
target contracts, operator procedures, security boundaries, failure modes, or
runtime compatibility. Every PR must declare either updated docs or no
documentation impact in the PR template.

Install the docs toolchain and run both documentation gates:

```bash
python -m pip install -r docs/requirements.txt
python scripts/check_docs.py
python -m mkdocs build --strict
```

Full writing, navigation, and CI publishing rules live in
[Documentation standards](docs/contributing/documentation.md).

## Pull requests

1. Rebase onto the target branch and resolve conflicts cleanly.
2. Run focused tests, the CPU suite, and all applicable hygiene checks.
3. Run `scripts/check_docs.py` and `mkdocs build --strict` when Markdown, CLI
   inventory, or `mkdocs.yml` changes.
4. Complete the PR template, including the documentation-impact declaration and
   what was (and was not) tested.

## License

Contributions are licensed under [Apache-2.0](LICENSE). Miner submissions are
governed separately by the [draft submission terms](docs/legal/submission-terms.md).
