# Documentation standards

Goldsplit documentation is versioned alongside the code in `docs/` and
published from `mkdocs.yml`. Generated `site/` output is never committed. When
prose and implementation disagree, the code, schemas, and tests in the same
revision take precedence.

## Writing standards

- **Lead directly:** Open every page with 1–2 sentences stating what the reader
  will build, operate, or verify. Place runnable commands or diagrams near the
  top of tutorials and guides.
- **Keep sections scannable:** Cap paragraphs at 4–5 lines. Prefer tables,
  Material tabs (`===`), code annotations, collapsible `??? note` blocks, and
  Mermaid diagrams over dense prose.
- **Keep one canonical home:** State each contract, disclaimer, or schema once
  on its owning page and link to it instead of duplicating text that drifts.
- **Name exact surfaces:** Use exact CLI commands, field names, exit codes, and
  failure modes (`FAIL` vs `NO_DECISION`), and use placeholders like `<network>`
  for operator values.
- **Avoid unsupported or private syntax:** Do not use raw dollar-delimited LaTeX
  math (`arithmatex` is disabled) or Material icon/emoji shortcodes
  (`pymdownx.emoji` is disabled). Never commit usernames, home paths, private
  hosts, wallet material, unpublished logs, or retired repository URLs.

## Navigation and source links

`mkdocs.yml` `exclude_docs` lists only private local records (`WORKLOG.md` and
`reference/state-of-record.md`). Every other Markdown file under `docs/` must
appear **exactly once** in `mkdocs.yml` `nav`—no orphans and no duplicates.
When moving or removing a page, update `nav` and inbound links in the same PR.

Use relative `.md` links between documentation pages. Never link outside `docs/`
with relative paths; link repository files and directories on `main` with
canonical GitHub URLs (checked locally by `scripts/check_docs.py`):

```text
https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/cli.py
https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_identity
```

## Keeping docs in sync with code

Update the owning page in the same pull request when changing any public
surface, or declare no documentation impact in the PR template for pure internal
refactors and tests:

| Code change | Update |
|---|---|
| CLI command, flag, or env var | [CLI reference](../reference/cli.md) and calling guide |
| Manifest, receipt, or wire schema | [Bundle & manifest schema](../reference/manifest-schema.md) or owning spec |
| Slot, target, or seam contract | [Slot contract](../architecture/slot-contract.md), [Slots](../miner-guide/slots.md), [Target catalog](../reference/target-catalog.md) |
| Qualification, scoring, or weights | [Validator guide](../validator-guide/overview.md) and [Emissions policy](../reference/emissions-policy.md) |
| Security boundary or refusal | [Threat model](../security/threat-model.md) and affected operator guide |
| Runtime pin or environment | [Local environment](../dev/environment.md) or [Runtime compatibility](../dev/sglang-tracking.md) |

## Local validation and CI publishing

Install the isolated documentation toolchain and run both gates locally:

```bash
python -m pip install -r docs/requirements.txt
python scripts/check_docs.py
python -m mkdocs build --strict
python -m mkdocs serve  # optional live preview
```

`scripts/check_docs.py` verifies internal links and heading anchors, complete
duplicate-free `mkdocs.yml` `nav` coverage and `exclude_docs`, the
`docs/reference/cli.md` `## Command inventory` table against
`scripts/surface_baseline/cli.json` (kept synced with
`goldsplit.cli.build_parser()` by `python scripts/surface_snapshot.py --check`),
canonical `blob/main` and `tree/main` targets, and the absence of private paths
or retired repository URLs.

`.github/workflows/docs.yml` runs `check_docs.py` and `mkdocs build --strict`
on pull requests without deploying. On pushes to `main`, if
`GOLDSPLIT_FRONTEND_DEPLOY_HOOK_URL` is unset, the publish job skips with exit
code `0`. When the secret is configured and `docs/` or `mkdocs.yml` changed,
publishing fails closed if Cloudflare rejects the build request or if
`goldsplit.ai/docs/` does not report a revision containing the triggering commit
within 10 minutes.
