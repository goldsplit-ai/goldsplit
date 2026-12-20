# Model provisioning

`goldsplit model-provision` seals a concrete checkpoint directory into a path-independent,
content-addressed receipt consumed by arena commissioning and OCI worker mounts. It proves
exactly which regular files exist in the tree; it does not download checkpoints or assign
arena policy.

## Provision a checkpoint tree

Create an owner-only publication directory **outside** the model root, then seal the tree:

```bash
install -d -m 0700 /srv/goldsplit/model-publication

python -m goldsplit.cli model-provision \
  /srv/models/model-revision \
  /srv/goldsplit/model-publication \
  --expected-content-digest <sha256> \
  --workers 8
```

- `--expected-content-digest <sha256>`: optional precondition; fails closed if the computed
  `content_digest` differs from the expected digest.
- `--workers <n>`: hashing concurrency (default `4`). Use `8` on fast NVMe storage for
  multi-terabyte checkpoints.

The command walks standalone regular files in canonical POSIX order, rejects `.cache`
components, symlinks, hard links, special objects, and mid-scan mutations, and writes
`model-provision-sha256-<receipt_digest>.json` to the publication directory. It prints
`content_digest`, `receipt_digest`, and `receipt_path`.

## Receipt format and consumers

```json
{
  "type": "goldsplit.model-provision",
  "schema_version": 1,
  "content_digest": "<sha256>",
  "files": [
    {"path": "config.json", "size": 123, "sha256": "<sha256>"}
  ]
}
```

Paths are sorted relative POSIX names unique both literally and under case folding, making
`content_digest` independent of the host mount path. Three production paths consume it:

- **Worker bootstrap (`scripts/bootstrap_worker.py`):** provisions the host checkpoint
  against the commissioned `content_digest` and records `model_publication` in
  `bootstrap-complete.json`.
- **Arena commissioning (`scripts/arena/render_operator.py`):** packages
  `model-provision-sha256-*.json` into `commission-inputs/model-receipts/`, where runtime
  preflight calls `reopen_model_provision('/goldsplit/input/model', ..., require_public_read_only=True)`.
- **OCI worker mounts (`goldsplit/eval/oci_backend.py`):** binds `model_content_digest`
  and `arena_model_receipt_digest` into every launch identity and mounts the verified
  tree read-only at `/goldsplit/input/model`.

## Identity rules and failure recovery

| Condition | Result and required action |
|---|---|
| Move unchanged tree to another host path | Same `content_digest`; host root is excluded from identity |
| Change any weight/config byte, filename, or extra sidecar file | New `content_digest`; keep downloader locks, credentials, and receipts outside the model root |
| `--expected-content-digest` mismatch | Fails closed; verify revision and download integrity instead of overriding the expected digest |
| `.cache` path component, symlink, hard link, or special file | Rejected; rebuild from standalone regular files rather than dereferencing links in place |
| File mutates during scan | Rejected as unstable tree; stop downloaders or stage an immutable copy, then rerun |
| Existing receipt at address has different bytes | Fails closed as storage corruption; never overwrite in place |
| Model bytes lost on disk | Receipt proves identity only, not availability; restore an independently retained copy and verify |

## Source anchors

- [Model provisioning](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/model_provision.py) · [Worker bootstrap](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/bootstrap_worker.py) · [Arena operator renderer](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/arena/render_operator.py) · [OCI runtime backend](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_backend.py)
