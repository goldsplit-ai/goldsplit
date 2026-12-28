# Threat model

Goldsplit evaluates untrusted Python and native GPU code under the assumption that
every candidate engine is fully hostile. This page defines the trust boundaries,
implemented controls, and residual risks across finalized intake, OCI qualification,
and weight publication. Production integration, release signing, and serving sit
outside this repository
([product model](../architecture/product-model.md#crown-and-ship-are-different-decisions)).

## Control goals and protected assets

Goldsplit enforces three independent control goals:

1. **Containment:** candidate code reaches only its bounded engine computation, never
   ambient secrets, networks, host state, or later workloads.
2. **Measurement integrity:** the host—never the candidate—owns identity, workload
   selection, roles, clocks, output buffers, quality grading, and verdict construction.
3. **Promotion integrity:** crown, settlement, and weight publication are distinct
   authenticated transitions backed by reopenable evidence.

Protected assets include:

- validator wallets, chain-signing keys, and bundle decryption keys;
- model weights and exact content/receipt digests;
- encrypted candidate archives and incumbent proposal bytes;
- workload selection secrets, host clocks, and device observations;
- SQLite intake state, content-addressed evidence, and evaluation-stack state.

## Trust boundaries

| Component | Trust position |
|---|---|
| Chain and finalized history | External consensus and ordering authority |
| HTTPS origin | Untrusted byte transport; URL, routing, archive, decryption, and `content_hash` are validated |
| Candidate proposal & OCI engine | Hostile code inside a constrained, no-egress runtime |
| Trusted controller & arena provider | Validator authority; must be reviewed and operated securely |
| Pristine T worker | Candidate-free quality authority dependent on reviewed runtime, model, and reference policy |
| SQLite and evidence store | Trusted durable state protected from unprivileged mutation; host root remains in scope |
| Private recovery object store | Off-pod mirror of digest-bound snapshots; never live authority; access and encryption remain operator-owned |
| Shared-weight store & gateway | Mutable availability layer; push-enabled mode verifies HMAC envelopes and live validator permits without holding chain-signing keys; push-disabled mode trusts its operator |
| Weight signer (`follow-weights` / `set-weights`) | High-value chain-signing control plane kept outside evaluator containers |

## Threats and controls

| Threat | Implemented control | Residual risk or assumption |
|---|---|---|
| Hostile URL, SSRF, redirect, or archive bomb | HTTPS only (TLS 1.2+), globally routable DNS, pinned IP with SNI/hostname check, revalidated redirects, bounded gzip/tar preflight (incl. PAX/GNU), strict member/size/path rules, rederived `content_hash` | CA, DNS, or origin compromise can affect availability; OS TLS stack remains trusted |
| Bundle eavesdropping or front-running | Native chain timelock commit-reveal, NaCl `SealedBox` (`x25519-sealedbox-v1`) recipient encryption (`chain/bundle_privacy.py`), and an 8-hour post-result dashboard disclosure delay (`dashboard/disclosure.py`) | Legacy plaintext archives stay readable if sent unencrypted; decryption-key compromise exposes archived ciphertexts |
| Proposal mutation after commit | `content_hash` verified after decryption/extraction and again across immutable worker publication | Hash proves byte identity, not authorship, license, or safety |
| Copy or repository-example submission | Finalized chain priority plus exact, normalized, and symmetric-containment delta fingerprints; automatic `validator_reference` rejection against `examples/` and `tests/fixtures/` (`chain/reference_copy_policy.py`) | Obfuscation or semantic rewrites can evade fingerprints; structural Python similarity is advisory only |
| Controller import or patching | Controller parses candidate files as data and never imports candidate Python/native code; engine runs inside separate OCI workers | Container, kernel, or GPU driver escape can cross the boundary |
| Model or evidence exfiltration | Prebuild has no GPU, model, network, or wallet; runtime has no network, exact read-only mounts, private `/goldsplit/runtime-cache`, disposable writable root, and bounded protocol ([isolation](isolation.md)); `raw_logs_open: false` keeps an arena's raw logs closed while its hidden test is in use | GPU/driver side channels, co-tenancy, and host compromise remain out of scope |
| Stock fallback masquerading as speedup | Qualification requires positive per-rank execution receipts for every registered slot, inside CUDA-graph capture where required; selected-path fallback invalidates evidence; host binds timing to launch identity | Closes accidental non-invocation; in-process receipt forgery by hostile code remains a known limit |
| Timer, role, or workload gaming | Host assigns physical lane and boot roles, owns clocks, validates turn timing and token counts, seals trajectories with post-commit entropy, destroys candidate speed lifetimes, and grades on candidate-free pristine T (plus separate eager Audit A) | Workload overfitting, reference bugs, and finite sampling remain; on PD lanes Audit A shares the host's other GPU half while T runs (contention can deny `PASS`, not forge it) |
| Exploiting measurement noise | Flushed caches in fresh boots on one physical lane, retained stock reference, calibrated one-sided error budget, every window retained | Hardware drift since reference capture, cross-validator variance, and boot outliers remain operational concerns |
| Hangs, OOMs, or intake spam | Stage deadlines, CPU/memory/PID/nofile/shm/tmpfs caps, forced cleanup, durable leases, and `max_evaluated_per_hotkey` (default `1`; infrastructure faults never spend the hotkey) | Severe GPU hangs may require host reset; Sybil hotkeys remain bounded by on-chain registration cost |
| Persistence across candidates | Ephemeral containers, read-only mounts, lease-scoped tmpfs, forced labeled cleanup, startup orphan recovery, post-run quiescence proof (unproven cleanup yields `NO_DECISION`) | Host or GPU driver/firmware persistence remains residual risk |
| State replay, snapshot tampering, or leak | Chain-scoped single-writer SQLite, lease generations, atomic settlement; `chain-snapshot` uses online SQLite backup, digest manifests, reopen verification, redacted journals, and excludes wallets/models/images/caches | Object-store writers can deny service or replay older valid snapshots; snapshots lack client-side encryption so bucket policy and encryption remain mandatory |
| Weight forgery, rollback, or ambiguity | Separate signer, live metagraph refresh, intent-before-submit journal, exact recipient-set + tolerance readback; shared-weight pushes use HMAC envelopes, block-monotonic offers, live validator permits, and follower freshness/UID gates | Compromised push secret, gateway hotkey, wallet, or host root remains authoritative; push-disabled raw storage trusts its operator |
| Crown promoted directly to serving | No release or serving path exists in this repository; a crown updates only the arena's isolated evaluation stack | Integration into maintained source, licensing, security review, and rollout live outside this repository |

## Candidate isolation boundary

Production splits candidate execution across two disposable OCI stages:

1. **Native prebuild:** parses the materialized tree as data and runs only
   validator-registered build patchers on a read-only root with no GPU, model, network,
   wallet, or Docker socket.
2. **GPU runtime:** mounts only the sealed model, materialized engine tree, reopened
   native publication, bound GPUs, and lease-scoped `/goldsplit/runtime-cache` tmpfs on
   a disposable writable overlay with `network=none` and reviewed seccomp
   ([isolation](isolation.md)).

## Control-plane separation

Evaluator workers never receive chain-signing keys, and `chain-validate` is intake-only.
Legacy `set-weights` runs separately against durable state and live chain readback. The
preferred split keeps evaluation off the signing path: `weight_offer_service` pushes an
HMAC-authenticated offer to `serve-weights`, the gateway verifies the stored envelope and
serves only callers with a live validator permit, and `follow-weights` submits on-chain
from a separate signer host.

Local commands (`scan`, `verify`, `check`) are contributor diagnostics only; validator
OCI qualification decides speed, quality, and settlement
([concepts](../get-started/concepts.md)).

??? note "Residual assumptions and security-review checklist"

    **Residual assumptions:** Goldsplit does not claim formal verification of Python,
    CUDA, OCI, the Linux kernel, GPU drivers, or firmware; side-channel or co-tenancy
    immunity; complete plagiarism detection; DoS immunity; protection against malicious
    host root or arena providers; or Byzantine agreement across validators.

    **Security-review checklist:**

    1. Identify the exact boundary changed (intake, prebuild, runtime, reference,
       settlement, or weight signing); never reuse controls across boundaries by analogy.
    2. Enumerate every new byte, mount, device, environment variable, protocol field,
       patcher, subprocess, or durable state visible to candidate code.
    3. Bound and authenticate every candidate-controlled input before allocation, import,
       compilation, launch, or persistence.
    4. Exercise malformed, oversized, timeout, crash, restart, and cleanup-race paths;
       verify infrastructure ambiguity yields `NO_DECISION`, never `PASS` or `FAIL`.
    5. Confirm stock fallback cannot pass as candidate execution and decisions reopen
       from retained evidence without process memory.
    6. Keep wallets, decryption keys, push secrets, Docker control, and selection secrets
       outside all candidate interfaces.

## Source anchors

- [HTTPS intake](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/fetch.py)
- [Bundle encryption](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/bundle_privacy.py)
- [Reference copy policy](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/reference_copy_policy.py)
- [OCI native prebuild](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_prebuild.py)
- [OCI runtime controller](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_backend.py)
- [Causal qualification](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/qualification_runner.py)
- [Weight publication](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weights.py)
- [Shared-weight gateway](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_share.py)
- [Shared-weight push authentication](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weight_push_auth.py)
- [Object-store adapters](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/object_store.py)
