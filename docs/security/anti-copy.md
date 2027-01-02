# Copy and priority controls

Goldsplit protects original miner work through recipient-encrypted bundle transport,
finalized chain arrival priority, and deterministic submitted-delta fingerprinting.
Automatic copy rules compare only miner-supplied attributable bytes—never validator
incumbents or base runtimes—while keeping fuzzy structural similarity strictly advisory.

## Confidentiality and arrival priority

- **NaCl `SealedBox` bundle encryption (`chain/bundle_privacy.py`):** `chain-package` and
  `chain-publish` seal archives to the validator's X25519 public key
  (`x25519-sealedbox-v1`, header `goldsplit-sealed-v1\0` + 32-byte recipient key, fetched
  from `GOLDSPLIT_BUNDLE_PUBLIC_KEY` or `GOLDSPLIT_BUNDLE_KEY_URL`) while committing the
  plaintext `content_hash` on-chain via native timelock commit-reveal. Intake decrypts
  with the validator's mode-`0600` private key (`GOLDSPLIT_BUNDLE_DECRYPTION_KEY`) before
  archive validation.
- **8-hour post-result disclosure delay (`dashboard/disclosure.py`):** Evaluation
  outcomes remain visible immediately, while bundle download links, raw worker logs, and
  source-bearing exception messages stay withheld until **8 hours (28,800 s)** after the
  finalized result block with no active evaluation lease. An arena set to
  `raw_logs_open: false` keeps raw logs closed until its hidden test is retired.
- **Finalized chain priority:** The intake loop reserves the full finalized reveal
  history in canonical `(block, event, subevent)` order before fetching bytes. Priority
  comes strictly from chain order—never HTTP latency, scheduling order, or wall clock.

## Fingerprint scope and automatic decisions

`SubmittedDeltaFingerprint` covers miner-supplied attributable bytes only: product kind
(`component`), target and target-spec identity, exact members, selected payload and delta
digests, normalized delta identity, substantial per-file containment fingerprints, and
advisory AST skeletons. Incumbent stacks, validator adapters, and base runtimes are
excluded so two miners never match for sharing the same incumbent.

Normalization strips Python comments, docstrings, and cosmetic formatting, normalizes
declared CUDA text, follows bundle-local Python imports, includes all explicit variants,
and hashes `weights` by tensor contents independent of file order.

Assume hotkey A finalizes before hotkey B in the same reward namespace (or B matches a
validator-published reference):

| Relationship | Disposition | Why |
|---|---|---|
| Matches any repository bundle in `examples/` or `tests/fixtures/` (`reference_copy_policy.py`) | **Automatic copy (`validator_reference`)** | Published examples and fixtures are unoriginal regardless of arrival order; rejected at CPU intake before GPU spend |
| Byte-identical selected target payload vs earlier hotkey A | **Automatic copy** | Exact selected payload identity matches |
| Comments, docstrings, or formatting altered vs A | **Automatic copy** | Normalized whole-delta identity matches |
| A's substantial file(s) copied with extra padding files or sibling variants | **Automatic copy** | Symmetric containment prevents padding from hiding copied work |
| Independently convergent deltas normalize identically | **Automatic copy** | Automatic identity cannot infer intent; finalized priority resolves the tie |
| Similar Python control-flow skeleton, different authoritative identities | **Advisory only** | Structural AST similarity (identifiers/constants blanked) is non-dispositive; CUDA identifier renames also evade it |
| Both materialized engines include the same validator incumbent | **No match** | Incumbent bytes sit outside submitted-delta scope |

An `engine_files` entry is compared whole, file by file and by path. It is a copy when every
file matches after the same normalization, whatever its `serve.json` says. An entry that is
only a `serve.json` is compared by that. For text other than Python and C-family sources the
normalization only collapses whitespace. The containment row
does not apply to it. An entry that carries a winner's files and changes or adds code is the
next step after that winner, and nothing keeps its per-file fingerprints.

Copy reconciliation compares across distinct hotkeys idempotently: if an earlier
fingerprint lands after a restart window, a later unresolved or even qualified copy is
demoted before settlement. Copy disposition never crowns the earlier proposal and does
not establish authorship, licensing, or copyright ownership.

## Investigation checklist

1. Verify finalized `(block, event, subevent)` order for both proposals before checking
   evaluator logs or wall-clock timestamps.
2. Confirm matching product/reward namespace, target, and target-spec context, and verify
   incumbent and adapter bytes are excluded.
3. Separate authoritative matches (exact, normalized, symmetric containment,
   `validator_reference`) from advisory structural signals.
4. Recompute fingerprints from immutable published bundles rather than mutable URLs.
5. Persist dispositions through the intake state machine before settlement, and route
   authorship or licensing disputes to human review.

## Source anchors

- [Submitted-delta fingerprints](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/copy_fingerprint.py)
- [Bundle encryption](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/bundle_privacy.py)
- [Validator reference copy policy](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/reference_copy_policy.py)
- [Delayed dashboard disclosure](https://github.com/goldsplit-ai/goldsplit/blob/main/dashboard/disclosure.py)
- [Finalized intake reconciliation](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/intake.py)
- [Validator loop](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/validator_loop.py)
- [Copy behavior tests](https://github.com/goldsplit-ai/goldsplit/blob/main/tests/test_validator_hostile_intake.py)
