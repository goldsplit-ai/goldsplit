# Goldsplit submissions dashboard

Read-only API and web dashboard over the live intake database. The overview
loads its own summary and the arena list in parallel. Metrics code loads on
the first result or detail view. Hidden tabs pause refresh. The server
revalidates overview, submissions, winners, miners and events with a private
ETag and returns 304 for unchanged data. The detail and delayed disclosure
routes still recheck availability. Public pages use system fonts.

## Run

```bash
./dashboard/run.sh
```

Then open http://127.0.0.1:8788/ (interactive API docs at `/docs`).

From a local repository checkout, install `python -m pip install -e ".[dashboard,dev]"`
to run the dashboard and its API tests.

## What it shows

| Tab | Content |
|-----|---------|
| Overview | Status counts, submissions/day sparkline, failure reasons, currently running eval |
| Queue | Pending submissions in queue order with wait times, running evals with wall clock + lease countdown, GPU spool requests, supervisor/heartbeat |
| Submissions | All reservations: status, hotkey, submit time/block, decisions, full detail drawer (qualification attempts, leases, settlement, plain-English worker forensics, downloadable logs) |
| Winners | Retained PASS settlement candidates: credited gain, the replay result (decode tok/s per user and first-token time, baseline → candidate), baseline kind, served weight share, settlement status, and current on-chain emission |
| Miners | Per-hotkey leaderboard sorted by served weight share: submissions, crowns, qualified/failed, registration + emission |
| Timeline | Settlement events (CROWN/ADOPTION/…; a HOLD reads PASSED, since only a PASS settles), the served weight offer's vector, and this validator's follower journal (intent/pending/held/confirmed) |
| System | DB/chain/process/heartbeat health, intake lag |

In the `GOLDSPLIT_DASH_SOURCES` JSON, each source may set `submissions_open: false`
to show a closed arena; omission means open. Closed arenas carry a `(closed)`
label in the selector and their history stays readable. This is display
configuration only and does not change intake admission or rewards. Set
`raw_logs_open: false` to keep an arena's raw logs closed past the eight hours,
until its hidden test is retired; each run's summary and hold message are then cut
at 4 KB. It covers the whole arena, so remove it only once every test its results
were graded on is retired: the withheld logs then open. When a
commission changes what the speedup measures, a source may set
`scale_estimates`: a `note` shown beside the arena and `speedups`, a map from
reservation id to that result's estimated speedup on the current scale. Lists
then show the estimate marked `est.` and keep the measured number as
`measured_speedup`; retained attempts, settlement and rewards do not read it. A pair stage
whose image was built from a SGLang fork may place `sglang-build.json` beside its
READY receipt (worker image, runtime digest, commit, version); the dashboard shows
the recorded commit and refuses metadata for another runtime.

The Winners tab places completed PASSes still awaiting earlier queue entries in
a separate, greyed-out **Potential winners** table above retained rewards. Their
measured gains remain visible, but payouts and final winner selection are pending.
Once queue eligibility is finalized, qualifying winners appear normally on the
next refresh; PASSes below the winning threshold do not enter retained rewards.
Resolution uses the shared reward comparison from the weight producer: scoring
gain is relative to the best earlier PASS in queue order within the same arena
and measured baseline that itself earned.
Later submissions never change an earlier submission's reference. Retained
baseline measurements and PASS evidence are unchanged.
Already finalized rewards retain their existing eligibility if earlier work is reopened.
`/api/winners` returns these pending results in `waiting_items` / `waiting_total`,
separate from finalized `items` / `pass_total`. Waiting rows have
`waiting_for_queue: true`, no weight share, and no finalized queue comparison.

## Design notes

- `snapshot.py` renders the answers behind every tab every 10 seconds and the 100 most recent submissions
  (`/api/details`) every minute, in a background thread. The page carries the tab answers inside it and fetches the
  submissions once after it draws, so a click waits for neither the network nor the database. These answers are at most
  that old, plus the seconds one round takes. A request that matches none of them, or finds one older than three minutes, runs the live
  route; `/api/details` has no live route and returns 404 until the first round is done.
- Completed qualification reports and worker-log explanations are cached as compact
  summaries. Concurrent reads share the first parse; changed result descriptors
  invalidate the summary, and unfinished results are checked again. The ordered reward
  comparison is walked again only when a row it reads has changed.
- Arena health checks share one process-table read per HTTP request or background round.
- Tab content refreshes independently of arena metadata. Opening a tab shows
  its last answer immediately while refreshing; refresh failures remain visible
  beside an explicit previous-data label. The browser filters submissions itself
  while it holds all of them (up to 200). Closed arenas remain selectable, and
  evaluator status distinguishes healthy idle workers from disconnected services.
- **Never writes the intake DB.** Opens it `mode=ro` with WAL visibility. Safe to run alongside intake/supervisor.
- Chain enrichment (block timestamps and metagraph emissions) runs on a
  background thread against an archive endpoint (default OnFinality's public
  archive) and caches results in `dashboard/state/enrichment.sqlite3`. If the
  chain is unreachable the API still serves everything from the DB; times fall
  back to block-number estimates (dotted underline in the UI).
  A failed enrichment connection is closed before reconnecting so its client
  caches and websocket resources can be released.
  Before loading the chain client, enrichment defaults its runtime metadata cache
  to two versions. Historical lookups reload evicted metadata; the SQLite results
  remain cached. This trades additional archive requests for lower memory use.
- Times are sent as unix seconds; the browser renders them in your locale.
- Explorer links: tao.app `/block/{n}` and `/portfolio/{ss58}`.

## Config (env)

| Var | Default |
|-----|---------|
| `GOLDSPLIT_DASH_HOST` | `127.0.0.1` |
| `GOLDSPLIT_DASH_PORT` | `8788` |
| `GOLDSPLIT_DASH_DB` | mission `state/intake.sqlite3` |
| `GOLDSPLIT_DASH_SPOOL` | mission `remote-worker/spool` |
| `GOLDSPLIT_DASH_NETWORK` | `wss://bittensor-finney.api.onfinality.io/public-ws` |
| `GOLDSPLIT_DASH_NETUID` | `0` (set to your subnet netuid) |
| `GOLDSPLIT_DASH_ENRICH` | `1` (set `0` to disable chain lookups) |
| `SUBSTRATE_RUNTIME_CACHE_SIZE` | `2` for enrichment (explicit values override; set before starting Python because the chain client reads it at import time) |
| `MALLOC_ARENA_MAX` | `2` in `run.sh`; limits glibc allocator arenas for concurrent reads, trading allocator concurrency for lower retained memory. Direct Python launches must set it before starting Python. |
| `GOLDSPLIT_DASH_OFFER` | `/var/lib/goldsplit/current_weights.json` (the file the weight-offer service serves) |
| `GOLDSPLIT_DASH_FOLLOW_JOURNAL` | unset; the follower journal SQLite named by the follow-weights lane's `--journal-db`. When unset the Timeline says so instead of showing a stale journal. |
| `GOLDSPLIT_DASH_EXCLUSIONS` | unset; the `exclusions.json` the running weight producer applies. A submission named in its `claims`, or a hotkey in its `records` that the served offer pays nothing, shows the operator's recorded decision. When unset no decision is shown. |

## API

`/api/overview`, `/api/queue`, `/api/submissions` (filters: `status`,
`hotkey`, `q`, `active`, `limit`, `offset`, `order`),
`/api/submissions/{id}`, `/api/details`, `/api/winners`, `/api/miners`,
`/api/events`, `/api/weights`, `/api/hotkey/{ss58}`, `/api/health`.

Bundle downloads and public raw-log downloads are withheld until **eight hours after
the terminal evaluation result**, not eight hours after submission. Queued,
running and held submissions remain withheld. The detail API returns an empty
`url` and `bundle_visibility` with `available`, `release_at` (Unix seconds or
null), and `result_block`. It uses the latest completed evaluation/retained PASS
block and its exact cached chain timestamp; missing or estimated result times
do not release source. Results and performance measurements remain visible.
Raw logs and source-bearing exception messages follow the same delay because
compiler output can contain source. Direct raw-log requests return HTTP 403
until release, and always in an arena with `raw_logs_open: false`, where
`release_at` is null; validator intake and private diagnostic access are unchanged.

Updated miner clients encrypt archives before uploading. The revealed chain URL
points to ciphertext; `/api/bundle-encryption-key` supplies only the recipient
public key. Set `GOLDSPLIT_BUNDLE_DECRYPTION_KEY` for both intake and the dashboard
to the validator-owned mode-0600 file containing the 32-byte private key as hex.
Back up this key privately and retain it while submissions encrypted to it remain
pending. The dashboard reads checked bundles from `GOLDSPLIT_DASH_MISSION/private`.
After release, detail `url` names `/api/submissions/{id}/bundle.tar.gz`, which
rechecks the retained bundle hash before download. Existing plaintext uploads
remain readable by intake and cannot be made confidential retroactively.

The evaluation baseline card links to the submission recorded by the evaluated
artifact's lineage transition, preserving the selected arena. A base-engine
baseline has no submission; missing historical links are labelled explicitly.
The card and the Submissions list also show what that submission must reach to
earn: the best paid PASS that arrived before it, at its re-time on this baseline
when one is recorded, plus the reward margin. It is the bar the grader seals into
the request; a failed submission shows only the bar it was graded on. The crown lineage decides adoption, not pay, and is not shown.
The previous-best scoring comparison also links to that submission's details.

A replay-graded submission leads with its `result` in the Submissions list, the
Winners table and the detail: the verdict with the measured gain, the gain that
was needed (the sealed payment bar when it is higher) and the boots run, then pooled decode tok/s and mean first-token
time, baseline → candidate. `reward` is its share of the served offer and the
ordered comparison that decided it (the detail carries the same fields under
`settlement`). Both are null where nothing is retained to report, which
includes every batch-cell attempt: its raw lane ratio is not the credited gain.

The submission detail renders the signed evaluation records in full. Each
qualification attempt carries
`speed` — the measurements from the retained stage-exit artifact: the paired
replay windows and the retained grade; `speed` is null when no local evidence
store retains that attempt's artifact, and for an attempt graded by a retired
batch-cell policy, whose stored lane rates are not rendered. It also reuses the validator's `worker_log` explanation.

The list and the head of the detail say in plain words why a submission failed (`guidance`). For a crash, `crash`
carries the error, what it means and the file and line where it surfaced, read from the worker log
(`goldsplit.eval.explain.crash_report`). It shows as soon as the result lands, even without a verdict. It is one line of
at most 200 characters and quotes no source; the source, the traceback and the raw log still open eight hours after
the result.

Each request with retained forensics links to
`/api/submissions/{reservation_id}/forensics/{request_id}.log`. The response is
built read-only from the hash-verified result and contains the exact
request-scoped adapter diagnostics and retained OCI diagnostic streams. The OCI
worker reserves stdout for framed protocol and redirects ordinary Python/native
stdout into the retained stderr stream, so miner prints and crash diagnostics are
both present. Section headers state byte counts, hashes, and whether the 16 MiB
stream bound truncated the output.

Each qualification attempt also has a **Performance** section:

- Completed `NO_DECISION` attempts held by the remote dispatcher remain visible
  from their retained result, even without a qualification-disposition row.
  Their measurements and original decision remain separate from the reservation's
  current status, including a later operator rejection. Importing the same
  attempt does not duplicate it in the history.
- **Agent replay:** the measured and required gain, then one row per pass. A
  pass pairs the baseline and the candidate that ran at the same moment: gain,
  time for the same work, decode tok/s pooled over the arm, mean and p95
  first-token time, and service attainment. A retained-reference grade adds one
  row per load: stock and candidate cost as the scorer computes it (seconds per
  warm turn under a sealed steady span), that load's gain, and the pooled decode
  median against the load's floor. An arena scored at a per-user speed shows one row per boot in their place: the
  open requests it held, the node-hour at list price, the first limit to give way and the average wait there.
  Warm output throughput counts output tokens over the timed warm span.
  Per-load service goodput counts completed turns meeting both sealed service limits and their output tokens over
  the full replay, from the first credit through the last request. Attainment includes every attempted turn.
  When the request sealed a payment bar it is
  shown beside the gain. A run that stopped after its first engine boot shows,
  as its needed gain, the line that first boot had to reach for the second to
  run: the sealed futility margin under the payment bar.
- A retained batch-cell attempt (speed policies 8–15) shows that its
  measurements are unavailable; its stored lane rates are not rendered.

The reader follows database-recorded and staged
evidence roots and selects the submission's target from historical multi-target
reports, so changing worker generations does not hide retained measurements.
An unreadable retained response or grading artifact is shown as an evidence
error. Execution summaries join PID identities to completed rank records, so
repeated snapshots do not become extra GPUs or lose the recorded graph capture.
Worker connection status reflects the CPU relay's last successful pod check.
It does not treat the relay's default adapter flag as a failed GPU process;
the pod starts an adapter when work arrives and retires it after qualification.

Metagraph emission is denominated in the subnet's own alpha token, so
`/api/winners` and `/api/miners` report `emission_alpha_per_day` beside an
`emission_symbol` read from the netuid's on-chain symbol.
The installed bittensor unit table can disagree with the chain, so the UI
renders the served symbol and never a local one.

Winners uses the producer's arrival order and payment margin. A recovered first
PASS can determine credit while the original signed retry stays in the performance
table. Winners and **Reward and crown** show both gains when they differ. The
champion and the earners can differ. Other settled rows read `passed`, paused
intake reads `waiting`, and `GOLDSPLIT_DASH_EXCLUSIONS` removes excluded claims
from the record.

`/api/winners` reads each reservation's rounded `weight_share` from the served
offer's `submission_weights_ppm`. An absent submission gets zero. An arena that holds
the whole pool serves no breakdown, and there a hotkey's share is shown on its one
rewarded submission. Waiting rows and offers that stay ambiguous get null. `/api/miners` gives the hotkey
total. Both include the projection digest, effective block and `crown_count`.
`/api/weights` shows the vector, UID, on-chain incentive and follower journal.

After static redistribution, point `GOLDSPLIT_DASH_SUBMISSION_SHARES` at the final
JSON with matching `projection_digest` and `submission_weights_ppm` by reservation.
A missing or mismatched report makes attribution unavailable. Miners still uses the served vector.

`improvement_pct` describes the signed replay. The credited gain uses the previous
best and relative improvement. The baseline can be stock, incumbent or unknown.
Missing retained measurements stay null.

## Multiple arenas

Submission links include server-rendered Open Graph and Twitter metadata, with a
1200×630 PNG at `/api/submissions/<id>/preview.png?arena=<key>`. Crawlers do not
need JavaScript. Cards show the model, target, evaluation status, throughput gain,
submission and stock SGLang tok/s and TTFT, plus the SGLang version tag and
seven-character Git commit. The dashboard extra includes Pillow; the bundled Ubuntu font keeps
rendering independent of host fonts.

An explicitly empty incumbent stack supplies a paired stock comparison.
The card uses the lower accepted qualification when a historical
PASS pair exists, and reads performance from that same attempt. Batch throughput
uses the fastest B/B-prime stock observation and the conservative candidate rate;
replay cards use mean decode throughput and mean TTFT. The headline is
`(submission tok/s / stock tok/s - 1) × 100`, not the qualification score.
Incumbent comparisons never become stock gains. Without stock measurements,
the card shows centered submission tok/s and TTFT, with no comparison section.
Missing measurements and commits are labelled unavailable. Pending and failed submissions
keep their actual status. HTML is not cached; PNGs are cached for 60 seconds so
new results can replace pending cards (social platforms may cache independently).

For replay submissions evaluated against an optimized incumbent, set
`GOLDSPLIT_DASH_STOCK_REFERENCES` to an absolute JSON file containing a list of
`{"summary": "/absolute/stock-run/summary.json", "inputs": "/absolute/stock-run/A-inputs.json"}`
entries. These are the saved stock-run summary and original lane inputs, not
submission-specific numbers. The inputs must contain an empty `stock_manifest`
(`stock_manifest._entries: []` in the saved dataclass inputs) and its
`workload_digest`; the summary supplies `kind: "stock_sglang_reference"`,
`workload_digest`, `load`, `mean_decode_tps`, `mean_ttft_s`, and `completed_unix`.
Keep both files with the retained raw measurements. The stock manifest's arena,
runtime, and base-engine digests must match the candidate; both workload digests
and concurrency must match its retained replay. The arena binds model and topology;
the workload binds engine configuration and replay inputs. One reference can then
serve future submissions with the same identities, across targets. Configure only
one reference per identity; ambiguous or unreadable configured references raise an
error rather than selecting a favorable run. Different identities remain unpaired.

Cards with a separate reference use the saved mean decode throughput and mean
TTFT, and visibly label the stock measurement date and **separate runs** in both
the PNG and crawler metadata. The headline still compares the displayed decode
tok/s, not replay turns/s or settlement credit. A paired stock measurement takes
precedence. This affects social presentation only; it does not regrade submissions
or change rewards.

A page request never opens SSH to a GPU. To label a SGLang build, retain
`sglang-build.json` with the commissioned READY file. Its `worker_image` and
`runtime_digest` must match READY and the submission. The build is omitted
when it cannot be verified. Share links read the selected result directly,
without expanding worker logs or making remote calls.

Set `GOLDSPLIT_DASH_SOURCES` to an absolute JSON config path. It has `default`
(the selected source key) and a `sources` array. Every source explicitly names:

```json
{
  "key": "secondary",
  "slug": "secondary-1.0",
  "label": "Secondary arena",
  "model": "Commissioned model name",
  "paths": {
    "db": "/arena/secondary/state/intake.sqlite3",
    "mission": "/arena/secondary",
    "audit": "/arena/secondary/state/chain-audit.jsonl",
    "spool": "/arena/secondary/remote-worker/spool",
    "heartbeat": "/arena/secondary/remote-worker/spool/state/heartbeat.json",
    "registration": "/arena/secondary/registration.json",
    "logs": "/arena/secondary/logs",
    "evidence_state": "/arena/secondary/remote-worker/state",
    "stage": "/arena/secondary/stage"
  },
  "cache": "/arena/dashboard-cache/secondary.sqlite3",
  "evidence_roots": ["/arena/secondary/qualification-evidence"],
  "cutoff_reservation": "",
  "weights_included": false,
  "checkpoint": null,
  "processes": {
    "intake": ["chain-validate", "/arena/secondary/state/intake.sqlite3"],
    "supervisor": ["goldsplit.chain.standing_cpu_supervisor", "/arena/secondary/supervisor.json"],
    "relay": ["cpu-serve", "/arena/secondary/remote-worker/spool"]
  }
}
```

Paths are absolute; private bundles remain under `mission/private`. Each source
needs its own enrichment cache, never an intake DB. Sources on different databases
need separate private, spool, log and evidence folders too. Arenas of one intake
name the same `db` and `mission`, because that intake keeps every checked bundle in
one private folder, and can share the other folders. Each sets its own
`worker_arena`, and a worker counts for the arena its registration names.

For replaceable GPU workers, point `heartbeat` and `registration` at the durable
CPU spool's current files, which the worker handoff updates, and `stage` at the
directory containing its worker generations. Process checks may name that
common deployment directory. The process table reports whether a supervisor
is running. A fresh worker heartbeat with a live evaluator and an active
request establishes evaluation activity. Weight publication remains separate.

For concurrent workers set `worker_arena` to the exact competition ID in
that source. This keeps the queue readable even with no rented GPUs. Put each
registration in `spool/<tag>/state/current-registration.json`, the two
heartbeats beside it, and the supervisor output in
`stage/<tag>/logs/supervisor.log`. Keep the spool for each retired worker
while its results are retained. Health and queue responses list the workers heard
from in the last hour, in tag order. Each worker has an independent epoch and relay. The queue reports
only outstanding requests. Delayed log disclosure uses the spool containing
the reservation and request together. A missing worker never implies a loss.

Before the first intake database exists, the `qwen435b` slug serves its
miner preview when both `submissions_open` and `weights_included` are false.
Set `GOLDSPLIT_DASH_ENRICH=0` to keep the dashboard off chain. The public
key endpoint reads the same key as intake. The normal dashboard continues to
serve historical results for closed arenas with an existing database.
Per-submission weights use the allocation evidence in a served offer and
exclude other rewards earned by the same hotkey.
The dashboard reads current WAL contents and reports an unreadable DB; it does
not substitute an immutable snapshot. Config changes take effect after restart.

The page's arena selector scopes every data tab, detail link, and delayed
bundle/log download. Share a competition at `/<slug>#<tab>`, where `slug` is
the versioned path name each source declares, for example `/secondary-1.0#winners`.
Submission links use `/secondary-1.0?submission=<id>#winners`.
Only the declared slugs are accepted as paths; unknown arena paths return 404.
Query parameters accept both the slug and the `?arena=<key>` key.
The root page selects the configured default; `?arena=<key>` page
links also work and become path links in the address bar without losing the
tab or submission. A path takes precedence over an `arena` query parameter.
The reverse proxy must forward these paths to
the dashboard app, as it does `/`; domain configuration is unchanged.
API clients continue to pass `?arena=<key>` (or the versioned name); omission
selects `default`. `/api/arenas` exposes each source's URL `slug` alongside its key.
Unknown keys return 404 and unavailable selected databases 503. Each source shows
and serves only the entries, leases, events and downloads of its own arena
(`competition_arena`), whatever else its database holds. `/api/arenas` reports each
source's health independently. `/api/arena-events` combines events by retained
block, using source and local sequence only for ties, and names unavailable
sources. The Timeline offers an all-arena toggle.

Process health matches command arguments plus a configured source path, rather
than global module substrings. The configured `heartbeat` path is the CPU relay's
local pulse. Successful SSH polls retain the worker's verified heartbeat unchanged
in adjacent `worker-heartbeat.json`; failed polls never advance its timestamp.
The health and queue APIs expose these separately as `relay_heartbeat` and
`gpu_heartbeat`, including `fresh`. A missing worker observation is unknown, one
older than 120 seconds is stale, and a registration-binding mismatch is explicit.
Stale or mismatched observations cannot report a current adapter or active request.
Older relay deployments without the worker file show unknown worker health.
The Queue, System and arena badges use worker observations for worker status;
CPU relay freshness and active evaluation leases do not establish worker liveness.
Public health omits operator paths and SSH errors.

`model` supplies the source's display label; leave it empty to retain historical
legacy labels. Optional `checkpoint` maps each retained engine digest to its
`repo`, `revision`, `content_digest`, and `url`. Only an exact engine match is shown,
so older checkpoints can remain visible alongside the current one.
Configured sources never search another source's checkpoint cache or legacy
operations roots. Labels and commercial presentation do not change service,
settlement or weight identities.

`/api/weights` and its journal remain global, ignoring the arena selector.
`weights_included=false` displays “weights off / not yet in served vector” and
null source-row shares, including when a miner earns elsewhere. Set it true only
after the source is included in the real producer. Displayed miner shares are
still global hotkey shares, not an inferred per-arena split. Future breakdowns
must consume retained producer allocation evidence. The status pills separately
show **target weights**, not actual reward shares. Set the optional top-level
`weight_producer_config` in the dashboard sources JSON to the absolute path of
the active weight-offer service configuration. The dashboard follows its
`weights_stage_config` and `arena_allocation_path` on every refresh, selecting
the latest settings row effective at the observed finalized intake block.
Source keys must match the allocation's keys. Overcommitted targets normalize
to 100% using the existing allocator; totals below 100% stay unchanged. Future
rows do not display early, and earnings or historical submission terms do not
alter the displayed target. A single-source producer without an allocation
schedule shows 100% for its configured intake database and 0% for other sources.
Missing configuration, unreadable settings or two sources on the producer's
database show no target.
`/api/arenas` exposes the result as `target_weight_ppm`; this does not enable
weights for an arena marked weights-off. For live process tracking, set
`weight_producer_pidfile` to the active service manager's absolute PID-file path.
On every refresh the dashboard resolves that PID's current `--config` argument;
this takes precedence over the fixed `weight_producer_config` path and follows
producer restarts or configuration relocations without a dashboard restart.
A stopped producer or unreadable PID/command shows no target;
it never falls back to a stale fixed configuration. If the service is deleted
and recreated with a different PID-file path, update the dashboard setting.
The header shows its last successful target check and the 15-second refresh
interval. The dashboard never changes producer settings. Sponsorship revenue
and miner alpha rewards remain separate.
