# Speed and service scoring

Speed policies **24** (single engine owning one lane) and **25** (prefill/decode pair on
one lane) grade candidates on commercial API-revenue rate per span second against a
retained stock reference pair, subject to hard per-load service gates. Policies below
24 are refused.

```text
cost(b)     = (1 / L) * sum_l log(mean_w (duration_s / list_usd))
variance(b) = (1 / L^2) * sum_l max(null_noise^2 / (2 * N), jackknife_l) + boot_noise^2 / 2
log_speedup = mean(stock_costs) - max(candidate_costs)            # slower candidate boot
SE          = sqrt(sum(stock_vars) / B_ref^2 + slower_cand_var)   # B_ref = 2 stock boots
PASS        = exp(log_speedup - z * SE) > 1                       # plus payment bar & gates
```

For a single-load arena (`L = 1`), `variance(b)` reduces to
`max(null_noise^2 / (2 * N), jackknife) + boot_noise^2 / 2`.

## Revenue-rate model and slower-boot rule

Each timed boot replays `N` windows at every sealed load (highest concurrency first) on
the commissioned lane ([Finite agent replay](qualification.md#finite-agent-replay)). The
retained stock reference is **1 stock pair (2 fresh boots)**; a candidate runs up to **2
fresh boots**.

- **API-priced revenue (`api_prices`):** Each window's cost is `duration_s / list_usd`,
  valuing completed turns with `input_per_m`, `cached_input_per_m`, and `output_per_m`
  using validator-sealed `ideal_cached_tokens` (never candidate-reported cache hits).
  Zero effective revenue fails the candidate (`service_revenue_zero`); zero stock
  revenue is an infrastructure error.
- **Slower-boot scoring:** Pristine T grades only the last candidate boot's text, so the
  candidate's speedup uses its **slower boot** (`max(terms)`) and that boot's variance
  against the stock mean. A candidate cannot win by running fast on an unchecked boot 1
  and slower on boot 2. Per-load guards, attainment, and latency/decode gates pool both
  candidate boots.
- **Half-arm variance and shared reference:** Sealed `null_noise` and `boot_noise` bound
  the stock/candidate log ratio, so each arm carries half of the variance (`/(2 * N)`
  and `/2`). Requests sharing a window are never treated as independent replicates, and
  shared reference variance never divides by candidate boot count.
- **Alpha spending and futility (`ERROR_RATE = 0.125`):** Looks fall at boot boundaries
  and spend the 12.5% one-sided error budget (`0.10` at boot 1, `0.80` at boot 2, giving
  the 90% one-sided normal quantile `z` on the final look). Boot 1 can stop early only
  on `FAIL` when below `1 - futility_margin` vs stock, or — with `bar_futility=1` —
  below `payment_bar * (1 - futility_margin)` (`below_payment_bar`). A `PASS` requires
  both boots and `exp(log_speedup - z * SE) > 1`.

## Revenue at a per-user speed (`speed_bar`)

An arena may seal a per-user speed and be scored by what the node earns at the heaviest
load that still gives its users that speed. This is the shape of a public endpoint: users
expect a speed, and the operator earns by how many of them the node holds there.

- **Speed of a request:** output tokens over the time from the host's release to the last
  token. The median and the slowest tenth run over timed replies of at least
  `bar_reply_tokens` tokens. The engine reports nothing about itself.
- **Limits:** the median reply keeps `bar_tps`, the slowest tenth keep `bar_p10_share` of it,
  99% of replies have no stall over `itl_bound_s`, and the average wait for a first token
  stays within `bar_wait_s`. They replace the per-load floors, `load_margin` and `cold_span`.
- **The wait:** each request counts by the time it was open, so a user who gets no answer
  weighs more the longer that lasts, however short the prompt is. Every request sent while
  the load was held counts, finished or not, since an engine that is short of time leaves
  its longest prompts unread. A longer pause later in the reply takes the place of the wait
  for its first token, and so does the time the reply ends behind one that starts at once and
  runs at `bar_tps`. Tokens guessed before the prompt was read therefore hide little.
- **The scored load:** every boot serves the same sealed loads. Going up from the lightest,
  the score lies between the last load before a limit is missed and the load that misses it.
  Each limit is read there on a straight line in seconds, and the first to give way sets the
  load. The score is the most the node earns in an hour at any load up to there, so an engine
  that is better at every load never scores less for it.
- **Outside the ladder:** a limit missed at the lightest load fails the entry with
  `service_speed_bar_not_met`, `bar_first_token_not_met`, `bar_slowest_tenth_not_met` or
  `bar_stall_not_met`. An engine that meets them all at the heaviest load is scored there.
  Stock has to reach a limit between two loads, or the commission is refused.
- **Untimed openings (`seed_turns`):** a session's first turn asks for one token, so its
  history is in the cache before any timed turn leaves. New conversations open later,
  inside running sessions, where they are timed and billed.
- **Gaps:** with `seed_turns`, the place a timed reply leaves stays empty for a random time of
  up to half a second before the next request goes out. No customer arrives the moment
  another one's reply ends, and an engine that could count on it would hold last tokens back
  so that every request came just before it reads again.
- **Salted openings (`salt_at`):** 16 tokens picked by the nonce of the session's first
  request go in behind the system prompt that all conversations share. A conversation read
  before its session starts is then another prompt, and the shared part stays cacheable.

A faster engine also holds more users at the bar, so this score moves by more than the
engine's speed does. One percent of speed was worth between 1% and 5% in the first arena
scored this way, more the closer the next limit was (8x B300, 2026-12-29). `max_noise` may
therefore reach `0.05` here, and the arena pays by its own margin (below).

## Payment bar and speed verdicts

Reward credit uses the point estimate `ratio = exp(log_speedup)` (not the lower bound),
paid only when `ratio >= (1 + m) * q`, where `q` is the best prior rewarded `PASS` on that
arena and incumbent stack (or `1.0` for the first `PASS`) and `m` is the arena's margin:
`0.015`, or the operator's own row for that arena in the intake's `reward_margins`. The dispatcher seals that
`payment_bar` into each request so a statistical `PASS` below it exits terminally at the
speed stage as `FAIL` (`below_payment_bar`), skipping Audit Role A and Pristine T.

| Verdict | Reason code | Trigger |
|---|---|---|
| `PASS` | — | Both boots complete, lower bound `> 1`, `ratio >= payment_bar`, and every service gate passes |
| `FAIL` | `below_payment_bar` | Statistical `PASS` below the payment bar, or boot 1 below `payment_bar * (1 - futility_margin)` |
| `FAIL` | `candidate_slower` | Measured ratio falls below the mirrored bound `1 - u` (for statistical bar `1 + u`) |
| `FAIL` | `speed_threshold_not_met` | Did not clear the statistical bar within sealed boots, without measuring slower than `1 - u` |
| `NO_DECISION` | *(infrastructure)* | Missing host boundary, stock reference fault, budget expiry, or unverified identity |

## Hard service gates

These apply to arenas without a `speed_bar`. Every hard service gate grades host-observed `TurnRecord` timing; breaching any active
gate fails the candidate at any speedup:

| Gate | Policy field | Failure reason | Rule |
|---|---|---|---|
| **Decode median** | `decode_floors` (or `contract.decode_floor_tps`) | `service_floor_not_met` | Per-load pooled `decode_p50` meets floor (stock below floor yields `NO_DECISION`) |
| **Decode tail** | `decode_p10_floors` *(optional)* | `service_tail_floor_not_met` | Per-load `decode_p10` meets tail floor so slow users cannot be starved |
| **TTFT tail** | `contract.ttft_bound_s` | `service_ttft_not_met` | Per-load `ttft_p95` (queueing + prefill + first token) stays within bound on stock and candidate |
| **ITL stall tail** | `itl_bound_s` *(optional)* | `service_itl_not_met` | Per-load `itl_p99` timed by host `phase_latency.HostTokenClock` stays within bound |
| **Attainment** | `contract.attainment`, `attainment_tolerance`, `attainment_margin` | `service_contract_not_met` | From boot 2: `a_cand - a_ref - attainment_margin >= -attainment_tolerance` across all turns |
| **Per-load guard** | `load_margin` *(optional)* | `load_regression` | From boot 2: each load's throughput-ratio upper bound stays `>= 1 - load_margin` |
| **Revenue floor** | `api_prices` | `service_revenue_zero` | Positive effective API revenue on every load and window |

## Qwen4 streamed-output profile

For output-only RL rollout arenas such as Qwen4 35B on 1x H100 (96 offered sessions),
the commission sets `input_per_m = 0`, `cold_span = 1`, `steady_span > 0`, and
`drain_ratio = 0.97`:

- **Host-delivered streamed output:** The host records `LoadRead.stream_credit` — all
  output tokens delivered through the steady-span cutoff, including partial output from
  unfinished replies and MTP draft bursts on host receipt. Window cost is
  `1e6 * duration_s / (delivered_output_tokens * output_per_m)`.
- **Through-drain floor (`service_drain_regression`):** Every turn must finish. Across
  both boots, total decoded tokens divided by total elapsed replay time must reach at
  least `97%` (`drain_ratio`) of stock's full-replay throughput.
- **Long-turn attainment (`service_long_turns`):** Replies over `2000` output tokens
  must meet `contract.attainment` at the sealed contract.
- **Diagnostic per-user timings:** Per-load decode tables and `itl_bound_s` are omitted,
  and the contract uses permissive positive sentinels (`0.000001` tok/s decode floor,
  `2400` s TTFT bound) so every completed multi-token reply passes them while raw
  timings stay recorded for inspection.

## Quality and settlement handoff

After a speed `PASS`, qualification runs eager **Audit Role A** and candidate-free
**Pristine T** (all 8 teacher metrics, including two-sided `entropy_delta`,
`entropy_residual`, `pick_mismatch`, and `pick_excess`, are defined in
[Audit and pristine quality](fidelity.md#quality-decisions)).

One complete audited `PASS` feeds settlement without a second qualification. Settlement
picks the winner by slower-boot speedup (finalized arrival breaks ties) and computes
v1.7 marginal log credit from `ratio / q`, stall bonus, and half-life decay. See
[Settlement and weights](settlement-and-weights.md) and
[Emissions policy](../reference/emissions-policy.md).

!!! note "Economic scope"
    At fixed basket value `V`, duration `T`, and GPU count `g`, revenue capacity per
    GPU-hour is `3600 * V / (g * T)`. A gain holds for the sealed workload, arrival
    schedule, and price table; it does not certify universal quality or an absolute SLA.

## Source anchors

- [Service capacity grader](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/service_capacity.py) and [API revenue math](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/api_revenue.py)
- [Goodput policy and runtime](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/goodput_runtime.py) and [host token clock](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/phase_latency.py)
- [Reward ordering](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/evaluation_order.py), [settlement](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/settlement.py), and [emissions math](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/economics.py)
