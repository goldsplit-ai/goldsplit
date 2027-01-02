# Emissions policy

Goldsplit separates economic accounting from chain publication. Settlement creates content-addressed claims, the emissions policy projects them into an exact 1,000,000-ppm weight vector, and a separate signer journals, submits, and confirms that vector on-chain.

Policy parameters are validator consensus configuration — never supplied by a miner or altered after observing a result.

```mermaid
flowchart LR
    P["Settled PASS (order b)<br/>c > 1 and c >= 1.015 × q"] --> C["v1.7 Credit<br/>ln(s) × stall(b - p)<br/>× decay(n - d)"]
    C --> M{"Pool mode"}
    M --> S["Standalone<br/>1M ppm · full stall"]
    M --> A["Static multi-arena<br/>frozen % and stall_bonus_ppm"]
    M --> I["Joint Ingot<br/>goldsplit_ppm and paid_kings"]
    S --> W["Weight Offer (1M ppm)<br/>confirmed pub locks d"]
    A --> W
    I --> W
```

## Active policy (`goldsplit.emissions.v1.7`) {: #legacy-v1 }

A distinct contribution with a complete audited PASS earns credit only when its **slower-lifetime point-estimate speedup** `c` clears the arena's margin (1.5%, `V17_REWARD_MARGIN = 0.015`, unless the operator set another for that arena) over `q`, the highest settled `c` among earlier rewarded PASSes in the same reward group (`q = 1` for the first PASS):

```text
eligibility: c >= 1.015 × q
s = floor((c / q) × 1000000) / 1000000
credit = floor(ln(s) × (1 + (stall_bonus_ppm / 1000000) × sqrt((b - p) / 1800)) × 2^(-(n - d) / h) × 10^12)
```

`c` is the slower candidate boot's **point-estimate** speedup over its measured baseline (not the statistical lower confidence bound). Comparison follows finalized submission order `(block, event_index, subindex, hotkey, content_hash)` across all targets sharing one `arena_digest:incumbent_stack_digest` reward group:

- **Below-bar PASSes**: PASSes below `1.015 × q` earn nothing and do not raise `q`.
- **Queue blocking**: an unresolved earlier submission blocks later reward eligibility, while a completed remote `HOLD` or `NO_DECISION` with a retained result does not.
- **Crowns and duplicates**: a crown is not required to earn credit, and duplicate packaging of the same contribution earns once.

| Symbol | Meaning |
|---|---|
| `c` | Candidate's slower-lifetime point-estimate speedup over its measured baseline |
| `q` | Highest settled `c` among earlier rewarded PASSes in the reward group (`1` for first PASS) |
| `s` | Queue-relative scoring ratio `c / q`, floored to ppm before `ln(s)` |
| `b` | Finalized submission block (freezes stall bonus and static arena terms) |
| `p` | Finalized submission block of the preceding earning PASS in the group (`b` for first PASS) |
| `n` | Current evaluation block for the weight projection |
| `d` | Decay start block (held at `2^0 = 1` until first confirmed publication containing the claim) |
| `h` | Validator-configured `half_life_blocks` |
| `stall_bonus_ppm` | Waiting-bonus strength in ppm (`1,000,000` full strength; reduced values such as `250,000` require static arena allocation) |

### Decay start confirmation

New PASS claims hold their decay factor at `1` until the first confirmed on-chain weight publication carrying their retained evidence and a positive share for their hotkey (`qualification_settlement.py`):

- For `block_inclusion` confirmations, `record.confirmed_block` is the publication block that starts the decay clock (`record.confirmed_last_update` is used for readback-based confirmations).
- Confirmation starts decay only when `record.status == "confirmed"` and the publication block is at least `projection.effective_block`, so an older identical vector cannot start a new claim's clock.
- Once fixed in append-only `reward_decay_adjustments` metadata, retries and restarts never move `d`.

In standalone single-store mode, credits normalize to `1,000,000 ppm` by largest remainder. If a claimant leaves the metagraph, its share routes to `validator_hotkey` for that tick and returns if it re-registers. A validator rebuild keeps the original PASS payable without creating a second claim as long as source artifact, attribution, target, and target contract still match.

## Joint Ingot offers

Joint offers (`goldsplit.ingot-allocation.v1`) combine Ingot's `paid_kings` with Goldsplit credits into a single 1,000,000-ppm vector (`chain/ingot.py`). The weight-offer service queries Ingot read-only inside Ingot's own virtualenv (`REPEATABLE READ READ ONLY`), verifying six pinned Ingot rule files byte-for-byte plus matching `netuid` and `burn_hotkey`.

- **Activation latch**: Before `activation_block`, or until at least one non-burn registered Goldsplit earner exists, Ingot receives `1,000,000 ppm` and Goldsplit receives `0`. On the first qualifying block at or after `activation_block`, `metadata.ingot_allocation` permanently latches the policy digest and `first_split_block`; from then on, Ingot splits `1,000,000 - goldsplit_ppm` and Goldsplit splits `goldsplit_ppm`.
- **Hotkey summing**: If one hotkey holds both an Ingot king and Goldsplit credit, its ppm shares add together before publishing.
- **Absent claimants**: Unregistered or validator-hotkey Goldsplit claimants route to `burn_hotkey` (unlike standalone single-store Goldsplit, which routes to `validator_hotkey`).
- **Fail-closed invariants**: Ingot mode refuses `.rewards.json` checkpoint fallback on a missing or busy DB, and fails closed if the Ingot split policy changes or the block regresses after activation (`ingot.py`).
- **Mutual exclusion**: Joint Ingot offers cannot be combined with static multi-arena allocation (`arena_allocation_path`) or burn-bootstrap flags. Designated followers require a fresh joint offer with `follow-weights --require-ingot`.

## Static arena percentages

Multi-arena deployments without Ingot can combine multiple intake stores into one V1 vector using operator-configured integer ppm rows (`600000` = 60%):

- **Normalization**: Configured percentages are normalized by largest remainders (tie-breaking by source name) **only when their sum exceeds `1,000,000`** (for example `40/40/40` normalizes to `33.33%` each, while `20/30` stays `20/30` and sends the `50%` remainder to `burn_hotkey`).
- **Frozen terms at `b`**: Each submission locks the normalized arena percentage and `stall_bonus_ppm` effective at its finalized submission block `b`. Rows omitting `stall_bonus_ppm` default to full strength (`1,000,000`) and do not inherit an earlier row's reduced value.
- **Per-source stall isolation**: Each source's pool is the credit-weighted average of its submissions' frozen percentages with stall multiplier set to `1`, then split within that source by frozen percentage × full credit. A higher stall bonus redistributes within a source without expanding its share against another source.
- **Allocation evidence**: Multi-arena projections attach `allocation_evidence` and `rewarded_evidence_digests` to `WeightProjection`, recording `submission_score_speedups_ppm`, `submission_weights_ppm`, and (when any reduced stall bonus is active) `submission_stall_bonus_ppm`. Confirmed publication starts decay only for rewarded claims.

See [Static allocation configuration](../validator-guide/chain-loop.md#static-allocation-configuration) for setup.

## Continuity metadata

Append-only intake `metadata` keys keep reward history intact across recommissions without rewriting retained evidence:

| Metadata key | Purpose |
|---|---|
| `reward_grandfathered_runtimes` | Sorted pre-policy runtime digests retaining baseline `q = 1` scoring and legacy clocks |
| `reward_group_continuations` | Maps a recommissioned `arena_digest:incumbent_stack_digest` pair to the earlier pair it continues (chains resolve to root; cycles refused) |
| `reward_group_remeasurements` | Maps a continued pair to `{"reservation_id": ..., "speedup": "<dec>"}` re-timed on a new host; uses `max(re-timed, carried)`. Adding `"new_scale": true` (when workload/policy/stock recipe changes) replaces the carried scale with the re-timed bar alone (`> 1`, tip-crowned record holder) |
| `reward_recovered_attempt:<reservation_id>` | Append the original `qualification`, `attempt_ref` and `evidence_root` after a complete causal regrade recovers the first audited PASS lost to a validator reader error. |

Recovery applies only to an already qualified submission whose first disposition was
`NO_DECISION` from `qualification_runner` without a report. Reopen the original request
and all three stages under its original authority. Apply the same rule to every affected
submission. The reward comparison uses that first PASS for credit and subsequent bars.
The signed decisions, crown, publication clocks and past weights remain intact.

## Worked example

Assume `h = 7,200` blocks (~1 day at 12 s/block), evaluated at block `n = 8,200`:

1. **Alice** submits first at `b = d = 1,000` with `c = 1.10` (`q = 1.00`, clears `1.015×`, gap `0`, age `7,200` → decay `0.5×`):
   `credit_Alice = floor(ln(1.10) × 1.0 × 0.5 × 10^12) = 47,655,089,902`.
2. **Bob** submits at `b = d = 2,800` (gap `1,800` blocks) with `c = 1.155` (`c / q = 1.05`, clears `1.015×`, age `5,400` → decay `2^(-0.75)`):
   - Full stall (`stall_bonus_ppm = 1,000,000`, multiplier `2.0`): `credit_Bob = 58,021,610,372`.
   - Quarter stall (`stall_bonus_ppm = 250,000`, multiplier `1.25`; requires static arena allocation): `credit_Bob = 36,263,506,482`.

Reduced `stall_bonus_ppm` terms require `arena_allocation_path` (`economics.py`), which cannot be combined with Joint Ingot (`weight_offer_service.py`); Joint Ingot therefore always uses full stall (`1,000,000`):

| Mode | Stall setting | Alice | Bob | Ingot paid kings |
|---|---|---:|---:|---:|
| Standalone Goldsplit (`1,000,000 ppm`) | Full (`1,000,000`) | `450,952 ppm` (45.10%) | `549,048 ppm` (54.90%) | — |
| Static arena allocation (100% single-arena pool) | Quarter (`250,000`) | `567,873 ppm` (56.79%) | `432,127 ppm` (43.21%) | — |
| Joint Ingot (`goldsplit_ppm = 500,000`) | Full (`1,000,000`) | `225,476 ppm` (22.55%) | `274,524 ppm` (27.45%) | `500,000 ppm` (summed if same hotkey) |

Goldsplit publishes normalized validator weight ppm; actual TAO/alpha payout depends on Bittensor consensus and subnet emission.

## Operational controls and source anchors

For split-role weight publishing (`weight_offer_service` → `serve-weights` → `follow-weights`), direct `set-weights`, all-uncrowned burn bootstrap (`--burn-hotkey`, `--burn-to-subnet-owner`), and hold recovery, see [Settlement and weights](../validator-guide/settlement-and-weights.md) and the [CLI reference](cli.md).

Source: [`economics.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/economics.py), [`chain/evaluation_order.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/evaluation_order.py), [`chain/qualification_settlement.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/qualification_settlement.py), [`arena_allocation.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/arena_allocation.py), [`chain/ingot.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/ingot.py), and [`chain/weights.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/weights.py).
