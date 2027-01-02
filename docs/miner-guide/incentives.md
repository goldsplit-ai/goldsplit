# How miners earn rewards

Miners earn validator weight by passing full qualification and beating the best
prior rewarded speedup in their arena by at least **1.5%**. Submitting a bundle
has no TAO fee; intake enforces **one evaluated submission per registered
hotkey**, and infrastructure `NO_DECISION` outcomes do not spend your hotkey.
Validators publish weights either standalone for Goldsplit, across static
multi-arena pools, or as a **Joint Ingot** offer sharing weight with **Ingot**
(a companion Bittensor competition).

```mermaid
flowchart LR
    S["Submit<br/>encrypted .sealed"] --> P["Speed (Policy 24/25)<br/>2 boots · slower boot wins<br/>and ≥ 1.015× prior best"]
    P --> A["Audit Role A<br/>eager · 0 violations<br/>and KV byte check"]
    A --> T["Pristine T<br/>teacher NLL & entropy"]
    T --> C["Credit (v1.7)<br/>ln(c/q) × stall × decay"]
    C --> W["Weight Offer (1M ppm)<br/>standalone, static, or Ingot"]
```

## Qualification and eligibility

Qualification grades each bundle on its slower candidate boot (`c`, the Policy
24/25 revenue-rate or Qwen4 streamed-output point estimate against the retained
stock reference). To earn credit, a proposal must pass speed, eager Audit Role A,
and Pristine T quality, **and** clear the marginal reward bar:

- **1.5% marginal bar (`c >= 1.015 * q`), unless the arena's page names another:** `q` is `1.0` for the first rewarded
  PASS in a reward group (`arena` + incumbent stack) or the highest settled
  speedup `c` among earlier rewarded PASSes in that group.
- **Finalized arrival order:** On-chain finalized submission order sets
  precedence, not evaluation completion order.
- **Non-earning PASSes do not raise `q`:** A PASS that beats stock (`> 1.0`) but
  falls short of `1.015 * q` earns no credit and leaves the bar unchanged for
  later miners.
- **Credit persists past crown turnover:** Becoming a crown is not required to
  earn credit, and a later crown does not cancel an earlier rewarded PASS's
  decaying credit.

| Stage | What it establishes | Weight impact |
|---|---|---|
| Finalized reveal accepted | Bundle identity, miner hotkey, and arrival order | None |
| Complete audited `PASS` (`qualified`) | Speed, graph capture, Audit A, and Pristine T passed | Earns v1.7 credit if `c >= 1.015 * q` |
| Weight publication confirmed | Finalized chain weights match projected offer | Starts decay clock (`d`); realizes validator weight |
| Later crown settled | New leader recorded in settlement | Earlier rewarded PASS keeps decaying credit |
| Absent claimant at tick | Hotkey deregistered from active metagraph | Share routes to `validator_hotkey` (standalone) or `burn_hotkey` (Joint Ingot) |

## Credit formula (v1.7)

Policy `goldsplit.emissions.v1.7` scores each earning PASS on its **marginal
gain** `c / q`, multiplied by a stall (waiting) bonus and half-life decay:

```text
s      = floor((c / q) * 1_000_000) / 1_000_000
stall  = 1 + (stall_bonus_ppm / 1_000_000) * sqrt((b - p) / 1800)
decay  = 2 ^ (-(n - d) / h)
credit = floor(ln(s) * stall * decay * 10^12)
```

| Symbol | Meaning |
|---|---|
| `c`, `q` | Settled slower-boot speedup `c` and best preceding rewarded speedup `q` (`1.0` if first). |
| `b`, `p` | Finalized submission block `b` and preceding earning PASS block `p` in the arena (`p = b` for the first winner). |
| `n`, `d`, `h` | Current block `n`, decay-start block `d` (held at `decay = 1` until first confirmed weight publication, including `block_inclusion` confirmations), and `half_life_blocks` `h`. |
| `stall_bonus_ppm` | Bonus strength frozen at `b`: `1,000,000` (full, always used in standalone and Joint Ingot) or a reduced value such as `250,000` (quarter-strength, available only under static arena allocation; e.g., a 7,200-block gap gives `1.5×` instead of `3.0×`). |

## Worked example: Alice and Bob

Assume `h = 7,200` blocks (~1 day at 12 s/block) and weights are computed at
block `n = 8,200`:

1. **Alice** submits first at `b = 1,000` (confirmed `d = 1,000`) and passes
   with `c = 1.10x` over stock (`q = 1.00`, clears `1.015x`). With gap `0`
   (`stall = 1.0`) and age `7,200` (`decay = 0.5`):
   - `credit_Alice = floor(ln(1.10) * 1.0 * 0.5 * 10^12) = 47,655,089,902`
2. **Bob** submits at `b = 2,800` (gap `1,800` blocks after Alice; confirmed
   `d = 2,800`) and passes with `c = 1.155x` over stock. His relative speedup is
   `c / q = 1.155 / 1.10 = 1.05x` (clears `1.015x`; Bob is scored on `+5%`, not
   `+15.5%`), with age `5,400` (`decay = 2^(-0.75) ≈ 0.5946`):
   - **Full stall (`1,000,000 ppm`):** `stall = 1 + 1.0 * sqrt(1800 / 1800) = 2.0`
     -> `credit_Bob = 58,021,610,372`
   - **Quarter stall (`250,000 ppm`, static arena allocation):** `stall = 1 + 0.25 * 1.0 = 1.25`
     -> `credit_Bob = 36,263,506,482`

Exact largest-remainder weight offers verified against
[`goldsplit/economics.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/economics.py)
and [`goldsplit/chain/ingot.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/chain/ingot.py):

| Offer mode | Stall setting | Alice weight | Bob weight | Other pool |
|---|---|---|---|---|
| **Standalone Goldsplit** (`1,000,000 ppm`) | Full (`1,000,000`) | **450,952 ppm** (45.10%) | **549,048 ppm** (54.90%) | — |
| **Static arena allocation** (100% single-arena pool, `stall_bonus_ppm = 250,000`) | Quarter (`250,000`) | **567,873 ppm** (56.79%) | **432,127 ppm** (43.21%) | — |
| **Joint Ingot** (`goldsplit_ppm = 500,000`, full stall) | Full (`1,000,000`) | **225,476 ppm** (22.55%) | **274,524 ppm** (27.45%) | Ingot paid kings split **500,000 ppm** |

Reduced `stall_bonus_ppm` values require static arena allocation (`arena_allocation_path`),
which cannot be combined with Joint Ingot; Joint Ingot offers always run at full stall
(`1,000,000`).

## Weight pools: standalone, multi-arena, and Joint Ingot

The validator publishes one `1,000,000`-ppm weight vector per tick under one of
three operator-announced pool modes:

- **Standalone Goldsplit:** All active claims aggregate by hotkey and normalize
  to `1,000,000 ppm`. If an active claimant leaves the metagraph, that tick's
  share routes to `validator_hotkey` rather than inflating other claims.
- **Static multi-arena:** The operator freezes per-arena integer ppm ceilings at
  `b`; stall bonuses redistribute only inside each arena's pool, and unassigned
  capacity burns to `burn_hotkey`. Mutually exclusive with Joint Ingot.
- **Joint Ingot offer:** Shares `1,000,000 ppm` with **Ingot** (the companion
  Bittensor competition) by splitting between Ingot's paid winners (*paid
  kings*, receiving `1,000,000 - goldsplit_ppm`) and Goldsplit (`goldsplit_ppm`).
  Before `activation_block` or before a registered non-burn Goldsplit earner
  exists, Ingot gets `1,000,000 ppm` and Goldsplit gets `0`; once activated, the
  split latches in store metadata.
- **Joint Ingot hotkey summing & burn:** A hotkey holding both an Ingot king and
  a Goldsplit claim receives the sum of both ppm shares. Absent or
  validator-owned Goldsplit claimants burn to `burn_hotkey`.

!!! note "Validator weight ppm is not a fixed TAO or alpha payout"
    Goldsplit outputs one validator's normalized weight vector (`1,000,000 ppm`).
    Realized token income depends on Bittensor stake-weighted Yuma Consensus and
    subnet emissions ([Bittensor emissions docs](https://www.bittensor.com/docs/concepts/emissions)).

## Before spending GPU compute

Confirm the operator's active announcement for:

1. Target network, `netuid`, active `arena`, and open targets in the catalog.
2. Active emissions policy digest, `half_life_blocks`, and `stall_bonus_ppm`.
3. Pool mode (standalone, static multi-arena percentages, or Joint Ingot
   `goldsplit_ppm` and `activation_block`) and metagraph registration rules.

## Read the exact rules

- [Emissions policy](../reference/emissions-policy.md) — exact integer rounding,
  flooring order, and continuity rules.
- [Settlement and weights](../validator-guide/settlement-and-weights.md#joint-ingot-offers)
  — validator settlement, Joint Ingot offers, and publication confirmation.
- [Submit on-chain](submitting.md) — hotkey registration, packaging, and chain
  submission commands.
