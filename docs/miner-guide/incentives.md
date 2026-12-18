# How miners earn rewards

Goldsplit does not reward the act of uploading a kernel. It rewards a measured
improvement that passes complete qualification and settlement. There is no TAO
submission fee: GPU evaluation is funded via Gamma, and intake enforces a
per-hotkey anti-spam limit of one evaluated submission per registered hotkey
(infrastructure faults do not spend the hotkey). See
[Submitting](submitting.md#step-by-step-commands).

!!! tip "The 30-second answer"
    You submit one optimization for a target in a validator-published evaluation
    arena. The validator compares it with that arena's exact evaluation incumbent
    on the registered workload and checks that it remains within the required
    behavior and quality limits. If the same optimization passes one complete audited
    qualification attempt and beats the best earlier rewarded PASS against the same
    arena and incumbent by the required margin, its retained contribution earns V1
    credit. Settlement may also name it the new **crown** for that target.

    The active policy determines how that claim contributes to validator weights.
    A separate publisher later combines all eligible claims into a weight vector and
    confirms that vector on-chain. Merely submitting code or reporting a local
    benchmark earns nothing.

## Why participate?

The opportunity is simple: make one published part of the validator's inference
workload faster. If the improvement passes full qualification, your
miner hotkey—the Bittensor identity used to submit—can receive a share of that
validator's on-chain weight. Bittensor uses network weights to determine token
emissions.

Goldsplit is designed so that a participant can contribute one valuable part of an
inference engine rather than build or operate the whole system. The validator
supplies the model, workload, current stack, reference behavior, and measurement
environment. The miner focuses on one published optimization target.

The value proposition has three parts:

- **Results, not promises.** Reward eligibility follows an end-to-end improvement
  measured by the validator with retained speed and correctness evidence. It does not depend on a
  self-reported benchmark or how large the submission is.
- **One focused improvement.** A miner can improve the model's modules
  (`forward_pass`) or the scheduler's prefix cache (`prefix_cache`) against the
  manually commissioned incumbent. A crown leaves that comparison baseline
  unchanged until the operator replaces it.
- **Verifiable credit.** The chain records which hotkey submitted each exact
  bundle and when. Qualification, settlement, and the reward claim retain that
  identity, creating an auditable record of the measured contribution.

This is an opportunity, not a guaranteed payout. It is economically sensible
only when your expected share under the operator's active policy justifies your
development and compute costs. A failed or unqualified proposal has
no reward claim, and an unconfirmed weight publication does not realize a
projection on-chain.

## From proposal to possible emission

```text
submit -> pass one complete audited qualification -> beat the best earlier rewarded PASS by the margin
       -> V1 credit -> validator publishes confirmed weights -> network determines emission
```

The stages have different meanings:

| Stage | What it establishes | Reward status |
|---|---|---|
| Finalized reveal accepted into intake | Exact proposal identity, miner hotkey, and finalized arrival order | No reward |
| Complete qualification `PASS` / `qualified` | Speed, graph, audit, and pristine quality gates passed | The distinct retained contribution earns V1 credit if it beats the best earlier rewarded PASS in its reward group by the margin |
| Crown settled | Settlement selected the proposal and recorded its crown and standing claim together | Its retained PASS credit continues |
| Weight publication confirmed | The intended recipients and weight values were read back from finalized chain state within the verifier tolerance | Goldsplit's projection is realized; token income remains network-dependent |
| Crown retired | The standing claim is no longer active | Its retained PASS credit continues to decay under V1 |
| Active claimant is absent from the metagraph | The claim stays active; that tick's allocated share cannot be paid to the miner | That family's ppm is burned to the validator hotkey; other families keep their ppm |
| Evidence cannot reopen | Reward authority cannot be projected safely | Publication is held; the missing share is not redistributed |

Settlement rechecks the evidence and selects a crown among competing proposals
for the same or overlapping work. V1 credit includes every distinct retained
qualified contribution that beats the best earlier rewarded PASS in its reward
group by the margin, including one that does not become the crown. A reward group
is one arena and one incumbent stack, so kernel and cache PASSes against the same
baseline compete with each other. Bundles committed before a baseline's first crown
still run against it; later ones are returned until a new baseline is commissioned.

The speedup used for settlement is the policy-24/25 revenue-rate point estimate:

```text
settled speedup = candidate revenue rate per span second
                  / retained stock reference revenue rate per span second
```

Qualification passes only when the one-sided lower bound on that speedup exceeds 1
and all decode, TTFT, ITL, and service-attainment gates hold, while credit uses
the point estimate rather than the lower bound.

## What “validator weight” means

Settlement records who earned credit. A separate publisher calculates how the
validator should divide its weight among all eligible hotkeys and submits that
division on-chain.

That confirmed vector is Goldsplit's economic output, not a fixed cash or token
prize. Bittensor combines it with the weights and stake of other active validators
at the subnet's epoch. Network consensus, clipping, subnet emission, and the
validator's realized influence determine the final miner emission. A Goldsplit
claim therefore does **not** promise a fixed amount of TAO, alpha, fiat value, or
even a fixed percentage of subnet emission.

The terms mean:

- a **claim** is the validator's record that a hotkey earned credit for an
  accepted improvement;
- a **projection** is the calculation that divides this validator's weight among
  eligible hotkeys;
- a **confirmed publication** means the intended recipients and weights were read
  back from finalized chain state within the verifier tolerance; and
- **realized emission** is the token amount the wider network ultimately
  allocates.

### Why this page does not quote an alpha amount

A Goldsplit weight share is one validator's intended allocation. It is not the
miner's final Bittensor incentive share. At an epoch, Bittensor filters active
permitted validators, weights their rows by stake, computes consensus, clips
outlying weights, and only then derives each miner's incentive. The miner's alpha
also depends on how much alpha is available to miners in that particular epoch.

That means a statement such as “this Goldsplit claim has 10% of one validator's
weight” is not enough to calculate “this miner receives 10% of alpha.” A defensible
alpha estimate needs a specific live subnet and epoch, its accumulated alpha,
tempo and halving state, the complete active validator stake-and-weight matrix,
the subnet's consensus parameters, and the resulting miner incentive. Those
inputs can change until the epoch runs.

This page therefore gives no numeric alpha example. An honest example is a
historical calculation from one exact finalized chain state, not a conversion from
local speedup alone. See Bittensor's official
[emissions and Yuma Consensus explanation](https://www.bittensor.com/docs/concepts/emissions).

## Active reward policy

The operator announces the active standing-reward policy, including its exact
digest, chain scope, arena, target catalog, and publication cadence.

Each distinct retained audited PASS that beats the best earlier rewarded PASS in
its reward group by the required margin earns credit based on its accepted
improvement. Credit decays after confirmed publication and is allocated
alongside other eligible claims. A crown is not required for each earning
contribution.

## How V1 standing rewards work

V1 is relative rather than fixed:

1. A distinct contribution with a complete audited PASS earns V1 credit when it
   beats the best earlier rewarded PASS on the same arena and commissioned baseline by
   at least the configured reward margin (1.5%); the first PASS must beat stock by the
   same margin. An unpaid result does not raise the next miner's hurdle.
   Finalized queue order determines precedence; completion order does not.
2. The claim's starting credit uses its settled speedup divided by that
   best preceding speedup. The first PASS uses a denominator of one.
3. New credit starts decaying after its first qualifying confirmed weight
   publication. Finalized submission time determines the waiting bonus and
   applicable arena terms. Retained historical decay clocks stay unchanged.
4. The projector reopens every live claim, aggregates credit by miner hotkey,
   and normalizes all eligible credit into one 1,000,000-part weight vector.
5. A separate signer journals, submits, reads back, and confirms that vector.
6. A later crown can retire the previous standing claim, but the earlier retained
   PASS continues earning decaying credit.

For example, an earlier PASS at `1.10×` baseline and a later PASS at `1.12×`
produce a scoring speedup of `1.12 / 1.10 = 1.018181…×`, or about **1.82%**
improvement. Policy v1.7 uses this ratio in the logarithmic credit formula, floored to parts
per million, rather than the later submission's full 12% baseline gain.
Both the Winners table and submission details show the baseline comparison and
queue-relative gain, with the earlier reservation identified. Qualification
records, claim identities, and existing publication decay clocks remain intact.
Explicitly grandfathered pre-policy runtime generations keep their original
baseline-based scoring. Comparisons never cross arena or baseline identities.

### Arena percentages and the reduced waiting bonus

When static arena allocation is enabled, the operator announces arena percentages
and a future submission cutoff for each settings change. Old submissions retain
their recorded terms. New winners can still change everyone's actual payout share.

The waiting bonus rewards a win after a gap without improvement in its arena.
The quarter-strength rule reduces the **extra bonus**, while keeping improvement
scoring and decay unchanged. For a 7200-block gap, the starting-score multiplier
is 1.5 instead of 3. This gap is one day only if blocks take 12 seconds.
The bonus affects how rewards are divided inside the arena, not its emission pool.

Submissions before the announced cutoff keep their older bonus even if they
qualify later. Check the operator's active allocation history: an omitted
`stall_bonus_ppm` means the full older bonus, and `250000` selects quarter
strength. Repository support does not mean this rule is already activated.

An invalid target set or missing evidence prevents the complete projection. An
active claimant absent from the metagraph does not: that family's allocated
share is burned to the validator hotkey for the tick, and other families keep
the ppm they would have received. Submission or readback failure leaves
publication pending or held.

### A simplified V1 example

Suppose a candidate records a complete audited PASS with a settled speedup of
`1.034x`: the candidate's API-priced revenue rate over the sealed workload is
1.034 times the retained stock reference's. If it is the first PASS against
that baseline, it is eligible and settlement uses `1.034x`.

Under V1, the `3.4%` marginal improvement becomes the input to the claim's
standing-credit calculation. It does **not** mean the miner receives 3.4% of
tokens or alpha. The final Goldsplit weight share depends on that claim's age,
every other live standing claim, claimant eligibility,
and successful publication. If a later accepted contribution replaces this
crown, its retained PASS credit continues to decay.

The exact integer formula, flooring order, failure rules, and operator commands
are in [Emissions policy](../reference/emissions-policy.md#legacy-v1).

## What actually determines a miner's reward?

At minimum:

- the exact policy and parameters announced for the deployment;
- the settled speedup from complete accepted qualification;
- whether a distinct complete audited PASS has been retained and beats the best
  earlier rewarded PASS in its reward group by the margin;
- the proposal's finalized block, frozen arena percentage and waiting-bonus rule;
- its confirmed decay-start block and retained decay adjustments;
- other live standing claims;
- whether the claimant hotkey remains eligible in the bound metagraph, or that
  tick's allocated share is burned to the validator;
- whether the validator publishes and confirms the calculated vector; and
- Bittensor's consensus, subnet emission, and chain mechanics after publication.

This is why a local speedup cannot be converted honestly into a token estimate
by itself.

## Check this before spending money

Before renting GPUs or submitting, obtain the operator's current announcement
and verify:

- network and netuid;
- active arena and target catalog;
- eligible targets and current evaluation stack;
- active incentive generation and exact policy digest;
- policy parameters and weight-publication cadence;
- claimant-registration requirements; and
- the status or receipt surface used after reveal.

If those facts are missing, there is no defensible payout estimate. Repository
support for a policy is not evidence that a particular deployment has activated
it, announced matching policy authority, or produced confirmed publication
evidence.

## What about unregistered work?

There is no discovery lane. A cross-cutting idea that does not fit a registered
target is not a valid submission; registering a new target is a reviewed
validator-side change.

## Read the exact rules

This page explains the participant-facing mechanism. The normative arithmetic
and operational boundaries live in:

- [Emissions policy](../reference/emissions-policy.md) — exact standing-reward formulas;
- [Settlement and weights](../validator-guide/settlement-and-weights.md) — validator
  settlement, signing, publication, and recovery;
