---
hide:
  - toc
---

<div class="goldsplit-hero" markdown>
<div class="goldsplit-eyebrow">vLLM &amp; SGLang · Isolated GPU Evaluation · On-Chain Rewards</div>

# Optimize inference with Goldsplit

Goldsplit measures how much your code speeds up **SGLang** or **vLLM** without making
the replies worse. The next arena opens on Monday, 4 January 2027. It serves DeepSeek
V4.1 Flash 1214 on eight B300s, and you may change the whole engine. Results are on the
[arena dashboard](https://dash.goldsplit.ai/).

<div class="goldsplit-actions" markdown>
[Enter the 1214 arena](miner-guide/engine-files.md){ .md-button .md-button--primary }
[How rewards work](miner-guide/incentives.md){ .md-button }
[Operate a validator](validator-guide/overview.md){ .md-button }
[Architecture](architecture/product-model.md){ .md-button }
</div>
</div>

## How Goldsplit works

Miners earn validator weight for measured speedups, not self-reported
benchmarks. A submission earns credit when one complete audited qualification
passes and beats the best prior rewarded PASS for that arena and incumbent by
the required margin. [See how rewards work →](miner-guide/incentives.md)

<div class="grid cards" markdown>

-   **Miner SDK & Slots**

    ---

    Target model nodes, prefix caches, and schedulers in PyTorch, Triton, CuTeDSL, or CUDA, then verify locally with `scan`, `verify`, and `check`.

    [Miner guide →](miner-guide/overview.md)

-   **Evaluation Pipeline**

    ---

    Replays one target delta in an isolated GPU container against a retained baseline, eager audit, and candidate-free quality reference.

    [Evaluation pipeline →](architecture/pipeline.md)

-   **Subnet & Weights**

    ---

    Orders encrypted timelock submissions, retains evidence, settles crowns, and publishes validator weights.

    [Finalized intake loop →](validator-guide/chain-loop.md)

</div>

Economic identity is scoped to one registered target so proposals compose without copying prior work, while integration and serving releases stay separate authorities outside this repository — see [Core concepts](get-started/concepts.md) and the [product model](architecture/product-model.md).

## Choose your path

| Goal | Start here |
|---|---|
| Change the whole engine for DeepSeek V4.1 Flash 1214 on 8×B300 | [Engine file entries](miner-guide/engine-files.md) |
| Write a PyTorch, Triton, CuTeDSL, or CUDA bundle | [Miner guide](miner-guide/overview.md) |
| Run the 5-minute CPU setup and local checks | [Local quickstart](get-started/quickstart.md) |
| Learn slots, targets, encryption, and qualification | [Core concepts](get-started/concepts.md) |
| Deploy intake, arena providers, and workers | [Validator guide](validator-guide/overview.md) |
| Audit isolation, evidence, and trust boundaries | [Threat model](security/threat-model.md) |
