# Kimi K3.1 Pro development check inputs

Use these inputs with the `moonshotai/Kimi-K3.1-Pro` checkpoint (revision
`80aff651e9b2d2f5b9f70f92a0a7a77054418e16`) on B300 GPUs. The model is a mixture of
experts with 2.78T parameters and 104B active: 93 decoder layers, 69 of them Kimi Delta
Attention (a recurrent state per request) and 24 Gated DSA (sparse MLA). Each token routes
to 16 of 896 experts, stored in MXFP4; the rest of the model is BF16. The checkpoint is
1.56 TB and needs its own code (`trust_remote_code`). The arena sends text only.

The DSpark draft `Inferact/Kimi-K3.1-Pro-DSpark` sits in the checkpoint directory as
`Kimi-K3.1-Pro-DSpark/`, so the model receipt and its content digest cover its bytes and
the engine reads it under the one read-only model mount.

The engine image is vLLM's Kimi K3.1 build (`vllm/vllm-openai:kimi-k31-cbadf19`), used
unmodified, with goldsplit installed into the image's system interpreter.
`GOLDSPLIT_ENGINE_BACKEND=vllm` selects the vLLM backend inside the worker.

## Engine shape

The weights fill about 70% of every GPU of an 8x B300 node, so one engine owns all eight
GPUs and the node holds one lane. `engine-config.json` follows vLLM's
`b300_agentx_ep` recipe at its 48-request server point:

- attention TP8 with decode context parallelism 8 (all-to-all), routed experts on
  expert parallelism 8 through MegaMoE;
- the low-latency decode backend on full decode CUDA graphs, captured at 5 to 240 rows
  in steps of 5 (one token plus four draft tokens per request, 48 requests);
- prefill admitted every 16 engine steps, not the recipe's 8 (9.7% faster per user at
  equal load, idle greedy outputs identical; 8x B300, 2026-12-11), 16,384-token batches;
- FP8 KV cache, MXFP4 indexer cache, FP32 recurrent state with ReplaySSM decode;
- prefix caching, and a host KV tier of 150 GB per rank (1.2 TB pinned host memory);
- 97% of device memory for weights and cache, 48 running requests;
- the served sampling defaults (temperature 1.0, top-p 0.95), as the stock server's
  generation-config override applies them;
- on top of the recipe, the image's own value-preserving switches it leaves off for a
  unified engine: the split KDA decode kernel, the fused prefill shared-expert GEMM, the
  fused MLA output gate, the fused drafter activation, scorer-first indexer launches,
  the side-stream priority, the fast stream lookup, huge pages for the host tier, text
  only (no vision tower, 6.7% more KV), and each rank loading only its own experts.
  Idle greedy outputs matched the recipe boot byte for byte; over a 4,060-turn pass the
  node rate was unchanged (1,351 against 1,354 output tok/s; 8x B300, 2026-12-10).

## Replay contract

The commissioned load is 24 sessions in flight over 64 resident sessions
(`replay_load: [24]`, `load_sessions: {"24": 64}`), one scored window, with the
recorded-pause order and load, a cache flush before the load, generated tokens fed
into the next turn, and quality drawn from the load (speed policy 24). Below the
server's 48 slots the in-flight count can rise with the trace's bursts without
queueing in the engine. The replay samples at temperature 1 with the served top-p.
The engine environment seals `GOLDSPLIT_SEEDED_SAMPLING=1`: every sampled token, under
DSpark too, is the request's seeded pick over the top-p nucleus
(`goldsplit.integrations.vllm_seeded`), and Pristine T reports that pick, so the quality
calibration seals `pick_mismatch` (the commission refuses the switch without it) and may
seal `pick_excess`. Work is valued at $2, $0.20 cached and $10 per million input, cached-input
and output tokens.

Every reply runs to a sealed length (`ignore_eos`): the shortest of the recorded reply
and three natural-stop passes on this engine, at least 16 tokens. Reply lengths do not
repeat between passes, even under one request seed (34% of turns did). The rule halves
the mean reply (180 tokens against 367 at a natural stop) and leaves 14% of the output
in turns of 1,000 tokens or more against 45%, so long replies are under-weighted
(8x B300, 2026-12-10).

Quality is the teacher's verdict on 64 prompts of about 160 graded tokens each. Limits
fit to pass a stock lifetime in 99% of panels resolve an MLP output scaled by 1.5 and
not one scaled by 1.08, which fails 7% of panels (pilot rows of one teacher boot,
2026-12-11). The eager audit compares every bundle call with stock.

The host tier is pinned inside the lifetime's container memory, so the node's
`lifetime_memory_gib` covers it.

A cold stock boot took 20 minutes on 8x B300: 137 s of weights, 12 minutes of CuTe DSL
compiles for the specialized decode, 31 s of graph capture and about 100 s to pin the host
tier. The runtime seed carries those compiles (`goldsplit.integrations.cute_seed`), so harvest
it with this exact engine config: the kernels are specialized to its KV pool.

## Development check

`goldsplit check` runs on this vLLM image via `VllmEngineAdapter` with `engine-config.json` and
`development-requests.json` (mount `/goldsplit/input/model`, this folder, bundles, and a fresh
output dir). The development requests are three batches, each greedy for 48 tokens:

- four 8.3K-token prompts sharing a 7.96K-token prefix (this repository's documentation,
  tokenized with Kimi's tokenizer);
- the same four extended by 200 tokens, so they hit the prefix cache;
- eight prompts of about 480 tokens.

Build the qualification image from the repository root:

```bash
build_dir=$(mktemp -d)
mkdir "$build_dir/src"
git archive HEAD | tar -x -C "$build_dir/src"
docker build -t goldsplit-kimik31pro -f examples/arena_inputs/kimik31pro/Dockerfile "$build_dir"
```
