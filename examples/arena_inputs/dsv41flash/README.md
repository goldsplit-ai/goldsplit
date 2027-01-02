# DeepSeek V4.1 Flash 1214 on eight B300s

These files build and serve the stock engine of the 1214 arena. It takes
[engine file entries](https://github.com/goldsplit-ai/goldsplit/blob/main/docs/miner-guide/engine-files.md),
with `arena = "dsv41flash1214-b300-node-v1"` and `target = "engine_files"` in the manifest.
A miner starts from the SGLang inside this image and the settings in `engine-config.json` and may change any of it.

The checkpoint is `deepseek-ai/DeepSeek-V4.1-Flash-1214` (revision
`1589ebaad349c28fa53ee02584ff0b48c1728522`, 510 GB). The model
is a mixture of experts. Each of its 40 decoder layers sends a token to 6 of 384 experts,
stored in FP4, and to one shared expert. Attention reads a 128-token sliding window and, from
the third layer on, 512 entries picked from a compressed cache that layers 2, 8, 14 and 20
write for the rest. Layers 1 and 14 also look up n-gram tables (Engram, 189 GiB together), and
four residual streams are mixed around every attention and expert block (mHC). The DSpark
drafter comes in the same checkpoint and proposes five tokens at a time from three layers of
128 experts. The model can read images, but the arena sends text only and leaves the vision
tower out.

The engine image is SGLang's nightly of 29 December 2026
(`lmsysorg/sglang-nightly:nightly-dev-20261229-7d214fd5`, pinned by digest in the
`Dockerfile`). SGLang is as published except for two patches. `sglang-62551.patch` is a fix SGLang
merged a few hours later. Without it an engine now and then dies while it loads its kernels, because
the garbage collector's hook looks at objects another thread is still building. `arena-cpus.patch`
puts the schedulers, the DP controller and the HTTP server on the cores that the validator names in
`GOLDSPLIT_CPU_PINS`. The build adds Goldsplit and `orjson`, and moves the image's Python packages to
where `/usr/bin/python3.12` finds them, because a lease starts that interpreter. The validator's own
build is public (27 GB), and your files have to run in it:
`docker.io/primarchlion/goldsplit-dsv41flash@sha256:9ee3edabc5a50b90747cfc410d7d502ee2c9a692b80b92c7cde7e0f5c5116c50`.
This makes one from the repository root.

```bash
build_dir=$(mktemp -d) && mkdir "$build_dir/src"
git archive HEAD | tar -x -C "$build_dir/src"
docker build -t goldsplit-dsv41flash -f examples/arena_inputs/dsv41flash/Dockerfile "$build_dir"
```

## Engine shape

A node holds one lane, because the engine takes all eight GPUs. Every GPU is a data-parallel
rank with its own requests and its own prefix cache, while the experts are spread over all eight
and run through DeepGEMM's MegaMoE. Prompts are read once every 16 decode steps, shortest first,
in passes of up to 4,096 tokens a rank (`chunked_prefill_size` counts all eight). The arena is not
TEE-shaped, since each rank holds an eighth of the Engram tables and reads the other rows over
NVLink.

Both halves of the work run under CUDA graphs. Decoding has them for up to 64 requests a rank, as
many as `max_running_requests` admits. SGLang leaves them off for this model's prompts unless asked,
and asking earned 25% more here (8x B300, 2026-12-29). Launching the kernels of a pass one by one
took about 75 ms whatever its size, so passes had to be long and far apart. A graph launches them in
one go. A pass is padded to the next of five captured sizes. `enable_encoder_swa_bounded_replay` stays
off, because inside a graph it would run the late layers for every token.

`engine-config.json` is the one place these values are written. The worker, the prompt authority
and the runtime seed all read that file. Changing stock is one edit there, followed by a new seed
and a new stock reference.

The arena's engine differs from one tuned only to serve in one way. Every sampled token is its
request's seeded pick (`GOLDSPLIT_SEEDED_SAMPLING`), and a drafted token is accepted when it is that
pick, so SGLang's block verification stays off. An arena can't seal `watchdog_timeout` either.
SGLang's default stops an engine whose pass takes longer than 300 seconds.

## What is scored

An entry is scored by what the node takes in per hour at OpenRouter's list price of $0.15 for a
million new prompt tokens, $0.003 for cached ones and $0.60 for written ones. The most it takes in
at any number of open requests counts, as long as four limits hold there
([how](https://github.com/goldsplit-ai/goldsplit/blob/main/docs/validator-guide/scoring.md#revenue-at-a-per-user-speed-speed_bar)).
The middle reply runs at 235 tok/s or more and the slowest tenth at half of that. A request waits at
most 4 seconds on average for its reply to start, and each counts by how long it was open, so one
that is left without an answer weighs the most. 99% of replies never pause for more than a second.

One boot serves coding-agent conversations at 255, 150, 90 and 54 open requests, from an empty
prefix cache each time. A turn brings 74,000 prompt tokens, 95% of them already read in the turn
before, and asks for 894 more, or 370 in the middle one. Those are the averages OpenRouter
publishes for this model. One turn in 17 opens a new conversation of about 56,000 unread tokens,
and 88% of everything the engine has to read comes in that way. When a reply ends, its place stays
empty for a random time of up to half a second before the next request leaves.

Stock holds 113 open requests and earns $117 an hour (mean of two boots, 8x B300, 2026-12-30).

| Open requests | Middle reply | Slowest tenth | Wait | Longest pause | An hour |
|---|---|---|---|---|---|
| 54 | 267 tok/s | 185 tok/s | 0.8 s | 0.25 s | $69 |
| 90 | 244 tok/s | 164 tok/s | 1.5 s | 0.36 s | $102 |
| 150 | 222 tok/s | 149 tok/s | 6.8 s | 0.43 s | $136 |
| 255 | 205 tok/s | 132 tok/s | 58 s | 0.58 s | $153 |

Its speed gives way first, and the wait would follow five requests later. These boots, scored again
with every time shortened, show what a faster engine is worth. One that does everything 13% faster
earns 1.2 times what stock does. At 50% it is 1.7 times, an engine twice as fast earns 2.35 times as
much, and one two and a half times as fast earns 2.95 times. The wait is the limit for all of them,
and reading prompts sooner is what shortens it. When decoding gets faster, try a shorter interval
between passes, because in a replay of the arena's conversations steps 10% shorter earned 13% more
with a pass every 16 steps and 27% more with one every 14.

An entry is paid when the slower of its two boots earns at least 4% more than the best paid entry
before it, or than stock while there is none. Before that, unmodified stock reads 128 replies of its
last boot, drawn from all four loads, and works out the seeded pick for every token. Stock's own
engine misses that pick about twice in a hundred tokens because kernels round, and an entry may not
miss it noticeably more often
([how](https://github.com/goldsplit-ai/goldsplit/blob/main/docs/validator-guide/fidelity.md#quality-decisions)).

## A serve.json to start from

An entry without a `serve.json` runs on these settings. One that brings its own starts from SGLang's
defaults instead, so write this file out in the entry's format first and change it from there. The
command leaves out what the validator sets itself.

```bash
python3 - <<'PY' > my_entry/serve.json
import json
config = json.load(open("examples/arena_inputs/dsv41flash/engine-config.json"))
env = {k: v for k, v in config.pop("engine_env").items() if not k.startswith("GOLDSPLIT_")}
args = {k: v for k, v in config.items() if v not in (None, False) and k not in ("random_seed", "trust_remote_code")}
print(json.dumps({"servers": [{"role": "both", "gpus": list(range(8)), "args": args, "env": env}], "router": {}}, indent=1))
PY
```

## Runtime seed

Harvest the seed in this image under `/usr/bin/python3.12`, and send the engine prompts before
sealing it. SGLang compiles DeepGEMM kernels for this model while it serves. The gate's kernel
goes by how many tokens a rank reads in one pass, the MoE's by how many all eight read together,
and the mHC kernel by both. The first pass of a new size makes every rank wait for the compile,
2 to 3 seconds for an mHC kernel (8x B300, 2026-12-29). `harvest_runtime_seed.py` seals the
caches at the engine's first healthy answer, when almost none of those sizes have been met. Send
prompts of every length a pass can hold first, on all ranks at once and then on one rank alone.
The kernels land in `deep_gemm` under `SGLANG_CACHE_DIR`. Without prompt graphs, 25 of the 126 mHC
kernels for passes of up to 8,192 tokens a rank were still missing after that, and calling
`deep_gemm.mega_mhc` once for every row count and MoE tile compiled the rest. The arena's seed
holds all 126, so an entry on this layout only waits for kernels that are its own.

The interpreter matters because FlashInfer knows its CuTe DSL kernels by the path they were
imported from. A cache made under the base image's own `python3` is thrown away and compiled
again in every lease.

This engine boots in three and a half minutes from the sealed seed. With empty caches it took 23,
before its prompts ran under graphs (8x B300, 2026-12-29). The arena waits 34 minutes for a server
to become healthy, because an entry that changes the layout compiles its own kernels again in every
boot. Two engines of four GPUs took nine minutes. A few short prompts follow, and each may take half
an hour. The four loads then have to finish within 30 minutes together, also the ones that don't set
the score, and both boots with their replays within 115.
