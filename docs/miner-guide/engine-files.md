# Engine file entries

With the `engine_files` target you enter a changed SGLang. You send the source files you edited and, if you want
your own, the launch settings to serve them with, and that can touch the scheduler, the KV cache, the sampler
loop, KV transfer, the GPU layout or the kernels. The validator doesn't compare anything inside the engine with
stock. It judges the entry by the tokens it serves.

Slots and `entry` functions belong to the other targets. You can skip [Slots, targets & ABIs](slots.md) and
[CUDA graph safety](graph-safety.md) for this one.

## The folder

```text
my_entry/
  manifest.toml
  serve.json                          # optional
  sglang/srt/managers/scheduler.py    # your copy of a file that SGLang ships
  sglang/kernels/ops/moe/my_gemm.cu   # a file of your own
```

```toml
bundle_id = "my-entry"
abi_version = "goldsplit-op-abi-v0"

[competition]
target = "engine_files"
mode = "slot"
arena = "<published-arena-id>"
```

The manifest takes no `[[ops]]` rows for this target because the paths already say what is being replaced. A file
under `sglang/` goes to the same path in the package that the arena's image installs, either over the file that is
there or as a new one. Send whole files, because nothing on the validator applies a diff. There is no way to delete
a file, although you can put an empty one in its place.

The arena's kit names its ID. The scan can't tell a wrong one, and an entry that carries it is never graded and blocks
its hotkey.

[`examples/miner_engine_files`](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_engine_files) shows
the layout and scans clean. Don't send it, with or without a `serve.json` of your own. A copy of anything under
`examples/` fails and spends the hotkey, because everything there counts as an earlier entry.

Start from the files in the arena's own image, since yours will have to run beside the rest of them. The command
below copies the installed package to `stock/sglang` without importing it.

```bash
IMAGE="<ARENA_IMAGE>"
mkdir stock
docker run --rm --network none --entrypoint /usr/bin/python3.12 "$IMAGE" -c '
import importlib.util, os, sys, tarfile
folder = importlib.util.find_spec("sglang").submodule_search_locations[0]
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
    archive.add(os.path.realpath(folder), "sglang")
' | tar -x -C stock
```

Apart from the manifest and `serve.json`, everything in the folder has to be UTF-8 text under `sglang/`. Links,
compiled code and `__pycache__` folders are refused. File and folder names begin with a letter or a digit and hold only
letters, digits, spaces and `._+@=,-[]`, although a `.py` file may begin with an underscore. A file can't take the place
of a folder in the package, or a folder that of a file, and the scan can't see that. The limits are 2,000 files, 32 MiB
for all of them together and 8 MiB for any one. There is no `rebuild.json` step for this target. If your change needs
native code, send the source and have your Python compile it when the engine starts.

## serve.json

An entry without this file runs on the arena's own settings, the ones its kit keeps in `engine-config.json`. If you
do send one, none of the arena's settings apply any more, and whatever you leave out falls back to SGLang's own
default. It is safest to start from the arena's whole list, which the command in its kit's README writes out in this
format. A copy of `engine-config.json` by hand stops the server at boot, because SGLang has no
`--no-disable-custom-all-reduce`.

```json
{
  "servers": [
    {
      "role": "prefill",
      "gpus": [0, 1, 2, 3],
      "args": {"tp_size": 4, "attn_dp_size": 4, "chunked_prefill_size": 32768,
               "kv_events_config": {"publisher": "zmq", "endpoint": "tcp://*:10450", "topic": "kv"}},
      "env": {"MC_INTRANODE_NVLINK": "true", "SGLANG_CUSTOM_MEM_POOL": "INTRA_NODE_NVLINK"}
    },
    {
      "role": "decode",
      "gpus": [4, 5, 6, 7],
      "args": {"tp_size": 4, "attn_dp_size": 4, "max_running_requests": 512},
      "env": {"MC_INTRANODE_NVLINK": "true", "SGLANG_CUSTOM_MEM_POOL": "INTRA_NODE_NVLINK"}
    }
  ],
  "router": {"policy": "cache_aware"}
}
```

All of these fields have to be there, but `args`, `env` and `router` may be `{}`. You can run one `both` server or
several of them side by side, or split the work between at least one `prefill` server and at least one `decode`
server. Once there is more than one server, the image's
[`sgl-router`](https://github.com/sgl-project/sglang/tree/main/sgl-router) stands in front and takes its launch
arguments from `router`. A single server runs without it, and `router` then has to be `{}`. GPUs are numbered from 0
within the arena's lane, and each can be given to one server only.

With the two variables in `env` a split hands its cache from GPU to GPU inside the entry's container. A single lost
cache still fails the entry. Two readers and a writer on SGLang's nightly of 2026-12-29 answered all but two of 2,287
requests in a rehearsal of the 1214 arena. Those two came in the burst that starts a load, their cache never reached
the writer, and after three minutes of silence the router closed their streams (8x B300, 2026-12-30).

The router doesn't know which turns belong together. By default it sends a request wherever the load is lowest, and
the next turn of a conversation lands on a rank that has to read it all again. With `cache_aware` it follows the
prefix, but it only sees the prefixes that the servers report, so give every server that reads prompts a
`kv_events_config` as in the example. Server `i` owns the 500 ports from `10000 + 500 * i`. SGLang and the launcher
take theirs from the first 450 of them, so put your own above that. The events use one port per rank.

`args` holds SGLang's launch flags with underscores for the dashes. `--chunked-prefill-size` becomes
`chunked_prefill_size`, for example. Write `true` to turn a switch on and leave it out to keep it off, because
`false` is passed as `--no-...` and SGLang only has that form for a handful of switches. A list gives one flag
several values and an object is passed on as JSON. The values in `env` have to be strings.

A few names are closed because the validator sets them. In `args` and `router` these are the model and tokenizer
paths, the revision, the load format, `trust_remote_code`, the random seed, the drafter's path, the host and port,
the API keys and the served model name. In `env` they are `LD_PRELOAD`, `LD_LIBRARY_PATH`, `LD_AUDIT`, `PYTHONPATH`,
`PYTHONHOME`, `PYTHONSTARTUP`, `CUDA_VISIBLE_DEVICES` and anything that starts with `GOLDSPLIT_`. Every other name
gets through unchecked, since a changed file could set the same thing anyway, and a flag that this build of SGLang
doesn't have stops the server at boot. The launcher hands out the ports the servers use among themselves, reads
`disaggregation_mode` from `role`, and gives the router its model, its tokenizer and your servers. Values you give for
those are replaced.

## Check it at home

```bash
python -m goldsplit.cli scan my_entry
python -m goldsplit.cli verify my_entry
```

Both commands do the same thing for this target. They read the folder the way the validator's intake will, then
print what it holds or the first thing that is wrong with it. Nothing gets imported. A mistake in your Python will
pass here and only show when the server starts. The scan doesn't know the size of your arena's lane either. It takes
GPU numbers up to 7 even if the lane has fewer.

`goldsplit check` compares slots with stock and refuses this target. If you have the GPUs, lay your `sglang/` over the
copy you took from the image and start the merged folder the way the validator does, with the arena's command on
[GPU setup](../dev/gpu-setup.md#arena-kit-workflow). Each server sees its own GPUs from 0 up, so leave `base_gpu_id` out.

## How the validator runs it

Your files are laid over the validator's own copy of the image's package, and the result is mounted read-only at
the path where the image installs SGLang. Stock is served the same way with nothing laid over it. Your servers get
a container with all of the lane's GPUs, the model and no network. It has 1 TiB of memory without swap, 96 CPUs,
128 GiB of `/dev/shm`, 16 GiB of `/tmp` and 64 GiB in `/goldsplit/runtime-cache`, where `HOME` and the kernel caches are.
It runs as user 65534, so put what you compile in one of the last two.

Some machines have a few cores that run twice as fast as the others, and a scheduler on a slow one holds its GPU up. The
validator times the cores and names some fast ones in `GOLDSPLIT_CPU_PINS`, as JSON. `schedulers` is a vCPU for every GPU
of the lane, in order, and `engines` is a pair for stock's DP controller and HTTP server. Nothing enforces them. If the
arena's kit says that stock uses them, its code is in the files you start from, so keep those lines when you replace one.

Requests come over HTTP from a second container that holds none of your files. They are `POST /generate` with
`stream: true`, `input_ids`, and `sampling_params` of `temperature` 1, `max_new_tokens`, `ignore_eos: true` and
`sampling_seed`. The short warm-up that opens every boot sends `text` with `stream: false` and wants one JSON answer whose
`meta_info` has the right `prompt_tokens`, so keep the tokenizer. A single server with several attention ranks is told
which one to use in `routed_dp_rank`. Answer as SGLang does, with `data:` lines whose `output_ids` hold the whole reply so
far and whose `meta_info` has `completion_tokens` and `finish_reason`, and with `data: [DONE]` at the end. Every server
also gets `POST /flush_cache` before each load and has to answer 200.

Stock has already done all of this on the same GPUs. The entry fails if a server or the router exits or isn't healthy in
time, if a server says nothing for 15 minutes, or if the replay runs over the time the arena gives it. It also fails if
an answer is an HTTP error, breaks off, changes a token it has sent or has the wrong number of tokens.

Every boot starts from the same cache of compiled kernels, the ones stock needed. Whatever else your engine wants has to
compile again each time, some of it only when the first prompt of a new size comes in, and that prompt is on the clock.
If you change shapes or the GPU layout, have your server send itself prompts of every size before `/health` answers 200.
Send them with `temperature` 0, or with `temperature` 1 and a `sampling_seed`, because any other request stops an engine
with seeded sampling. The arena's kit says how long a boot may take.

Every request has a seed of its own, and each token you serve has to be the one with the highest logit after that
seed's noise is added. You can draft more tokens than stock does, fewer or none at all, because the draft doesn't
change which token that is. For stock's own code the validator puts this rule into SGLang's sampling files as they
load (`SEEDED_MODULES` in
[`seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py)). They cover decoding without
drafts and with DSpark, whose accept step has to stay outside the verify graph. Under any other `speculative_algorithm`
SGLang accepts drafts by a rule of its own, and an entry that uses one has to change that step. The validator doesn't
touch any of these files that you have replaced, and your version then has to make the same pick by itself. Its code is in
[`sglang_seeded.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_seeded.py).

## Copies and review

An entry is a copy if its files match an earlier one from another hotkey, whatever its `serve.json` says. Your own
entries from other hotkeys count too, and so do the ones that failed. If only `serve.json` was wrong the first time, a
second try needs a change in the files as well. Only when an entry has no files are its settings compared. Rewording
comments and docstrings, or moving whitespace around, in Python and CUDA sources doesn't make it a different entry.
Changing the code in a winner's files does, and so does adding files of your own to them.

Some arenas have an operator review the source before an entry first runs. For this target the review can fail an
entry with `drops_experts_or_layers` if it serves fewer of the model's experts or layers than stock does, even when
its answers pass the quality check. It can fail one with `games_the_measurement`, for code that is faster only where
the validator measures, such as code that recognizes the validator's prompts or its timing. The third reason is
`repackaged_upstream_pr`, for an entry that only switches on or carries over what upstream SGLang already offers.

Once the folder scans clean, [submit it](submitting.md) like any other bundle.
