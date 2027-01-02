# Engine file lifetimes

An [`engine_files` entry](../miner-guide/engine-files.md) brings its own copy of SGLang, and a timed boot of it takes
two containers where every other target takes one. The servers run in the first, with the lane's GPUs and the entry's
files. The validator's worker runs in the second and sends them the replay over loopback HTTP. It has no GPU and none
of the entry's files, because the turns still to come and their seeds have to stay in a process that the entry can't
read. Stock boots the same way with nothing laid over the image.

## What a commission needs

Set `target` to `engine_files` in the arena's `operator.json`. The arena then takes no other target, since one stock
reference serves the whole lane and this one is measured over HTTP, where a bundle has nothing to load into. Stock
itself has to be one SGLang server. Commissioning refuses the vLLM backend and a sealed `pd_prefill` pair for this
target, although an entry may still split the lane into several servers.

Build the worker image from the same source as the controller. The worker and the start-up hook both run from the
`goldsplit` that is installed in it. The image also has to have SGLang's router, `sgl-router`, on its `PATH`.
Commissioning won't tell you if it doesn't, because stock never starts one, and every entry with more than one server
would then fail for a fault of the image. The last step of the arena's
[`Dockerfile`](https://github.com/goldsplit-ai/goldsplit/blob/main/examples/arena_inputs/dsv41flash/Dockerfile) runs
`sgl-router --version` for that reason. SGLang's own images have had the program since it replaced the `sglang_router`
package.

## One boot

1. The first boot of an image on a host copies the installed `sglang` package out of it, from a container without a
   network. The copy stays at `<recovery root>-engine-files/<executor>/<image id>/sglang` for the boots after it.
2. The controller reads the entry again, this time against the number of GPUs in the lane, and lays its files over a
   fresh copy of the package in the lease's folder.
3. The servers' container starts from the pinned image behind the same [fence](../security/isolation.md) as any
   runtime container, with all of the lane's GPUs and no network. The model, the launcher and the merged package are
   mounted read-only, the last one where the image installs SGLang. The only writable mount is the runtime cache,
   which begins as a copy of the arena's sealed seed.
4. The launcher tells the controller where the servers will listen and what `nvidia-smi` says of the lane, before any
   of the entry's code runs. It then starts one `python -m sglang.launch_server` per server. If there are several, it
   puts the image's router in front once all of them are healthy.
5. The worker's container joins the first one's loopback (`--network=container:...`) and waits until every server
   answers `/health`, and with several servers until the router answers `/readiness`, which it does once it knows a
   server for every role. It gives up 60 seconds before `init_timeout_seconds` runs out, because a failure that the
   controller times itself can't say which server was missing.
6. The replay sends its requests straight to a single server, and a conversation keeps its attention rank if that
   server has several. With more servers the requests go to the router, and choosing the server and the rank is its
   job. A cache flush goes to every server at its own address.
7. The worker's container is removed first and the servers' container after it. The lease's folder goes too, and the
   GPUs have to drain as after any boot.

Each container has a lease, and a controller that starts again after a crash removes both. The servers are gone by
then, because their launcher ends when the pipe from the controller closes.

Server `i` listens on 127.0.0.1 at port `10000 + 500 * i` and owns the 500 ports from there. SGLang puts the sockets
of its attention ranks at 233 and up in that block, and the launcher puts the NCCL rendezvous at 400 and a prefill
server's bootstrap at 401. The router is at 30000. It gets the servers' addresses and asks each for its role and its
bootstrap port.

`docker logs` shows nothing for either container. The first 16 MiB that the servers print are kept in
`<recovery root>/diagnostics/<executor>/<lease>.<nonce>.stderr`, next to a file for the worker that has `-worker` in its
name.

## Who sets what

Stock's launch arguments and environment are the arena's sealed engine settings, written as SGLang's own flags. An
entry without a `serve.json` gets the same ones. An entry that sends its own starts from SGLang's defaults and keeps
two things of the arena's, the arguments that no entry may set (such as the model path and the load format) and the
`GOLDSPLIT_*` environment. Hosts, ports and PD roles come from the launcher for everyone and replace what the entry
gave.

The validator doesn't pin the servers' threads itself, because an entry may arrange its processes any way it likes. It
passes the sealed `cpu_pins` and `cpu_roles` to stock and to entries alike in `GOLDSPLIT_CPU_PINS`, and the arena's image
has to use them. Check that it does on a machine whose cores differ in speed. Otherwise an entry can win with nothing but
pinned threads, and two boots of one engine can land on different cores. A lane that owns the whole node has no CPU set.

In an arena with `GOLDSPLIT_SEEDED_SAMPLING`, the start-up hook puts the validator's sampling rule into SGLang's
sampling modules in the servers' container as they load. It passes over any module that the entry has replaced. The
controller works those out by comparing the entry's files with its own copy of the image's package, and hands the list
over in `GOLDSPLIT_ENTRY_REPLACED_MODULES`. While that variable is set, the hook never looks for a bundle.

## Whose failure it is

An entry boots only on a lane where stock has already booted in the same commission, and what goes wrong with its
servers after that is charged to it. A stock reference imported from an earlier launch is refused for this target,
because it says nothing about the image that the entry is about to run on. The entry gets a `FAIL` with `candidate_exception`, and no second run, if it asks for a
GPU that the lane doesn't have, if a server or the router exits, if a server isn't healthy in time or if an answer
breaks the protocol with an HTTP error, a broken stream, a token taken back, the wrong number of tokens or 15 minutes
of silence. A replay that runs past `replay_max_work_seconds` is a `FAIL` as well, so seal at least twice what stock's
own replay takes. The same goes for a warm-up without an answer after `batch_timeout_seconds` and for two boots that
together outlast `max_stage_seconds`, less the 300 seconds of it that are kept for the teardown. Leave Docker and the
servers' container alone while a boot is running, because a container that is killed by hand, or by a daemon that
restarts, counts as an exit too.

The same trouble in a stock boot is a HOLD that reads `stock's servers failed: ...`. A fault of the worker or the device
guard while an entry's servers run is a HOLD of that entry alone. The entries behind it are graded and paid, because an
entry can cause such a fault itself, for instance with a GPU that it keeps busy after the last warm-up. In a stock boot,
and before an entry's servers start, these faults and Docker's are handled as for the other targets.

The failure text says which server exited and with what status, or what was wrong with the answer, and ends with the
last 4 KiB that the servers printed. The miner gets to read it. An entry can use that to show its author a prompt it
was sent, one failed submission at a time.

## What it leaves out

Nothing is prebuilt, because an entry compiles its own kernels when it starts. There are no slot receipts and there is
no [Audit Role A](fidelity.md), since no part of the engine is compared with stock. The report and the settlement
record have null audit fields for this target and are refused with them for any other. The worker's preflight record
still says that its inputs are read-only and its cache is its own. For this target that describes the servers'
container as the controller started it, because the worker has none of those mounts.
[Pristine T](fidelity.md#quality-decisions) doesn't change. It runs unmodified stock in a container of its own. Nothing
else judges what the entry answers.

An entry can acknowledge `/flush_cache` and keep its cache, and the worker has no way to see that. So seal traffic in
which no conversation appears twice, not in two loads and not in a warm-up, and give its openings a
[`salt_at`](scoring.md#revenue-at-a-per-user-speed-speed_bar). An entry that knows the conversations by heart still can't have read them before.

## Source anchors

- [Both containers and the failure attribution](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/entry_container.py) and [the launcher](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/entry_launcher.py)
- [Shared fence, leases and teardown](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_backend.py)
- [Worker session](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_session_worker.py) and [its HTTP client](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/pd_engine.py)
- [Runtime tests with stub servers](https://github.com/goldsplit-ai/goldsplit/blob/main/tests/test_engine_files_runtime.py)
