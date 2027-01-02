"""Run one ``engine_files`` lifetime's SGLang servers, and a router over several, until the first of them ends.

The validator mounts this file read-only as the only command of the servers' container. It imports nothing but the
standard library, because the ``sglang`` beside it is the entry's. It first writes one control frame: where the worker
sends requests, every server whose cache it flushes, and what ``nvidia-smi`` says of the lane. That frame leaves before
any of the entry's code runs, so a failure up to then is the validator's. After it comes one line of text, naming the
process that ended. What the servers print goes to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import shlex
import socket
import struct
import subprocess
import sys
from pathlib import Path

ADDRESS_ENV = "GOLDSPLIT_ENTRY_ADDRESS"  # carries the first frame on to the worker's container
FRAME_MAGIC = b"OES1"  # ``oci_session_protocol.CONTROL_MAGIC``, which the controller's transport reads
HOST = "127.0.0.1"
NVIDIA_SMI_QUERIES = (("--query-gpu=compute_cap", "--format=csv,noheader,nounits"), ("topo", "-m"))
# A server with DP attention also binds its HTTP port + 233 and the ports after it, one per rank, so servers on
# neighbouring ports killed each other at boot (2026-10-27). Each owns a block instead. The blocks end below 15000,
# where Mooncake starts to pick its own ports, and the router stays out of SGLang's random 22000-29999.
FIRST_PORT, PORT_BLOCK, ROUTER_PORT = 10_000, 500, 30_000
NCCL_OFFSET, BOOTSTRAP_OFFSET = 400, 401
POLL_S = 0.2


def flags(args: dict) -> list[str]:
    """Spell Python-named arguments as command-line flags; the program that reads them refuses the ones it lacks."""
    def text(value) -> str:
        return value if type(value) is str else json.dumps(value)

    command: list[str] = []
    for name, value in args.items():
        flag = "--" + name.replace("_", "-")
        if value is None:
            continue
        if type(value) is bool:
            command.append(flag if value else "--no-" + flag[2:])
        elif type(value) is list:
            command += [flag, *map(text, value)]
        else:
            command.append(f"{flag}={text(value)}")
    return command


def _count(args: dict, *names: str) -> int:
    try:
        return max(int(args.get(name) or 1) for name in names)
    except (TypeError, ValueError):
        return 1  # the server's own parser refuses it and says why


# SGLang's flags for the two kinds of data parallelism, each with its second spelling.
REPLICAS, ATTENTION = ("dp_size", "data_parallel_size"), ("attn_dp_size", "attention_data_parallel_size")


def ranks(args: dict) -> int:
    """Attention ranks one server schedules, as ``pd_engine.dp_ranks`` counts them."""
    return _count(args, *REPLICAS) * _count(args, *ATTENTION)


def server_flags(index: int, server: dict, fixed: dict) -> list[str]:
    """One server's settings: the entry's, then the validator's, which win."""
    port, args = FIRST_PORT + index * PORT_BLOCK, server["args"]
    own = {**fixed, "host": HOST, "port": port}
    if _count(args, *REPLICAS) == 1:  # whole-model replicas each need a port of their own, which SGLang picks
        own["nccl_port"] = port + NCCL_OFFSET
    if server["role"] != "both":
        own["disaggregation_mode"] = server["role"]
    if server["role"] == "prefill":
        own["disaggregation_bootstrap_port"] = port + BOOTSTRAP_OFFSET
    return flags({**args, **own})


def router_flags(serve: dict, urls: list[str], fixed: dict) -> list[str]:
    """The router's settings: the entry's, then the model and the servers it stands in front of.

    SGLang's router asks each server for its role and its bootstrap port, and serves one model under the name the
    servers have, which is its path here.
    """
    args = {name: value for name, value in serve["router"].items() if value is not False}  # it has no --no- flags
    own: dict = {"host": HOST, "port": ROUTER_PORT, "model_id": fixed["model_path"]}
    if not args.get("no_tokenizer"):
        own["tokenizer_path"] = f"{fixed['model_path']}/tokenizer.json"
    if any(ranks(server["args"]) > 1 for server in serve["servers"]):
        own["dp_aware"] = True  # a conversation goes back to the rank that holds its prefix, and not just its server
    return [*flags({**args, **own}), "--worker-urls", *urls]


def _environment(server: dict, lane: int) -> dict[str, str]:
    # The server's own GPUs come first, where it places its ranks. The rest of the lane stays visible because a KV
    # transfer over CUDA IPC opens the other server's GPU.
    order = [*server["gpus"], *(gpu for gpu in range(lane) if gpu not in server["gpus"])]
    return {**os.environ, **server["env"], "CUDA_VISIBLE_DEVICES": ",".join(map(str, order)),
            # The container has only loopback, where SGLang's KV managers find no address of their own.
            "SGLANG_HOST_IP": HOST}


def _start(name: str, command: list[str], env: dict[str, str] | None = None) -> subprocess.Popen:
    print(f"{name}: {shlex.join(command)}", file=sys.stderr, flush=True)
    return subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=sys.stderr)


def answers(url: str, path: str) -> bool:
    """Whether one GET gets a 200, by the first bytes alone, so a server that trickles its answer holds nobody up."""
    try:
        with socket.create_connection((HOST, int(url.rpartition(":")[2])), timeout=5) as peer:
            peer.sendall(f"GET {path} HTTP/1.1\r\nHost: {HOST}\r\nConnection: close\r\n\r\n".encode())
            return peer.recv(64).split(b" ")[1:2] == [b"200"]
    except OSError:
        return False


def waits(address: dict) -> list[tuple[str, str]]:
    """What has to answer 200 before the first request: every server, then the router.

    The router's /health answers before it knows a server, and it turned 7 of 24 healthy entries away with a 503 in a
    trial (2026-12-29). Its /readiness waits for them.
    """
    ready = [(url, "/health") for url in address["servers"]]
    return ready if address["url"] in address["servers"] else [*ready, (address["url"], "/readiness")]


def _nvidia_smi(query: tuple[str, ...]) -> str:
    done = subprocess.run(["nvidia-smi", *query], capture_output=True, text=True, timeout=30, check=False)
    if done.returncode or done.stderr.strip():
        raise SystemExit(f"nvidia-smi {' '.join(query)} exited {done.returncode}: {done.stderr[:512]}")
    return done.stdout


def main(argv: list[str] | None = None) -> int:
    """Start every server, then the router once they are healthy, and return when one ends or the controller leaves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serve", type=Path, help="the normalized serve.json")
    parser.add_argument("fixed", type=json.loads, help="the launch arguments an entry may not set, as JSON")
    parser.add_argument("--server", type=json.loads, default=[sys.executable, "-m", "sglang.launch_server"])
    parser.add_argument("--router", type=json.loads, default=["sgl-router"])  # the program SGLang's images carry
    options = parser.parse_args(argv)
    serve = json.loads(options.serve.read_bytes())
    servers = serve["servers"]
    urls = [f"http://{HOST}:{FIRST_PORT + index * PORT_BLOCK}" for index in range(len(servers))]
    facts = {" ".join(query): _nvidia_smi(query) for query in NVIDIA_SMI_QUERIES}
    lane = len(facts[" ".join(NVIDIA_SMI_QUERIES[0])].split())
    # HOME and the compile caches live in the fresh runtime cache, where only a sealed seed has made folders.
    for path in os.environ.values():
        if path.startswith("/goldsplit/runtime-cache/"):
            os.makedirs(path, mode=0o700, exist_ok=True)
    several = len(servers) > 1
    address = json.dumps({
        "url": f"http://{HOST}:{ROUTER_PORT}" if several else urls[0], "servers": urls,
        "ranks": 1 if several else ranks(servers[0]["args"]), "nvidia_smi": facts,
    }).encode()
    sys.stdout.buffer.write(FRAME_MAGIC + struct.pack(">I", len(address)) + address)
    sys.stdout.flush()
    running: dict[str, subprocess.Popen] = {}
    waiting = list(urls) if several else []
    try:
        for index, server in enumerate(servers):
            name = f"server {index} ({server['role']})"
            command = [*options.server, *server_flags(index, server, options.fixed)]
            running[name] = _start(name, command, _environment(server, lane))
        while True:
            for name, process in running.items():
                if process.poll() is not None:
                    print(f"{name} exited with status {process.returncode}", flush=True)
                    return 1
            if waiting and answers(waiting[0], "/health"):
                waiting.pop(0)
                if not waiting:
                    running["router"] = _start("router", [*options.router, *router_flags(serve, urls, options.fixed)])
            # The controller never writes here, so input that ends means it is gone and this container has no owner.
            if select.select([0], [], [], POLL_S)[0] and not os.read(0, 1):
                return 1
    finally:
        for process in running.values():
            process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
