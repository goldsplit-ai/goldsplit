"""One engine_files lifetime: two containers, the servers' launcher, the worker's requests and whose failure ended it.

A stand-in for the docker client runs each container's command on this machine. The launcher, the session worker, its
protocol and the lease manager are the real ones; the servers and their router are a stub that speaks SGLang's HTTP.
"""

import asyncio
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from goldsplit.eval import entry_container, goodput_runtime
from goldsplit.eval.entry_container import EntryServers
from goldsplit.eval.oci_backend import (
    OCIBackendDeadlineError, OCIBackendError, OCIRuntimeResourcePolicy, expected_runtime_preflight,
)
from goldsplit.eval.oci_outer_session import (
    OpenedOuterSession, OuterSessionCandidateError, OuterSessionInfrastructureError, OuterSessionOverrunError,
    OuterSessionProcessError, OuterSessionProtocolError, OuterSessionWorkerError, SessionExecutionPlan,
)
from goldsplit.eval.oci_process import CommandResult, OCIProcessError, OCIProcessManager
from goldsplit.eval.oci_reference_session import AttachedReferenceTransport
from goldsplit.eval.oci_request_exchange import flush_cache
from goldsplit.eval.oci_session_protocol import CONTROL_MAGIC, EngineSessionConfig, encode_message, error_message
from goldsplit.eval.reference_execution import reference_evidence
from goldsplit.eval.reference_protocol import ReferencePromptInput, ReferenceRequest, ReferenceRoleInput
from goldsplit.seams import ENTRY_REPLACED_ENV, SEEDED_SAMPLING_ENV
from tests.support.b300 import sha

pytest.importorskip("aiohttp")
REPO = Path(__file__).resolve().parents[1]
IMAGE, INSTALLED = "sha256:" + "a" * 64, "/usr/local/lib/python3.12/dist-packages/sglang"
LOGITS, POOL = "srt/layers/logits_processor.py", "srt/sampling/sampling_params_pool.py"
FIRST = 10_000 + os.getpid() % 10_000  # each run moves the launcher's ports, because this machine has one loopback
STUBS = {
    "nvidia-smi": '#!/bin/sh\n[ "$1" = topo ] && printf "GPU0 GPU1\\nGPU0 X NV18\\nGPU1 NV18 X\\n" || printf "10.3\\n10.3\\n"\n',
    "orjson.py": "import json\nloads, JSONDecodeError = json.loads, json.JSONDecodeError\n"
                 "def dumps(value): return json.dumps(value).encode()\n",
    # The worker's own checks of its fence cannot pass outside a container.
    "worker.py": """\
import importlib.metadata
from goldsplit.eval import engine_worker, oci_session_worker
for check in "_loopback_is_up _network_namespace_is_loopback_only _egress_is_blocked _process_sandbox_is_hardened".split():
    setattr(engine_worker, check, lambda: True)
importlib.metadata.version = lambda name: "1.0.0"
raise SystemExit(oci_session_worker.main())
""",
    "launcher.py": f"""\
import os, sys
sys.path.insert(0, os.path.dirname(sys.argv[1]))
import entry_launcher
entry_launcher.FIRST_PORT, entry_launcher.ROUTER_PORT = {FIRST}, {FIRST + 10_000}
raise SystemExit(entry_launcher.main(sys.argv[2:]))
""",
    "server.py": """\
import itertools, json, os, sys, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
flags = dict(word[2:].partition("=")[::2] for word in sys.argv[1:] if word.startswith("--"))
behind = sys.argv[sys.argv.index("--worker-urls") + 1:] if "worker-urls" in flags else []
turn, began = itertools.count(), time.monotonic()
def knows_its_servers(): return not behind or time.monotonic() > began + 1  # SGLang's router looks them up after it listens
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        while "drip" in flags:  # a status line that never ends
            self.wfile.write(b"H")
            time.sleep(0.5)
        ok = "sick" not in flags and (self.path != "/readiness" or knows_its_servers())
        self.send_response(200 if ok else 503)
        self.end_headers()
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if flushes := self.path.startswith("/flush_cache"):
            print("flushed", flags["port"], flush=True)
        self.send_response(200 if knows_its_servers() else 503)
        self.end_headers()
        if flushes:
            return
        if behind:
            with urllib.request.urlopen(behind[next(turn) % 2] + self.path, body) as answer:
                while chunk := answer.read1():
                    self.wfile.write(chunk)
        else:
            request = json.loads(body)
            if "nul" in flags:
                return self.wfile.write(b'data: {"error": "\\\\u0000"}\\n\\n')
            while "trickle" in flags:  # never silent, and never an answer
                self.wfile.write(b":\\n\\n")
                time.sleep(0.1)
            wanted = request["sampling_params"]["max_new_tokens"]
            for count in (1, 2, wanted):
                ids = [int(flags["port"])] * count
                if "takes-back" in flags and count == 2:
                    ids[1] += 1
                row = {"output_ids": ids, "meta_info": {"prompt_tokens": 3,
                       "completion_tokens": count, "finish_reason": {"type": "length"} if count == wanted else None}}
                self.wfile.write(b"data: " + json.dumps(row).encode() + b"\\n\\n")
                if request["text"] == "crash":
                    os._exit(3)
            self.wfile.write(b"data: [DONE]\\n\\n")
ThreadingHTTPServer((flags["host"], int(flags["port"])), Handler).serve_forever()
""",
}
DOCKER = """\
#!{python}
import json, os, sys
command = sys.argv[1:]
if command[0] != "run":
    sys.exit()  # no container is listed, and none is left to remove
with open({calls!r}, "a") as calls:
    calls.write(json.dumps(command) + "\\n")
image = command.index({image!r})
mounts = [dict(part.split("=", 1) for part in word[8:].split(",") if "=" in part)
          for word in command if word.startswith("--mount=")]
def here(text):
    for mount in mounts:
        text = text.replace(mount["dst"], mount["src"])
    return text
env = dict(here(word[6:]).split("=", 1) for word in command if word.startswith("--env="))
env.update(PATH={stubs!r} + ":" + os.environ["PATH"], PYTHONPATH={stubs!r} + ":" + {repo!r})
stub = [sys.executable, {stubs!r} + "/server.py"]
args = [{stubs!r} + "/worker.py"] if command[image + 2] == "-m" else [
    command[image + 1], {stubs!r} + "/launcher.py", *map(here, command[image + 2:]),
    "--server", json.dumps(stub), "--router", json.dumps(stub)]
os.execve(sys.executable, [sys.executable, *args], env)
"""


def _write(root: Path, files: dict, mode: int = 0o644) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
        (root / name).chmod(mode)
    return root


def _plan(launch, preflight) -> SessionExecutionPlan:
    config = EngineSessionConfig(
        model_path="/goldsplit/input/model", dtype="bfloat16", deterministic=False, attention_backend=None,
        disable_cuda_graph=False, mem_fraction_static=0.8, log_level="error", max_running_requests=64, tp_size=2,
        moe_runner_backend="auto", disable_custom_all_reduce=False,
        engine_kwargs={"random_seed": 7, "attn_dp_size": 2, "trust_remote_code": True,
                       "engram_config": {"lookup": "peer_read"}},
        engine_env={SEEDED_SAMPLING_ENV: "1", "SGLANG_TOPK_V2_MODE": "2"},
    )
    launch.engine_config_digest = config.digest
    return SessionExecutionPlan(
        launch.digest, config.digest, config, expected_runtime_preflight(launch, preflight),
        prompt_batches=(("warm", "up"), ("crash",)), warmup_count=1, conditioning_count=1, max_new_tokens=4,
        top_logprobs_num=0, temperature=1.0, measure_phase_latency=True, engine_files=True,
    )


@contextlib.contextmanager
def _lifetime(tmp_path, serve, *, candidate=True, init_s=120, stage_s=100):
    """Open one lifetime with the lease the executor would hold, and close everything the way it does."""

    stubs, calls = _write(tmp_path / "stubs", STUBS, 0o755), tmp_path / "calls"
    docker = _write(tmp_path / "bin", {"docker": DOCKER.format(
        python=sys.executable, calls=str(calls), image=IMAGE, stubs=str(stubs), repo=str(REPO))}, 0o755) / "docker"
    manager = OCIProcessManager(docker_binary=str(docker), recovery_root=tmp_path / "recovery", executor_id="lane-a")
    exported = manager.recovery_root.with_name("recovery-engine-files") / "lane-a" / ("a" * 64)
    _write(exported, {f"sglang/{LOGITS}": "stock = 1\n", f"sglang/{POOL}": "pool = 1\n",
                      "sglang.json": json.dumps({"image_id": IMAGE, "path": INSTALLED})})
    entry = _write(tmp_path / "entry", {
        "manifest.toml": (REPO / "examples/miner_engine_files/manifest.toml").read_text(),
        "serve.json": json.dumps(serve), f"sglang/{LOGITS}": "changed = 1\n", f"sglang/{POOL}": "pool = 1\n"})
    topology = hashlib.sha256(
        b'{"matrix":[["X","NV18"],["NV18","X"]],"schema":"goldsplit-gpu-topology-v1"}').hexdigest()
    launch = SimpleNamespace(
        hardware=SimpleNamespace(architecture="sm103", visible_gpu_count=2, topology_digest=topology),
        **{name: sha(name) for name in (
            "digest", "runtime_digest", "stack_digest", "tree_digest", "worker_distribution_digest",
            "model_revision_digest", "model_manifest_digest", "model_content_digest")})
    preflight = SimpleNamespace(
        local_image_id=IMAGE, docker_binary=str(docker), oci_platform="linux/amd64", sglang_version="1.0.0")
    policy = OCIRuntimeResourcePolicy(
        uid=1000, gid=1000, cpu_millis=1000, memory_bytes=1 << 30, pids_limit=512, nofile_limit=4096,
        cache_bytes=1 << 30, cache_inodes=4096, tmpfs_bytes=1 << 30, shm_bytes=1 << 30, init_timeout_seconds=init_s,
        batch_timeout_seconds=60, container_python="/usr/bin/python3.12", cpu_pins={"0": [4, 5], "1": [6, 7]},
        cpu_roles={"0": [8, 9]})
    plan = _plan(launch, preflight)
    servers = EntryServers(manager, SimpleNamespace(runtime=policy), preflight, plan.engine_config)
    lease = manager.register(
        lease_id="runtime-1", container_name="goldsplit-runtime-1", mount_relpaths=("runtime-cache",),
        stage_relpaths=("seccomp.json", *EntryServers.STAGED))
    closers = [lambda: manager.release(lease)]
    try:
        lease.mount_paths[0].mkdir()
        lease.stage_paths[0].write_text("{}")
        resolved = SimpleNamespace(
            spec=launch, physical_hardware=SimpleNamespace(physical_gpu_ids=("0", "1")),
            materialized_tree=SimpleNamespace(root=entry, runtime_manifest="manifest.toml" if candidate else None))
        deadline = time.monotonic() + stage_s
        transport, commands = servers.open(
            lease, closers, resolved, _write(tmp_path / "model", {"config.json": "{}"}), deadline=deadline)
        session = OpenedOuterSession(plan, transport=transport, deadline=deadline, init_timeout_s=init_s, batch_timeout_s=60)
        yield SimpleNamespace(servers=servers, session=session, lease=lease, commands=commands)
    finally:
        for close in reversed(closers):
            close()
    assert manager.prove_quiescent()
    assert [json.loads(line) for line in calls.read_text().splitlines()] == [list(row[1:]) for row in commands]


def _both(**args) -> dict:
    return {"servers": [{"role": "both", "gpus": [gpu], "args": {"tp_size": 1, **args}, "env": {}} for gpu in (0, 1)],
            "router": {}}


@pytest.mark.parametrize("candidate", [True, False])
def test_two_containers_serve_a_replay_until_a_server_dies(tmp_path, monkeypatch, candidate):
    with _lifetime(tmp_path, _both(schedule_policy="lpm"), candidate=candidate) as run:
        servers, worker = run.commands
        name = run.lease.container_name
        # Each container has the same fence; the worker has the servers' network, no GPU and none of the entry's files.
        own = ("--name=", "--cidfile=", "--label=", "--network=", "--gpus=", "--mount=", "--env=")
        fence = [[word for word in command[:command.index(IMAGE)] if not word.startswith(own)] for command in run.commands]
        assert fence[0] == fence[1] and {"--cap-drop=ALL", "--security-opt=no-new-privileges=true"} <= set(fence[0])
        assert "--network=none" in servers and '--gpus="device=0,1"' in servers
        assert f"--network=container:{name}" in worker and not any(word.startswith("--gpus") for word in worker)
        mounts = [[word for word in command if word.startswith("--mount=")] for command in run.commands]
        assert [word.split("dst=")[1].split(",")[0] for word in mounts[0]] == [
            "/goldsplit/input/model", INSTALLED, "/goldsplit/launcher", "/goldsplit/runtime-cache"]
        assert [word.endswith(",readonly") for word in mounts[0]] == [True, True, True, False]
        assert len(mounts[1]) == 1 and "/goldsplit/eval/engine_worker.py," in mounts[1][0]
        assert (run.lease.stage_paths[2] / LOGITS).read_text() == ("changed = 1\n" if candidate else "stock = 1\n")
        replaced = "sglang.srt.layers.logits_processor" if candidate else ""  # the pool's copy is stock's, byte for byte
        assert f"--env={ENTRY_REPLACED_ENV}={replaced}" in servers and f"--env={SEEDED_SAMPLING_ENV}=1" in servers
        pins = '--env=GOLDSPLIT_CPU_PINS={"schedulers":[4,6],"pool":[5,7],"engines":[[8,9]]}'
        assert pins in servers and pins not in worker
        serve = json.loads((run.lease.stage_paths[1] / "serve.json").read_text())
        if not candidate:
            assert serve == {"router": {}, "servers": [{"role": "both", "gpus": [0, 1], "env": {"SGLANG_TOPK_V2_MODE": "2"},
                "args": {"attn_dp_size": 2, "dtype": "bfloat16", "engram_config": {"lookup": "peer_read"}, "log_level": "error",
                         "max_running_requests": 64, "mem_fraction_static": 0.8, "moe_runner_backend": "auto", "tp_size": 2}}]}
        assert json.loads(servers[-1]) == {
            "model_path": "/goldsplit/input/model", "random_seed": 7, "trust_remote_code": True}

        run.session.start()
        row = run.session.execute_next()
        served = {prompt.output_ids for prompt in row.evidence.prompts}
        assert served == ({(FIRST,) * 4, (FIRST + 500,) * 4} if candidate else {(FIRST,) * 4})
        assert all(0 < first < last for first, last in row.prompt_latencies)
        asyncio.run(flush_cache(run.session))
        with monkeypatch.context() as alive:  # both containers run on, so there are no last words to wait for
            alive.setattr(entry_container, "LAST_WORDS_S", 0.1)
            for kind in (OuterSessionOverrunError, OCIBackendDeadlineError):
                slow = run.servers.charge(kind("the replay was not finished after its sealed 9 s"))
                assert type(slow) is (OuterSessionCandidateError if candidate else OuterSessionWorkerError)
                assert "its sealed 9 s" in slow.message
            # An entry can bring these about and the validator can too, so they hold the entry and nobody behind it.
            for kind in (OCIBackendError, OuterSessionProcessError, OuterSessionProtocolError):
                held = run.servers.charge(fault := kind("a GPU is busy, or the worker is gone"))
                assert (type(held), held.__cause__) == (OuterSessionInfrastructureError, fault) if candidate else held is fault
            assert run.servers.charge(other := RuntimeError("docker")) is other
        with pytest.raises(Exception) as lost:
            run.session.execute_next()
        failure = run.servers.charge(lost.value)
        log = failure.diagnostic.stderr_tail.decode()
        ports = {FIRST, FIRST + 500} if candidate else {FIRST}
        assert {int(line.split()[1]) for line in log.splitlines() if line.startswith("flushed")} == ports
        # The launcher names the server. A candidate pays for its own; stock's is the validator's to look at.
        assert "(both) exited with status 3" in failure.message and f"flushed {FIRST}" in failure.message
        assert type(failure) is (OuterSessionCandidateError if candidate else OuterSessionWorkerError)
        assert not candidate or failure.candidate_failure_type == "CandidateEngineFailure"


@pytest.mark.parametrize("fault,limits", [
    ("sick", {"init_s": 63}), ("drip", {"init_s": 63}), ("sick", {"init_s": 180, "stage_s": 63})])
def test_a_server_that_never_becomes_healthy_is_the_entrys_failure(tmp_path, fault, limits):
    with _lifetime(tmp_path, _both(**{fault: True}), **limits) as run:
        with pytest.raises(OuterSessionWorkerError) as sick:
            run.session.start()
        failure = run.servers.charge(sick.value)
    assert type(failure) is OuterSessionCandidateError
    assert f"server at http://127.0.0.1:{FIRST} did not become healthy" in failure.candidate_failure


@pytest.mark.parametrize("fault,said", [
    ("takes_back", "stream changed a token it had already sent"),
    ("nul", r"\x00"),  # passed on as it is, the controller refuses the report and the worker stops for everyone
])
def test_a_broken_answer_is_the_entrys_failure(tmp_path, fault, said):
    with _lifetime(tmp_path, _both(**{fault: True})) as run:
        run.session.start()
        with pytest.raises(OuterSessionWorkerError) as broken:
            run.session.execute_next()
        failure = run.servers.charge(broken.value)
    assert type(failure) is OuterSessionCandidateError
    assert said in failure.candidate_failure


def test_a_container_that_leaves_while_it_is_looked_at_counts_as_removed(tmp_path):
    listed = iter([b"c" * 64, b"", b"c" * 64, b"c" * 64])
    manager = OCIProcessManager(
        docker_binary="/bin/docker", recovery_root=tmp_path, executor_id="lane-a",
        runner=lambda argv, **_: CommandResult(0, next(listed), b"") if "ls" in argv else CommandResult(
            1, b"", b"Error response from daemon: No such container"))
    lease = SimpleNamespace(container_name="goldsplit-runtime-1")
    manager.force_remove_container(lease)
    with pytest.raises(OCIProcessError, match="No such container"):
        manager.force_remove_container(lease)  # it is still listed, so nothing has been shown


def test_a_warm_up_that_is_never_answered_is_the_entrys_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(entry_container, "LAST_WORDS_S", 0.1)
    monkeypatch.setattr(goodput_runtime.gc, "freeze", lambda: None)
    fields = {"arm": "", "lane": "", "output_directory": tmp_path, "max_work_seconds": 60}
    plan = make_dataclass("Plan", ["replay", "warmup_count"])(make_dataclass("Replay", fields)(**fields), 1)
    with _lifetime(tmp_path, _both(trickle=True)) as run:
        run.session.start()
        run.session.batch_timeout_s = 1.0
        executor = SimpleNamespace(execute_opened=lambda *_args, driver, **_kwargs: driver(run.session))
        with pytest.raises(OuterSessionOverrunError) as late:
            goodput_runtime._boot(executor, SimpleNamespace(session_plan=plan, launch=None, binding=None), "lane", None,
                                  prefix="candidate", deadline=0.0)
        failure = run.servers.charge(late.value)
    assert type(failure) is OuterSessionCandidateError and "no answer after 1 s" in failure.message
    # The same stage may leave a second boot no time to start its servers, and then nobody has said whose fault it is.
    early = SimpleNamespace(servers=None)
    assert type(EntryServers.charge(early, OCIBackendDeadlineError("no time"))) is OuterSessionInfrastructureError
    assert EntryServers.charge(early, fault := OCIBackendError("docker")) is fault


def test_a_token_the_model_does_not_have_is_the_entrys_failure_when_the_teacher_meets_it():
    engine = SimpleNamespace(tokenizer_manager=SimpleNamespace(tokenizer=SimpleNamespace(vocab_size=100)))
    stock, unknown = ReferenceRoleInput((20, 21)), ReferenceRoleInput((20, 2**31 - 1))

    def ask(*roles):
        request = ReferenceRequest("1" * 32, "a" * 64, "b" * 64, "2" * 32, "3" * 32, 0, 2,
                                   (ReferencePromptInput("1" * 64, roles, (1, 2)),))
        with pytest.raises(Exception) as refused:
            reference_evidence(engine, request)
        report = encode_message(error_message(session_id="1" * 32, launch_digest="a" * 64, stage="reference",
                                              error=refused.value), max_bytes=1 << 16)
        pipe = SimpleNamespace(_header=lambda deadline: (CONTROL_MAGIC, len(report)), _diagnostic_provider=lambda: None,
                               _read_exact=lambda size, deadline: report)
        with pytest.raises(OuterSessionWorkerError) as told:
            AttachedReferenceTransport.read_reference_evidence(pipe, request, deadline=1.0)
        return told.value

    # In its reply, or in an earlier one that the teacher would read as history. Stock's own is nobody's to pay for.
    for role in (unknown, ReferenceRoleInput((20, 21), (1, 100))):
        assert type(charged := ask(stock, role, stock)) is OuterSessionCandidateError and "the model has 100" in str(charged)
    assert type(ask(unknown, stock, stock)) is OuterSessionWorkerError


def test_the_hook_leaves_an_entrys_modules_alone_and_loads_no_bundle(tmp_path):
    loader = "srt/model_loader/loader.py"  # a seam's module, whose import loads a bundle in every other engine
    package = _write(tmp_path, {f"sglang/{name}": "" for name in (LOGITS, POOL, loader)})
    script = (
        "import sys, goldsplit.bootstrap as b\nseen = []\nb._install_seeded = lambda module: seen.append(module.__name__)\n"
        "import sglang.srt.layers.logits_processor, sglang.srt.sampling.sampling_params_pool, sglang.srt.model_loader.loader\n"
        "from goldsplit.integrations.sglang_plugin import register\nregister()\n"
        "print(sorted(set(seen)), 'goldsplit.seam' in sys.modules)")
    env = {**os.environ, "PYTHONPATH": f"{package}:{REPO}", SEEDED_SAMPLING_ENV: "1",
           ENTRY_REPLACED_ENV: "sglang.srt.layers.logits_processor"}
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "['sglang.srt.sampling.sampling_params_pool'] False", done.stderr


@pytest.mark.parametrize(("gpus", "cpus"), [(None, []), ("0,1", [6, 8, 9]), ("2,3", [13])])
def test_the_1214_images_thread_pins_leave_the_reply_check_alone(monkeypatch, gpus, cpus):
    """Only a winner gets to the check, where the worker names no GPUs. The helper crashed it (B300, 2027-01-02)."""
    patch = (REPO / "examples/arena_inputs/dsv41flash/arena-cpus.patch").read_text()
    added = patch.split("+++ b/python/sglang/srt/utils/arena_cpus.py\n")[1].splitlines()[1:]
    exec("\n".join(line[1:] for line in added), helper := {})
    monkeypatch.setenv("GOLDSPLIT_CPU_PINS", '{"schedulers":[4,6,11,13],"pool":[5,7],"engines":[[8,9]]}')
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", gpus) if gpus else monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    pinned = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, mask: pinned.extend(mask), raising=False)
    for role, gpu in (("scheduler", 1), ("controller", 0), ("http", 0)):
        helper["pin_thread"](role, gpu)
    assert pinned == cpus
