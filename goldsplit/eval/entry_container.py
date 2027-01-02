"""The two containers of one ``engine_files`` lifetime, and whose failure ended it.

The servers' container is the pinned image with the entry laid over its copy of SGLang. It has every GPU of the lane and
no network but its own loopback. The validator's worker runs in a second container that joins that loopback and has no
GPU and no file of the entry, so the replay's lengths, seeds and later prompts stay in a process the entry cannot read.
Stock takes the same path with no files laid over the image.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from goldsplit import engine_files
from goldsplit.eval import entry_launcher
from goldsplit.eval.engine_launch import ResolvedEngineLaunch
from goldsplit.eval.engine_worker import engine_kwargs
from goldsplit.eval.oci_backend import (
    CONTAINER_CACHE,
    CONTAINER_ENGINE_WORKER_POLICY,
    CONTAINER_MODEL,
    OCIBackendConfig,
    OCIBackendDeadlineError,
    OCIBackendError,
    build_bind_mount_arg,
    fence_flags,
    session_environment,
)
from goldsplit.eval.oci_cpuset import lane_cpu_pin_plan
from goldsplit.eval.oci_outer_session import (
    AttachedSessionTransport,
    OuterSessionCandidateError,
    OuterSessionInfrastructureError,
    OuterSessionOverrunError,
    OuterSessionProcessError,
    OuterSessionProtocolError,
    OuterSessionWorkerError,
)
from goldsplit.eval.oci_process import OCILease, OCIProcessManager
from goldsplit.eval.oci_session_protocol import MAX_CONTROL_BYTES, EngineSessionConfig
from goldsplit.eval.oci_worker_policy import worker_policy_files
from goldsplit.eval.runtime_preflight import RuntimePreflightReceipt
from goldsplit.seams import ENTRY_REPLACED_ENV, SEEDED_MODULES
from goldsplit.stack_identity import sha256_hex

CONTAINER_LAUNCHER = "/goldsplit/launcher"
# The worker gives up on a server this long before the controller gives up on the worker, so the failure that reaches
# the controller names the server.
HEALTH_MARGIN_S = 60.0
LAST_WORDS_S = 5.0
STDERR_TAIL_BYTES = 4096


def stock_serve(config: EngineSessionConfig, lane: int) -> tuple[engine_files.Server, dict]:
    """Stock's one server over the lane's GPUs, and those of the arena's sealed arguments that no entry may set."""

    args = engine_kwargs(SimpleNamespace(**config.to_dict(), seed=0, extra_engine_kwargs=dict(config.engine_kwargs)))
    fixed = {name: args.pop(name) for name in sorted(args) if name in engine_files._CLOSED_ARGS}
    env = {name: value for name, value in config.engine_env.items() if not name.startswith("GOLDSPLIT_")}
    return engine_files.Server("both", tuple(range(lane)), args, env), fixed


def replaced_modules(base: Path, entry: engine_files.Entry) -> str:
    """The seeded-sampling modules whose source differs from the image's, which the start-up hook leaves alone."""

    def differs(name: str, digest: str) -> bool:
        stock = base.parent / name
        return not stock.is_file() or sha256_hex(stock.read_bytes()) != digest

    changed = {name for name, digest, _size in entry.files if differs(name, digest)}
    paths = {module: module.replace(".", "/") for module in SEEDED_MODULES}
    return ",".join(sorted(
        module for module, path in paths.items() if changed & {f"{path}.py", f"{path}/__init__.py"}))


def _held(error: BaseException) -> OuterSessionInfrastructureError:
    """Turn ``error`` into a hold of its own entry.

    As a NO_DECISION it would keep later winners unpaid, and as a protocol error it would stop the worker for everyone.
    """

    held = OuterSessionInfrastructureError(str(error))
    held.__cause__ = error
    return held


class EntryServers:
    """One lifetime's servers: what they are made of, their container and the worker's, and whose failure ended them."""

    STAGED = ("launcher", engine_files.PACKAGE)  # beside the lease's seccomp profile

    def __init__(
        self, manager: OCIProcessManager, config: OCIBackendConfig, preflight: RuntimePreflightReceipt,
        engine_config: EngineSessionConfig,
    ) -> None:
        self.manager, self.config, self.preflight, self.engine_config = manager, config, preflight, engine_config
        self.servers: AttachedSessionTransport | None = None  # set once the entry's own code may run
        self.candidate = False
        image, root = preflight.local_image_id, manager.recovery_root
        # One copy per image and executor, beside the recovery root because the backend's host roots may not overlap.
        self.base = (root.with_name(f"{root.name}-engine-files") / manager.executor_id / image.partition(":")[2]
                     / engine_files.PACKAGE)
        self.package = engine_files.export_base(
            manager.docker_binary, image, self.base, python=config.runtime.container_python)

    def open(
        self, lease: OCILease, closers: list[Callable[[], object]], resolved: ResolvedEngineLaunch, model_root: Path,
        *, deadline: float,
    ) -> tuple[AttachedSessionTransport, tuple[tuple[str, ...], tuple[str, ...]]]:
        """Start the servers and return the worker's transport, not started, with both commands.

        Every container and lease made here is on ``closers`` before anything can fail inside it.
        """

        tree, gpu_ids = resolved.materialized_tree, resolved.physical_hardware.physical_gpu_ids
        self.candidate = tree.runtime_manifest is not None
        seccomp, launcher, package = lease.stage_paths
        stock, fixed = stock_serve(self.engine_config, len(gpu_ids))
        entry = (engine_files.read_entry(tree.root, gpus=len(gpu_ids)) if self.candidate
                 else engine_files.Entry((), None, {}, ""))
        engine_files.merge_tree(self.base, tree.root, entry, package)
        launcher.mkdir()
        shutil.copyfile(entry_launcher.__file__, launcher / "entry_launcher.py")
        (launcher / "serve.json").write_bytes(engine_files.serve_document(entry.serve or (stock,), entry.router))
        for path in (launcher, *launcher.iterdir()):
            path.chmod(0o755)  # the container reads them as another user, whatever this process's umask is
        environment = session_environment(resolved.spec, self.preflight)
        rules = {name: value for name, value in self.engine_config.engine_env.items() if name.startswith("GOLDSPLIT_")}
        if (limits := self.config.runtime).cpu_pins is not None:
            # Only a hint. The image's SGLang puts its busiest threads on these cores, and an entry may do as it likes.
            rules["GOLDSPLIT_CPU_PINS"] = lane_cpu_pin_plan(limits.cpu_pins, gpu_ids, limits.cpu_roles)
        servers_argv = (
            *fence_flags(lease, self.preflight, self.config.runtime, seccomp, gpu_ids=gpu_ids),
            build_bind_mount_arg(model_root, CONTAINER_MODEL, readonly=True),
            build_bind_mount_arg(package, self.package, readonly=True),
            build_bind_mount_arg(launcher, CONTAINER_LAUNCHER, readonly=True),
            build_bind_mount_arg(lease.mount_paths[0], CONTAINER_CACHE, readonly=False),
            *self._python(
                {**environment, **rules, ENTRY_REPLACED_ENV: replaced_modules(self.base, entry)},
                f"{CONTAINER_LAUNCHER}/entry_launcher.py", f"{CONTAINER_LAUNCHER}/serve.json",
                json.dumps(fixed, sort_keys=True)),
        )
        servers = AttachedSessionTransport(self.manager, lease, servers_argv, clock=self.manager.clock)
        closers.append(servers.abort)
        servers.start()
        boot_s = self.config.runtime.init_timeout_seconds
        booted = min(deadline, self.manager.clock() + boot_s)
        address = servers.read_control(max_bytes=MAX_CONTROL_BYTES, deadline=booted)
        self.servers = servers

        worker = self.manager.register(
            lease_id=f"{lease.lease_id}-worker", container_name=f"{lease.container_name}-worker")
        closers.append(lambda: self.manager.release(worker))
        mounts, digests = worker_policy_files(tree, model_root, CONTAINER_ENGINE_WORKER_POLICY, OCIBackendError)
        address["health_s"] = min(boot_s, deadline - self.manager.clock()) - HEALTH_MARGIN_S
        worker_argv = (
            *fence_flags(worker, self.preflight, self.config.runtime, seccomp,
                         network=f"container:{lease.container_name}"),
            *mounts,
            *self._python({**environment, **digests, entry_launcher.ADDRESS_ENV: json.dumps(address)},
                          "-m", "goldsplit.eval.oci_session_worker"),
        )
        transport = AttachedSessionTransport(self.manager, worker, worker_argv, clock=self.manager.clock)
        closers.append(transport.abort)
        transport.check_cancelled = self._require_running
        return transport, (servers_argv, worker_argv)

    def _python(self, environment: dict[str, str], *command: str) -> tuple[str, ...]:
        return (*(f"--env={name}={environment[name]}" for name in sorted(environment)),
                f"--entrypoint={self.config.runtime.container_python}", self.preflight.local_image_id, "-I", *command)

    def _require_running(self) -> None:
        """End the worker's wait as soon as a server does, long before the health deadline."""

        if self.servers.has_pending_output():
            raise OuterSessionProcessError("the servers' container ended")

    def _last_words(self) -> str | None:
        """What the launcher said as the servers' container ended, or None while it still runs and has said nothing.

        The launcher writes nothing before its end, so a blank line here came from the entry, which runs as the same
        user and can open the launcher's output.
        """

        said, until = b"", time.monotonic() + LAST_WORDS_S
        while select.select([self.servers._stdout_fd], [], [], max(0.0, until - time.monotonic()))[0]:
            chunk = os.read(self.servers._stdout_fd, STDERR_TAIL_BYTES)
            if not chunk:
                return said.decode("utf-8", "replace").strip() or "the servers' container was killed"
            said = (said + chunk)[:STDERR_TAIL_BYTES]
        return (said.decode("utf-8", "replace").strip() or "the servers wrote to the launcher's output") if said else None

    def charge(self, error: BaseException) -> BaseException:
        """Say whose failure ``error`` is, in the outcome types the intake already sorts.

        A folder that does not fit the lane is the entry's. So is a server or router that ended, one that never became
        healthy, an answer that broke the protocol and servers too slow for their sealed times, because stock has done
        all of it on this lane before any candidate does (``goodput_runtime.open_reference``). The same failure in a
        stock lifetime is the validator's to look at. A fault that an entry can bring about without showing whose it was
        only holds that entry. Any other error passes through as it is.
        """

        if isinstance(error, engine_files.EngineFilesError):
            reason = str(error)
        elif self.servers is None:
            # A stage only runs out before the servers start when the boot before this one took too long.
            return _held(error) if isinstance(error, OCIBackendDeadlineError) else error
        else:
            late = isinstance(error, (OuterSessionOverrunError, OCIBackendDeadlineError))
            said = self._last_words() or (str(error) if late else getattr(error, "candidate_failure", None))
            if said is None:
                # The device check fails beside a GPU that never rests, the worker at an answer it can't report.
                shared = (OCIBackendError, OuterSessionProcessError, OuterSessionProtocolError)
                return _held(error) if self.candidate and isinstance(error, shared) else error
            tail = self.servers.stderr_diagnostic().stderr_tail[-STDERR_TAIL_BYTES:].decode("utf-8", "replace")
            reason = f"{said}\n{tail}".replace("\0", "")
        provider = None if self.servers is None else self.servers.stderr_diagnostic
        failure = (
            OuterSessionCandidateError(
                reason, provider, candidate_failure=reason, candidate_failure_type="CandidateEngineFailure")
            if self.candidate else OuterSessionWorkerError(f"stock's servers failed: {reason}", provider)
        )
        failure.__cause__ = error
        return failure
