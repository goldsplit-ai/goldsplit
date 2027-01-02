"""An ``engine_files`` entry: SGLang's own source files, changed, and how the lane serves them.

An entry is data everywhere outside its own container. This module checks its folder, names it by its
contents and lays it over the pinned image's copy of the package. Submitted Python is never imported or
scanned here, because the entry is the whole engine and is judged by what it serves.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from goldsplit._strict import duplicate_key_pairs, require_exact_fields
from goldsplit.bundle_hash import CARRIER_RECEIPT_NAME, _iter_files
from goldsplit.chain.fetch import MAX_INSPECTABLE_BYTES, MAX_INSPECTABLE_FILE_BYTES
from goldsplit.eval.native_artifact import NativeArtifactError, NativeArtifactFile
from goldsplit.manifest import ENGINE_FILES_TARGET as TARGET, ManifestError, load_manifest
from goldsplit.stack_identity import canonical_digest, sha256_hex

PACKAGE = "sglang"
MANIFEST = "manifest.toml"
SERVE = "serve.json"
MAX_FILES = 2_000
# Intake and ``goldsplit scan`` do not know the arena's lane, so they read an entry for the widest host. The pod
# reads it again for the lane it has.
MAX_GPUS = 8
EXPORT_TIMEOUT_S = 600
# What the validator puts beside an entry: the publication's receipt and the assembled tree's inventory.
_VALIDATOR_FILES = frozenset({CARRIER_RECEIPT_NAME, "metadata/goldsplit_engine_tree.json"})
# ``model`` and ``speculative_draft_model`` are SGLang's second names for two of these.
_CLOSED_ARGS = frozenset({
    "model", "model_path", "tokenizer_path", "revision", "load_format", "trust_remote_code", "random_seed",
    "speculative_draft_model", "speculative_draft_model_path", "host", "port", "api_key", "admin_api_key",
    "served_model_name",
})
# These pick the code a process loads or the GPUs it sees, and a server's ``gpus`` already says the second.
_CLOSED_ENV = frozenset({
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "CUDA_VISIBLE_DEVICES",
})
# Runs inside the image. ``find_spec`` locates the package without importing it, and the archive's first member
# is the package folder under its own absolute path.
_EXPORT = f"""\
import importlib.util, os, sys, tarfile
folder = os.path.realpath(importlib.util.find_spec({PACKAGE!r}).submodule_search_locations[0])
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
    archive.add(folder)
"""


class EngineFilesError(ValueError):
    """The submitted folder is wrong; a fault of the host raises something else."""


@dataclass(frozen=True)
class Server:
    """One SGLang process of an entry: its role, its lane GPUs, and its launch arguments by their Python names."""

    role: str
    gpus: tuple[int, ...]
    args: dict
    env: dict


@dataclass(frozen=True)
class Entry:
    """A checked entry: each file's path from the entry's root, SHA-256 and size, and how it is served.

    ``serve`` is None when the entry has no serve.json and runs with stock's own settings.
    """

    files: tuple[tuple[str, str, int], ...]
    serve: tuple[Server, ...] | None
    router: dict
    digest: str


def _entry_files(root: Path) -> Iterator[tuple[str, bytes]]:
    """Yield the folder's files in path order, stopping at the first one an entry may not hold."""

    identity = frozenset(_iter_files(root))
    count = total = 0
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if name in _VALIDATOR_FILES or (path.is_dir() and not path.is_symlink()):
            continue
        if path not in identity:
            raise EngineFilesError(f"{name}: an entry holds no links, devices, __pycache__, .pyc, .git or ._ files")
        if name not in (MANIFEST, SERVE):
            if not name.startswith(f"{PACKAGE}/"):
                raise EngineFilesError(f"{name}: an entry holds {MANIFEST}, {SERVE} and files under {PACKAGE}/")
            count += 1
        size = path.stat().st_size
        total += size
        # The bundle fetch has the same byte limits, so a folder that passes here is not refused on arrival.
        if count > MAX_FILES or size > MAX_INSPECTABLE_FILE_BYTES or total > MAX_INSPECTABLE_BYTES:
            raise EngineFilesError(
                f"{name}: an entry holds at most {MAX_FILES} files and {MAX_INSPECTABLE_BYTES >> 20} MiB, "
                f"with no file over {MAX_INSPECTABLE_FILE_BYTES >> 20} MiB"
            )
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise EngineFilesError(f"{name} is not UTF-8 text") from None
        if b"\0" in data:
            raise EngineFilesError(f"{name} is not text: it holds a NUL byte")
        yield name, data


def read_entry(root: Path, *, gpus: int) -> Entry:
    """Check one entry folder for a lane of ``gpus`` GPUs and name it by its contents.

    The digest covers the files and the normalized serve.json. It leaves out ``bundle_id`` and what the
    validator adds, so the miner's folder, the published bundle and the assembled tree share it.
    """

    root = Path(root)
    try:
        request = load_manifest(root).competition
    except ManifestError as exc:
        raise EngineFilesError(str(exc)) from None
    if request is None or request.target != TARGET:
        raise EngineFilesError(f"{MANIFEST} does not name the target {TARGET!r}")
    files: list[tuple[str, str, int]] = []
    serve, router, document = None, {}, None
    for name, data in _entry_files(root):
        if name == SERVE:
            serve, router = parse_serve(data, gpus=gpus)
            document = serve_document(serve, router).decode("utf-8")
        elif name != MANIFEST:
            try:
                row = NativeArtifactFile(name, sha256_hex(data), len(data))  # intake publishes these paths
            except NativeArtifactError as exc:
                raise EngineFilesError(f"{name}: {exc}") from None
            files.append((row.path, row.sha256, row.size))
    digest = canonical_digest("goldsplit.engine-files.entry", {"files": files, "serve": document})
    return Entry(tuple(files), serve, router, digest)


def _settings(value: object, label: str, closed: frozenset[str]) -> dict:
    if type(value) is not dict:
        raise EngineFilesError(f"{label} must be an object")
    for name in value:
        if not name.isidentifier():
            raise EngineFilesError(f"{label} names {name!r}, which is not a Python name")
        if name in closed or name.startswith("GOLDSPLIT_"):
            raise EngineFilesError(f"{label} may not set {name!r}")
    return value


def _server(row: object, label: str, gpus: int) -> Server:
    fields = require_exact_fields(
        row, fields=frozenset({"role", "gpus", "args", "env"}), label=label, error=EngineFilesError, exact_dict=True,
    )
    if fields["role"] not in ("both", "prefill", "decode"):
        raise EngineFilesError(f"{label} role must be 'both', 'prefill' or 'decode'")
    indices = fields["gpus"]
    if type(indices) is not list or not indices or any(
        type(gpu) is not int or not 0 <= gpu < gpus for gpu in indices
    ):
        raise EngineFilesError(f"{label} gpus must list one or more of the lane's GPUs, 0 to {gpus - 1}")
    env = _settings(fields["env"], f"{label} env", _CLOSED_ENV)
    if not all(isinstance(value, str) for value in env.values()):
        raise EngineFilesError(f"{label} env values must be strings")
    return Server(fields["role"], tuple(indices), _settings(fields["args"], f"{label} args", _CLOSED_ARGS), env)


def parse_serve(raw: bytes, *, gpus: int) -> tuple[tuple[Server, ...], dict]:
    """Check serve.json for a lane of ``gpus`` GPUs and return its servers in order and its router arguments.

    Only the closed names are refused. No table holds the open ones, because a changed file can set anything.
    """

    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=lambda pairs: duplicate_key_pairs(
            pairs, label=SERVE, error=EngineFilesError))
    except EngineFilesError:
        raise
    except (ValueError, RecursionError) as exc:
        raise EngineFilesError(f"{SERVE} is not JSON: {exc}") from None
    require_exact_fields(
        document, fields=frozenset({"servers", "router"}), label=SERVE, error=EngineFilesError, exact_dict=True,
    )
    if type(document["servers"]) is not list:
        raise EngineFilesError(f"{SERVE} servers must be a list")
    servers = tuple(_server(row, f"{SERVE} server {index}", gpus) for index, row in enumerate(document["servers"]))
    if {server.role for server in servers} not in ({"both"}, {"prefill", "decode"}):
        raise EngineFilesError(f"{SERVE} needs only 'both' servers, or at least one 'prefill' and one 'decode'")
    claimed = [gpu for server in servers for gpu in server.gpus]
    if len(set(claimed)) != len(claimed):
        raise EngineFilesError(f"{SERVE} gives a GPU out twice: {sorted(claimed)}")
    router = _settings(document["router"], f"{SERVE} router", _CLOSED_ARGS)
    if router and len(servers) == 1:
        raise EngineFilesError(f"{SERVE} sets router arguments, but one server runs without a router")
    return servers, router


def serve_document(servers: Iterable[Server], router: dict) -> bytes:
    """Write the one canonical serve.json the launcher reads, whatever order or spacing the entry used."""

    rows = [{"role": row.role, "gpus": list(row.gpus), "args": row.args, "env": row.env} for row in servers]
    try:
        return json.dumps(
            {"servers": rows, "router": router}, allow_nan=False, ensure_ascii=False, separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except ValueError as exc:  # NaN, infinity or half a surrogate pair, which Python's parser lets through
        raise EngineFilesError(f"{SERVE} holds a value JSON cannot carry: {exc}") from None


def scan(root: Path) -> int:
    """Print what the validator reads from an entry folder, or why it refuses it, for ``goldsplit scan``."""

    try:
        entry = read_entry(root, gpus=MAX_GPUS)
    except EngineFilesError as exc:
        print(f"  [VIOLATIONS] {exc}")
        return 2
    print(f"  [clean] {len(entry.files)} files, {sum(size for *_, size in entry.files)} bytes, digest {entry.digest}")
    for server in entry.serve or ():
        print(f"  [clean] {server.role} server on GPUs {', '.join(map(str, server.gpus))}: "
              f"{len(server.args)} arguments, {len(server.env)} environment variables")
    if entry.serve is None:
        print(f"  [clean] no {SERVE}: served with the arena's own settings")
    return 0


def tree_digest(root: Path) -> str:
    """Name a package folder by its paths, bytes and link targets; modes and times stay out."""

    rows = []
    for path in sorted(Path(root).rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            rows.append([name, "link", os.readlink(path)])
        elif path.is_file():
            rows.append([name, "file", sha256_hex(path.read_bytes())])
    return canonical_digest("goldsplit.engine-files.tree", rows)


def _overlay(package: Path, name: str, data: bytes) -> None:
    """Put one entry file into a merged package, replacing a link there instead of writing through it."""

    folder = package
    *parents, leaf = PurePosixPath(name).parts[1:]
    for part in parents:
        folder = folder / part
        if folder.is_symlink() or folder.is_file():
            raise EngineFilesError(f"{name}: the installed package has a link or a file at {part!r}, not a folder")
        if not folder.exists():
            folder.mkdir()
            folder.chmod(0o755)
    target = folder / leaf
    if target.is_dir() and not target.is_symlink():
        raise EngineFilesError(f"{name} is a folder in the installed package")
    target.unlink(missing_ok=True)
    target.write_bytes(data)
    target.chmod(0o644)  # the container reads it as another user, whatever the worker's umask is
    if target.suffix == ".py":  # bytecode compiled without a source check would serve stock's file in silence
        for stale in folder.glob(f"__pycache__/{glob.escape(target.stem)}.*.pyc"):
            stale.unlink()


def merge_tree(base: Path, entry_root: Path, entry: Entry, destination: Path) -> None:
    """Lay an entry's files over a copy of ``base`` at ``destination``.

    ``base`` and ``destination`` are the package folder itself, so ``destination`` mounts over the path
    :func:`export_base` returned. The base is copied, because a hard link would carry a later write or
    chmod back into it. ``destination`` must not exist and appears only once it is whole.
    """

    base, destination = Path(base), Path(destination)
    if destination.exists():
        raise FileExistsError(f"merged tree already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as staged:
        package = Path(staged) / PACKAGE
        shutil.copytree(base, package, symlinks=True)
        for name, digest, _size in entry.files:
            data = (Path(entry_root) / name).read_bytes()
            if sha256_hex(data) != digest:
                raise RuntimeError(f"{entry_root}/{name} is not the file this entry was read with")
            _overlay(package, name, data)
        package.rename(destination)


def export_base(docker: str, image_id: str, destination: Path, *, python: str = "/usr/bin/python3.12") -> str:
    """Copy the installed package out of a pinned image, without a network, and return its path in the image.

    ``destination`` becomes the package folder itself and :func:`tree_digest` names it. The image and the path
    stay in ``<destination>.json``, so a later call for the same image starts no container. Two callers must
    not export to one destination at once.
    """

    destination = Path(destination)
    record = destination.with_name(f"{destination.name}.json")
    if destination.exists():
        kept = json.loads(record.read_bytes())
        if kept["image_id"] != image_id:
            raise RuntimeError(f"{destination} was copied out of image {kept['image_id']}, not {image_id}")
        return kept["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    for stale in destination.parent.glob(f".{destination.name}.*"):  # an export that was killed half way
        shutil.rmtree(stale)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as staged:
        archive = Path(staged) / "package.tar"
        with archive.open("wb") as output:
            done = subprocess.run(
                [docker, "run", "--rm", "--pull=never", "--network=none", "--log-driver=none",
                 f"--entrypoint={python}", image_id, "-I", "-c", _EXPORT],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.PIPE, timeout=EXPORT_TIMEOUT_S,
            )
        if done.returncode:
            detail = done.stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(f"cannot copy {PACKAGE} out of image {image_id}: {detail}")
        with tarfile.open(archive) as members:
            path = members.next().name
            members.extractall(staged, filter="tar")
        record.write_text(json.dumps({"image_id": image_id, "path": f"/{path}"}) + "\n")
        (Path(staged) / path).rename(destination)
    return f"/{path}"
