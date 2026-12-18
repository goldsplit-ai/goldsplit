"""Stable artifact I/O used by crash-safe remote request planning."""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import stat
import tarfile
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from goldsplit.chain.publication import WorkerBundlePublication, reopen_worker_bundle
from goldsplit.chain.remote_worker_spool import (
    MAX_ARTIFACT_BYTES,
    NATIVE_ARTIFACT_MANIFEST,
    fail,
    require_closed,
    require_digest,
    require_int,
    spool_canonical_json,
    tar_info,
)


QUALIFICATION_ARTIFACT_ROLES = (
    "qualification_payload",
    "candidate_publication",
    "qualification_checkpoint",
)
_PLANNED_ARTIFACT_FIELDS = frozenset({"role", "sha256", "size"})


@dataclass(frozen=True)
class PlannedQualificationArtifact:
    """One path-free artifact identity retained by a request plan."""

    role: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        if self.role not in QUALIFICATION_ARTIFACT_ROLES:
            fail("qualification plan artifact role is not closed")
        require_digest(self.sha256, "qualification plan artifact digest")
        require_int(
            self.size,
            "qualification plan artifact size",
            maximum=MAX_ARTIFACT_BYTES,
        )

    def to_dict(self) -> dict[str, object]:
        return {"role": self.role, "sha256": self.sha256, "size": self.size}

    @classmethod
    def from_dict(cls, value: object) -> "PlannedQualificationArtifact":
        row = require_closed(value, _PLANNED_ARTIFACT_FIELDS, "planned artifact")
        return cls(row["role"], row["sha256"], row["size"])


def qualification_source_map(
    artifact_inputs: Sequence[tuple[str, Path]],
) -> tuple[tuple[str, Path], ...]:
    """Close qualification inputs to one payload plus its ordered carriers."""

    rows = tuple((role, source) for role, source in artifact_inputs)
    require_qualification_roles(tuple(role for role, _source in rows))
    return rows


def require_qualification_roles(roles: tuple[str, ...]) -> None:
    """Keep candidate carriers ordered, followed by at most one checkpoint."""
    if roles and roles[-1] == "qualification_checkpoint":
        roles = roles[:-1]
    if (
        len(roles) < 2
        or roles[0] != "qualification_payload"
        or any(role != "candidate_publication" for role in roles[1:])
    ):
        fail("qualification artifact inputs are not one payload plus its carriers")


def _stream_stable_file(
    path: Path,
    *,
    on_chunk: Callable[[bytes], None],
    max_size: int | None = None,
    expected_mode: int | None = None,
    expected_size: int | None = None,
    chunk_size: int = 1 << 20,
    label: str = "planned artifact",
) -> tuple[int, str]:
    """Read a regular, single-link file while proving its inode and bytes stay fixed."""

    try:
        before = path.lstat()
        if (
            not stat.S_ISREG(before.st_mode)
            or stat.S_ISLNK(before.st_mode)
            or before.st_nlink != 1
            or before.st_size < 0
            or (max_size is not None and before.st_size > max_size)
            or (expected_mode is not None and stat.S_IMODE(before.st_mode) != expected_mode)
            or (expected_size is not None and before.st_size != expected_size)
        ):
            fail(f"{label} shape is unsafe")
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        digest = hashlib.sha256()
        size = 0
        try:
            opened = os.fstat(descriptor)
            identity = (
                before.st_dev,
                before.st_ino,
                before.st_mode,
                before.st_nlink,
                before.st_size,
            )
            if identity != (
                opened.st_dev,
                opened.st_ino,
                opened.st_mode,
                opened.st_nlink,
                opened.st_size,
            ):
                fail(f"{label} changed while opening")
            while chunk := os.read(descriptor, chunk_size):
                on_chunk(chunk)
                digest.update(chunk)
                size += len(chunk)
            after = os.fstat(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        fail(f"{label} cannot be reopened: {exc}")
    if (
        identity
        != (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_nlink,
            after.st_size,
        )
        or before.st_mtime_ns != after.st_mtime_ns
        or size != before.st_size
    ):
        fail(f"{label} changed while reading")
    return size, digest.hexdigest()


def stable_artifact_identity(path: Path) -> tuple[int, str]:
    """Hash one regular, single-link source while proving stable identity."""

    if not isinstance(path, Path) or not path.is_absolute():
        fail("planned artifact source must be an absolute Path")
    return _stream_stable_file(
        path,
        on_chunk=lambda _chunk: None,
        max_size=MAX_ARTIFACT_BYTES,
        label="planned artifact source",
    )


def copy_stable_artifact(
    source: Path,
    destination: Path,
    *,
    expected_size: int,
    expected_sha256: str,
) -> None:
    """Copy, fsync, and revalidate an artifact against a planned identity."""

    try:
        with destination.open("xb") as output:
            size, digest = _stream_stable_file(
                source,
                on_chunk=output.write,
                expected_size=expected_size,
                label="planned artifact",
            )
            output.flush()
            os.fsync(output.fileno())
    except OSError as exc:
        fail(f"planned artifact cannot be copied: {exc}")
    if size != expected_size or digest != expected_sha256:
        fail("planned artifact bytes or identity changed")
    os.chmod(destination, 0o400)


def publication_archive(publication: object, destination: Path) -> None:
    """Copy one exact WorkerBundlePublication into a path-free worker archive."""

    if type(publication) is not WorkerBundlePublication:
        fail("remote transport requires an exact WorkerBundlePublication")
    root = publication.root
    if root.is_symlink() or not root.is_dir():
        fail("worker publication root is unavailable or symlinked")
    try:
        reopened = reopen_worker_bundle(
            root,
            publication.content_hash,
            expected_publication_digest=publication.publication_digest,
            expected_receipt_digest=publication.digest,
        )
    except Exception as exc:
        fail(f"worker publication cannot be reopened before transport: {exc}")
    if reopened.to_dict() != publication.to_dict():
        fail("reopened worker publication differs before transport")

    def stable_bytes(path: Path, *, size: int | None, sha256: str | None) -> bytes:
        chunks: list[bytes] = []
        _read_size, digest = _stream_stable_file(
            path,
            on_chunk=chunks.append,
            expected_mode=0o444,
            expected_size=size,
            chunk_size=4 << 20,
            label="worker publication file",
        )
        if sha256 is not None and digest != sha256:
            fail("worker publication bytes differ from retained inventory")
        return b"".join(chunks)

    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    os.close(descriptor)
    try:
        manifest = (
            spool_canonical_json(
                {
                    "publication": publication.to_dict(),
                    "schema": "goldsplit-remote-worker-publication-v1",
                }
            )
            + b"\n"
        )
        with tarfile.open(temporary, "w") as archive:
            archive.addfile(
                tar_info("publication.json", len(manifest)), io.BytesIO(manifest)
            )
            native_manifest = stable_bytes(
                root / NATIVE_ARTIFACT_MANIFEST, size=None, sha256=None
            )
            if len(native_manifest) > 16 << 20:
                fail("worker publication native manifest exceeds its hard bound")
            archive.addfile(
                tar_info(f"bundle/{NATIVE_ARTIFACT_MANIFEST}", len(native_manifest)),
                io.BytesIO(native_manifest),
            )
            for row in publication.files:
                relative = Path(row.path)
                if relative.is_absolute() or ".." in relative.parts:
                    fail("worker publication inventory contains an unsafe path")
                data = stable_bytes(
                    root.joinpath(*relative.parts), size=row.size, sha256=row.sha256
                )
                archive.addfile(
                    tar_info(f"bundle/{relative.as_posix()}", len(data)),
                    io.BytesIO(data),
                )
        if Path(temporary).stat().st_size > MAX_ARTIFACT_BYTES:
            fail("worker publication archive exceeds transport limit")
        os.chmod(temporary, 0o400)
        os.replace(temporary, destination)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


__all__ = [
    "PlannedQualificationArtifact",
    "QUALIFICATION_ARTIFACT_ROLES",
    "copy_stable_artifact",
    "publication_archive",
    "qualification_source_map",
    "stable_artifact_identity",
]
