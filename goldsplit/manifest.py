"""Bundle manifest parsing and validation.

A *bundle* is what a miner submits: a directory (or tarball) containing a
``manifest.toml`` plus kernel source and optional eligibility metadata. The
manifest is **data**, not code — it declares which slots the bundle claims to
implement and where the source lives. The validator reads it; the miner never
runs code at this stage.

This module is pure-Python (no torch/GPU) so the whole intake/validation path
runs anywhere.

Bundle layout::

    bundle/
      manifest.toml
      kernels/
        silu_and_mul.py        # exposes the slot's `entry` callable
        silu_and_mul.cu        # optional: declared via ops.cuda_sources (sanctioned
                                # inspectable CUDA source; compiled only by a
                                # validator-reviewed patcher, see goldsplit/rebuild.py)
      metadata/
        silu_and_mul.json      # optional eligibility (dtypes, arch, max dims)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from goldsplit.seams import WEIGHTS


def _load_toml(p: Path) -> dict:
    """Parse a TOML file using whatever backend is available.

    Prefers stdlib ``tomllib`` (3.11+), then ``tomli`` (the de-facto 3.10
    backend, same binary-mode API), then the older ``toml`` package.
    """
    try:
        import tomllib  # type: ignore

        with p.open("rb") as f:
            return tomllib.load(f)
    except ModuleNotFoundError:
        pass
    try:
        import tomli  # type: ignore

        with p.open("rb") as f:
            return tomli.load(f)
    except ModuleNotFoundError:
        pass
    import toml  # type: ignore

    return toml.loads(p.read_text())


# ``abi_version`` is part of committed bundle bytes and the selected-payload identity.
ABI_VERSION = "goldsplit-op-abi-v0"
SUPPORTED_ABI_VERSIONS = frozenset({ABI_VERSION})
_ID_RE = re.compile(r"^[0-9A-Za-z._\-]+$")
DEFAULT_VARIANT = "default"
WEIGHTS_SUFFIX = ".safetensors"
# The one target whose manifest declares no rows: the paths of an entry's files say what it replaces.
ENGINE_FILES_TARGET = "engine_files"


class ManifestError(ValueError):
    """Raised when a manifest is malformed or violates a structural rule."""


@dataclass(frozen=True)
class OpEntry:
    slot: str
    source: str  # bundle-relative path to the kernel module, or to the tensors of the ``weights`` address
    entry: str  # callable name inside the module; empty for ``weights``, which is data
    dtypes: tuple[str, ...]
    architectures: tuple[str, ...]
    metadata: str | None
    variant: str = DEFAULT_VARIANT
    prepare: str | None = None  # optional 2nd callable (weight-prep) for (prepare, forward) slots
    # Sanctioned "CUDA source" tier: bundle-relative paths to inspectable ``.cu``/``.cuh``
    # sources declared for this op. Compiled only by a validator-reviewed patcher
    # (rebuild.json — a different track); this module only validates the declaration is
    # well-formed and safe to point at. Declaring a path here is what lets scan_tree (see
    # goldsplit/sandbox.py) treat the file as sanctioned instead of an unscanned stray binary.
    cuda_sources: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompetitionEntry:
    """A bundle's requested validator-owned contribution target.

    This table is syntax only.  The miner may request an identifier and assert
    whether it expects a singleton slot or a registered atomic target, but it
    cannot declare members, overlap, displacement, or allowed features.  Those
    are resolved independently by :mod:`goldsplit.target_catalog`.
    """

    target: str
    mode: str
    arena: str = ""


@dataclass(frozen=True)
class Manifest:
    bundle_id: str
    abi_version: str
    ops: tuple[OpEntry, ...]
    raw: dict[str, Any] = field(default_factory=dict)
    competition: CompetitionEntry | None = None


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ManifestError(msg)


def _safe_relpath(root: Path, rel: str, *, kind: str) -> Path:
    """Resolve ``rel`` under ``root`` and refuse to escape the bundle.

    Rejects absolute paths, ``..`` traversal, and symlinks that resolve outside
    ``root``. Returns the resolved path (which must exist).
    """
    _require(isinstance(rel, str) and rel != "", f"{kind} path must be a non-empty string")
    _require(not rel.startswith("/"), f"{kind} path must be relative: {rel!r}")
    p = (root / rel).resolve()
    root_resolved = root.resolve()
    _require(
        p == root_resolved or root_resolved in p.parents,
        f"{kind} path escapes bundle root: {rel!r}",
    )
    _require(p.exists(), f"{kind} not found: {rel!r}")
    _require(p.is_file(), f"{kind} must be a file: {rel!r}")
    return p


_CUDA_SOURCE_SUFFIXES = (".cu", ".cuh")


def _validate_cuda_source(root: Path, rel: str, *, slot: str) -> Path:
    """Validate one declared ``cuda_sources`` entry: exists, resolves inside the bundle,
    is a regular non-symlink file, and has a ``.cu``/``.cuh`` suffix.

    Mirrors ``_safe_relpath``'s containment check but additionally refuses symlinks
    (a bundle-relative symlink could point a "reviewed" .cu path at file contents
    outside the reviewed tree even while resolving inside the bundle boundary) and
    restricts the suffix so this declaration can't be used to sneak an arbitrary file
    past scan_tree's binary-suffix rejection under the "sanctioned CUDA source" cover.
    """
    kind = "cuda_sources"
    _require(isinstance(rel, str) and rel != "", f"ops ({slot}) {kind} path must be a non-empty string")
    _require(not rel.startswith("/"), f"ops ({slot}) {kind} path must be relative: {rel!r}")
    unresolved = root / rel
    _require(not unresolved.is_symlink(), f"ops ({slot}) {kind} must not be a symlink: {rel!r}")
    p = unresolved.resolve()
    root_resolved = root.resolve()
    _require(
        p == root_resolved or root_resolved in p.parents,
        f"ops ({slot}) {kind} path escapes bundle root: {rel!r}",
    )
    _require(p.exists(), f"ops ({slot}) {kind} not found: {rel!r}")
    _require(not p.is_symlink(), f"ops ({slot}) {kind} must not be a symlink: {rel!r}")
    _require(p.is_file(), f"ops ({slot}) {kind} must be a regular file: {rel!r}")
    _require(
        p.suffix in _CUDA_SOURCE_SUFFIXES,
        f"ops ({slot}) {kind} must be .cu or .cuh: {rel!r}",
    )
    return p




def load_manifest(bundle_root: str | Path) -> Manifest:
    """Load and structurally validate ``manifest.toml`` under ``bundle_root``.

    Validates schema and path-safety only. It does NOT import or execute any
    miner code (that is ``goldsplit.sandbox``'s job) and it does NOT check the slot
    contract numerically (that is ``goldsplit.miner_check``'s and qualification's job).
    """
    root = Path(bundle_root).resolve()
    _require(root.is_dir(), f"bundle root is not a directory: {root}")
    manifest_path = root / "manifest.toml"
    _require(manifest_path.is_file(), f"manifest.toml not found in {root}")

    try:
        data = _load_toml(manifest_path)
    except Exception as exc:  # noqa: BLE001 - surface parse errors cleanly
        raise ManifestError(f"failed to parse manifest.toml: {exc}") from exc

    bundle_id = str(data.get("bundle_id", "")).strip()
    _require(bool(bundle_id), "manifest must set a non-empty bundle_id")
    _require(bool(_ID_RE.match(bundle_id)), f"bundle_id has illegal chars: {bundle_id!r}")

    abi = str(data.get("abi_version", "")).strip()
    _require(
        abi in SUPPORTED_ABI_VERSIONS,
        f"unsupported abi_version {abi!r}; supported versions are "
        f"{sorted(SUPPORTED_ABI_VERSIONS)!r}",
    )

    ops_raw, competition_raw = data.get("ops"), data.get("competition")
    if isinstance(competition_raw, dict) and competition_raw.get("target") == ENGINE_FILES_TARGET:
        _require(ops_raw is None, f"a manifest for target {ENGINE_FILES_TARGET!r} takes no [[ops]]")
        ops_raw = []
    else:
        _require(isinstance(ops_raw, list) and ops_raw, "manifest must contain a non-empty [[ops]] list")

    ops: list[OpEntry] = []
    seen_variants: dict[str, dict[str, bool]] = {}
    for i, op in enumerate(ops_raw):
        _require(isinstance(op, dict), f"ops[{i}] must be a table")
        slot = str(op.get("slot", "")).strip()
        _require(bool(slot), f"ops[{i}] missing 'slot'")
        variant_explicit = "variant" in op
        raw_variant = op.get("variant", DEFAULT_VARIANT)
        _require(
            isinstance(raw_variant, str),
            f"ops[{i}] ({slot}) 'variant' must be a string",
        )
        variant = raw_variant.strip()
        _require(
            bool(variant) and bool(_ID_RE.match(variant)),
            f"ops[{i}] ({slot}) 'variant' must be a simple identifier: {variant!r}",
        )
        prior = seen_variants.setdefault(slot, {})
        if prior:
            _require(
                variant_explicit and all(prior.values()),
                f"duplicate slot {slot!r} requires every row to declare an explicit "
                "unique 'variant' identifier",
            )
        _require(
            variant not in prior,
            f"duplicate variant {variant!r} for slot {slot!r}",
        )
        prior[variant] = variant_explicit

        source = str(op.get("source", "")).strip()
        entry = str(op.get("entry", "")).strip()
        _require(bool(source), f"ops[{i}] ({slot}) missing 'source'")
        if slot == WEIGHTS:
            # Data the engine loads and never runs, so nothing that describes a callable belongs on the row.
            _require(
                set(op) == {"slot", "source"} and source.endswith(WEIGHTS_SUFFIX),
                f"ops[{i}] ({slot}) takes a {WEIGHTS_SUFFIX} 'source' and no other field",
            )
            _safe_relpath(root, source, kind="source")
            ops.append(OpEntry(slot, source, "", (), (), None))
            continue
        _require(bool(entry) and entry.isidentifier(), f"ops[{i}] ({slot}) 'entry' must be a python identifier")

        prepare = op.get("prepare")
        if prepare is not None:
            prepare = str(prepare).strip()
            _require(prepare.isidentifier(), f"ops[{i}] ({slot}) 'prepare' must be a python identifier")

        # Path-safety check now (existence + containment); content scanning later.
        _safe_relpath(root, source, kind="source")

        metadata = op.get("metadata")
        if metadata is not None:
            metadata = str(metadata).strip()
            _safe_relpath(root, metadata, kind="metadata")

        def _string_array(name: str) -> tuple[str, ...]:
            raw = op.get(name, ())
            _require(
                isinstance(raw, (list, tuple)),
                f"ops[{i}] ({slot}) {name!r} must be an array of strings",
            )
            _require(
                all(isinstance(value, str) and value.strip() for value in raw),
                f"ops[{i}] ({slot}) {name!r} must contain non-empty strings",
            )
            return tuple(value.strip() for value in raw)

        dtypes = _string_array("dtypes")
        archs = _string_array("architectures")

        cuda_sources_raw = op.get("cuda_sources", ())
        _require(
            isinstance(cuda_sources_raw, (list, tuple)),
            f"ops[{i}] ({slot}) 'cuda_sources' must be a list of paths",
        )
        for cs in cuda_sources_raw:
            _validate_cuda_source(root, cs, slot=slot)
        cuda_sources = tuple(str(cs) for cs in cuda_sources_raw)

        known = {"slot", "variant", "source", "entry", "prepare", "dtypes", "architectures",
                 "metadata", "cuda_sources"}
        extra = {k: v for k, v in op.items() if k not in known}

        ops.append(
            OpEntry(
                slot=slot,
                source=source,
                entry=entry,
                dtypes=dtypes,
                architectures=archs,
                metadata=metadata,
                variant=variant,
                prepare=prepare,
                cuda_sources=cuda_sources,
                extra=extra,
            )
        )

    competition: CompetitionEntry | None = None
    if competition_raw is not None:
        _require(
            isinstance(competition_raw, dict),
            "top-level 'competition' must be a {target, mode} table",
        )
        unknown = set(competition_raw) - {"target", "mode", "arena"}
        _require(not unknown, f"competition has unknown keys: {sorted(unknown)}")

        raw_target = competition_raw.get("target")
        _require(
            isinstance(raw_target, str),
            "competition 'target' must be a string",
        )
        target = raw_target.strip()
        _require(
            bool(target) and bool(_ID_RE.match(target)),
            f"competition 'target' must be a simple identifier: {target!r}",
        )

        raw_mode = competition_raw.get("mode")
        _require(
            isinstance(raw_mode, str),
            "competition 'mode' must be a string",
        )
        mode = raw_mode.strip()
        _require(mode == "slot", "competition 'mode' must be 'slot'")
        arena = competition_raw.get("arena", "")
        _require(
            isinstance(arena, str) and (not arena or bool(re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,255}", arena))),
            "competition 'arena' must be a canonical arena identifier",
        )
        competition = CompetitionEntry(target=target, mode=mode, arena=arena)

    return Manifest(
        bundle_id=bundle_id,
        abi_version=abi,
        ops=tuple(ops),
        raw=data,
        competition=competition,
    )


def resolve_source(bundle_root: str | Path, op: OpEntry) -> Path:
    """Return the absolute, containment-checked path to an op's source file."""
    return _safe_relpath(Path(bundle_root), op.source, kind="source")


def resolve_cuda_sources(bundle_root: str | Path, op: OpEntry) -> tuple[Path, ...]:
    """Return the absolute, containment-checked paths to an op's declared ``cuda_sources``.

    Re-validates (cheap; these are small source files) rather than trusting the
    manifest was loaded from this exact ``bundle_root`` — same posture as
    ``resolve_source``.
    """
    root = Path(bundle_root)
    return tuple(_validate_cuda_source(root, cs, slot=op.slot) for cs in op.cuda_sources)


def declared_files(bundle_root: str | Path, manifest: Manifest) -> frozenset[Path]:
    """Every file the manifest declares that is not Python: CUDA sources and the entry's own weights.

    The shape ``goldsplit.sandbox.scan_tree`` wants for its declared-allowlist parameter.
    """
    weights = {resolve_source(bundle_root, op) for op in manifest.ops if op.slot == WEIGHTS}
    return all_declared_cuda_sources(bundle_root, manifest) | weights


def all_declared_cuda_sources(bundle_root: str | Path, manifest: Manifest) -> frozenset[Path]:
    """Resolved, deduped set of every ``cuda_sources`` path declared across all ops."""
    root = Path(bundle_root)
    out: set[Path] = set()
    for op in manifest.ops:
        out.update(resolve_cuda_sources(root, op))
    return frozenset(out)
