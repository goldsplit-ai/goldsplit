"""A bundle's own weights: the one safetensors file its ``weights`` address names.

Each tensor in the file stands in for the checkpoint tensor of the same name while the engine loads the
model (``goldsplit.integrations.sglang_weights``). Stock, its reference and the teacher load the checkpoint
untouched, so what a change costs in quality is measured against the original model.

The file is data. Nothing in it is imported or run, so this module reads it with the standard library alone
and serves intake, the scan and the engine alike.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from goldsplit._strict import truthy_flag
from goldsplit.manifest import load_manifest, resolve_source
from goldsplit.seams import WEIGHTS as ADDRESS

INPUT_SCALE = ".input_scale"

_MAX_HEADER_BYTES = 8 * 1024 * 1024
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{0,255}\Z")
_WIDTH = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I16": 2, "U16": 2, "F16": 2,
          "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}
# The bytes that spell infinity or NaN in each 8-bit float, and the exponent that does in each 16-bit one.
_NONFINITE_BYTES = {"F8_E4M3": (0x7F, 0xFF), "F8_E8M0": (0xFF,), "F8_E5M2": (*range(0x7C, 0x80), *range(0xFC, 0x100))}
_NONFINITE_EXPONENT = {"F16": 0x7C00, "BF16": 0x7F80}


class EntryWeightsError(ValueError):
    """A bundle's weights file is malformed or changes what an entry may not change."""


@dataclass(frozen=True)
class Tensor:
    """One tensor of the file. ``data`` holds its raw little-endian bytes."""

    dtype: str
    shape: tuple[int, ...]
    data: memoryview

    def numbers(self, code: str) -> memoryview:
        return memoryview(bytes(self.data)).cast(code)


def _unique(pairs):
    found = dict(pairs)
    if len(found) != len(pairs):
        raise EntryWeightsError("weights header names a tensor twice")
    return found


def read(path: str | Path) -> dict[str, Tensor]:
    """Parse the file, refusing anything but a gapless safetensors layout of usable numbers."""

    raw = Path(path).read_bytes()
    size = int.from_bytes(raw[:8], "little")
    if not 2 <= size <= min(_MAX_HEADER_BYTES, len(raw) - 8):
        raise EntryWeightsError("weights file has no safetensors header")
    try:
        header = json.loads(raw[8:8 + size], object_pairs_hook=_unique)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise EntryWeightsError(f"weights header is not JSON: {exc}") from None
    if not isinstance(header, dict):
        raise EntryWeightsError("weights header is not an object")
    header.pop("__metadata__", None)
    rows = []
    for name, row in header.items():
        fields = row if isinstance(row, dict) else {}
        dtype, shape, offsets = (fields.get(key) for key in ("dtype", "shape", "data_offsets"))
        if (_NAME.match(name) is None or len(fields) != 3 or not isinstance(dtype, str) or dtype not in _WIDTH
                or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int for n in (*shape, *offsets)) or min((*shape, 1)) < 1 or offsets[0] < 0
                or offsets[1] - offsets[0] != math.prod(shape) * _WIDTH[dtype]):
            raise EntryWeightsError(f"weights header describes {name!r} badly")
        rows.append((*offsets, name, dtype, tuple(shape)))
    body, end, tensors = memoryview(raw)[8 + size:], 0, {}
    for start, stop, name, dtype, shape in sorted(rows):
        if start != end or stop > len(body):
            raise EntryWeightsError(f"weights file does not hold {name!r} where its header says")
        tensor, end = Tensor(dtype, shape, body[start:stop]), stop
        if name.endswith(INPUT_SCALE) and (dtype != "F32" or shape or not 0 < tensor.numbers("f")[0] < math.inf):
            raise EntryWeightsError(f"{name!r} must be one positive F32 number")
        if not _finite(tensor):
            raise EntryWeightsError(f"{name!r} holds an infinite or undefined value")
        tensors[name] = tensor
    if not rows or end != len(body):
        raise EntryWeightsError("weights file holds no tensor, or bytes that no tensor names")
    return tensors


def _finite(tensor: Tensor) -> bool:
    if tensor.dtype in _NONFINITE_BYTES:
        return not set(_NONFINITE_BYTES[tensor.dtype]).intersection(tensor.data)
    if tensor.dtype in _NONFINITE_EXPONENT:
        mask = _NONFINITE_EXPONENT[tensor.dtype]
        return all(value & mask != mask for value in set(tensor.numbers("H")))
    if tensor.dtype in ("F32", "F64"):
        return all(map(math.isfinite, tensor.numbers("f" if tensor.dtype == "F32" else "d")))
    return True


def check(path: str | Path) -> dict[str, Tensor]:
    """Read the file and hold it to what an entry may change.

    The router picks which experts serve a token. A changed one can starve experts of every token, which is
    dropping them with their count unchanged, and a bundle may not drop experts that stock keeps.
    """

    tensors = read(path)
    check_names(tensors)
    return tensors


def check_names(tensors) -> None:
    for name in tensors:
        if {"gate", "router"}.intersection(name.split(".")[:-1]):
            raise EntryWeightsError(f"{name!r} belongs to the expert router, which an entry may not change")


def digest(path: str | Path) -> str:
    """Identity of the tensors alone, blind to the file's order and metadata."""

    found = hashlib.sha256()
    for name, tensor in sorted(read(path).items(), key=lambda row: row[0]):
        found.update(json.dumps([name, tensor.dtype, tensor.shape]).encode())
        found.update(hashlib.sha256(tensor.data).digest())
    return found.hexdigest()


def of_bundle(root: str | Path) -> Path | None:
    """The weights file of a bundle or an assembled engine tree, if it names one."""

    return next((resolve_source(root, op) for op in load_manifest(root).ops if op.slot == ADDRESS), None)


def identity(root: str | Path) -> str:
    """The digest of a bundle's weights, or "" for one that serves the checkpoint's."""

    path = of_bundle(root)
    return "" if path is None else digest(path)


def admit(root: str | Path) -> None:
    """Refuse at intake a bundle whose weights change what an entry may not change."""

    path = of_bundle(root)
    if path is not None:
        check(path)


def active() -> Path | None:
    """The file this process serves over the checkpoint: none on stock, or for an entry without weights."""

    root = os.environ.get("GOLDSPLIT_BUNDLE_PATH", "").strip()
    return of_bundle(root) if root and truthy_flag(os.environ.get("GOLDSPLIT_ACTIVE")) else None
