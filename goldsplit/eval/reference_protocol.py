"""Exact binary wire for one candidate-free pristine-reference session.

The controller derives requests from retained B/C/B-prime trajectories. The
worker returns only primitive teacher logprobs and entropies; it never receives
a verdict, quality threshold, or miner identity. Session orchestration and the
final ``t_session_digest`` deliberately live outside this module.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Callable

from goldsplit._strict import require_digest, require_int
from goldsplit.stack_identity import sha256_hex


ROLE_TOKEN_REQUEST_MAGIC = b"ORQ4"
# ORQ4 with each role's sampling seed after its inputs. The evidence wire is ORE3: the token that was the
# teacher's argmax is its seeded pick.
SEEDED_REQUEST_MAGIC = b"ORQ5"
_ROLE_MAGICS = (ROLE_TOKEN_REQUEST_MAGIC, SEEDED_REQUEST_MAGIC)
ENTROPY_EVIDENCE_MAGIC = b"ORE3"
FRAME_HEADER_BYTES = 8
MAX_REQUEST_BYTES = 384 * 1024 * 1024
MAX_EVIDENCE_BYTES = 512 * 1024 * 1024
MAX_PROMPTS = 4096
MAX_PROMPT_BYTES = 4_194_304
MAX_TOTAL_PROMPT_BYTES = 256_000_000
MAX_TOKENS = 32_768
MAX_TOKEN_ID = 2_147_483_647
MAX_INDEX = 0xFFFFFFFE

ROLE_NAMES = ("baseline", "candidate", "stock_control")
_ROLE_COUNT = len(ROLE_NAMES)
_LOGPROB_MIN = -1_000_000.0
_LOGPROB_MAX = 1e-4

_REQUEST_HEADER = struct.Struct(">16s32s32s16s16sIII")
_PROMPT_HEADER = struct.Struct(">32sI")
_U32 = struct.Struct(">I")
_SEED = struct.Struct(">Q")
_EVIDENCE_HEADER = struct.Struct(">16s32s32s32s16s16sIIII")
_EVIDENCE_PROMPT = struct.Struct(">32sI32s")
_TOKEN_ENTROPY_EVIDENCE = struct.Struct(">fIf")
_F32 = struct.Struct(">f")


class ReferenceProtocolError(ValueError):
    """A reference frame is malformed, ambiguous, or outside its bounds."""


def _digest(value: object, field: str) -> str:
    return require_digest(value, field=field, error=ReferenceProtocolError)


def _binding(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 32
        or any(char not in "0123456789abcdef" for char in value)
        or value == "0" * 32
    ):
        raise ReferenceProtocolError(f"{field} must be nonzero lowercase 128-bit hex")
    return value


def _integer(value: object, field: str, low: int, high: int) -> int:
    return require_int(value, field=field, error=ReferenceProtocolError, minimum=low, maximum=high)


def _tuple(value: object, field: str) -> tuple:
    if not isinstance(value, (tuple, list)):
        raise ReferenceProtocolError(f"{field} must be an array")
    return tuple(value)


def _f32(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReferenceProtocolError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not _LOGPROB_MIN <= result <= _LOGPROB_MAX:
        raise ReferenceProtocolError(f"{field} is nonfinite or outside the logprob bound")
    return _F32.unpack(_F32.pack(result))[0]


def _roles(value: object, expected: type, field: str) -> tuple:
    rows = _tuple(value, field)
    if len(rows) != _ROLE_COUNT or any(type(row) is not expected for row in rows):
        raise ReferenceProtocolError(f"{field} must contain baseline/candidate/stock-control")
    return rows


@dataclass(frozen=True)
class ReferenceRoleInput:
    output_ids: tuple[int, ...]
    input_ids: tuple[int, ...] = ()
    # The seed the role's engine sampled this response with (goldsplit.integrations.sglang_seeded).
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.seed is not None:
            _integer(self.seed, "role sampling seed", 0, 2**63 - 1)
        outputs = tuple(
            _integer(value, "output token ID", 0, MAX_TOKEN_ID)
            for value in _tuple(self.output_ids, "output IDs")
        )
        ids = _tuple(self.input_ids, "role canonical input IDs")
        if ids:
            if len(ids) > MAX_PROMPT_BYTES // _U32.size:
                raise ReferenceProtocolError("role canonical prompt exceeds its byte bound")
            for token in ids:
                _integer(token, "role prompt token ID", 0, MAX_TOKEN_ID)
        if not outputs:
            raise ReferenceProtocolError("role output token coverage is empty")
        object.__setattr__(self, "output_ids", outputs)
        object.__setattr__(self, "input_ids", ids)

    @property
    def input_bytes(self) -> bytes:
        return struct.pack(f">{len(self.input_ids)}I", *self.input_ids) if self.input_ids else b""


@dataclass(frozen=True)
class ReferencePromptInput:
    """One prompt's three rollouts and canonical replay input IDs."""

    prompt_digest: str
    roles: tuple[ReferenceRoleInput, ReferenceRoleInput, ReferenceRoleInput]
    input_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_digest", _digest(self.prompt_digest, "prompt digest"))
        ids = _tuple(self.input_ids, "canonical input IDs")
        if not ids or len(ids) > MAX_PROMPT_BYTES // _U32.size:
            raise ReferenceProtocolError("canonical prompt is empty or outside its bound")
        for token in ids:
            _integer(token, "prompt token ID", 0, MAX_TOKEN_ID)
        object.__setattr__(self, "input_ids", ids)
        object.__setattr__(self, "roles", _roles(self.roles, ReferenceRoleInput, "prompt roles"))

    @property
    def input_bytes(self) -> bytes:
        """Wire input bytes: canonical token IDs packed as big-endian uint32."""
        return struct.pack(f">{len(self.input_ids)}I", *self.input_ids)


@dataclass(frozen=True)
class ReferenceRequest:
    session_id: str
    launch_digest: str
    plan_digest: str
    request_id: str
    nonce: str
    request_index: int
    tokens_per_prompt: int
    prompts: tuple[ReferencePromptInput, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "session_id", _binding(self.session_id, "session ID"))
        object.__setattr__(self, "launch_digest", _digest(self.launch_digest, "launch digest"))
        object.__setattr__(self, "plan_digest", _digest(self.plan_digest, "plan digest"))
        object.__setattr__(self, "request_id", _binding(self.request_id, "request ID"))
        object.__setattr__(self, "nonce", _binding(self.nonce, "nonce"))
        if len({self.session_id, self.request_id, self.nonce}) != 3:
            raise ReferenceProtocolError("session, request, and nonce bindings must be distinct")
        object.__setattr__(self, "request_index", _integer(self.request_index, "request index", 0, MAX_INDEX))
        object.__setattr__(self, "tokens_per_prompt", _integer(self.tokens_per_prompt, "token count", 1, MAX_TOKENS))
        prompts = _tuple(self.prompts, "reference prompts")
        if not 1 <= len(prompts) <= MAX_PROMPTS or any(type(row) is not ReferencePromptInput for row in prompts):
            raise ReferenceProtocolError("reference prompt coverage is invalid")
        keys = tuple(row.prompt_digest for row in prompts)
        if keys != tuple(sorted(set(keys))):
            raise ReferenceProtocolError("reference prompts must be unique and digest-sorted")
        seeded = {role.seed is not None for row in prompts for role in row.roles}
        if len(seeded) != 1:
            raise ReferenceProtocolError("reference request seeds every role or none")
        total_text = sum(len(row.input_bytes) for row in prompts)
        if total_text > MAX_TOTAL_PROMPT_BYTES:
            raise ReferenceProtocolError("reference prompt bytes exceed the aggregate bound")
        if max(self.token_counts) != self.tokens_per_prompt:
            raise ReferenceProtocolError("request token maximum differs from its geometry")
        for prompt, count in zip(prompts, self.token_counts, strict=True):
            for role in prompt.roles:
                if len(role.output_ids) != count:
                    raise ReferenceProtocolError("request role geometry differs from its header")
        object.__setattr__(self, "prompts", prompts)
        _request_payload_size(self)

    @property
    def token_counts(self) -> tuple[int, ...]:
        return tuple(len(prompt.roles[0].output_ids) for prompt in self.prompts)

    @property
    def request_magic(self) -> bytes:
        return SEEDED_REQUEST_MAGIC if self.prompts[0].roles[0].seed is not None else ROLE_TOKEN_REQUEST_MAGIC

    @property
    def evidence_magic(self) -> bytes:
        return ENTROPY_EVIDENCE_MAGIC


@dataclass(frozen=True)
class ReferenceTokenEvidence:
    target_logprob: float
    true_argmax_token_id: int
    teacher_entropy: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_logprob", _f32(self.target_logprob, "target logprob"))
        object.__setattr__(self, "true_argmax_token_id", _integer(self.true_argmax_token_id, "true argmax token", 0, MAX_TOKEN_ID))
        if isinstance(self.teacher_entropy, bool) or not isinstance(self.teacher_entropy, (int, float)):
            raise ReferenceProtocolError("teacher entropy must be numeric")
        ent = float(self.teacher_entropy)
        if not math.isfinite(ent) or not 0.0 <= ent <= -_LOGPROB_MIN:
            raise ReferenceProtocolError("teacher entropy is nonfinite or outside its bound")
        object.__setattr__(self, "teacher_entropy", _F32.unpack(_F32.pack(ent))[0])


@dataclass(frozen=True)
class ReferenceRoleEvidence:
    tokens: tuple[ReferenceTokenEvidence, ...]

    def __post_init__(self) -> None:
        rows = _tuple(self.tokens, "reference token evidence")
        if not rows or any(type(row) is not ReferenceTokenEvidence for row in rows):
            raise ReferenceProtocolError("reference token evidence is invalid")
        object.__setattr__(self, "tokens", rows)


@dataclass(frozen=True)
class ReferencePromptEvidence:
    prompt_digest: str
    prompt_token_count: int
    prompt_token_sha256: str
    roles: tuple[ReferenceRoleEvidence, ReferenceRoleEvidence, ReferenceRoleEvidence]

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_digest", _digest(self.prompt_digest, "prompt digest"))
        object.__setattr__(self, "prompt_token_count", _integer(self.prompt_token_count, "prompt token count", 1, MAX_INDEX))
        object.__setattr__(self, "prompt_token_sha256", _digest(self.prompt_token_sha256, "prompt-token digest"))
        object.__setattr__(self, "roles", _roles(self.roles, ReferenceRoleEvidence, "evidence roles"))


@dataclass(frozen=True)
class ReferenceEvidence:
    session_id: str
    launch_digest: str
    plan_digest: str
    request_sha256: str
    request_id: str
    nonce: str
    request_index: int
    vocab_size: int
    prompts: tuple[ReferencePromptEvidence, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "session_id", _binding(self.session_id, "session ID"))
        object.__setattr__(self, "launch_digest", _digest(self.launch_digest, "launch digest"))
        object.__setattr__(self, "plan_digest", _digest(self.plan_digest, "plan digest"))
        object.__setattr__(self, "request_sha256", _digest(self.request_sha256, "request digest"))
        object.__setattr__(self, "request_id", _binding(self.request_id, "request ID"))
        object.__setattr__(self, "nonce", _binding(self.nonce, "nonce"))
        object.__setattr__(self, "request_index", _integer(self.request_index, "request index", 0, MAX_INDEX))
        object.__setattr__(self, "vocab_size", _integer(self.vocab_size, "vocabulary size", 1, MAX_TOKEN_ID + 1))
        prompts = _tuple(self.prompts, "reference evidence prompts")
        if not prompts or any(type(row) is not ReferencePromptEvidence for row in prompts):
            raise ReferenceProtocolError("reference evidence prompt coverage is invalid")
        object.__setattr__(self, "prompts", prompts)


def _request_payload_size(request: ReferenceRequest) -> int:
    total = _REQUEST_HEADER.size
    seeds = _ROLE_COUNT * _SEED.size if request.request_magic == SEEDED_REQUEST_MAGIC else 0
    for prompt, count in zip(request.prompts, request.token_counts, strict=True):
        geometry = _ROLE_COUNT * count * _U32.size + seeds
        role_inputs = sum(_U32.size + len(role.input_bytes) for role in prompt.roles)
        total += _PROMPT_HEADER.size + _U32.size + len(prompt.input_bytes) + geometry + role_inputs
    if total > MAX_REQUEST_BYTES:
        raise ReferenceProtocolError("reference request exceeds its hard byte bound")
    return total


def _frame(magic: bytes, payload: bytes, maximum: int) -> bytes:
    if len(payload) > maximum:
        raise ReferenceProtocolError("reference frame exceeds its hard byte bound")
    return magic + struct.pack(">I", len(payload)) + payload


def _payload(frame: bytes, magic: bytes, maximum: int, label: str) -> bytes:
    if not isinstance(frame, bytes) or len(frame) < FRAME_HEADER_BYTES:
        raise ReferenceProtocolError(f"{label} frame is truncated")
    if frame[:4] != magic:
        raise ReferenceProtocolError(f"{label} frame magic/version mismatch")
    size = struct.unpack(">I", frame[4:8])[0]
    if size > maximum or len(frame) != FRAME_HEADER_BYTES + size:
        raise ReferenceProtocolError(f"{label} frame has an invalid size")
    return frame[8:]


def encode_reference_request(request: ReferenceRequest) -> bytes:
    if type(request) is not ReferenceRequest:
        raise ReferenceProtocolError("reference request is not typed")
    payload = bytearray(_REQUEST_HEADER.pack(
        bytes.fromhex(request.session_id), bytes.fromhex(request.launch_digest),
        bytes.fromhex(request.plan_digest), bytes.fromhex(request.request_id),
        bytes.fromhex(request.nonce), request.request_index, len(request.prompts),
        request.tokens_per_prompt,
    ))
    for prompt, count in zip(request.prompts, request.token_counts, strict=True):
        text = prompt.input_bytes
        payload.extend(_PROMPT_HEADER.pack(bytes.fromhex(prompt.prompt_digest), len(text)))
        payload.extend(_U32.pack(count))
        payload.extend(text)
        for role in prompt.roles:
            rbytes = role.input_bytes
            payload.extend(_U32.pack(len(rbytes)))
            payload.extend(rbytes)
            if role.seed is not None:
                payload.extend(_SEED.pack(role.seed))
            for token in role.output_ids:
                payload.extend(_U32.pack(token))
    if len(payload) != _request_payload_size(request):  # pragma: no cover
        raise AssertionError("reference request encoder violated its size table")
    return _frame(request.request_magic, bytes(payload), MAX_REQUEST_BYTES)


def decode_reference_request(frame: bytes) -> ReferenceRequest:
    magic = frame[:4] if isinstance(frame, bytes) and frame[:4] in _ROLE_MAGICS else ROLE_TOKEN_REQUEST_MAGIC
    payload = _payload(frame, magic, MAX_REQUEST_BYTES, "reference request")
    if len(payload) < _REQUEST_HEADER.size:
        raise ReferenceProtocolError("reference request binding is truncated")
    (session, launch, plan, request_id, nonce, request_index, prompt_count,
     token_count) = _REQUEST_HEADER.unpack_from(payload)
    if not 1 <= prompt_count <= MAX_PROMPTS:
        raise ReferenceProtocolError("reference request prompt count is invalid")
    _integer(request_index, "request index", 0, MAX_INDEX)
    _integer(token_count, "token count", 1, MAX_TOKENS)
    offset = _REQUEST_HEADER.size

    def take(size: int) -> bytes:
        nonlocal offset
        if size < 0 or offset + size > len(payload):
            raise ReferenceProtocolError("reference request is truncated")
        result = payload[offset:offset + size]
        offset += size
        return result

    prompts = []
    for _ in range(prompt_count):
        prompt_digest, text_size = _PROMPT_HEADER.unpack(take(_PROMPT_HEADER.size))
        count = _U32.unpack(take(_U32.size))[0]
        _integer(count, "prompt token count", 1, token_count)
        if text_size > MAX_PROMPT_BYTES or text_size % _U32.size:
            raise ReferenceProtocolError("canonical input bytes are invalid")
        text = tuple(row[0] for row in struct.iter_unpack(">I", take(text_size)))
        roles = []
        for _role in range(_ROLE_COUNT):
            rsize = _U32.unpack(take(_U32.size))[0]
            if rsize > MAX_PROMPT_BYTES or rsize % _U32.size:
                raise ReferenceProtocolError("role canonical input bytes are invalid")
            role_ids = tuple(row[0] for row in struct.iter_unpack(">I", take(rsize)))
            seed = _SEED.unpack(take(_SEED.size))[0] if magic == SEEDED_REQUEST_MAGIC else None
            outputs = tuple(_U32.unpack(take(_U32.size))[0] for _ in range(count))
            roles.append(ReferenceRoleInput(outputs, role_ids, seed))
        prompts.append(ReferencePromptInput(prompt_digest.hex(), tuple(roles), text))
    if offset != len(payload):
        raise ReferenceProtocolError("reference request contains trailing bytes")
    result = ReferenceRequest(
        session.hex(), launch.hex(), plan.hex(), request_id.hex(), nonce.hex(),
        request_index, token_count, tuple(prompts),
    )
    if encode_reference_request(result) != frame:
        raise ReferenceProtocolError("reference request encoding is not canonical")
    return result


def request_sha256(request: ReferenceRequest) -> str:
    return sha256_hex(encode_reference_request(request))


def read_reference_request(read: Callable[[int], bytes]) -> ReferenceRequest:
    """Bound the frame before reading its payload from the worker's exact reader."""
    header = read(FRAME_HEADER_BYTES)
    if header[:4] not in _ROLE_MAGICS:
        raise ReferenceProtocolError("reference request frame magic/version mismatch")
    size = _U32.unpack(header[4:])[0]
    if size > MAX_REQUEST_BYTES:
        raise ReferenceProtocolError("reference request exceeds its hard byte bound")
    return decode_reference_request(header + read(size))


def expected_evidence_payload_bytes(request: ReferenceRequest) -> int:
    if type(request) is not ReferenceRequest:
        raise ReferenceProtocolError("reference request is not typed")
    total = (_EVIDENCE_HEADER.size + len(request.prompts) * _EVIDENCE_PROMPT.size
             + _ROLE_COUNT * sum(request.token_counts) * _TOKEN_ENTROPY_EVIDENCE.size)
    if total > MAX_EVIDENCE_BYTES:
        raise ReferenceProtocolError("reference evidence exceeds its hard byte bound")
    return total


def _bind_evidence(evidence: ReferenceEvidence, request: ReferenceRequest) -> None:
    expected = (
        request.session_id, request.launch_digest, request.plan_digest,
        request_sha256(request), request.request_id, request.nonce,
        request.request_index,
    )
    actual = (
        evidence.session_id, evidence.launch_digest, evidence.plan_digest,
        evidence.request_sha256, evidence.request_id, evidence.nonce,
        evidence.request_index,
    )
    if actual != expected or len(evidence.prompts) != len(request.prompts):
        raise ReferenceProtocolError("reference evidence binds another request")
    if tuple(row.prompt_digest for row in evidence.prompts) != tuple(
        row.prompt_digest for row in request.prompts
    ):
        raise ReferenceProtocolError("reference evidence prompt order differs from request")
    for prompt, expected_prompt, count in zip(evidence.prompts, request.prompts, request.token_counts, strict=True):
        if (
            prompt.prompt_token_count != len(expected_prompt.input_ids)
            or prompt.prompt_token_sha256 != sha256_hex(expected_prompt.input_bytes)
        ):
            raise ReferenceProtocolError("reference evidence changed the canonical input IDs")
        for role in prompt.roles:
            if len(role.tokens) != count:
                raise ReferenceProtocolError("reference evidence geometry differs from request")
            if any(token.true_argmax_token_id >= evidence.vocab_size for token in role.tokens):
                raise ReferenceProtocolError("reference evidence argmax exceeds vocabulary")


def encode_reference_evidence(evidence: ReferenceEvidence, request: ReferenceRequest) -> bytes:
    if type(evidence) is not ReferenceEvidence or type(request) is not ReferenceRequest:
        raise ReferenceProtocolError("reference evidence/request is not typed")
    _bind_evidence(evidence, request)
    payload = bytearray(_EVIDENCE_HEADER.pack(
        bytes.fromhex(evidence.session_id), bytes.fromhex(evidence.launch_digest),
        bytes.fromhex(evidence.plan_digest), bytes.fromhex(evidence.request_sha256),
        bytes.fromhex(evidence.request_id), bytes.fromhex(evidence.nonce),
        evidence.request_index, len(evidence.prompts), request.tokens_per_prompt,
        evidence.vocab_size,
    ))
    for prompt in evidence.prompts:
        payload.extend(_EVIDENCE_PROMPT.pack(
            bytes.fromhex(prompt.prompt_digest), prompt.prompt_token_count,
            bytes.fromhex(prompt.prompt_token_sha256),
        ))
        for role in prompt.roles:
            for token in role.tokens:
                payload.extend(_TOKEN_ENTROPY_EVIDENCE.pack(
                    token.target_logprob, token.true_argmax_token_id, token.teacher_entropy
                ))
    if len(payload) != expected_evidence_payload_bytes(request):  # pragma: no cover
        raise AssertionError("reference evidence encoder violated its size table")
    return _frame(request.evidence_magic, bytes(payload), MAX_EVIDENCE_BYTES)


def decode_reference_evidence(frame: bytes, request: ReferenceRequest) -> ReferenceEvidence:
    payload = _payload(frame, request.evidence_magic, MAX_EVIDENCE_BYTES, "reference evidence")
    expected = expected_evidence_payload_bytes(request)
    if len(payload) != expected:
        raise ReferenceProtocolError("reference evidence has the wrong exact size")
    (session, launch, plan, request_digest, request_id, nonce, request_index,
     prompt_count, token_count, vocab_size) = _EVIDENCE_HEADER.unpack_from(payload)
    if (prompt_count, token_count) != (len(request.prompts), request.tokens_per_prompt):
        raise ReferenceProtocolError("reference evidence geometry binding mismatch")
    offset = _EVIDENCE_HEADER.size
    prompts = []
    for count in request.token_counts:
        prompt_digest, prompt_tokens, prompt_token_digest = _EVIDENCE_PROMPT.unpack_from(payload, offset)
        offset += _EVIDENCE_PROMPT.size
        roles = []
        for _role in range(_ROLE_COUNT):
            tokens = []
            for _position in range(count):
                target, argmax, entropy = _TOKEN_ENTROPY_EVIDENCE.unpack_from(payload, offset)
                offset += _TOKEN_ENTROPY_EVIDENCE.size
                tokens.append(ReferenceTokenEvidence(target, argmax, entropy))
            roles.append(ReferenceRoleEvidence(tuple(tokens)))
        prompts.append(ReferencePromptEvidence(
            prompt_digest.hex(), prompt_tokens, prompt_token_digest.hex(), tuple(roles)
        ))
    if offset != len(payload):  # pragma: no cover - exact size already proves it
        raise ReferenceProtocolError("reference evidence contains trailing bytes")
    result = ReferenceEvidence(
        session.hex(), launch.hex(), plan.hex(), request_digest.hex(),
        request_id.hex(), nonce.hex(), request_index, vocab_size, tuple(prompts),
    )
    _bind_evidence(result, request)
    if encode_reference_evidence(result, request) != frame:
        raise ReferenceProtocolError("reference evidence encoding is not canonical")
    return result


__all__ = [
    "ENTROPY_EVIDENCE_MAGIC", "FRAME_HEADER_BYTES", "MAX_EVIDENCE_BYTES",
    "MAX_REQUEST_BYTES", "ROLE_TOKEN_REQUEST_MAGIC", "SEEDED_REQUEST_MAGIC",
    "ROLE_NAMES", "ReferenceEvidence", "ReferencePromptEvidence",
    "ReferencePromptInput", "ReferenceProtocolError", "ReferenceRequest",
    "ReferenceRoleEvidence", "ReferenceRoleInput", "ReferenceTokenEvidence",
    "decode_reference_evidence", "decode_reference_request",
    "encode_reference_evidence", "encode_reference_request",
    "expected_evidence_payload_bytes", "request_sha256", "read_reference_request",
]
