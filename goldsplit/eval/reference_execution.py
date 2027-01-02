"""Pristine teacher logprob execution with prefix-sorted deduplication.

Flattens ``(prompt, role)`` calls across a ``ReferenceRequest``, deduplicates
identical ``(input_ids, output_ids, seed)`` tasks, and runs unique calls sorted
by ``(input_ids[:64], len(input_ids))`` for radix/block prefix reuse.
"""

from __future__ import annotations

import hashlib
import math
import struct

from goldsplit.eval.engine_worker import CandidateEngineFailure
from goldsplit.eval.oci_session_protocol import SessionProtocolError
from goldsplit.eval.reference_protocol import (
    ReferenceEvidence,
    ReferencePromptEvidence,
    ReferenceRoleEvidence,
    ReferenceTokenEvidence,
    request_sha256,
)


def _canonical_prompt_ids(prompt: tuple[int, ...]) -> list[int]:
    ids = list(prompt)
    if not ids or any(type(t) is not int or not 0 <= t <= 2_147_483_647 for t in ids):
        raise SessionProtocolError("pristine reference tokenization is invalid")
    return ids


def _tokenizer_vocab_size(engine: object) -> int:
    tokenizer = getattr(getattr(engine, "tokenizer_manager", None), "tokenizer", None)
    try:
        size = len(tokenizer)
    except (TypeError, AttributeError):
        size = getattr(tokenizer, "vocab_size", None)
    if type(size) is not int or not 1 <= size <= 2_147_483_648:
        raise SessionProtocolError("pristine reference vocabulary is invalid")
    return size


def _logprob_entry(value: object, *, label: str) -> tuple[float, int]:
    if not isinstance(value, (tuple, list)) or len(value) < 2:
        raise SessionProtocolError(f"pristine reference {label} entry is malformed")
    lp, tid = value[0], value[1]
    if isinstance(lp, bool) or not isinstance(lp, (int, float)) or not math.isfinite(float(lp)) or type(tid) is not int:
        raise SessionProtocolError(f"pristine reference {label} entry is invalid: logprob={lp!r}, token_id={tid!r}")
    return float(lp), tid


def _execute_roles(engine: object, prompt_ids: list[list[int]], role_inputs: list[object],
                   *, vocab_size: int) -> list[ReferenceRoleEvidence]:
    output_ids = [list(getattr(r, "output_ids")) for r in role_inputs]
    if any(token >= vocab_size for rows in output_ids for token in rows):
        raise SessionProtocolError("pristine reference request contains an OOV token")
    outputs = getattr(engine, "generate", None)
    if not callable(outputs):
        raise SessionProtocolError("pristine reference does not expose generate()")
    rows = outputs(
        input_ids=[prefix + resp for prefix, resp in zip(prompt_ids, output_ids, strict=True)],
        # A role's seed has the engine report its seeded pick at each position in the place of the argmax.
        sampling_params=[{"temperature": 0.0, "max_new_tokens": 0, "ignore_eos": True,
                          **({} if getattr(r, "seed", None) is None else {"sampling_seed": r.seed})}
                         for r in role_inputs],
        logprob_start_len=[max(0, len(prefix) - 1) for prefix in prompt_ids],
        return_logprob=True, top_logprobs_num=2,
    )
    rows = [rows] if isinstance(rows, dict) else rows
    if not isinstance(rows, list) or len(rows) != len(role_inputs):
        raise SessionProtocolError("pristine reference returned wrong prompt coverage")
    parsed_rows: list[ReferenceRoleEvidence] = []
    for response, row in zip(output_ids, rows, strict=True):
        meta = row.get("meta_info") if isinstance(row, dict) else None
        if not isinstance(meta, dict):
            raise SessionProtocolError("pristine reference output metadata is missing")
        targets, top_one = meta.get("input_token_logprobs"), meta.get("input_top_logprobs")
        if not isinstance(targets, list) or not isinstance(top_one, list):
            raise SessionProtocolError("pristine reference omitted teacher logprobs")
        targets, top_one = targets[-len(response):], top_one[-len(response):]
        if not (len(targets) == len(top_one) == len(response)):
            raise SessionProtocolError("pristine reference teacher coverage is incomplete")
        tokens = []
        for expected, raw_target, raw_top in zip(response, targets, top_one, strict=True):
            target_lp, target_id = _logprob_entry(raw_target, label="target")
            if target_id != expected:
                raise SessionProtocolError("pristine reference scored the wrong target")
            if not isinstance(raw_top, list) or len(raw_top) != 2:
                raise SessionProtocolError("pristine reference true-argmax evidence is malformed")
            _argmax_lp, argmax_id = _logprob_entry(raw_top[0], label="argmax")
            if not 0 <= argmax_id < vocab_size:
                raise SessionProtocolError("pristine reference argmax is out of vocabulary")
            neg_ent, ent_id = _logprob_entry(raw_top[1], label="entropy")
            if ent_id != 0 or neg_ent > 1e-4:
                raise SessionProtocolError("pristine reference teacher entropy entry is malformed")
            tokens.append(ReferenceTokenEvidence(target_lp, argmax_id, max(0.0, -neg_ent)))
        parsed_rows.append(ReferenceRoleEvidence(tuple(tokens)))
    return parsed_rows


def reference_evidence(engine: object, request: object) -> ReferenceEvidence:
    """Score every prompt/role in ``request`` via deduplicated prefix-sorted engine calls."""
    prompt_ids = [_canonical_prompt_ids(item.input_ids) for item in request.prompts]
    base_tuples = [tuple(ids) for ids in prompt_ids]
    vocab_size = _tokenizer_vocab_size(engine)
    unique: dict[tuple, list] = {}
    for p_idx, (prompt, base_ids, base_tup) in enumerate(zip(request.prompts, prompt_ids, base_tuples, strict=True)):
        for r_idx, role in enumerate(prompt.roles):
            ids_list = _canonical_prompt_ids(role.input_ids) if role.input_ids else base_ids
            ids_tup = tuple(ids_list) if role.input_ids else base_tup
            if r_idx == 1 and max(*ids_tup, *role.output_ids) >= vocab_size:  # as anyone's fault it held the entry, to be sent again
                raise CandidateEngineFailure(f"a reply holds token {max(*ids_tup, *role.output_ids)}, and the model has {vocab_size}")
            key = (ids_tup, role.output_ids, role.seed)
            unique.setdefault(key, [ids_list, ids_tup, role, []])[3].append((p_idx, r_idx))
    ordered = sorted(unique.values(), key=lambda e: (e[1][:64], len(e[1])))
    parsed_rows = _execute_roles(engine, [e[0] for e in ordered], [e[2] for e in ordered], vocab_size=vocab_size)
    role_grid: list[list[ReferenceRoleEvidence | None]] = [[None, None, None] for _ in request.prompts]
    for entry, role_ev in zip(ordered, parsed_rows, strict=True):
        for p_idx, r_idx in entry[3]:
            role_grid[p_idx][r_idx] = role_ev
    prompts = tuple(
        ReferencePromptEvidence(p.prompt_digest, len(ids), hashlib.sha256(struct.pack(f">{len(ids)}I", *ids)).hexdigest(), tuple(role_grid[i]))  # type: ignore[arg-type]
        for i, (p, ids) in enumerate(zip(request.prompts, prompt_ids, strict=True))
    )
    return ReferenceEvidence(request.session_id, request.launch_digest, request.plan_digest, request_sha256(request),
                             request.request_id, request.nonce, request.request_index, vocab_size, prompts)


__all__ = ["reference_evidence"]
