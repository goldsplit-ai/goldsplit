"""Native multi-turn token replay over the isolated engine session exchange.

Replays sealed pre-tokenized real-text coding/agent trajectories directly over
``session.exchange()`` without an external HTTP client, supporting decoupled
``(active_concurrency L, resident_sessions S)``, recorded pause-order arrival, clean
per-load cache flushes, validator-sealed ideal prefix-cache accounting, host-clocked
streaming ITL bounds, and real generated-output continuation (``feedback_turns``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import struct
import time
from bisect import bisect_right
from dataclasses import replace

from goldsplit.eval import pd_engine
from goldsplit.eval.agent_slice import SliceManifest
from goldsplit.eval.oci_session_protocol import BatchRequest
from goldsplit.eval.phase_latency import _cache_report
from goldsplit.eval.service_capacity import LoadRead, ServiceEvidenceError, TurnRecord, _scored_span


SALT_TOKENS = 16


def _lcp_len(left: list[int] | tuple[int, ...], right: list[int] | tuple[int, ...]) -> int:
    limit = min(len(left), len(right))
    i = 0
    while i < limit and left[i] == right[i]:
        i += 1
    return i


def _load_session_turns(current: SliceManifest, sessions: int, start: int = 0) -> list[tuple[str, list[dict]]]:
    rows: list[tuple[str, list[dict]]] = []
    for index, session in enumerate(current.sessions[start:start + sessions], start):
        path = current.directory / f"{index:03d}_{session.id}.json"
        trace = json.loads(path.read_text(encoding="utf-8"))
        turns = trace.get("turns")
        if type(turns) is not list or len(turns) != session.main_turns or session.inner_requests != 0:
            raise ServiceEvidenceError(f"multi-turn session {session.id!r} differs from manifest turn counts")
        rows.append((session.id, turns))
    return rows


def _opening(turn: dict, nonce: str) -> tuple[int, ...]:
    """A conversation's first prompt. Where the slice names ``salt_at``, tokens the session's first nonce picks go in there.

    The conversations are public text, so an entry could read the sealed ones before the clock starts, if a crash
    message had ever named them. ``salt_at`` lies behind the system prompt that all of them share. What follows the salt
    is a prompt nobody could have read earlier, and the shared part stays as cacheable as it is in service."""
    ids, at = tuple(turn["prompt_ids"]), turn.get("salt_at")
    if at is None:
        return ids
    if type(at) is not int or not 0 < at < len(ids) or not nonce:
        raise ServiceEvidenceError("salted opening lacks its position or its session's nonce")
    draw = hashlib.shake_256(b"goldsplit/opening-salt/v1\0" + nonce.encode()).digest(4 * SALT_TOKENS)
    salt = tuple(ids[at + value % (len(ids) - at)] for value in struct.unpack(f">{SALT_TOKENS}I", draw))
    return ids[:at] + salt + ids[at:]


def _turn_prompt(
    turns: list[dict], ordinal: int, prev_prompt: tuple[int, ...] | None,
    prev_out: tuple[int, ...] | None, *, feedback: bool, nonce: str = "",
) -> tuple[tuple[int, ...], int]:
    """Derive exact token IDs and validator-sealed ideal cached prefix length for one turn.

    ``nonce`` is the one the session's first request was sent with."""
    turn = turns[ordinal]
    if ordinal == 0 or (feedback and "prompt_ids" in turn and "delta_ids" not in turn and turn.get("opening")):
        # A session may go on to a new conversation, whose opening is a timed turn that reuses only a shared prefix.
        ids = _opening(turn, nonce)
        return ids, _lcp_len(prev_prompt, ids) if ordinal else 0
    if feedback:
        if prev_prompt is None or prev_out is None:
            raise ServiceEvidenceError("feedback turn lacks prior turn output")
        if "delta_ids" in turn:
            delta = tuple(turn["delta_ids"])
        else:
            prev_turn = turns[ordinal - 1]
            full = turn["prompt_ids"]
            asst_len = int(prev_turn.get("asst_len", prev_turn["out_len"]))
            start = min(len(full), len(prev_turn["prompt_ids"]) + asst_len)
            delta = tuple(full[start:])
        prefix = prev_prompt + prev_out
        return prefix + delta, len(prefix)
    ids = tuple(turn["prompt_ids"])
    prev_static = turns[ordinal - 1]["prompt_ids"]
    return ids, _lcp_len(prev_static, ids)


def reconstruct_turn_inputs(
    current: SliceManifest, sessions: int, outputs_by_turn: dict[tuple[str, int], tuple[int, ...]],
    *, feedback: bool, start: int = 0, nonces: dict[str, str] | None = None,
) -> dict[tuple[str, int], tuple[int, ...]]:
    """Deterministically reconstruct every turn's canonical input IDs from the sealed slice, the retained outputs and
    the nonce each session's first request was sent with."""
    result: dict[tuple[str, int], tuple[int, ...]] = {}
    for root_id, turns in _load_session_turns(current, sessions, start):
        prev_prompt: tuple[int, ...] | None = None
        prev_out: tuple[int, ...] | None = None
        for ordinal in range(len(turns)):
            ids, _ = _turn_prompt(turns, ordinal, prev_prompt, prev_out, feedback=feedback,
                                  nonce=(nonces or {}).get(root_id, ""))
            result[(root_id, ordinal)] = ids
            prev_prompt = ids
            if feedback:
                prev_out = outputs_by_turn[(root_id, ordinal)]
    return result


def pause_load_at(traces: list[tuple[str, list[dict]]], floor_tps: float, stagger_s: float):
    """The trace's own count of turns in flight at a virtual due time, for ``_Arrival``'s ``load_at``.

    A turn holds a slot from its due time for its output at the contract's decode floor, and a session's next turn
    is due after the pause the trace recorded: the timeline ``_Arrival`` orders releases by. Sessions open over a
    period sized so the count averages the sealed load, and the timeline is folded onto that period as if the
    slice replayed end to end, so the count neither climbs while sessions open nor sags while the last finish.
    An engine, slower while more are in flight, spends longer at the higher counts than this timeline does.
    """
    period, starts, ends, laps = len(traces) * stagger_s, [], [], 0
    for order, (_root, turns) in enumerate(traces):
        due = order * stagger_s
        for ordinal, turn in enumerate(turns):
            service = int(turn["out_len"]) / max(1.0, floor_tps)
            begin = due % period
            end = begin + service % period
            laps += int(service // period) + (end > period)  # in flight across the fold, and once per whole period
            starts.append(begin)
            ends.append(end - period if end > period else end)
            if ordinal + 1 < len(turns):
                # The association ``_Arrival.done`` uses, so each due time here is the one it asks about.
                due = due + service + float(turns[ordinal + 1].get("think_time") or 0.0)
    starts.sort()
    ends.sort()
    return lambda due: max(1, laps + bisect_right(starts, due % period) - bisect_right(ends, due % period))


def _credit_deliveries(read, work, share, deliveries):
    """A speculative burst arrives together. Never interpolate a rate across a missing step."""
    _, completed = _scored_span(read, work, share, True)
    cutoff = max(record.request_end_ns for record in completed)
    counts = [cutoff]
    for record in read.records:
        times = deliveries[record.root_session_id, record.ordinal]
        if (not times or times[-1][1] != record.output_tokens
                or times[-1][0] > record.request_end_ns or times[0][0] < record.request_start_ns):
            raise ServiceEvidenceError("stream does not cover the host request")
        index = bisect_right(times, (cutoff, record.output_tokens))
        counts.append(times[index - 1][1] if index else 0)
    return replace(read, stream_credit=tuple(counts))


async def run_multiturn_load_read(session, plan, current: SliceManifest, load: int) -> LoadRead:
    """Execute one decoupled ``(load, sessions_at(load))`` real-text multi-turn window."""
    from goldsplit.eval.agent_replay import _Arrival, _Placement, _record_load_read

    output = plan.output_directory
    output.mkdir(parents=True, exist_ok=False)
    nsess = plan.sessions_at(load)
    traces = _load_session_turns(current, nsess, plan.session_start(load))
    offset_ns = time.time_ns() - round(session.clock() * 1e9)
    (output / "clock.json").write_text(json.dumps({
        "clock": "host-monotonic-to-unix-ns", "offset_ns": offset_ns,
    }) + "\n")

    def to_ns(value: float) -> int:
        return offset_ns + round(value * 1e9)

    first_batch_index = session.next_batch_index
    total_out = sum(int(t["out_len"]) for _rid, turns in traces for t in turns)
    # Sessions open over 70% of the window's length at the decode floor, or over all of it under pause load, whose
    # count then repeats over that period with the sealed load as its mean.
    stagger_s = (
        (1.0 if plan.pause_load else 0.7) * total_out / max(1.0, load * plan.contract.decode_floor_tps * nsess)
        if plan.pause_order and nsess > load and not plan.seed_turns
        else 0.0
    )
    placement = _Placement(pd_engine.routes(dict(session.plan.engine_config.engine_kwargs)))
    rounds = _Arrival(
        nsess if plan.pause_order else load,
        session.clock,
        load if plan.pause_order else None,
        open_stagger_s=stagger_s,
        load_at=pause_load_at(traces, plan.contract.decode_floor_tps, stagger_s) if plan.pause_load else None,
        seeded=plan.seed_turns, crowd=placement.crowd if plan.seed_turns else None,
    )
    records: list[TurnRecord] = []
    batch_rows: list[object] = []
    bridge_lines: list[str] = []
    share = float(current.rules.get("stream_credit_share", 0))
    deliveries = {}

    async with session.exchange() as exchange:
        async def run_session_turns(sess_order: int, root_id: str, turns: list[dict]) -> None:
            prev_prompt: tuple[int, ...] | None = None
            prev_out: tuple[int, ...] | None = None
            first_nonce = ""
            for ordinal, turn in enumerate(turns):
                out_len, nonce = int(turn["out_len"]), secrets.token_hex(16)
                first_nonce = first_nonce or nonce
                pause_next = (
                    float(turns[ordinal + 1].get("think_time") or 0.0)
                    if ordinal + 1 < len(turns)
                    else None
                )
                ids, ideal_cached = _turn_prompt(
                    turns, ordinal, prev_prompt, prev_out, feedback=plan.feedback_turns, nonce=first_nonce,
                )
                req_id = secrets.token_hex(16)
                rank = None
                try:
                    est_turn_s = out_len / max(1.0, plan.contract.decode_floor_tps)
                    stamp, dispatch_ord = await rounds.hold(req_id, (sess_order, ordinal, pause_next, est_turn_s))
                    batch_index = first_batch_index + dispatch_ord
                    rank = placement.acquire(sess_order)
                    request = BatchRequest(
                        session.session_id, session.plan.launch_digest,
                        req_id, nonce, batch_index, (), out_len, 0,
                        session.plan.temperature, len(ids), True, (ids,), rank,
                    )
                    if batch_index == session.plan.warmup_count and session.boundary_callback:
                        session.boundary_callback("before_first_timed", batch_index, session.deadline)
                    cache: dict[str, object] = {}
                    times = []

                    def on_progress(message: dict) -> None:
                        if share:
                            # The exchange checks each boundary against the output IDs and enforces order.
                            count = out_len if message["boundary"] == "last" else message.get("completion_tokens", 1)
                            times.append((to_ns(session.clock()), count))
                        if message.get("boundary") == "last":
                            cache.update(_cache_report(message))

                    row = await exchange.execute(
                        request,
                        deadline=min(session.deadline, session.clock() + session.batch_timeout_s),
                        on_progress=on_progress,
                    )
                finally:
                    if rank is not None:
                        placement.release(rank)
                    rounds.done(req_id)
                prompt = row.evidence.prompts[0]
                prev_prompt = ids
                prev_out = tuple(prompt.output_ids)
                max_itl_ns = round(row.prompt_max_itl_s[0] * 1e9) if row.prompt_max_itl_s else None
                record = TurnRecord(
                    root_id, "main", ordinal, to_ns(stamp), to_ns(row.request_started_at),
                    to_ns(row.request_started_at + row.prompt_latencies[0][0]),
                    to_ns(row.response_completed_at), prompt.prompt_tokens, len(prompt.output_ids),
                    "ok", cache.get("cached_tokens"), max_itl_ns, ideal_cached,
                )
                records.append(record)
                if share:
                    deliveries[root_id, ordinal] = times
                batch_rows.append(row)
                bridge_lines.append(json.dumps({
                    "request_id": req_id, "batch_index": batch_index, "root_session_id": root_id,
                    "outer": ordinal, "input_sha256": row.input_ids_sha256[0], "output_ids": list(prompt.output_ids),
                    "requested_dp_rank": rank, "request_start_ns": record.request_start_ns,
                    "first_token_ns": record.first_token_ns, "request_end_ns": record.request_end_ns,
                    "max_itl_ns": max_itl_ns, "ideal_cached_tokens": ideal_cached,
                    "prompt_tokens": prompt.prompt_tokens, "completion_tokens": len(prompt.output_ids),
                    **cache,
                }))

        await asyncio.gather(*(
            run_session_turns(order, root_id, turns) for order, (root_id, turns) in enumerate(traces)
        ))

    records.sort(key=lambda r: (r.root_session_id, r.ordinal))
    (output / "bridge.jsonl").write_text("\n".join(bridge_lines) + "\n")
    read = _record_load_read(session, plan, current, load, records, batch_rows)
    if not share:
        return read
    read = _credit_deliveries(read, plan.work_at(load), share, deliveries)
    with (output / "deliveries.jsonl").open("x") as receipt:
        for (root, ordinal), times in sorted(deliveries.items()):
            receipt.write(json.dumps([root, ordinal, times], separators=(",", ":")) + "\n")
    return read


__all__ = ["reconstruct_turn_inputs", "run_multiturn_load_read"]
