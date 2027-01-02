"""Run a sealed multi-turn token slice through the isolated-engine session.

The validator owns arrival timing and timestamps. The candidate still sees only
disclosed generation inputs over its OCI pipes: one cold round, then closed-loop
arrival at the sealed session count, or under ``pause_order`` release in the order
of the trace's recorded pauses.
"""

from __future__ import annotations

import asyncio
import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from goldsplit.eval.agent_slice import SliceManifest, load_slice_manifest
from goldsplit.eval.oci_request_exchange import flush_cache
from goldsplit.eval.service_capacity import (
    LoadRead, ServiceContract, TurnRecord, attainment, fixed_work_rate,
)


def window_sessions(max_load: int, loads: tuple[int, ...], load_sessions: tuple[tuple[int, int], ...]) -> dict:
    """``{load: (sessions, first session)}`` for one window at each sealed load, loads highest first."""
    if not load_sessions:
        return {load: (max(load, max_load * load // loads[0]), 0) for load in loads}
    counts, rows, start = dict(load_sessions), {}, 0
    for load in loads:
        rows[load] = (counts[load], start)
        start += counts[load]
    return rows


@dataclass(frozen=True)
class AgentReplayPlan:
    """Validator-local inputs for one sealed load window, separate from candidate inputs."""

    manifest_path: Path
    loads: tuple[int, ...]
    output_directory: Path
    contract: ServiceContract
    arm: str
    window: int
    lane: str
    windows: int = 1
    max_work_seconds: int = 0
    warm_windows: int = 0
    pause_order: bool = False
    quality_every_load: bool = False
    flush_each_load: bool = False
    load_sessions: tuple[tuple[int, int], ...] = ()
    feedback_turns: bool = False
    pause_load: bool = False
    seed_turns: bool = False
    slice: SliceManifest = field(init=False, repr=False)

    def __post_init__(self):
        manifest = load_slice_manifest(self.manifest_path)
        if type(self.loads) is not tuple or not self.loads or list(self.loads) != sorted(set(self.loads), reverse=True):
            raise ValueError("replay needs descending distinct sealed loads")
        if manifest.loader != "multi_turn_tokens":
            raise ValueError("agent replay requires the multi_turn_tokens slice loader")
        if self.load_sessions:
            if (type(self.load_sessions) is not tuple
                or any(type(row) is not tuple or len(row) != 2 or type(row[0]) is not int
                       or type(row[1]) is not int or row[1] < row[0] for row in self.load_sessions)
                or set(row[0] for row in self.load_sessions) != set(self.loads)
                or len(self.load_sessions) != len(self.loads)):
                raise ValueError("load_sessions must map each sealed load of a token slice to resident sessions >= load")
        counts = dict(self.load_sessions)
        for position, load in enumerate(self.loads):
            manifest.expected_work(counts.get(load, load), sum(counts.get(earlier, 0) for earlier in self.loads[:position]))
        if self.arm not in ("incumbent", "candidate") or not self.lane or self.window < 1:
            raise ValueError("agent replay read identity is invalid")
        if type(self.windows) is not int or self.windows < 1:
            raise ValueError("agent replay needs at least one sealed window")
        if type(self.warm_windows) is not int or not 0 <= self.warm_windows <= 2:
            raise ValueError("agent replay warm windows are outside their bound")
        if "stream_credit_share" in manifest.rules and (
            not 0 < float(manifest.rules["stream_credit_share"]) < 1
            or self.warm_windows or self.windows != 1 or (len(self.loads) > 1 and not self.load_sessions)
        ):
            raise ValueError("stream credit requires a fractional span and one disjoint pass per load")
        if any(type(v) is not bool for v in (
            self.pause_order, self.quality_every_load, self.flush_each_load, self.feedback_turns, self.pause_load,
            self.seed_turns,
        )):
            raise ValueError("replay policy flags must be boolean")
        if self.seed_turns and (not self.pause_order or self.pause_load or self.windows != 1 or self.warm_windows):
            raise ValueError("seed_turns needs one pause-order pass per load at a constant count")
        if self.pause_load and not (self.pause_order and all(
                sessions > load for load, (sessions, _start) in
                window_sessions(manifest.max_load, self.loads, self.load_sessions).items())):
            raise ValueError("pause_load needs a pause-order token slice with more sessions than each load")
        if type(self.max_work_seconds) is not int or not 0 <= self.max_work_seconds <= 7200:
            raise ValueError("replay work deadline is outside its bound")
        object.__setattr__(self, "slice", manifest)

    @property
    def sessions(self) -> int:
        """Sessions one window at the top load replays."""
        return self.sessions_at(self.loads[0])

    def sessions_at(self, load: int) -> int:
        """Sessions one window at ``load`` replays."""
        return window_sessions(self.slice.max_load, self.loads, self.load_sessions)[load][0]

    def session_start(self, load: int) -> int:
        """Slice position of the first session ``load`` replays: 0, or past every earlier load's own sessions."""
        return window_sessions(self.slice.max_load, self.loads, self.load_sessions)[load][1]

    def work_at(self, load: int) -> dict[str, tuple[int, int]]:
        """The fixed work one window at ``load`` completes."""
        return self.slice.expected_work(self.sessions_at(load), self.session_start(load))

    def turns_at(self, load: int) -> int:
        return self.slice.turns(self.sessions_at(load), self.session_start(load))

    def workload_identity(self) -> dict:
        """Bind the consumed bytes, root accounting and replay policy, not local paths."""
        contract_dict = {
            key: format(value, ".17g")
            for key, value in asdict(self.contract).items()
            if key != "max_itl_s" or value
        }
        return {
            "time_accounting": "elapsed-serving-span",
            **({"max_work_seconds": self.max_work_seconds} if self.max_work_seconds else {}),
            "slice": self.slice.digest, "dataset": self.slice.dataset,
            "revision": self.slice.revision,
            "rules_json": json.dumps(self.slice.rules, sort_keys=True, separators=(",", ":"), allow_nan=False),
            "expected_work": {str(load): self.work_at(load) for load in self.loads},
            "loads": list(self.loads),
            **({"load_sessions": {str(l): s for l, s in self.load_sessions}} if self.load_sessions else {}),
            "windows": self.windows,
            **({"warm_windows": self.warm_windows} if self.warm_windows else {}),
            "arrival": "closed-loop-after-cold-round",
            **({"release_order": "recorded-pause"} if self.pause_order else {}),
            **({"in_flight": "recorded-pause"} if self.pause_load else {}),
            **({"quality_loads": "every"} if self.quality_every_load else {}),
            **({"feedback_turns": True} if self.feedback_turns else {}),
            **({"seed_turns": True} if self.seed_turns else {}),
            "contract": contract_dict,
            "client": "goldsplit-multiturn-v1",
            "scenario": None, "ignore_trace_delays": True,
            "cache_bust_identity": "sealed-slice-digest",
            "cache_boundary": ("flush_device_and_host_before_each_load"
                               if len(self.loads) == 1 or self.flush_each_load
                               else "flush_device_and_host_before_top_load_windows"),
        }


class _Placement:
    """Balanced session-to-rank placement for one read: each DP rank owns its own radix cache."""

    def __init__(self, ranks: int) -> None:
        self.ranks = ranks
        self.assigned = [0] * ranks
        self.inflight = [0] * ranks
        self.table: dict[int, int] = {}

    def acquire(self, key: int) -> int:
        rank = self.table.get(key)
        if rank is None:
            rank = min(range(self.ranks), key=lambda r: (self.inflight[r], self.assigned[r], r))
            self.table[key] = rank
            self.assigned[rank] += 1
        self.inflight[rank] += 1
        return rank

    def release(self, rank: int) -> None:
        self.inflight[rank] -= 1

    def crowd(self, key: int) -> int:
        """Open requests on the rank that holds this session's history."""
        return self.inflight[self.table[key]] if key in self.table else 0


_Place = tuple[int, int | None, float | None] | tuple[int, int | None, float | None, float]
_FIRST_ROUND_WAIT_S = 120.0
# Under seed_turns a freed place stays empty for up to this long. No customer arrives the moment another one's reply ends. An
# engine that could count on it would hold last tokens back so that each request came just before it reads again, which in
# a model of 1214's stock was worth 8 to 17% without any more work done (2026-12-29).
_GAP_S = 0.5


class _Arrival:
    """Release the window's first ``openings`` conversations together, then every later request by the sealed rule."""

    def __init__(self, openings: int, clock, limit: int | None = None, first_wait_s: float = _FIRST_ROUND_WAIT_S,
                 open_stagger_s: float = 0.0, load_at=None, seeded: bool = False, crowd=None):
        self.openings, self.clock, self.limit, self.first_wait_s = openings, clock, limit, first_wait_s
        self.open_stagger_s, self.load_at = float(open_stagger_s), load_at
        self.released = 0
        self.seeding = openings if seeded else 0  # untimed first turns still to finish before any timed turn starts
        self.gap_s = _GAP_S if seeded else 0.0
        self.crowd = crowd or (lambda order: 0)  # the session whose rank has the fewest open requests goes first
        self._timer = None
        self.places: dict[str, _Place] = {}
        self.inflight: set[str] = set()
        self.waiting: dict[str, tuple[float, int, asyncio.Future]] = {}
        self.active: dict[int, int] = defaultdict(int)
        self.pauses: dict[int, float] = {}
        self.expected: dict[int, float] = {}
        self._v_due: dict[int, float] = {}

    async def hold(self, request_id: str, place: _Place) -> tuple[float, int]:
        """Wait for release; return the release time on the session clock and dispatch ordinal."""
        if self.limit is None and self.released:
            self.released += 1
            return self.clock(), self.released - 1
        order, turn, _pause = place[:3]
        self.places[request_id] = place
        self.active[order] += 1
        future = asyncio.get_running_loop().create_future()
        if self.released:
            due = self.expected.pop(order, None)
            if turn is not None:
                self.pauses.pop(order, None)
            fallback = self._v_due.get(order, 0.0) if self.open_stagger_s > 0.0 else self.clock()
            self.waiting[request_id] = (fallback if due is None or turn is None else due, order, future)
            self._grant()
            return await future
        self.waiting[request_id] = (0.0, order, future)
        # Never inline: in the last opening's own hold() its future is already done, so it took
        # rank 0 before the others woke in session order, randomising placement.
        full = len(self.waiting) >= self.openings
        self._arm(0 if full else self.first_wait_s, self._grant if full else lambda: self._fail(
            f"cold round holds {len(self.waiting)} of {self.openings} conversations"))
        return await future

    def done(self, request_id: str) -> None:
        self.waiting.pop(request_id, None)
        place = self.places.pop(request_id, None)
        if place is None:
            return
        order, turn, pause = place[:3]
        if self.seeding and not turn:
            self.seeding -= 1
        est_turn_s = place[3] if len(place) > 3 else 0.0
        if request_id in self.inflight and pause is not None:
            self.pauses[order] = pause
        self.active[order] -= 1
        if not self.active[order] and order in self.pauses:
            if self.open_stagger_s > 0.0:
                self.expected[order] = self._v_due.get(order, order * self.open_stagger_s) + est_turn_s + self.pauses[order]
            else:
                self.expected[order] = self.clock() + self.pauses[order]
        if self.gap_s and turn:
            asyncio.get_running_loop().call_later(random.uniform(0, self.gap_s), self._free, request_id)
        else:
            self._free(request_id)

    def _free(self, request_id: str) -> None:
        self.inflight.discard(request_id)
        if self.limit is not None and self.released:
            self._grant()

    def _arm(self, delay: float | None, callback=None) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = None if delay is None else asyncio.get_running_loop().call_later(delay, callback)

    def _grant(self) -> None:
        stamp = self.clock()
        if not self.released and self.open_stagger_s > 0.0:
            self.waiting = {
                rid: (order * self.open_stagger_s, order, future)
                for rid, (_due, order, future) in self.waiting.items()
            }
        free = float("inf") if self.limit is None else self.limit - len(self.inflight)
        for request_id, (due, order, future) in sorted(
                self.waiting.items(), key=lambda item: (self.crowd(item[1][1]), *item[1][:2])):
            if self.seeding and self.places[request_id][1]:
                continue
            if self.load_at is not None:
                free = self.load_at(due) - len(self.inflight)
            if free <= sum(1 for expected in self.expected.values() if expected < due):
                break
            del self.waiting[request_id]
            if not future.done():
                self.inflight.add(request_id)
                if self.open_stagger_s > 0.0:
                    self._v_due[order] = due
                future.set_result((stamp, self.released))
                self.released += 1
                free -= 1
        # A seed lasts as long as the engine takes over it, and the replay's work bound ends one that never does. This wait
        # is for our own client: failing it stops the worker and the queue behind it.
        held = bool(self.waiting) and free > 0 and not self.seeding
        self._arm(self.first_wait_s if held else None, lambda: self._fail(
            f"{len(self.expected)} idle conversations sent no next turn; {len(self.waiting)} requests are held behind them"))

    def _fail(self, cause: str) -> None:
        self._timer = None
        error = RuntimeError(f"{cause} after {self.first_wait_s:g} s without a new arrival")
        for _due, _order, future in self.waiting.values():
            if not future.done():
                future.set_exception(error)
        self.waiting.clear()


def _record_load_read(
    session, plan: AgentReplayPlan, current: SliceManifest, load: int,
    records: list[TurnRecord], rows: list[object],
) -> LoadRead:
    """Persist one completed load read and attach its batch rows to the session."""
    ordered = sorted(rows, key=lambda row: row.batch_index)
    session.batch_rows.extend(ordered)
    if session.first_timed_completed_at is None and ordered:
        session.first_timed_completed_at = min(row.response_completed_at for row in ordered)
    if ordered:
        session.last_host_time = max(row.response_completed_at for row in ordered)
    read = LoadRead(plan.arm, plan.window, plan.lane, load, tuple(records))
    rate = fixed_work_rate(read, current.expected_work(plan.sessions_at(load), plan.session_start(load)))
    output = plan.output_directory
    with (output / "turns.jsonl").open("x") as f:
        for record in records:
            f.write(json.dumps({"arm": read.arm, "window": read.window, "lane": read.lane,
                                "load": read.load, **asdict(record)}) + "\n")
    (output / "read.json").write_text(json.dumps({
        **asdict(rate), "attainment": attainment(read, plan.contract),
        "workload": plan.workload_identity(),
    }, indent=2) + "\n")
    return read


def _current_slice(plan: AgentReplayPlan) -> SliceManifest:
    current = load_slice_manifest(plan.manifest_path)
    if current != plan.slice:
        raise ValueError("replay manifest changed after planning")
    return current


async def _run_load_read(session, plan: AgentReplayPlan, load: int) -> LoadRead:
    """Drain one sealed load on the opened engine and retain the scorer's input."""
    from goldsplit.eval.multiturn_replay import run_multiturn_load_read

    return await run_multiturn_load_read(session, plan, _current_slice(plan), load)


async def run_replay(session, plan: AgentReplayPlan) -> tuple[LoadRead, ...]:
    """Execute the sealed windows of each load, highest first, flushing cache before each top-load window's read."""
    reads = []
    top = plan.loads[0]
    for warm in range(1, plan.warm_windows + 1):
        await flush_cache(session)
        await _run_load_read(session, replace(plan, window=warm, output_directory=plan.output_directory / f"warm{warm}"), top)
    for load in plan.loads:
        directory = plan.output_directory / ("" if load == top else f"load{load}")
        for window in range(1, plan.windows + 1):
            if load == top or plan.flush_each_load:
                await flush_cache(session)
            read_plan = replace(plan, window=window, output_directory=directory / f"window{window}")
            read = await _run_load_read(session, read_plan, load)
            session.replay_reads.append(read)
            reads.append(read)
    result = {"workload": plan.workload_identity(), "reads": [asdict(read) for read in reads]}
    (plan.output_directory / "window.json").write_text(json.dumps(result, indent=2) + "\n")
    return tuple(reads)
