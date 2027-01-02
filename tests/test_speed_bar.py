"""Score a ladder of loads at the heaviest one that keeps the sealed speed and its limits, and hold the replay that feeds it."""

import asyncio
import json
import math
import sqlite3
from dataclasses import replace

import pytest

from goldsplit.eval.agent_replay import _Arrival, _Placement
from goldsplit.eval.api_revenue import ApiPriceTable
from goldsplit.eval.goodput_runtime import GoodputPolicy, GoodputReadSet
from goldsplit.eval.resident_speed_policy import ResidentSpeedPolicy
from goldsplit.eval.service_capacity import (
    LoadRead, ServiceContract, ServiceEvidenceError, SpeedBar, TurnRecord, bar_point,
)
from goldsplit.eval.speed_verdict import SpeedStageDecision, fail_reason

SECOND, TURNS, WRITTEN = 1_000_000_000, 3, 1000
PRICES, BAR = ApiPriceTable(0, 0, 1), SpeedBar(200, 110, 2, .5)
POLICY = GoodputPolicy(
    ServiceContract(.001, 3600, .8), 1, .01, 1, 0, PRICES, boot_noise=.01, steady_span=.999, itl_bound_s=1,
    bar_tps=200, bar_reply_tokens=110, bar_wait_s=2, bar_p10_share=.5)
STOCK = {10: 4, 20: 8, 40: 16}  # seconds a reply of 1,000 tokens takes at each load: 200 tok/s falls at 12.5 open


def _read(role, boot, load, seconds, first=1.0, slow=0.0, stall=.1):
    """One load whose sessions each send an untimed one-token seed and then their timed turns back to back."""
    start, records = (boot * 100 + load) * 10_000 * SECOND, []
    for i in range(load):
        records.append(TurnRecord(f"{load}-{i}", "main", 0, start, start, start + SECOND, start + SECOND, 60_000, 1, "ok"))
        took = seconds * (3 if i < slow * load else 1)
        for turn in range(1, TURNS + 1):
            begin = start + round((2 + (turn - 1) * took) * SECOND)
            records.append(TurnRecord(f"{load}-{i}", "main", turn, begin, begin, begin + round(first * SECOND),
                                      begin + round(took * SECOND), 60_000, WRITTEN, "ok", 0, round(stall * SECOND)))
    return LoadRead(role, 1, "lane", load, tuple(records))


def _boots(role, seconds, numbers, **shape):
    return tuple(_read(role, n, load, took, **shape) for n in numbers for load, took in sorted(seconds.items(), reverse=True))


def _grade(seconds, bar="1.06", stock=STOCK, **shape):
    roots = {load: tuple(sorted(f"{load}-{i}" for i in range(load))) for load in sorted(stock, reverse=True)}
    reads = GoodputReadSet(
        _boots("incumbent", stock, (1, 2)), _boots("candidate", seconds, (3, 4), **shape),
        tuple(sorted((root, TURNS + 1, 0) for names in roots.values() for root in names)), 1, 2, 2, bar, "",
        tuple(roots.items()))
    return GoodputReadSet.from_dict(reads.to_dict()).grade(POLICY)


def _point(*lifetime):
    work = {read.load: {f"{read.load}-{i}": (TURNS + 1, 0) for i in range(read.load)} for read in lifetime}
    return bar_point(lifetime, work, .999, PRICES, BAR, 1)


def test_the_score_is_what_the_node_earns_where_the_median_user_falls_to_the_bar():
    point = _point(*_boots("incumbent", STOCK, (1,)))
    # A token's time is a straight line in the load, so 200 tok/s falls a quarter of the way from 10 to 20 open.
    assert (point.loads, point.load, point.limit) == ((10, 20), pytest.approx(12.5), "service_speed_bar_not_met")
    assert 1e6 * math.exp(-point.log_cost) == pytest.approx(12.5 * WRITTEN / 5, rel=1e-6)

    same, double = _grade(STOCK), _grade({load: took / 2 for load, took in STOCK.items()})
    assert same.verdict.speedup == pytest.approx(1) and same.decision is SpeedStageDecision.FAIL
    assert double.verdict.speedup == pytest.approx(2) and double.decision is SpeedStageDecision.PASS


@pytest.mark.parametrize("seconds,shape,reason", [
    ({10: 6, 20: 12, 40: 24}, {}, "service_speed_bar_not_met"),
    ({10: 4, 20: 5, 40: 8}, {"first": 2.5}, "bar_first_token_not_met"),
    ({10: 3.4, 20: 5, 40: 8}, {"slow": .3, "first": .5}, "bar_slowest_tenth_not_met"),
    ({10: 2, 20: 4, 40: 8}, {"stall": 1.5}, "bar_stall_not_met"),
])
def test_an_engine_that_misses_a_limit_at_the_lightest_load_fails_by_its_name(seconds, shape, reason):
    graded = _grade(seconds, **shape)
    assert graded.decision is SpeedStageDecision.FAIL and graded.verdict.detail.startswith(reason)
    assert fail_reason(graded.verdict) == reason


def test_the_first_limit_to_give_way_sets_the_load_and_never_costs_a_faster_engine_its_gain():
    # Three times stock's speed, and first tokens that pass their 2 s a quarter of the way from 20 to 40 open.
    lifetime = [_read("candidate", 3, load, took, first=first, stall=0)
                for load, took, first in ((10, 1.5, 1), (20, 3, 1.5), (40, 6, 3.5))]
    point = _point(*lifetime)
    assert (point.load, point.limit, point.wait_s) == (pytest.approx(25), "bar_first_token_not_met", pytest.approx(2))
    assert point.tps > 200 and point.log_cost < _point(*_boots("incumbent", STOCK, (1,))).log_cost
    # Replies that never show two token times stall forever, so the load before them is the last one held.
    silent = replace(lifetime[2], records=tuple(replace(row, max_itl_ns=None) for row in lifetime[2].records))
    assert (_point(*lifetime[:2], silent).load, _point(*lifetime[:2], silent).limit) == (20, "bar_stall_not_met")
    # Holding 40 open as well costs nothing, although this node earns less there than at 20.
    point = _point(*_boots("candidate", {10: 1, 20: 1.5, 40: 4.5}, (3,)))
    assert point.load == 40 and 1e6 * math.exp(-point.log_cost) == pytest.approx(20 * WRITTEN / 1.5, rel=1e-6)


@pytest.mark.parametrize("pause,waits", ((None, 901), (901, 901), (.9, 899)))
def test_a_request_left_without_an_answer_counts_against_the_wait_however_short_its_prompt(pause, waits):
    def park(row):
        """Every turn adds 500 tokens, and one conversation of 40 is left waiting until everyone else is done."""
        parked, opening = row.root_session_id == "40-0" and row.ordinal, row.ordinal == 1
        late = ("first_token_ns", "request_end_ns") + (() if opening else ("credit_issued_ns", "request_start_ns"))
        row = replace(row, ideal_cached_tokens=59_500, **{name: getattr(row, name) + 900 * SECOND for name in late if parked})
        # Or the engine answers at once, with one guessed token or with one every 0.9 s, and reads the prompt meanwhile.
        return replace(row, first_token_ns=row.request_start_ns, max_itl_ns=round(pause * SECOND)) if pause and parked and opening else row

    read = _read("candidate", 3, 40, 4)
    point = _point(replace(read, records=tuple(map(park, read.records))))
    # It is open for 904 s and waits 901 of them, or 899 more than 1,000 tokens take at the bar. The other 117 turns that
    # left while the load was held are open for 4 s and wait 1 s.
    assert point.wait_s == pytest.approx((904 * waits + 4 * 117) / (904 + 4 * 117))
    assert (point.limit, point.loads) == ("bar_first_token_not_met", (0, 40)) and point.itl_p99_s == pytest.approx(.1)


def test_an_arena_whose_stock_never_reaches_a_limit_cannot_be_graded():
    with pytest.raises(ServiceEvidenceError, match="stock does not reach a limit"):
        _grade(STOCK, stock={10: 2, 20: 3, 40: 4})


def test_the_sealed_policy_round_trips_and_only_a_speed_bar_may_carry_the_wider_noise():
    assert GoodputPolicy.from_dict(POLICY.to_dict()) == POLICY and POLICY.floors((40, 20, 10)) == {}
    sealed = ResidentSpeedPolicy(3600, 1.0, .05, "a" * 64, "b" * 64, 24, POLICY)
    assert ResidentSpeedPolicy.from_dict(sealed.to_dict()) == sealed
    plain = GoodputPolicy(ServiceContract(10, 5, .8), 1, .01, 1, 0, PRICES, boot_noise=.01, steady_span=.5)
    with pytest.raises(RuntimeError, match="max_noise <= 0.02"):
        ResidentSpeedPolicy(3600, 1.0, .05, "a" * 64, "b" * 64, 24, plain)
    with pytest.raises(ValueError):
        GoodputPolicy(ServiceContract(10, 5, .8), 1, .01, 1, 0, PRICES, boot_noise=.01, steady_span=.5, bar_tps=200)


def test_timed_turns_leave_after_the_last_seed_and_never_the_moment_a_reply_ends(monkeypatch):
    monkeypatch.setattr("goldsplit.eval.agent_replay._GAP_S", .02)
    monkeypatch.setattr("goldsplit.eval.agent_replay.random.uniform", lambda _low, high: high)

    async def replay(load=4, sessions=12, turns=3):
        now, log, out, peak = [0.0], [], 0, 0
        clock = asyncio.get_running_loop().time
        place = _Placement(4)
        gate = _Arrival(sessions, lambda: now[0], load, first_wait_s=.1, seeded=True, crowd=place.crowd)

        async def session(order):
            nonlocal out, peak
            for turn in range(turns):
                name = f"{order}-{turn}"
                await gate.hold(name, (order, turn, 0.0 if turn + 1 < turns else None, 1.0))
                rank, out = place.acquire(order), out + 1
                peak = max(peak, out)
                log.append(("sent", turn, clock()))
                # An engine may take longer over a seed than the gate waits for a turn that this client owes it.
                await asyncio.sleep(.001 * (1 + order % 3) if turn or order else .25)
                now[0], out = now[0] + 1, out - 1
                log.append(("ended", turn, clock()))
                place.release(rank)
                gate.done(name)

        await asyncio.gather(*(session(order) for order in range(sessions)))
        return log, peak

    log, peak = asyncio.run(replay())
    last_seed = max(i for i, row in enumerate(log) if row[:2] == ("ended", 0))
    timed = [i for i, row in enumerate(log) if row[0] == "sent" and row[1]]
    assert last_seed < min(timed) and peak == 4 and len(log) == 72
    ended = [at for kind, turn, at in log if kind == "ended" and turn]
    # Four timed turns fill the load. Each later one takes the place of a reply that ended 0.02 s before.
    assert min(log[i][2] - end for i, end in zip(timed[4:], ended)) > .015


def test_a_session_can_open_a_new_conversation_that_shares_only_its_prefix():
    from goldsplit.eval.multiturn_replay import _turn_prompt

    turns = [{"prompt_ids": [1, 2, 3, 4], "out_len": 1}, {"delta_ids": [9, 9], "out_len": 2},
             {"prompt_ids": [1, 2, 7, 7, 7], "opening": True, "out_len": 2}, {"delta_ids": [8], "out_len": 1}]
    seed, _ = _turn_prompt(turns, 0, None, None, feedback=True)
    second, cached = _turn_prompt(turns, 1, seed, (5,), feedback=True)
    assert (second, cached) == ((1, 2, 3, 4, 5, 9, 9), 5)
    opening, shared = _turn_prompt(turns, 2, second, (6, 6), feedback=True)
    assert (opening, shared) == ((1, 2, 7, 7, 7), 2)
    assert _turn_prompt(turns, 3, opening, (4, 4), feedback=True) == ((1, 2, 7, 7, 7, 4, 4, 8), 7)


def test_an_arena_pays_by_its_own_margin_and_every_other_arena_by_the_ruled_one():
    from goldsplit.chain.evaluation_order import V17_REWARD_MARGIN, reward_margin

    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
    assert reward_margin(db, "a" * 64) == V17_REWARD_MARGIN
    db.execute("INSERT INTO metadata VALUES('reward_margins', ?)", (json.dumps({"a" * 64: "0.06"}),))
    assert str(reward_margin(db, "a" * 64)) == "0.06" and reward_margin(db, "b" * 64) == V17_REWARD_MARGIN


def test_every_load_gives_as_many_graded_replies(monkeypatch):
    from types import SimpleNamespace
    from goldsplit.eval import qualification_trajectories as trajectories

    pools = {200: {f"h{i}": 40 for i in range(60)} | {"hs": 1}, 40: {f"l{i}": 40 for i in range(12)} | {"ls": 1}}
    monkeypatch.setattr(trajectories, "_load_pool", lambda _replay, load: pools[load])
    replay = SimpleNamespace(loads=(200, 40), quality_every_load=True, seed_turns=True)
    drawn = trajectories.graded_prompts(replay)
    assert sorted(key[0] for key in drawn) == ["h"] * 12 + ["l"] * 12 and "hs" not in drawn and "ls" not in drawn
    replay.seed_turns = False
    assert len(trajectories.graded_prompts(replay)) == 74


def test_a_salted_opening_cannot_be_read_before_its_session_starts():
    from goldsplit.eval.multiturn_replay import SALT_TOKENS, _opening, _turn_prompt

    shared, text = tuple(range(10, 20)), tuple(range(100, 400))
    turns = [{"prompt_ids": [*shared, *text], "salt_at": 10, "out_len": 1},
             {"delta_ids": [7], "out_len": 2},
             {"prompt_ids": [*shared, *reversed(text)], "salt_at": 10, "opening": True, "out_len": 2}]
    first, _ = _turn_prompt(turns, 0, None, None, feedback=True, nonce="a" * 32)
    other, _ = _turn_prompt(turns, 0, None, None, feedback=True, nonce="b" * 32)
    assert first[:10] == other[:10] == shared and first[10 + SALT_TOKENS:] == other[10 + SALT_TOKENS:] == text
    assert first[10:10 + SALT_TOKENS] != other[10:10 + SALT_TOKENS] and set(first) == {*shared, *text}
    # The session's next conversation keeps the salt's draw, so what both share is what they would share in service.
    second, _ = _turn_prompt(turns, 1, first, (5,), feedback=True, nonce="a" * 32)
    opening, cached = _turn_prompt(turns, 2, second, (6, 6), feedback=True, nonce="a" * 32)
    assert opening[:10] == shared and cached >= 10 and len(opening) == 10 + SALT_TOKENS + 300
    assert _opening({"prompt_ids": [1, 2]}, "") == (1, 2)
    with pytest.raises(Exception, match="nonce"):
        _opening(turns[0], "")
