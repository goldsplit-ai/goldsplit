"""Stock imports retain old lane identities without admitting unrelated reads."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from goldsplit.eval.api_revenue import ApiPriceTable
from goldsplit.eval.goodput_runtime import GoodputPolicy, GoodputReadSet
from goldsplit.eval.service_capacity import LoadRead, ServiceContract, TurnRecord

_PRICES = ApiPriceTable(1.0, 0.25, 4.0)


def _reads(lane):
    def read(arm, index, seconds, identity):
        start = (index + 1) * 1000 * 10**9
        cold = TurnRecord("session", "main", 0, start, start, start + 10**8,
                          start + 10**9, 100, 2, "ok")
        start += 2 * 10**9
        warm = TurnRecord("session", "main", 1, start, start, start + 10**8,
                          start + round(seconds * 10**9), 100, 2, "ok")
        return LoadRead(arm, 1, identity, 24, (cold, warm))

    return GoodputReadSet(
        tuple(read("incumbent", i, 100, lane) for i in range(2)),
        tuple(read("candidate", i + 2, 95, "current") for i in range(2)),
        (("session", 2, 0),), 1, boots=2, reference_boots=2,
        reference_lane=lane if lane != "current" else "",
    )


def test_large_witness_reopens_exact_turns_and_rejects_truncated_columns(monkeypatch):
    from goldsplit.eval import goodput_runtime

    reads = _reads("original")
    ordinary = reads.to_dict()
    monkeypatch.setattr(goodput_runtime, "_COMPACT_AFTER_BYTES", 0)
    compact = reads.to_dict()
    assert compact != ordinary
    assert GoodputReadSet.from_dict(compact) == GoodputReadSet.from_dict(ordinary) == reads
    compact["value"]["incumbent"][0]["records"]["ordinal"].pop()
    with pytest.raises(ValueError):
        GoodputReadSet.from_dict(compact)


def test_import_keeps_original_reads_and_regrades_identically():
    policy = GoodputPolicy(ServiceContract(1.0, 0.001, 0.8), 1.0, 0.0003,
                           0.0, 0.0, _PRICES, boot_noise=0.0001)
    imported, same = _reads("original"), _reads("current")
    assert imported.grade(policy) == same.grade(policy)
    assert {row.lane for row in imported.incumbent} == {"original"}
    assert GoodputReadSet.from_dict(imported.to_dict()) == imported
    encoded = same.to_dict()
    assert encoded["value"]["reference_lane"] == ""
    assert GoodputReadSet.from_dict(encoded) == same


def test_import_rejects_another_reference_or_candidate_lane():
    imported = _reads("original")
    with pytest.raises(ValueError, match="whole lifetimes"):
        replace(imported, reference_lane="unrelated")
    with pytest.raises(ValueError, match="whole lifetimes"):
        replace(imported, incumbent=(replace(imported.incumbent[0], lane="unrelated"),
                                     *imported.incumbent[1:]))
    with pytest.raises(ValueError, match="whole lifetimes"):
        replace(imported, candidate=(replace(imported.candidate[0], lane="unrelated"),
                                     imported.candidate[1]))
    bracket = replace(imported.incumbent[0], lane="original")
    with pytest.raises(ValueError, match="whole lifetimes"):
        replace(imported, incumbent=(*imported.incumbent, bracket))


def test_an_engine_files_arena_refuses_an_imported_reference():
    from goldsplit.eval import goodput_runtime

    plan = SimpleNamespace(baseline=SimpleNamespace(session_plan=SimpleNamespace(engine_files=True)))
    assert goodput_runtime._reference_arm(plan, "") is plan.baseline
    with pytest.raises(goodput_runtime.CrossoverRuntimeError, match="cannot import a stock reference"):
        goodput_runtime._reference_arm(plan, "{}")


def test_steady_span_policy_round_trips_and_grades_the_same_complete_work():
    policy = GoodputPolicy(ServiceContract(1.0, 0.001, 0.8), 1.0, 0.0003,
                           0.0, 0.0, _PRICES, boot_noise=0.0001, steady_span=0.5)
    assert GoodputPolicy.from_dict(policy.to_dict()) == policy
    assert "steady_span" not in replace(policy, steady_span=0.0).to_dict()
    reads = _reads("original")
    assert reads.grade(policy) == reads.grade(replace(policy, steady_span=0.0))


def test_cold_span_gives_holding_every_opening_no_gain():
    from goldsplit.eval.service_capacity import steady_span_cost

    def read(*opened):  # two sessions open together; each sends one 10 s warm turn once its opening finishes
        rows = []
        for index, end in enumerate(opened):
            end *= 10**9
            rows += [TurnRecord(f"s{index}", "main", 0, 1, 1, 10**8, end, 100, 2, "ok"),
                     TurnRecord(f"s{index}", "main", 1, end, end, end + 10**8, end + 10 * 10**9, 100, 2, "ok")]
        return LoadRead("candidate", 1, "lane", 2, tuple(rows))

    work = {"s0": (2, 0), "s1": (2, 0)}
    honest, held = read(2, 20), read(20, 20)  # the same last finish; one holds its first opening
    assert steady_span_cost(held, work, 0.5) < steady_span_cost(honest, work, 0.5) / 2
    assert steady_span_cost(held, work, 0.5, True) == steady_span_cost(honest, work, 0.5, True)
    policy = GoodputPolicy(ServiceContract(1.0, 0.001, 0.8), 1.0, 0.0003, 0.0, 0.0, _PRICES,
                           boot_noise=0.0001, steady_span=0.5, cold_span=1.0)
    assert GoodputPolicy.from_dict(policy.to_dict()) == policy
    assert "cold_span" not in replace(policy, cold_span=0.0).to_dict()
    with pytest.raises(ValueError, match="calibration inputs"):
        replace(policy, steady_span=0.0)


def test_single_stock_pair_regrades_with_its_own_uncertainty_and_control():
    from goldsplit.eval.qualification_trajectories import _stock_pair

    policy = GoodputPolicy(ServiceContract(1.0, 0.001, 0.8), 1.0, 0.0003, 0.0, 0.0, _PRICES, boot_noise=0.0001)
    two = _reads("current")
    assert GoodputReadSet.from_dict(two.to_dict()) == two
    grade = two.grade(policy)
    assert grade.verdict.noise > 0
    assert _stock_pair(two.incumbent, 2) == two.incumbent
    with pytest.raises(ValueError, match="whole lifetimes"):
        replace(two, incumbent=(*two.incumbent, *two.incumbent), reference_boots=4)
