from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from goldsplit.eval.evidence_store import EvidenceArtifactRef
from goldsplit.eval.oci_session_protocol import SlotAuditPolicy
from goldsplit.manifest import ENGINE_FILES_TARGET
from goldsplit.settlement import (
    ResidentLaneOrientation,
    SettlementCandidate,
    SettlementError,
    SettlementEvidence,
    SettlementEvent,
    SettlementEventType,
    SettlementQualification,
    TargetLineage,
    TargetLineageNode,
    plan_settlement,
)
from goldsplit.stack_identity import sha256_hex
from goldsplit.stack_manifest import (
    EvaluationStackContext,
    EvaluationStackManifest,
    ProposalContributionRef,
)
from goldsplit.stack_plan import plan_marginal_arm
from goldsplit.target_catalog import TargetCatalog, default_target_catalog


FORWARD = "forward_pass"
CACHE = "prefix_cache"


def _h(label: str) -> str:
    return sha256_hex(label.encode())


def _audit_policy(label: str, slots: tuple[str, ...]) -> SlotAuditPolicy:
    return SlotAuditPolicy(_h(f"audit-seed:{label}")[:32], 100_000, 32, slots, 1)


def _context(catalog: TargetCatalog) -> EvaluationStackContext:
    rows = catalog.snapshot()["targets"]
    assert isinstance(rows, list)
    return EvaluationStackContext(
        runtime_digest=_h("runtime"),
        base_engine_digest=_h("base"),
        arena_digest=_h("arena"),
        catalog_snapshot=catalog.snapshot(),
        catalog_digest=catalog.digest,
        target_spec_digests={
            row["target_id"]: catalog.target_spec_digest(row["target_id"])
            for row in rows
        },
    )


def _stack(
    catalog: TargetCatalog,
    entries: dict[str, ProposalContributionRef] | None = None,
) -> EvaluationStackManifest:
    return EvaluationStackManifest(
        runtime_digest=_h("runtime"),
        base_engine_digest=_h("base"),
        arena_digest=_h("arena"),
        catalog_snapshot=catalog.snapshot(),
        catalog_digest=catalog.digest,
        entries=entries or {},
    )


def _ref(catalog: TargetCatalog, target: str, label: str) -> ProposalContributionRef:
    return ProposalContributionRef(
        target_id=target,
        target_spec_digest=catalog.target_spec_digest(target),
        artifact_digest=_h(f"artifact:{label}"),
        selected_payload_digest=_h(f"payload:{label}"),
        attribution_digest=_h(f"attribution:{label}"),
    )


def _candidate(
    incumbent: EvaluationStackManifest,
    replacement: ProposalContributionRef,
    catalog: TargetCatalog,
    *,
    label: str,
    speedup: str = "1.05",
    block: int = 10,
    event: int = 0,
    parent: EvaluationStackManifest | None = None,
    audited: bool = True,
) -> SettlementCandidate:
    plan = plan_marginal_arm(
        incumbent,
        replacement,
        catalog=catalog,
        incumbent_tree_digest=_h("incumbent-tree"),
        candidate_tree_digest=_h(f"candidate-tree:{label}"),
        expected_context=_context(catalog),
        parent=parent,
    )
    members = catalog.require(replacement.target_id).members
    audit_slots = tuple(sorted(members))
    primary_audit = _audit_policy(f"primary:{label}", audit_slots)
    orientation = _resident_orientation()
    primary = SettlementQualification(
        lane="registered",
        arena_digest=incumbent.arena_digest,
        reservation_digest=_h(f"reservation:{label}"),
        finalized_block=block,
        event_index=event,
        event_subindex=0,
        hotkey=f"miner-{label}",
        target_id=replacement.target_id,
        members=tuple(sorted(members)),
        selected_delta_digest=plan.selected_delta_digest,
        qualification_authority_digest=_h(f"authority:{label}"),
        qualification_plan_digest=_h(f"plan-authority:{label}"),
        qualification_attempt_digest=_h(f"attempt:{label}"),
        qualification_report_digest=_h(f"report:{label}"),
        selection_commitment_digest=_h(f"selection-commitment:{label}"),
        selection_secret_commitment_digest=_h(f"selection-secret:{label}"),
        selection_evidence_digest=_h(f"selection-evidence:{label}"),
        arm_digest=plan.digest,
        incumbent_stack_digest=plan.baseline_before.stack_digest,
        incumbent_tree_digest=plan.baseline_before.tree_digest,
        candidate_stack_digest=plan.challenger.stack_digest,
        candidate_tree_digest=plan.challenger.tree_digest,
        speedup=speedup,
        incumbent_manifest=incumbent,
        candidate_manifest=plan.candidate,
        audit_control_digest=primary_audit.control.digest if audited else None,
        audit_policy=primary_audit if audited else None,
        audit_evidence_digest=_h(f"audit-evidence:{label}") if audited else None,
        resident_lane_orientation=orientation,
    )
    return SettlementCandidate(primary)


def test_candidate_json_round_trip_and_digest_are_canonical() -> None:
    catalog = default_target_catalog()
    candidate = _candidate(_stack(catalog), _ref(catalog, FORWARD, "a"), catalog, label="a")
    reopened = SettlementCandidate.from_dict(candidate.to_dict())
    assert reopened == candidate
    assert reopened.digest == candidate.digest
    assert candidate.speedup == "1.05"
    with pytest.raises(SettlementError, match="canonical decimal"):
        replace(candidate.primary, speedup="1.050")
    with pytest.raises(SettlementError, match="target/delta"):
        replace(candidate.primary, selected_delta_digest=_h("other"))


def _resident_orientation(
    lane: str = "lane-a",
    *,
    control: str = "resident-lane-control",
) -> ResidentLaneOrientation:
    return ResidentLaneOrientation(
        _h(control),
        _h(lane),
        _h(lane),
    )


def test_resident_lane_orientation_and_audit_policy_are_required() -> None:
    with pytest.raises(SettlementError, match="all-zero"):
        ResidentLaneOrientation(
            "0" * 64,
            _h("lane-a"),
            _h("lane-a"),
        )
    orientation = _resident_orientation()
    assert ResidentLaneOrientation.from_dict(orientation.to_dict()) == orientation

    catalog = default_target_catalog()
    candidate = _candidate(
        _stack(catalog), _ref(catalog, FORWARD, "resident-policy"), catalog,
        label="resident-policy",
    )
    with pytest.raises(SettlementError, match="physical lane orientation"):
        replace(candidate.primary, resident_lane_orientation=None)  # type: ignore[arg-type]
    with pytest.raises(SettlementError, match="audit policy"):
        replace(candidate.primary, audit_policy=None)  # type: ignore[arg-type]
    assert "resident_lane_orientation" in candidate.primary.to_dict()


def test_only_an_engine_files_entry_settles_without_a_slot_audit() -> None:
    catalog = default_target_catalog()

    def candidate(target: str, audited: bool) -> SettlementCandidate:
        return _candidate(_stack(catalog), _ref(catalog, target, "entry"), catalog, label="entry", audited=audited)

    entry = candidate(ENGINE_FILES_TARGET, False)
    assert SettlementCandidate.from_dict(entry.to_dict()) == entry
    with pytest.raises(SettlementError, match="settles without a slot audit"):
        candidate(ENGINE_FILES_TARGET, True)
    with pytest.raises(SettlementError, match="audit_control_digest"):
        candidate(FORWARD, False)


def test_settlement_evidence_binds_retained_attempt() -> None:
    catalog = default_target_catalog()
    candidate = _candidate(
        _stack(catalog), _ref(catalog, FORWARD, "a"), catalog, label="a"
    )
    primary_ref = EvidenceArtifactRef(
        "qualification.cohort-attempt",
        candidate.primary.qualification_attempt_digest,
        1,
        "application/json",
        "goldsplit.qualification.cohort-attempt.v1",
    )
    other_ref = EvidenceArtifactRef(
        "qualification.cohort-attempt",
        _h("other-attempt"),
        1,
        "application/json",
        "goldsplit.qualification.cohort-attempt.v1",
    )
    evidence = SettlementEvidence.bind(
        candidate,
        primary_attempt_ref=primary_ref,
    )
    assert SettlementEvidence.from_dict(evidence.to_dict()) == evidence
    with pytest.raises(SettlementError, match="differ from the candidate"):
        SettlementEvidence.bind(
            candidate,
            primary_attempt_ref=other_ref,
        )


def test_highest_speedup_wins_and_events_form_hash_chain() -> None:
    catalog = default_target_catalog()
    incumbent = _stack(catalog)
    early = _candidate(
        incumbent, _ref(catalog, FORWARD, "early"), catalog,
        label="early", speedup="1.04", block=10,
    )
    late = _candidate(
        incumbent, _ref(catalog, FORWARD, "late"), catalog,
        label="late", speedup="1.06", block=11,
    )
    plan = plan_settlement(
        (early, late), current_manifest=incumbent,
        current_tree_digest=_h("incumbent-tree"), initial_event_sequence=7,
    )
    assert plan.winner_candidate_digest == late.digest
    assert plan.transition is not None
    assert plan.transition.manifest == late.candidate_manifest
    assert [row.event_type for row in plan.events] == [
        SettlementEventType.HOLD,
        SettlementEventType.CROWN,
        SettlementEventType.ADOPTION,
        SettlementEventType.STACK_TRANSITION,
    ]
    assert plan.events[0].reason == "conflict_lost"
    assert [row.sequence for row in plan.events] == [7, 8, 9, 10]
    for prior, current in zip(plan.events, plan.events[1:]):
        assert current.previous_event_digest == prior.digest
    assert SettlementEvent.from_dict(plan.events[1].to_dict()) == plan.events[1]


def test_equal_speedup_uses_finalized_order_not_input_order() -> None:
    catalog = default_target_catalog()
    incumbent = _stack(catalog)
    first = _candidate(
        incumbent, _ref(catalog, FORWARD, "first"), catalog,
        label="first", speedup="1.05", block=10, event=2,
    )
    second = _candidate(
        incumbent, _ref(catalog, FORWARD, "second"), catalog,
        label="second", speedup="1.05", block=11, event=0,
    )
    plan = plan_settlement(
        (second, first), current_manifest=incumbent,
        current_tree_digest=_h("incumbent-tree"),
    )
    assert plan.winner_candidate_digest == first.digest


def test_stale_candidate_holds_without_stack_change() -> None:
    catalog = default_target_catalog()
    old = _stack(catalog)
    candidate = _candidate(old, _ref(catalog, FORWARD, "old"), catalog, label="old")
    current_ref = _ref(catalog, CACHE, "current")
    current = _stack(catalog, {CACHE: current_ref})
    plan = plan_settlement(
        (candidate,), current_manifest=current, current_tree_digest=_h("other-tree")
    )
    assert plan.transition is None
    assert plan.before == plan.after
    assert [row.event_type for row in plan.events] == [SettlementEventType.HOLD]
    assert plan.events[0].reason == "stale_incumbent"
    # A row assembled on a parent keeps its stock baseline and settles only while that parent is the stack.
    parent = _stack(catalog, {FORWARD: _ref(catalog, FORWARD, "crown")})
    rider = _candidate(old, _ref(catalog, CACHE, "rider"), catalog, label="rider", parent=parent)
    assert plan_settlement((rider,), current_manifest=parent, current_tree_digest=_h("tree")).after == rider.challenger
    assert plan_settlement((rider,), current_manifest=current, current_tree_digest=_h("tree")).events[0].reason == "stale_incumbent"


def test_nonoverlapping_loser_is_held_for_requalification() -> None:
    catalog = default_target_catalog()
    incumbent = _stack(catalog)
    forward = _candidate(
        incumbent, _ref(catalog, FORWARD, "forward"), catalog,
        label="forward", speedup="1.07",
    )
    cache = _candidate(
        incumbent, _ref(catalog, CACHE, "cache"), catalog,
        label="cache", speedup="1.06",
    )
    plan = plan_settlement(
        (cache, forward), current_manifest=incumbent,
        current_tree_digest=_h("incumbent-tree"),
    )
    hold = next(row for row in plan.events if row.event_type is SettlementEventType.HOLD)
    assert hold.candidate_digest == cache.digest
    assert hold.reason == "incumbent_advanced"


def test_replacement_retires_prior() -> None:
    catalog = default_target_catalog()
    prior = _ref(catalog, FORWARD, "prior")
    incumbent = _stack(catalog, {FORWARD: prior})
    replacement = _candidate(
        incumbent, _ref(catalog, FORWARD, "next"), catalog, label="next"
    )
    replaced = plan_settlement(
        (replacement,), current_manifest=incumbent,
        current_tree_digest=_h("incumbent-tree"),
    )
    assert SettlementEventType.RETIREMENT in {
        row.event_type for row in replaced.events
    }


def _tip(candidate: SettlementCandidate) -> TargetLineage:
    assert candidate.candidate_manifest is not None
    incumbent = candidate.incumbent_manifest.entries.get(candidate.target_id)
    return TargetLineage(
        (
            TargetLineageNode(
                candidate.candidate_manifest.entries[
                    candidate.target_id
                ].artifact_digest,
                "" if incumbent is None else incumbent.artifact_digest,
                candidate.speedup,
                _h(f"transition:{candidate.digest}"),
            ),
        )
    )


def _lineage(*candidates: SettlementCandidate) -> TargetLineage:
    nodes = []
    for candidate in candidates:
        assert candidate.candidate_manifest is not None
        incumbent = candidate.incumbent_manifest.entries.get(
            candidate.target_id
        )
        nodes.append(
            TargetLineageNode(
                candidate.candidate_manifest.entries[
                    candidate.target_id
                ].artifact_digest,
                "" if incumbent is None else incumbent.artifact_digest,
                candidate.speedup,
                _h(f"transition:{candidate.digest}"),
            )
        )
    return TargetLineage(tuple(nodes))


def test_admitted_sibling_above_last_winner_can_crown_without_arrival_snapshot() -> None:
    catalog = default_target_catalog()
    parent = _stack(catalog, {FORWARD: _ref(catalog, FORWARD, "parent")})
    last_winner = _candidate(
        parent, _ref(catalog, FORWARD, "winner"), catalog, label="winner", speedup="1.05"
    )
    better_sibling = _candidate(
        parent, _ref(catalog, FORWARD, "better"), catalog, label="better",
        speedup="1.09", block=11,
    )
    planned = plan_settlement(
        (better_sibling,),
        current_manifest=parent,
        current_tree_digest=_h("incumbent-tree"),
        lineage_tips={FORWARD: _tip(last_winner)},
    )
    assert planned.winner_candidate_digest == better_sibling.digest
    crown = next(
        event for event in planned.events
        if event.event_type is SettlementEventType.CROWN
    )
    assert crown.reason == "qualified_ancestor_win"


def test_faster_stale_sibling_becomes_the_next_baseline_and_threshold() -> None:
    catalog = default_target_catalog()
    parent = _stack(catalog, {FORWARD: _ref(catalog, FORWARD, "parent")})
    first = _candidate(
        parent, _ref(catalog, FORWARD, "first"), catalog,
        label="first", speedup="1.05",
    )
    faster = _candidate(
        parent, _ref(catalog, FORWARD, "faster"), catalog,
        label="faster", speedup="1.09",
    )
    accepted = plan_settlement(
        (faster,),
        current_manifest=parent,
        current_tree_digest=_h("incumbent-tree"),
        lineage_tips={FORWARD: _tip(first)},
    )
    assert accepted.winner_candidate_digest == faster.digest
    assert accepted.after == faster.challenger

    # Once accepted, the faster sibling owns the lineage and its score is the
    # threshold. Another sibling from the old parent cannot clear it with a
    # score that only beat the former winner.
    middle_sibling = _candidate(
        parent, _ref(catalog, FORWARD, "middle"), catalog,
        label="middle", speedup="1.07",
    )
    rejected = plan_settlement(
        (middle_sibling,),
        current_manifest=parent,
        current_tree_digest=_h("incumbent-tree"),
        lineage_tips={FORWARD: _tip(faster)},
    )
    assert rejected.winner_candidate_digest == ""
    assert rejected.events[0].reason == "lost_potential"

    # A fresh challenger measured against the faster sibling is current and
    # uses ordinary marginal settlement, not the stale-sibling exception.
    assert faster.candidate_manifest is not None
    current_challenger = _candidate(
        faster.candidate_manifest,
        _ref(catalog, FORWARD, "current-child"),
        catalog,
        label="current-child",
        speedup="1.02",
    )
    current = plan_settlement(
        (current_challenger,),
        current_manifest=faster.candidate_manifest,
        current_tree_digest=_h("incumbent-tree"),
        lineage_tips={FORWARD: _tip(faster)},
    )
    assert current.winner_candidate_digest == current_challenger.digest


def test_admitted_uncle_must_beat_composed_tip_score_from_ancestor() -> None:
    catalog = default_target_catalog()
    a = _stack(catalog, {FORWARD: _ref(catalog, FORWARD, "A")})
    b = _candidate(
        a, _ref(catalog, FORWARD, "B"), catalog, label="B", speedup="1.1"
    )
    assert b.candidate_manifest is not None
    c = _candidate(
        b.candidate_manifest,
        _ref(catalog, FORWARD, "C"),
        catalog,
        label="C",
        speedup="1.1",
    )
    assert c.candidate_manifest is not None
    active = _lineage(b, c)
    assert active.threshold_from(a.entries[FORWARD].artifact_digest) == (
        Decimal("1.21"),
        active.nodes[0].transition_event_id,
    )

    equal_d = _candidate(
        a, _ref(catalog, FORWARD, "D-equal"), catalog,
        label="D-equal", speedup="1.21",
    )
    equal_plan = plan_settlement(
        (equal_d,),
        current_manifest=c.candidate_manifest,
        current_tree_digest=c.candidate_tree_digest,
        lineage_tips={FORWARD: active},
    )
    assert equal_plan.winner_candidate_digest == ""

    faster_d = _candidate(
        a, _ref(catalog, FORWARD, "D-faster"), catalog,
        label="D-faster", speedup="1.22",
    )
    faster_plan = plan_settlement(
        (faster_d,),
        current_manifest=c.candidate_manifest,
        current_tree_digest=c.candidate_tree_digest,
        lineage_tips={FORWARD: active},
    )
    assert faster_plan.winner_candidate_digest == faster_d.digest
    assert faster_plan.after == faster_d.challenger


@pytest.mark.parametrize("speedup", ("1.05", "1.04"))
def test_admitted_sibling_must_still_be_strictly_better(speedup: str) -> None:
    catalog = default_target_catalog()
    parent = _stack(catalog, {FORWARD: _ref(catalog, FORWARD, "parent")})
    last_winner = _candidate(
        parent, _ref(catalog, FORWARD, "winner"), catalog, label="winner",
        speedup="1.05",
    )
    stale = _candidate(
        parent, _ref(catalog, FORWARD, f"stale:{speedup}"),
        catalog, label=f"stale:{speedup}", speedup=speedup,
    )
    planned = plan_settlement(
        (stale,),
        current_manifest=parent,
        current_tree_digest=_h("incumbent-tree"),
        lineage_tips={FORWARD: _tip(last_winner)},
    )
    assert planned.winner_candidate_digest == ""
    assert [event.event_type for event in planned.events] == [
        SettlementEventType.HOLD
    ]
    assert planned.events[0].reason == "lost_potential"


def test_lineage_tip_naming_the_incumbent_still_crowns() -> None:
    catalog = default_target_catalog()
    parent = _stack(catalog, {FORWARD: _ref(catalog, FORWARD, "parent")})
    last_winner = _candidate(
        parent, _ref(catalog, FORWARD, "winner"), catalog, label="winner"
    )
    assert last_winner.candidate_manifest is not None
    current = last_winner.candidate_manifest
    candidate = _candidate(
        current, _ref(catalog, FORWARD, "next"), catalog, label="next"
    )
    crowned = plan_settlement(
        (candidate,),
        current_manifest=current,
        current_tree_digest=_h("incumbent-tree"),
        lineage_tips={FORWARD: _tip(last_winner)},
    )
    assert crowned.winner_candidate_digest == candidate.digest
    assert crowned.after == candidate.challenger

    with pytest.raises(SettlementError, match="lineage tip artifact"):
        TargetLineageNode(
            "not-a-digest", parent.entries[FORWARD].artifact_digest,
            "1.05", _h("transition"),
        )


def test_genesis_target_without_a_lineage_tip_crowns() -> None:
    catalog = default_target_catalog()
    incumbent = _stack(catalog)
    candidate = _candidate(incumbent, _ref(catalog, FORWARD, "first"), catalog, label="first")

    # No prior crown for this target, so nothing constrains its lineage yet.
    planned = plan_settlement(
        (candidate,),
        current_manifest=incumbent,
        current_tree_digest=_h("incumbent-tree"),
        lineage_tips={
            CACHE: TargetLineage(
                (
                    TargetLineageNode(
                        _h("artifact:other-target"), "", "1.01",
                        _h("transition"),
                    ),
                )
            ),
        },
    )
    assert planned.winner_candidate_digest == candidate.digest


def test_duplicate_reservation_is_rejected() -> None:
    catalog = default_target_catalog()
    incumbent = _stack(catalog)
    candidate = _candidate(
        incumbent, _ref(catalog, FORWARD, "one"), catalog, label="one"
    )
    with pytest.raises(SettlementError, match="duplicates"):
        plan_settlement(
            (candidate, candidate), current_manifest=incumbent,
            current_tree_digest=_h("incumbent-tree"),
        )
