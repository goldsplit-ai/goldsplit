"""The completed arrival prefix shared by settlement, rewards and the dashboard."""

from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from goldsplit.chain.intake import FinalizedIntakeStore, IntakeReservation

# Callers join reservations as r. A completed remote HOLD retains its failure
# evidence but has no reward or priority over later PASSes (owner, 2026-11-03).
# Physical worker state is deliberately absent: later active jobs do not block
# earlier completed submissions.
COMPLETED_ARRIVAL_PREFIX = """
NOT EXISTS (
    SELECT 1 FROM reservations AS predecessor
    WHERE predecessor.competition_arena=r.competition_arena
      AND (predecessor.block,predecessor.event_index,predecessor.event_subindex,
           predecessor.hotkey,predecessor.content_hash)
        < (r.block,r.event_index,r.event_subindex,r.hotkey,r.content_hash)
      AND predecessor.status NOT IN ('qualified','failed','expired')
      AND NOT (
          predecessor.status='held'
          AND predecessor.reason GLOB 'remote_qualification_hold:*'
          AND predecessor.qualification_evidence_digest!=''
      )
)
"""


def _completed_hold(row: "IntakeReservation") -> bool:
    """Recognize the retained non-verdict written by remote HOLD completion."""
    return (
        row.status == "held"
        and row.reason.startswith("remote_qualification_hold:")
        and bool(row.qualification_evidence_digest)
    )


def finalize_reward_prefix(store: "FinalizedIntakeStore") -> None:
    """Make only the completed arrival prefix available to reward consumers."""
    with store._transaction():
        store._db.execute(
            "UPDATE settlement_candidates SET reward_eligible=1 WHERE reward_eligible=0 "
            "AND reservation_id IN (SELECT r.reservation_id FROM reservations r "
            "WHERE r.status='qualified' AND r.decision='PASS' AND "
            + COMPLETED_ARRIVAL_PREFIX + ")"
        )


def reward_visibility_sql(_db=None) -> str:
    return "sc.reward_eligible=1"


def reward_comparisons(db) -> dict[str, dict]:
    """Compare each PASS with the best preceding rewarded PASS on its measured baseline, or stock.

    Prefix eligibility only says earlier work finished. It does not establish a
    performance record. Recompute this filter for historical and new PASSes so
    an old eligibility bit cannot preserve a non-winning reward claim.
    """
    return _reward_walk(db)[0]


def payment_bar(db, stack, reservation_id: str) -> str:
    """The speedup at which settlement would pay a PASS of this reservation on ``stack``; "" for any PASS.

    That is the arena's ``reward_margin`` over the best rewarded PASS that arrived before it in the stack's reward
    group (or its re-time on this commission, when recorded and higher or on a new scale), or over
    stock; a grandfathered runtime pays every PASS. The dispatcher seals it into a new request and a speed
    PASS below it ends as a FAIL, skipping the quality controls, audit and T (Shiv, 2026-10-30).
    Should the crown above it later be revoked, that FAIL stands; re-run it.
    """
    if stack.runtime_digest in reward_grandfathered_runtimes(db):
        return ""
    arrival = db.execute("SELECT block,event_index,event_subindex,hotkey,content_hash FROM reservations "
                         "WHERE reservation_id=?", (reservation_id,)).fetchone()
    best = _reward_walk(db, tuple(arrival))[1]
    continuations = reward_group_continuations(db)
    previous, _ = _previous_best(best, continuations, _reward_group_remeasurements(db, continuations),
                                 f"{stack.arena_digest}:{stack.digest}")
    return str(previous * (1 + reward_margin(db, stack.arena_digest)))


def _reward_walk(db, before: tuple | None = None) -> tuple[dict[str, dict], dict[str, tuple]]:
    """Walk the rewarded PASSes in arrival order, or only those arriving before ``before``."""
    import json

    best = {}
    seen = set()
    comparisons = {}
    grandfathered = set(reward_grandfathered_runtimes(db))
    continuations = reward_group_continuations(db)
    remeasured = _reward_group_remeasurements(db, continuations)
    rows = db.execute(
        "SELECT sc.*, recovery.value AS recovered FROM settlement_candidates sc "
        "JOIN reservations r USING(reservation_id) "
        "LEFT JOIN metadata recovery ON recovery.key='reward_recovered_attempt:' || sc.reservation_id "
        "WHERE r.status='qualified' AND r.decision='PASS' AND " + reward_visibility_sql(db) +
        ("" if before is None else " AND (r.block,r.event_index,r.event_subindex,r.hotkey,r.content_hash)<(?,?,?,?,?)")
        + " ORDER BY r.block,r.event_index,r.event_subindex,r.hotkey,r.content_hash", before or ()
    ).fetchall()
    for row in rows:
        payload = json.loads(row["candidate_json"])
        # Read economic fields without reinterpreting historical audit schemas.
        # The producer separately reopens and validates every retained candidate.
        primary = payload["primary"]
        exempt = primary["incumbent_manifest"]["runtime_digest"] in grandfathered
        manifest = primary["candidate_manifest"]
        if manifest is None:
            continue
        contribution = manifest["entries"][primary["target_id"]]
        # Scores describe the complete workload, including different target slots.
        # A newly commissioned baseline has a different denominator; a declared
        # recommission of the same baseline continues the earlier record.
        pair = f"{primary['arena_digest']}:{primary['incumbent_stack_digest']}"
        group = _continued_group(continuations, pair)
        identity = (group.split(":")[0], primary["target_id"],
                    json.dumps(contribution, sort_keys=True, separators=(",", ":")))
        if identity in seen and not exempt:
            continue
        seen.add(identity)
        qualifications = (primary,)
        score = (Decimal(primary["speedup"]) if row["recovered"] is None
                 else _first_pass_speedup(db, primary, json.loads(row["recovered"])))
        previous, previous_id = _previous_best(best, continuations, remeasured, pair)
        relative = score / previous
        margin = Decimal(0)
        # The first PASS clears the margin over stock too: Shiv, 2026-10-30, after a +1.42% first PASS was paid.
        if not exempt and score > previous:
            margin = _reward_min_margin(db, qualifications)
        eligible = exempt or (score > previous and score >= previous * (1 + margin))
        comparisons[row["reservation_id"]] = {
            "previous_best_reservation_id": previous_id,
            "previous_best_speedup": previous,
            "relative_speedup": relative,
            "score_speedup": score if exempt else relative,
            "reward_eligible": eligible,
            "grandfathered": exempt,
        }
        if eligible and score > previous:
            best[group] = (score, row["reservation_id"])
    return comparisons, best


def _first_pass_speedup(db, primary, recovered):
    """Price a retained PASS at its fully regraded first attempt after a validator reopen failure."""
    import json
    from goldsplit.chain.intake import IntakeError
    from goldsplit.eval.evidence_store import EvidenceArtifactRef, reopen_evidence
    from goldsplit.eval.qualification_runner import ATTEMPT_DOMAIN, ATTEMPT_SCHEMA_V3, CandidateQualificationReport
    from goldsplit.settlement import SettlementQualification
    from goldsplit.stack_identity import canonical_digest

    first = db.execute(
        "SELECT authority_digest FROM qualification_dispositions WHERE reservation_id=? AND attempt_index=0 "
        "AND decision='NO_DECISION' AND reason='qualification_runner' AND attempt_ref_json=''",
        (primary["reservation_digest"],),
    ).fetchone()
    q = SettlementQualification.from_dict(recovered["qualification"])
    ref = EvidenceArtifactRef.from_dict(recovered["attempt_ref"])
    if (first is None or first[0] != q.qualification_authority_digest
            or q.reservation_digest != primary["reservation_digest"] or q.hotkey != primary["hotkey"]
            or q.target_id != primary["target_id"] or q.selected_delta_digest != primary["selected_delta_digest"]
            or q.incumbent_manifest.runtime_digest != primary["incumbent_manifest"]["runtime_digest"]
            or ref.domain != ATTEMPT_DOMAIN or ref.schema != ATTEMPT_SCHEMA_V3
            or ref.sha256 != q.qualification_attempt_digest):
        raise IntakeError("recovered first qualification differs from its reservation or authority")
    attempt = json.loads(reopen_evidence(recovered["evidence_root"], ref))
    report, = attempt["reports"]
    if (attempt["authority_digest"] != q.qualification_plan_digest
            or canonical_digest(CandidateQualificationReport._domain, report) != q.qualification_report_digest
            or report["selected_delta_digest"] != q.selected_delta_digest or report["speedup"] != q.speedup
            or report["decision"] != "PASS"):  # a report whose speed, audit or quality did not pass cannot say this
        raise IntakeError("recovered first report differs from its audited PASS")
    return Decimal(q.speedup)


def reward_grandfathered_runtimes(db) -> list[str]:
    """Read the operator's frozen pre-policy runtime generations."""
    import json
    from goldsplit.stack_identity import require_sha256_hex

    row = db.execute(
        "SELECT value FROM metadata WHERE key='reward_grandfathered_runtimes'"
    ).fetchone()
    values = [] if row is None else json.loads(row[0])
    if not isinstance(values, list) or values != sorted(set(values)):
        raise ValueError("grandfathered reward runtimes must be a sorted unique list")
    for value in values:
        require_sha256_hex(value, field="grandfathered reward runtime")
    return values


def reward_group_continuations(db) -> dict[str, str]:
    """Read the operator's recommissions: each later ``arena:stack`` group continues an earlier one.

    Owner ruling 2026-10-16: a validator recommission must not change who is paid. Its
    digests change with validator source even when the measured stock baseline does not
    (the e4aced40 audit-gate recommission made 37a3330a a "first PASS" below 97f82e0f).
    """
    import json
    from goldsplit.stack_identity import require_sha256_hex

    row = db.execute("SELECT value FROM metadata WHERE key='reward_group_continuations'").fetchone()
    values = {} if row is None else json.loads(row[0])
    if not isinstance(values, dict):
        raise ValueError("reward group continuations must map later groups to earlier ones")
    for key in (*values, *values.values()):
        if not isinstance(key, str) or key.count(":") != 1:
            raise ValueError("reward group continuation must name arena:stack")
        for part in key.split(":"):
            require_sha256_hex(part, field="reward group continuation")
    for key in values:
        _continued_group(values, key)
    return values


def reward_arena_continuations(db) -> dict[str, str]:
    """Map each continued commission's arena to the arena whose stall clock it continues."""
    continuations = reward_group_continuations(db)
    return {key.split(":")[0]: _continued_group(continuations, key).split(":")[0] for key in continuations}


def _continued_group(continuations: dict[str, str], key: str) -> str:
    for _ in range(len(continuations) + 1):
        if key not in continuations:
            return key
        key = continuations[key]
    raise ValueError("reward group continuations form a cycle")


def _reward_group_remeasurements(db, continuations: dict[str, str]) -> dict[str, tuple[str, Decimal, bool]]:
    """Read the operator's re-timed records: a continued record's best PASS measured on the later commission.

    A continued record's speedups were measured against the earlier commission's stock reference.
    On a new host the higher of the carried and re-timed speedups is the previous best until a later
    PASS replaces it (Shiv, 2026-11-09: keep the arena strict; n9 re-timed the 1.1088 crown at 1.1059).
    A commission that changes what the speedup measures declares ``new_scale``: the carried number is in
    other units, so the re-time alone is the record, and settlement reads the crown lineage at it, which
    takes a win over stock (Shiv, 2026-11-27, "re-measure everything for the current crown and set that as
    the baseline to beat"; Inkling's 2.1454 crown measures near 1.40 under policy 24).
    """
    import json
    from goldsplit.stack_identity import require_sha256_hex

    row = db.execute("SELECT value FROM metadata WHERE key='reward_group_remeasurements'").fetchone()
    result = {}
    for key, value in ({} if row is None else json.loads(row[0])).items():
        new_scale = value.get("new_scale", False)
        if (key not in continuations or type(new_scale) is not bool
                or set(value) - {"new_scale"} != {"reservation_id", "speedup"}):
            raise ValueError("reward group remeasurement must re-time a continued arena:stack record")
        require_sha256_hex(value["reservation_id"], field="reward group remeasurement")
        speedup = Decimal(str(value["speedup"]))
        if not speedup.is_finite() or speedup <= (1 if new_scale else 0):
            raise ValueError("reward group remeasurement speedup must be positive, and above stock on a new scale")
        result[key] = (value["reservation_id"], speedup, new_scale)
    return result


def _previous_best(best, continuations, remeasured, key):
    """The record a PASS on ``key`` must beat: the carried record, or its re-time there when higher or re-scaled."""
    previous, previous_id = best.get(_continued_group(continuations, key), (Decimal(1), None))
    if key in remeasured and remeasured[key][0] == previous_id:
        previous = remeasured[key][1] if remeasured[key][2] else max(previous, remeasured[key][1])
    return previous, previous_id


# Owner ruling 2026-09-30: a later V17 PASS pays when it beats the previous best by 1.5%. The
# statistical contrast it replaces (about 3% at the median) paid a truly 3%-better successor ~27%
# of the time; 1.5% pays it ~81%.
V17_REWARD_MARGIN = Decimal("0.015")


def reward_margin(db, arena_digest: str) -> Decimal:
    """The gain over the previous best that pays in one arena: the operator's row for it, else the ruled 1.5%.

    Where the score is revenue at a sealed speed it moves by more than the engine's speed does, and so do two boots of
    one engine. 1.5% there would pay a copy of the best entry one time in six or oftener."""
    import json

    row = db.execute("SELECT value FROM metadata WHERE key='reward_margins'").fetchone()
    margin = Decimal(({} if row is None else json.loads(row[0])).get(arena_digest, V17_REWARD_MARGIN))
    if not 0 < margin < 1:
        raise ValueError("reward margin must lie between 0 and 1")
    return margin


def _reward_min_margin(db, qualifications):
    """Use the ruled V17 margin once the qualifications' retained attempts reopen. Every policy since v17 is
    statistical and seals ``min_margin`` 0, which is no margin (read as one, v18's 0 broke weights 2026-10-15)."""
    _reward_reports(db, qualifications)
    return reward_margin(db, qualifications[0]["arena_digest"])


def _reward_reports(db, qualifications):
    """Reopen the existing attempt authority without introducing another reward record."""
    import json
    from pathlib import Path

    from goldsplit.chain.intake import IntakeError
    from goldsplit.eval.evidence_store import EvidenceArtifactRef, reopen_evidence

    rows = db.execute(
        "SELECT attempt_ref_json,evidence_root FROM settlement_qualifications "
        "WHERE reservation_id=? ORDER BY reproduction_index",
        (qualifications[0]["reservation_digest"],),
    ).fetchall()
    if len(rows) != len(qualifications):
        raise IntakeError("reward comparison lacks retained qualifications")
    selected = []
    for row, qualification in zip(rows, qualifications, strict=True):
        reference = EvidenceArtifactRef.from_dict(json.loads(row["attempt_ref_json"]))
        if reference.sha256 != qualification["qualification_attempt_digest"]:
            raise IntakeError("reward comparison attempt differs from qualification")
        try:
            payload = json.loads(reopen_evidence(Path(row["evidence_root"]), reference))
            reports = payload.get("reports", [payload])
            if "reports" in payload:
                reports = [report for report in reports
                           if report["selected_delta_digest"] == qualification["selected_delta_digest"]]
            if len(reports) != 1 or type(reports[0]["speed_witness"]["resident_policy"]) is not dict:
                raise ValueError("reward comparison report is ambiguous")
            selected.append(reports[0])
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise IntakeError(f"reward comparison cannot read retained margin: {exc}") from None
    return tuple(selected)
