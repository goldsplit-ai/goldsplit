"""Answer one miner's question: what happened to my submissions, and why?

``operator_status.reservation_status`` explains exactly one reservation and
refuses a selector that matches more than one, so an operator can never
accidentally explain the wrong submission.  That is the right contract for
incident response and the wrong one for the question miners actually ask, which
is about a hotkey with several submissions over time.

This module answers that question instead.  It reads the same durable rows
through the same read-only snapshot and reuses the same redaction and
attribution helpers, so the two views cannot disagree about a verdict.  What it
adds is the part a miner cannot reconstruct: the typed disposition turned into
a stated cause and a next step.

Nothing here is an authority.  It reports persisted decisions; it never derives
one.  A row that carries no typed decision is reported as having none rather
than being narrated into a failure.
"""

from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path
from typing import Any

from goldsplit.chain.operator_status import (
    OperatorStatusError,
    _attribution,
    _cursor,
    _qualification_dispositions,
    _readonly_connection,
    _reason,
)


SCHEMA = "goldsplit.miner.submission-report.v1"

# Stated cause and next step per typed disposition.  Keyed by the reason code as
# persisted; prefixed codes (``copy_of:<hash>``) match on the prefix.  A code
# absent here is reported verbatim with no invented explanation.
_GUIDANCE: dict[str, tuple[str, str]] = {
    "qualified": (
        "The bundle beat its baseline and passed qualification.",
        "One audited PASS qualifies. It earns reward credit when it beats the "
        "previous best PASS on its baseline, or stock for the first, by 1.5%.",
    ),
    "below_payment_bar": (
        "The bundle's speedup was below the "
        "payment bar: the arena's margin (1.5% unless its page says otherwise) "
        "over the best paid PASS on its baseline, or over stock "
        "when there is none. Qualification stopped at the speed stage.",
        "Only a speedup that clears the bar can be paid, so the audit and quality "
        "stages did not run. A larger gain clears it.",
    ),
    "service_speed_bar_not_met": (
        "At the arena's lightest load the median user's speed, output tokens over the "
        "whole request, was already under the sealed bar.",
        "The score is revenue at the heaviest load that keeps every limit. Shorten the "
        "request from the host's release to the last token before adding users.",
    ),
    "bar_first_token_not_met": (
        "At the arena's lightest load, the average wait for a first token was over the sealed "
        "limit. Each request counts by how long it was open.",
        "Every request sent while the load was held counts, finished or not. Read waiting "
        "prompts sooner; one that is left without an answer weighs most.",
    ),
    "bar_slowest_tenth_not_met": (
        "At the arena's lightest load, the slowest tenth of the replies was under the sealed "
        "share of the arena's speed.",
        "Look for requests that the scheduler passes over.",
    ),
    "bar_stall_not_met": (
        "At the arena's lightest load, more than 1% of the replies stood still for longer than "
        "the sealed limit after their first token.",
        "One long prompt read in a single pass stops every reply on its GPU. Stream tokens as "
        "they are made, because all of a reply that arrives in one piece counts as waiting.",
    ),
    "candidate_kernel_does_not_compile": (
        "A @triton.jit kernel in the bundle cannot be traced, so it never "
        "compiles and never runs.",
        "Triton is a JIT and compiles on first invocation, so this is not "
        "visible until the kernel is called. Run `goldsplit.cli scan` before "
        "submitting; it reports this statically in seconds.",
    ),
    # Retained coarse vocabulary: reports settled before the band split
    # recorded every speed FAIL under this one code.
    "speed_regression": (
        "The bundle was correct, compiled, and graph-safe, and was not faster "
        "than the baseline in the timed windows.",
        "This is an ordinary competitive result, not a defect. The baseline is a "
        "tuned production stack.",
    ),
    "speed_threshold_not_met": (
        "The bundle was correct, compiled, and graph-safe. Its measured "
        "speedup fell inside the round's noise band: it did not clear the "
        "required threshold, and it was not measurably slower either.",
        "This is an ordinary competitive result, not a regression. The bar "
        "is statistical: the speedup must exceed the arena's sealed noise "
        "band across both lane orientations, so a larger win clears it.",
    ),
    "candidate_slower": (
        "The bundle was correct, compiled, and graph-safe, and the timed "
        "windows measured it slower than the baseline beyond the arena's "
        "noise band.",
        "The baseline is a tuned production stack. Profile the kernel "
        "against the stock implementation before resubmitting.",
    ),
    "graph_member_not_applicable": (
        "The declared CUDA-graph applicability did not hold for the shapes "
        "actually captured.",
        "CUDA graphs are part of the scored contract. Check the graph metadata "
        "the slot requires against the shapes the target is measured at.",
    ),
    "graph_eager_failed": (
        "The bundle failed in eager execution before graph capture.",
        "Reproduce locally with `goldsplit.cli verify` before submitting.",
    ),
    "copy_of": (
        "The bundle was detected as a copy of an earlier submission or of a "
        "validator reference example.",
        "Changing only comments or whitespace does not make a copy new. A kernel bundle is also a "
        "copy when it holds all of an earlier one's code, wherever it puts it.",
    ),
    "duplicate_of": (
        "Byte-identical content was already submitted.",
        "A FAIL verdict replays onto identical bytes. Change the kernel, not the "
        "packaging.",
    ),
    "baseline_closed_at_submission": (
        "This baseline closed before your submission.",
        "Your hotkey was not spent. Resubmit against the current open baseline.",
    ),
    "target_unavailable": (
        "The commissioned arena workload cannot currently measure this "
        "registered target family, so the submission was parked before any "
        "evaluation.",
        "This is NOT a judgement on the bundle and your hotkey was not spent. "
        "Resubmit when the family reopens; the arena manifest lists closed targets.",
    ),
    "finalized_block_sla_expired": (
        "The submission left the queue on its service-level window without "
        "reaching a verdict.",
        "This is NOT a judgement on the bundle. Nothing about it was measured "
        "and it may be resubmitted.",
    ),
    "remote_qualification_hold": (
        "The engine stopped, and the grader could not tell whether the bundle or "
        "the validator caused it.",
        "This is not a FAIL. The validator reads the error and reruns or decides it.",
    ),
    "hotkey_already_evaluated": (
        "This hotkey already has an evaluated submission.",
        "Each registered hotkey gets one evaluated submission. Infrastructure "
        "faults do not spend the hotkey; register a new hotkey to submit again.",
    ),
}

_GUIDANCE.update(
    {
        "audit_not_covered": (
            "The untimed audit compared too few calls to grade this kernel.",
            "This is not a kernel fault; the validator re-evaluates the bundle.",
        ),
        "slot_audit_failed": (
            "In-engine outputs differed from stock beyond the slot's tolerance.",
            "Compare against stock at the live shapes; any call under its bar fails.",
        ),
        "routed_expert_pruning": (
            "The bundle drops routed experts that stock's own prune keeps.",
            "Prune no more than stock; any pruning beyond it fails, inside tolerance or not.",
        ),
        "repackaged_upstream_pr": (
            "The review found the bundle repackages an existing upstream SGLang change.",
            "Submit your own work; upstream changes are not paid.",
        ),
        "drops_experts_or_layers": (
            "The review found that the entry serves fewer of the model's experts or layers than stock does.",
            "Run every expert and layer that stock runs; the answers passing the quality check does not excuse it.",
        ),
        "games_the_measurement": (
            "The review found code that is faster only where the validator measures.",
            "Remove whatever recognizes the validator, its workload or its timing, and submit again.",
        ),
        "candidate_exception": (
            "The bundle crashed the engine.",
            "Fix the error shown and submit again. The full log opens eight hours after the result.",
        ),
        "quality_regression": (
            "The bundle was fast enough, but its answers were worse than stock's.",
            "Find the approximation that costs accuracy and compare its outputs with stock's.",
        ),
        "invalid_payload": (
            "The on-chain commitment was not a valid submission, so nothing was fetched or graded.",
            "Submit with `goldsplit.cli chain-submit`, which writes the commitment in the right form.",
        ),
        "candidate_never_executed": (
            "Every expected rank loaded the slot, but none invoked the candidate.",
            "Fix the routing domain or entry binding before resubmitting.",
        ),
        "fetch": (
            "The validator could not fetch or materialize the archive.",
            "Make the URL readable and remove excluded host-metadata members.",
        ),
        "manifest": (
            "The fetched manifest or metadata violated the target contract.",
            "Fix the named field and validate the bundle locally.",
        ),
        "systemic_release_cap": (
            "Repeated validator-side releases reached the configured cap.",
            "The validator must close the repeated fault before another evaluation.",
        ),
    }
)


def _guidance(code: object) -> dict[str, str] | None:
    if not isinstance(code, str) or not code:
        return None
    if code.startswith("Operator FAIL"):
        cause = code.partition(": ")[2] or code
        return {"cause": cause[0].upper() + cause[1:], "next_step": "The operator decided this one by hand. Fix the cause and submit again."}
    key = code if code in _GUIDANCE else code.partition(":")[0]
    entry = _GUIDANCE.get(key)
    if entry is None:
        return None
    return {"cause": entry[0], "next_step": entry[1]}


def _compile_defect(publication_root: object) -> str | None:
    """Recompute the static compile finding for a retained bundle.

    This is the closest thing to a traceback that can be handed back without
    re-running anything: the same tracked scan the ``scan`` command applies,
    replayed over the retained tree so the miner gets file, line, and kernel.

    Advisory by construction -- it reports a kernel that cannot be traced, not
    proof that this kernel is the one the verdict rested on.
    """

    if not isinstance(publication_root, str) or not publication_root:
        return None
    from goldsplit.sandbox import scan_compilability

    root = Path(publication_root)
    if not root.is_dir():
        return None
    for path in sorted(root.rglob("*.py")):
        try:
            source = path.read_text(errors="ignore")
        except OSError:
            continue
        for violation in scan_compilability(source, filename=path.name).violations:
            if "syntax error" not in violation:
                return violation
    return None


def _attempt_evidence(
    dispositions: list[dict[str, Any]],
    evidence_roots: tuple[Path, ...],
) -> list[dict[str, Any]]:
    """Reopen each attempt's retained evidence and render what it measured.

    The durable row keeps the verdict and a digest; the bytes behind that digest
    live in a content-addressed store keyed by the worker generation that ran, so
    an attempt's evidence sits in whichever store was live at the time. Reading
    it back is the difference between telling a miner "FAIL, candidate_slower"
    and telling them which shapes passed, how many replays, by how much they
    lost, and whether their kernel was even running when it lost.

    Reports what it could not reopen instead of omitting it: a missing artifact
    is an operator problem the miner should be able to see, not a silent gap.
    """

    from goldsplit.eval.evidence_store import (
        EvidenceArtifactRef,
        reopen_evidence_anywhere,
    )
    from goldsplit.eval.candidate_failure_product import (
        CANDIDATE_FAILURE_SCHEMA,
        validate_candidate_failure,
    )
    from goldsplit.eval.explain import candidate_failure_lines, explain

    reports: list[dict[str, Any]] = []
    for row in dispositions:
        reference = row.get("attempt_ref")
        if not isinstance(reference, dict):
            continue
        try:
            typed = EvidenceArtifactRef(**reference)
            payload = reopen_evidence_anywhere(evidence_roots, typed)
        except Exception:  # noqa: BLE001 - reporting must survive a bad artifact
            payload = None
        entry: dict[str, Any] = {"attempt_index": row.get("attempt_index")}
        if payload is None:
            entry["retained"] = False
            entry["note"] = (
                "the evidence for this attempt was not found in any configured "
                "store; the verdict above stands on the durable record"
            )
        else:
            entry["retained"] = True
            if typed.schema == CANDIDATE_FAILURE_SCHEMA:
                try:
                    failure = validate_candidate_failure(json.loads(payload))
                except (TypeError, ValueError) as exc:
                    entry["explanation"] = [
                        f"candidate failure artifact is unreadable: {exc}"
                    ]
                else:
                    entry["explanation"] = candidate_failure_lines(failure)
            else:
                entry["explanation"] = explain(
                    {
                        "evidence": [
                            {
                                "reference": {"domain": typed.domain},
                                "payload_base64": base64.b64encode(payload).decode("ascii"),
                            },
                        ]
                    }
                )
        reports.append(entry)
    return reports


def _lease_history(
    db: sqlite3.Connection, reservation_id: str
) -> tuple[list[dict[str, Any]], set[str]]:
    """Read the existing immutable lease/recovery journals for one reservation."""

    names = {
        row[0]
        for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'evaluation_%'"
        )
    }
    if not {"evaluation_leases", "evaluation_lease_members"} <= names:
        return [], set()
    histories: list[dict[str, Any]] = []
    request_ids: set[str] = set()
    leases = db.execute(
        "SELECT el.* FROM evaluation_leases AS el JOIN evaluation_lease_members AS em "
        "ON em.lease_id=el.lease_id WHERE em.reservation_id=? ORDER BY el.generation",
        (reservation_id,),
    )
    for lease in leases:
        record = {key: lease[key] for key in lease.keys()}
        record["events"] = (
            [
                {key: event[key] for key in event.keys()}
                for event in db.execute(
                    "SELECT * FROM evaluation_lease_events WHERE lease_id=? ORDER BY sequence",
                    (lease["lease_id"],),
                )
            ]
            if "evaluation_lease_events" in names
            else []
        )
        recoveries = (
            [
                {key: event[key] for key in event.keys()}
                for event in db.execute(
                    "SELECT * FROM evaluation_recovery_events WHERE lease_id=? ORDER BY sequence",
                    (lease["lease_id"],),
                )
            ]
            if "evaluation_recovery_events" in names
            else []
        )
        record["recovery_events"] = recoveries
        request_ids.update(
            event["request_id"] for event in recoveries if event.get("request_id")
        )
        histories.append(record)
    return histories, request_ids


def _submission(
    db: sqlite3.Connection,
    row: sqlite3.Row,
    evidence_roots: tuple[Path, ...] = (),
    spool_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    reason = _reason(row["reason"])
    qualifications = _qualification_dispositions(db, row["reservation_id"])
    for disposition in qualifications:
        detail = disposition.get("reason")
        disposition["guidance"] = _guidance(
            detail.get("code") if isinstance(detail, dict) else None
        )
    leases, request_ids = _lease_history(db, row["reservation_id"])
    record: dict[str, Any] = {
        "content_hash": row["content_hash"],
        "reservation_id": row["reservation_id"],
        "submitted_at_block": row["block"],
        "target_id": row["target_id"] or None,
        "status": row["status"],
        "decision": row["decision"] or None,
        "attribution": _attribution(row),
        "reason": reason,
        "guidance": (None if reason.get("code") == "baseline_closed_at_submission"
                     and row["decision"] != "NO_DECISION" else _guidance(reason.get("code"))),
        "qualification_dispositions": qualifications,
        "evaluation_leases": leases,
    }
    if evidence_roots:
        record["attempt_evidence"] = _attempt_evidence(
            record["qualification_dispositions"], evidence_roots
        )
    if reason.get("code") == "candidate_kernel_does_not_compile":
        record["static_finding"] = _compile_defect(row["publication_root"])
    if spool_roots:
        from goldsplit.eval.remote_run_forensics import remote_runs

        record["remote_runs"] = remote_runs(
            spool_roots, row["reservation_id"], request_ids
        )
    return record


def miner_submissions(
    intake_db: str | Path,
    *,
    hotkey: str,
    evidence_roots: tuple[Path, ...] = (),
    spool_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Return every retained submission for one hotkey, oldest first.

    Unlike the single-reservation operator view this does not refuse a hotkey
    with several rows -- that is the normal case for a real miner and the whole
    point of the report.

    ``evidence_roots`` are the content-addressed stores the validator kept; when
    given, each qualification attempt's retained evidence is reopened and
    rendered under ``attempt_evidence``.
    """

    if (
        not isinstance(hotkey, str)
        or not hotkey
        or len(hotkey) > 256
        or hotkey.strip() != hotkey
        or any(ord(character) < 32 for character in hotkey)
    ):
        raise OperatorStatusError("hotkey selector is malformed")

    db = _readonly_connection(intake_db)
    try:
        db.execute("BEGIN")
        rows = db.execute(
            "SELECT * FROM reservations WHERE hotkey=? ORDER BY "
            "block,event_index,event_subindex,content_hash",
            (hotkey,),
        ).fetchall()
        return {
            "schema": SCHEMA,
            "hotkey": hotkey,
            "cursor": _cursor(db),
            "submission_count": len(rows),
            "submissions": [
                _submission(db, row, evidence_roots, spool_roots) for row in rows
            ],
        }
    except OperatorStatusError:
        raise
    except sqlite3.Error as exc:
        raise OperatorStatusError(f"miner submission query failed: {exc}") from None
    finally:
        if db.in_transaction:
            db.execute("ROLLBACK")
        db.close()


def format_miner_submissions(value: dict[str, Any]) -> str:
    """Render the report as text a miner can act on without reading JSON."""

    lines = [
        f"hotkey: {value['hotkey']}",
        f"submissions: {value['submission_count']}",
    ]
    cursor = value.get("cursor")
    if isinstance(cursor, dict):
        lines.append(f"validator has read the chain through block {cursor['block']}")
    for record in value["submissions"]:
        attribution = record["attribution"]
        reason = record["reason"]
        lines.append("")
        lines.append(
            f"[block {record['submitted_at_block']}] {record['content_hash'][:16]} "
            f"target={record['target_id'] or '-'}"
        )
        lines.append(
            f"  outcome: {record['decision'] or record['status']} "
            f"({attribution['class']})  reason: {reason['code'] or '-'}"
        )
        guidance = record.get("guidance")
        if guidance is not None:
            lines.append(f"  what happened: {guidance['cause']}")
            lines.append(f"  what to do:    {guidance['next_step']}")
        finding = record.get("static_finding")
        if finding:
            lines.append(f"  static finding: {finding}")
        for attempt in record.get("attempt_evidence") or ():
            lines.append(f"  attempt[{attempt['attempt_index']}] evidence:")
            if attempt["retained"]:
                lines.extend(f"    {line}" for line in attempt["explanation"])
            else:
                lines.append(f"    {attempt['note']}")
        for lease in record.get("evaluation_leases") or ():
            lines.append(
                f"  lease[{lease['generation']}] {lease['stage']} {lease['state']} "
                f"blocks={lease['claimed_block']}..{lease['expires_block']}"
            )
            for event in (*lease.get("events", ()), *lease.get("recovery_events", ())):
                lines.append(
                    f"    {event['event_type']} @block {event['finalized_block']}"
                    + (f": {event['reason']}" if event.get("reason") else "")
                )
        for run in record.get("remote_runs") or ():
            lines.append(
                f"  remote request {run['request_id'][:16]}: "
                f"{run.get('result_state') or 'no result'}"
                + (f" ({run['failure_code']})" if run.get("failure_code") else "")
            )
            worker_log = run.get("worker_log")
            if worker_log:
                lines.append(
                    f"    retained worker log: {worker_log['size']} bytes, "
                    f"sha256 {worker_log['sha256']}"
                )
                lines.extend(f"    {line}" for line in worker_log["explanation"])
            elif run.get("worker_log_error"):
                lines.append(f"    worker log unreadable: {run['worker_log_error']}")
            elif run.get("worker_log_state"):
                lines.append(f"    worker log: {run['worker_log_state']}")
            elif run.get("events"):
                last = run["events"][-1]
                lines.append(f"    last transport event: {last.get('event')}")
    return "\n".join(lines)
