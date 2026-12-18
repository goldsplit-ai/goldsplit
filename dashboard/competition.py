"""Display the selected competition and its retained evaluation history."""

import json
import sqlite3
from typing import Any

from dashboard.sources import selected


def competition_label(block: int, arena: str = "") -> str:
    """Return the configured model label for the selected arena."""
    del block
    source = selected.get()
    if source is not None and source.model:
        return source.model
    return arena


def checkpoint_for_engine(engine: str) -> dict | None:
    """Use only the selected source's declared checkpoint for its exact engine."""
    source = selected.get()
    if source is not None and engine:
        return (source.checkpoint or {}).get(engine)
    return None


def submission_baseline(con: sqlite3.Connection, reservation_id: str, target_id: str, *, bars=None) -> dict[str, Any]:
    """Describe the baseline a submission is measured on and the best retained result on it."""
    from dashboard.winners import reward_bars

    candidate = con.execute(
        "SELECT candidate_json FROM settlement_candidates WHERE reservation_id=?", (reservation_id,)).fetchone()
    raw: dict[str, Any] = {}
    evaluated = assigned = False
    if candidate is not None:
        doc = json.loads(candidate["candidate_json"] or "{}")
        raw, evaluated = doc.get("primary") or doc, True
    else:
        qualification = con.execute(
            "SELECT qualification_json FROM settlement_qualifications "
            "WHERE reservation_id=? ORDER BY reproduction_index LIMIT 1", (reservation_id,)).fetchone()
        if qualification is not None:
            raw, evaluated = json.loads(qualification["qualification_json"] or "{}"), True
        elif _has_table(con, "reservation_baseline_segments"):
            segment = con.execute(
                "SELECT arena_id,stack_digest,tree_digest,stack_json "
                "FROM reservation_baseline_segments WHERE reservation_id=?", (reservation_id,)).fetchone()
            if segment is not None:
                raw = {"arena_digest": segment["arena_id"], "incumbent_manifest": json.loads(segment["stack_json"]),
                       "incumbent_stack_digest": segment["stack_digest"],
                       "incumbent_tree_digest": segment["tree_digest"]}
                assigned = True
    if not raw:
        return {"evaluated": False, "assigned": False, "artifact_digest": "", "reward_bar": None}

    manifest = raw.get("incumbent_manifest") or {}
    artifact = ((manifest.get("entries") or {}).get(target_id) or {}).get("artifact_digest") or ""
    stack = raw.get("incumbent_stack_digest") or manifest.get("digest") or ""
    arena = raw.get("arena_digest") or manifest.get("arena_digest") or ""
    result: dict[str, Any] = {
        "kind": "incumbent" if manifest.get("entries") else "stock",
        "checkpoint": checkpoint_for_engine(manifest.get("base_engine_digest") or ""),
        "evaluated": evaluated, "assigned": assigned, "artifact_digest": artifact, "reservation_id": None,
        "stack_digest": stack, "tree_digest": raw.get("incumbent_tree_digest") or "", "arena_digest": arena,
        # Pay compares a PASS with the best retained PASS on its own baseline, never with the crown lineage.
        "reward_bar": (reward_bars(con) if bars is None else bars).get((arena, stack)),
    }
    if artifact and _has_table(con, "target_lineage_nodes"):
        reservation = con.execute(
            "SELECT competition_arena FROM reservations WHERE reservation_id=?", (reservation_id,)).fetchone()
        origin = con.execute(
            "SELECT e.reservation_id FROM target_lineage_nodes n "
            "JOIN settlement_events e ON e.event_id=n.transition_event_id "
            "WHERE n.target_id=? AND n.artifact_digest=? AND n.competition_arena=?",
            (target_id, artifact, reservation["competition_arena"]),
        ).fetchone()
        if origin is not None:
            result["reservation_id"] = origin["reservation_id"]
    return result


def _has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def target_summary(target_id: str) -> str:
    if not target_id:
        return ""
    return target_id.replace("_", " ").replace(".", " › ")
