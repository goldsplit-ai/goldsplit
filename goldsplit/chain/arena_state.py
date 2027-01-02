"""Arena-scoped queue and lineage operations for the shared intake authority.

The default competition retains its historical empty namespace. Named arenas
use the runtime's stable arena_id; service digests continue to name immutable
commissions within that competition. No signed historical identity is rewritten.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from goldsplit.chain.intake import IntakeReservation


def _error(message: str) -> RuntimeError:
    from goldsplit.chain.intake import IntakeError

    return IntakeError(message)


class ArenaStateMixin:
    """Share one intake database while selecting one competition per dispatcher."""

    _competition_arena = ""

    def select_arena(self, arena_id: str) -> None:
        """Bind the dispatcher's verified runtime arena namespace."""
        from goldsplit.arena_service import _identifier

        _identifier(arena_id, "arena_id")
        self._competition_arena = arena_id

    def publication_arena(self, arena_id: str) -> str:
        """Validate a hash-bound bundle selector."""
        from goldsplit.arena_service import _identifier

        if arena_id != "":
            _identifier(arena_id, "competition arena")
        return arena_id

    def _ensure_arena_schema(self) -> None:
        from goldsplit.chain.evaluation_order import finalize_reward_prefix

        with self._transaction():
            for table, key in (("target_lineage_tips", "target_id"),
                               ("target_lineage_nodes", "target_id,artifact_digest")):
                unique = ",UNIQUE(transition_event_id)" if table.endswith("nodes") else ""
                self._db.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
                    competition_arena TEXT NOT NULL DEFAULT '', target_id TEXT NOT NULL,
                    artifact_digest TEXT NOT NULL, parent_artifact_digest TEXT NOT NULL,
                    winner_speedup TEXT NOT NULL, arena_id TEXT NOT NULL,
                    stack_digest TEXT NOT NULL, transition_event_id TEXT NOT NULL,
                    crowned_block INTEGER NOT NULL CHECK(crowned_block>=0),
                    PRIMARY KEY(competition_arena,{key}){unique}) STRICT""")
        finalize_reward_prefix(self)

    def _write_lineage(self, candidate, artifact, parent, event_id, crowned_block) -> None:
        """Use the same lineage update during settlement and journal backfill."""
        scope = self.get(candidate.reservation_digest).competition_arena
        fields = ("competition_arena", "target_id", "artifact_digest", "parent_artifact_digest",
                  "winner_speedup", "arena_id", "stack_digest", "transition_event_id", "crowned_block")
        values = (scope, candidate.target_id, artifact, parent, candidate.speedup,
                  candidate.arena_digest, candidate.candidate_stack_digest, event_id, crowned_block)
        for table, key in (("target_lineage_nodes", "competition_arena,target_id,artifact_digest"),
                           ("target_lineage_tips", "competition_arena,target_id")):
            updates = ",".join(f"{name}=excluded.{name}" for name in fields if name not in key.split(","))
            self._db.execute(
                f"INSERT INTO {table}({','.join(fields)}) VALUES(?,?,?,?,?,?,?,?,?) "
                f"ON CONFLICT({key}) DO UPDATE SET {updates}", values,
            )

    def claimable(self, *, limit: int | None = None) -> tuple[IntakeReservation, ...]:
        """Return validator-selected work awaiting its qualification claim, in FIFO order."""

        bound = self.policy.max_cohort if limit is None else limit
        if type(bound) is not int or bound <= 0 or bound > self.policy.max_cohort:
            raise _error("claimable cohort limit is invalid")
        rows = self._db.execute(
            "SELECT r.* FROM reservations AS r WHERE status='published' "
            "AND NOT EXISTS ("
            "SELECT 1 FROM evaluation_lease_members AS em WHERE "
            "em.reservation_id=r.reservation_id AND em.active=1) AND r.competition_arena=? ORDER BY "
            "block,event_index,event_subindex,hotkey,content_hash LIMIT ?",
            (self._competition_arena, bound),
        )
        return tuple(self._row(row) for row in rows)


    def target_lineage_tips(self, competition_arena: str | None = None, challenger=None) -> Mapping[str, object]:
        """Reopen each target's contiguous active root-to-tip lineage.

        The settlement candidate ``challenger`` meets a tip whose winner its commission re-timed on a new
        scale as one edge from its own baseline at that re-time: the stored speedups are in the earlier
        commission's units (``reward_group_remeasurements``; read as stored, Inkling's 2.1454 tip would have
        held every policy-24 PASS as lost potential).
        """

        from goldsplit.chain.evaluation_order import _reward_group_remeasurements, reward_group_continuations
        from goldsplit.chain.intake import IntakeError
        from goldsplit.settlement import TargetLineage, TargetLineageNode

        scope = self._competition_arena if competition_arena is None else competition_arena
        retimed = None if challenger is None else _reward_group_remeasurements(
            self._db, reward_group_continuations(self._db),
        ).get(f"{challenger.arena_digest}:{challenger.incumbent_stack_digest}")
        try:
            lineages: dict[str, TargetLineage] = {}
            for tip in self._db.execute(
                "SELECT target_id,artifact_digest,transition_event_id FROM target_lineage_tips "
                "WHERE competition_arena=? ORDER BY target_id", (scope,),
            ):
                nodes: list[TargetLineageNode] = []
                artifact = tip["artifact_digest"]
                seen: set[str] = set()
                while artifact:
                    if artifact in seen:
                        raise IntakeError("target lineage contains a cycle")
                    seen.add(artifact)
                    row = self._db.execute(
                        "SELECT * FROM target_lineage_nodes "
                        "WHERE competition_arena=? AND target_id=? AND artifact_digest=?",
                        (scope, tip["target_id"], artifact),
                    ).fetchone()
                    if row is None:
                        if nodes:
                            break
                        raise IntakeError("target lineage tips require a successful backfill")
                    nodes.append(TargetLineageNode(row["artifact_digest"], row["parent_artifact_digest"],
                                                   row["winner_speedup"], row["transition_event_id"]))
                    artifact = row["parent_artifact_digest"]
                if retimed is not None and retimed[2] and self._db.execute(
                    "SELECT 1 FROM settlement_events WHERE event_id=? AND reservation_id=?",
                    (tip["transition_event_id"], retimed[0]),
                ).fetchone() is not None:
                    baseline = challenger.incumbent_manifest.entries.get(tip["target_id"])
                    nodes = [TargetLineageNode(
                        tip["artifact_digest"], "" if baseline is None else baseline.artifact_digest,
                        format(retimed[1].normalize(), "f"), tip["transition_event_id"])]
                lineages[tip["target_id"]] = TargetLineage(tuple(reversed(nodes)))
            return MappingProxyType(lineages)
        except (TypeError, ValueError, IntakeError) as exc:
            raise IntakeError(f"target lineage tips are corrupt: {exc}") from None


    def _active_qualification_rows(self, competition_arena: str | None = None, *, owner: str | None = None):
        scope = self._competition_arena if competition_arena is None else competition_arena
        return tuple(self._db.execute(
            "SELECT * FROM evaluation_leases WHERE stage='qualification' "
            "AND state='active' AND competition_arena=?"
            + (" AND owner=?" if owner is not None else ""),
            (scope, owner) if owner is not None else (scope,),
        ))

    def _select_evaluation_rows(
        self, stage: str, bound: int, *, owner: str | None = None,
        max_active: int | None = None,
    ) -> tuple[sqlite3.Row, ...]:
        """Shared, non-mutating ordered selector for preview and atomic claim."""

        if max_active is not None and (type(max_active) is not int or max_active <= 0):
            raise _error("evaluation capacity must be a positive integer")
        active = tuple(self._db.execute(
            "SELECT owner,stage FROM evaluation_leases WHERE state='active' "
            "AND competition_arena=?", (self._competition_arena,),
        ))
        if owner is not None and any(row["owner"] == owner for row in active):
            return ()
        capacity = 1 if max_active is None else max_active
        if sum(row["stage"] == stage for row in active) >= capacity:
            return ()
        baseline = self.qualification_queue_baseline()
        if baseline is None:
            # Genesis may be installed by the recoverable dispatcher only
            # after reopening a qualification lease claimed by legacy CPU
            # composition. Preserve that bootstrap path; once any durable
            # stack exists, an unbound queue head must wait for binding.
            if self._db.execute(
                "SELECT 1 FROM evaluation_stacks WHERE competition_arena=? LIMIT 1",
                (self._competition_arena,),
            ).fetchone() is not None:
                return ()
            segment_join = " "
            segment_predicate = " AND r.competition_arena=?"
            segment_parameters: tuple[object, ...] = (self._competition_arena,)
        else:
            segment_join = (
                " JOIN reservation_baseline_segments AS b USING(reservation_id) "
            )
            segment_predicate = (
                " AND r.competition_arena=? AND b.arena_id=? AND b.generation=? AND b.stack_digest=? "
                "AND b.tree_digest=? AND b.stack_json=? "
                "AND b.transition_event_id=?"
            )
            segment_parameters = (
                self._competition_arena, baseline.arena_digest,
                baseline.generation,
                baseline.manifest.digest,
                baseline.tree_digest,
                self._encoded_stack_manifest(baseline),
                baseline.transition_event_id,
            )
        query = (
            "SELECT r.* FROM reservations AS r" + segment_join + "WHERE r.status='published'"
            " AND NOT EXISTS (SELECT 1 FROM evaluation_lease_members AS em "
            "WHERE em.reservation_id=r.reservation_id AND em.active=1)" + segment_predicate
        )
        order = " ORDER BY r.block,r.event_index,r.event_subindex,r.hotkey,r.content_hash"
        first = self._db.execute(query + order + " LIMIT 1", segment_parameters).fetchone()
        if first is None:
            return ()
        if first["retry_group_digest"]:
            selected = tuple(self._db.execute(
                query + " AND r.retry_group_digest=? ORDER BY r.retry_position",
                (*segment_parameters, first["retry_group_digest"]),
            ))
            total = self._db.execute(
                "SELECT COUNT(*) AS n FROM reservations WHERE status='published' "
                "AND retry_group_digest=? AND competition_arena=?",
                (first["retry_group_digest"], self._competition_arena),
            ).fetchone()["n"]
            if len(selected) != total:
                raise _error("qualification retry group is partially leased")
            if len(selected) > bound:
                raise _error("qualification retry group exceeds lease capacity")
            return selected
        return tuple(self._db.execute(
            query + " AND r.retry_group_digest=''" + order + " LIMIT ?",
            (*segment_parameters, bound),
        ))

    def _expire_before_claim(self, reservation_id: str, reason: str) -> IntakeReservation:
        """Reject work before its first claim without spending the hotkey."""
        with self._transaction():
            self._require_evaluation_mutation_authority(reservation_id)
            row = self.get(reservation_id)
            if row.status not in {"fetching", "published"} or row.arena_service_digest:
                raise _error(
                    f"pre-claim disposal from {row.status!r} is forbidden"
                )
            self._db.execute(
                "UPDATE reservations SET status='expired',"
                "decision='NO_DECISION',reason=? WHERE reservation_id=?",
                (reason, reservation_id),
            )
        return self.get(reservation_id)

    def prepare_qualification_queue(
        self, *, service_digest: str, closed_targets: tuple[str, ...] = (), limit: int | None = None
    ) -> tuple[tuple[str, str], ...]:
        """Admit routed submissions before their first claim and replay prior losers.

        Duplicate FAIL replay follows duplicate_replay; a PASS is never
        replayed. Closed targets leave via the existing no-decision transaction
        before acquiring a lease so the hotkey is not spent.
        A crown keeps the commissioned baseline open to new commitments.
        Settlement compares completed ancestor-based results with the current
        lineage tip; arrival after a crown is not an admission failure. An
        engine change naming no model or cache slot is audited through the
        record's, so with neither crowned it is parked the same way: its plan
        could not be built and the failure cost an adapter epoch (audit #8).
        """
        from goldsplit.chain.duplicate_replay import PriorVerdict, decide_replay
        from goldsplit.seams import audited
        from goldsplit.stack_identity import require_sha256_hex
        from goldsplit.target_catalog import (
            ENGINE_TARGET, ENGINE_WEIGHTS_TARGET, FORWARD_PASS_TARGET, PREFIX_CACHE_TARGET,
        )

        require_sha256_hex(service_digest, field="arena service digest")
        graded = self._db.execute(
            "SELECT 1 FROM target_lineage_tips WHERE competition_arena=? AND target_id IN (?,?)",
            (self._competition_arena, FORWARD_PASS_TARGET, PREFIX_CACHE_TARGET),
        ).fetchone() is not None
        priors = tuple(
            PriorVerdict(
                reservation_id=row["reservation_id"],
                content_hash=row["content_hash"],
                arena_service_digest=row["arena_service_digest"],
                decision=row["decision"],
                reason=row["reason"],
            )
            for row in self._db.execute(
                "SELECT reservation_id,content_hash,arena_service_digest,decision,"
                "reason FROM reservations WHERE decision IN ('PASS','FAIL') "
                "AND arena_service_digest=?",
                (service_digest,),
            )
        )
        retired: list[tuple[str, str]] = []
        while True:
            before = len(retired)
            baseline = self.qualification_queue_baseline()
            for row in self.claimable(limit=limit):
                first_claim = row.status == "published" and not row.arena_service_digest
                ungraded = (row.target_id in (ENGINE_TARGET, ENGINE_WEIGHTS_TARGET) and not graded
                            and not any(map(audited, row.target_members)))
                # A lane commissioned before a target existed has no row to close for it, and cannot plan one either.
                unknown = baseline is not None and row.target_id not in baseline.manifest.sealed_target_spec_digests
                if (row.target_id in closed_targets or unknown or ungraded) and first_claim:
                    parked = self.mark_target_unavailable(row.reservation_id, target_id=row.target_id)
                    retired.append((row.reservation_id, parked.reason))
                    continue
                decision = decide_replay(
                    content_hash=row.arrival.content_hash,
                    arena_service_digest=service_digest,
                    priors=priors,
                )
                if decision.replay:
                    self.mark_failed(row.reservation_id, decision.reason)
                    retired.append((row.reservation_id, decision.reason))
            if len(retired) == before:
                return tuple(retired)
