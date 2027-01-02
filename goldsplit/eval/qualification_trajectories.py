"""Select replay turns and retain a small incumbent control for the existing pristine reference."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from goldsplit.eval.qualification import QualificationProfile
    from goldsplit.eval.reference_quality import RawRolloutEvidence

from goldsplit.eval.oci_request_input import sampling_seed
from goldsplit.eval.qualification import QualificationError, SelectionReceipt
from goldsplit.eval.reference_protocol import ReferencePromptInput, ReferenceRoleInput
from goldsplit.eval.scoring import marginal_workload_digest
from goldsplit.seams import SEEDED_SAMPLING_ENV
from goldsplit.stack_identity import canonical_digest


def _role_seed(plan):
    """A timed batch's sampling seed where the plan's engine samples by seed, which the teacher then recomputes."""
    seeded = plan.baseline.session_plan.engine_config.engine_env.get(SEEDED_SAMPLING_ENV) == "1"
    return (lambda batch: sampling_seed(batch.nonce)) if seeded else (lambda batch: None)


def source_digest(replay, root: str, outer: int, inner: int | None, load: int | None = None) -> str:
    """Name a dataset turn independently of its dispatch or completion order; a lower load's repeat names its load."""
    if (type(root) is not str or type(outer) is not int or outer < 0
        or (inner is not None and (type(inner) is not int or inner < 0))):
        raise QualificationError("replay source coordinate is malformed")
    return canonical_digest("goldsplit.qualification.replay-prompt.v1", {
        "slice": replay.slice.digest, "root": root, "outer": outer, "inner": inner,
        **({} if load is None or load == replay.loads[0] else {"load": load}),
    })


def quality_loads(replay) -> tuple[int, ...]:
    """The loads whose first timed window the quality controls draw from."""
    return replay.loads if replay.quality_every_load else replay.loads[:1]


def prompt_pool(replay) -> dict[str, int]:
    """Enumerate the windows a replay serves (the whole slice under closed loop); never choose or truncate another."""
    return {key: count for load in quality_loads(replay) for key, count in _load_pool(replay, load).items()}


def graded_prompts(replay) -> tuple[str, ...]:
    """The pool's turns that quality is drawn from.

    Where sessions open with a one-token seed the seeds are left out, and every load gives as many turns as the lightest
    one, so that the heavy loads' many turns don't crowd out the two loads that set the score."""
    if not replay.seed_turns:
        return tuple(sorted(prompt_pool(replay)))
    pools = [sorted(key for key, count in _load_pool(replay, load).items() if count > 1) for load in quality_loads(replay)]
    return tuple(sorted(key for pool in pools for key in pool[:min(map(len, pools))]))


def _load_pool(replay, load: int) -> dict[str, int]:
    result = {}
    start = replay.session_start(load)
    for index, session in enumerate(replay.slice.sessions[start:start + replay.sessions_at(load)], start):
        path = replay.slice.directory / f"{index:03d}_{session.id}.json"
        trace = json.loads(path.read_text())
        counts = [0, 0]
        for outer, turn in enumerate(trace["turns"]):
            count = turn["out_len"]
            if type(count) is not int or count < 1:
                raise QualificationError("replay quality requires a positive recorded output budget")
            result[source_digest(replay, session.id, outer, None, load)] = count
            counts[0] += 1
        if tuple(counts) != (session.main_turns, session.inner_requests):
            raise QualificationError("replay prompt pool differs from the sealed turn counts")
    return result


def _window(directory: Path, replay, load: int) -> Path:
    """A load's first timed window directory, as run_replay lays it out."""
    return directory / ("" if load == replay.loads[0] else f"load{load}") / "window1"


def _window_start(arm, replay, load: int) -> int:
    """Index of a load's first timed request in a lifetime: warm-up, the top load's warm windows, earlier loads."""
    first = arm.session_plan.warmup_count + arm.session_plan.replay.warm_windows * replay.slice.turns(replay.sessions)
    return first + sum(replay.windows * replay.turns_at(earlier) for earlier in replay.loads[:replay.loads.index(load)])


def _frame(prompt):
    if any(prompt.top_logprobs):
        raise QualificationError("replay quality requires teacher-NLL rollout evidence")
    return {"output_ids": list(prompt.output_ids)}


def trajectory_digest(workload: str, pairs, baseline_batches, candidate_batches) -> str:
    """Bind both completed timed trajectories before the selected control exists."""
    return canonical_digest("goldsplit.qualification.replay-trajectories.v1", {
        "workload_digest": workload,
        "prompts": [[key, _frame(baseline_batches[b].evidence.prompts[0]),
                     _frame(candidate_batches[c].evidence.prompts[0])]
                    for key, b, c in pairs],
    })


def selected_frames(lifecycle):
    """Project the retained reference inputs onto the existing quality scorer's three roles."""
    return tuple((item.prompt_digest, [{"output_ids": list(role.output_ids)} for role in item.roles])
                 for item in lifecycle.crossover.reference_inputs)


def _source_rows(replay, directory: Path, batches, load: int):
    rows = {row.request_id: row for row in batches}
    result = {}
    path = _window(directory, replay, load) / "bridge.jsonl"
    for line in path.read_text().splitlines():
        meta = json.loads(line)
        key = source_digest(replay, meta["root_session_id"], meta["outer"], None, load)
        request_id = meta["request_id"]
        if key in result or request_id not in rows:
            raise QualificationError("replay source-to-request join is not one-to-one")
        result[key] = rows[request_id]
    if set(result) != set(_load_pool(replay, load)):
        raise QualificationError("replay quality sources differ from the committed prompt pool")
    return result


def _matched_by_records(execution, arm, replay, load: int):
    """Join one stored lifetime's window to source digests using its validated turn records."""
    rows = _timed_rows(execution, arm, replay, load)
    read = next(r for r in execution.session.replay_reads if r.load == load and r.window == 1)
    by_start = sorted(rows, key=lambda r: (
        r.request_started_at, r.response_completed_at,
        r.evidence.prompts[0].prompt_tokens, len(r.evidence.prompts[0].output_ids),
    ))
    records = sorted(read.records, key=lambda r: (
        r.request_start_ns, r.request_end_ns, r.prompt_tokens, r.output_tokens,
    ))
    result = {}
    for row, record in zip(by_start, records, strict=True):
        prompt = row.evidence.prompts[0]
        if prompt.prompt_tokens != record.prompt_tokens or len(prompt.output_ids) != record.output_tokens:
            raise QualificationError("stored turn record differs from its timed batch evidence")
        key = source_digest(replay, record.root_session_id, record.ordinal, None, load)
        result[key] = row
    return result


def _stock_pair(executions, count):
    return executions[0], executions[count // 2]


def stock_rollouts(evidence):
    """The two stored stock rollout and control lifetimes."""
    return _stock_pair(evidence.prior_executions, evidence.policy.reference_boots)


def _timed_rows(execution, arm, replay, load: int):
    first = _window_start(arm, replay, load)
    return execution.session.batches[first:first + replay.turns_at(load)]


def _matched(rows, compared, pool):
    """Join one stored stock window to the candidate's sources by input digest and output budget, one to one."""
    free = {}
    for row in rows:
        free.setdefault((row.input_ids_sha256, len(row.evidence.prompts[0].output_ids)), []).append(row)
    try:
        return {key: free[compared[key].input_ids_sha256, pool[key]].pop(0) for key in sorted(compared)}
    except (KeyError, IndexError):
        raise QualificationError("stored stock window lacks a timed request for a replay source") from None


def create_controls(value, reference, candidate, candidate_directory, candidate_quiescence, entropy_provider):
    """Select stored stock controls after the candidate's timed reads and teardown; no engine runs."""
    from goldsplit.eval.goodput_runtime import _reference_arm
    from goldsplit.eval.multiturn_replay import reconstruct_turn_inputs

    plan = value.resident_speed_plan
    replay = plan.baseline.session_plan.replay
    pool = prompt_pool(replay)
    arm = _reference_arm(plan, getattr(reference, "origin", ""))
    lifetimes = _stock_pair(reference, plan.policy.reference_boots)
    compared, stock, control = {}, {}, {}
    for load in quality_loads(replay):
        sources = _source_rows(replay, candidate_directory, candidate.session.batches, load)
        compared.update(sources)
        for joined, row in zip((stock, control), lifetimes):
            if replay.feedback_turns:
                joined.update(_matched_by_records(row, arm, replay, load))
            else:
                joined.update(_matched(_timed_rows(row, arm, replay, load), sources, pool))
    pairs = tuple((key, stock[key].batch_index, compared[key].batch_index) for key in sorted(compared))
    entropy = entropy_provider(value.commitment, candidate_quiescence)
    selection = SelectionReceipt.reveal(
        value.commitment, secret=value.selection_secret, entropy=entropy,
        sealed_cohort_trajectory_digest=trajectory_digest(
            marginal_workload_digest(value.prepared.baseline_session_plan), pairs,
            lifetimes[0].session.batches, candidate.session.batches,
        ),
    )
    seed = _role_seed(plan)
    role_maps = ({}, {}, {})
    for load in quality_loads(replay):
        sessions, start = replay.sessions_at(load), replay.session_start(load)
        for role_map, joined in zip(role_maps, (stock, compared, control)):
            outputs = {
                (s.id, ordinal): tuple(joined[source_digest(replay, s.id, ordinal, None, load)].evidence.prompts[0].output_ids)
                for s in replay.slice.sessions[start:start + sessions] for ordinal in range(s.main_turns)
            }
            for (root_id, ordinal), ids in reconstruct_turn_inputs(
                replay.slice, sessions, outputs, feedback=replay.feedback_turns, start=start,
                nonces={s.id: joined[source_digest(replay, s.id, 0, None, load)].nonce
                        for s in replay.slice.sessions[start:start + sessions]},
            ).items():
                role_map[source_digest(replay, root_id, ordinal, None, load)] = ids
    result = []
    for key in selection.selected_prompt_digests:
        role_batches = (stock[key], compared[key], control[key])
        role_ids = tuple(role_map[key] for role_map in role_maps)
        for ids, batch in zip(role_ids, role_batches):
            if (hashlib.sha256(struct.pack(f">{len(ids)}I", *ids)).hexdigest(),) != batch.input_ids_sha256:
                raise QualificationError("selected replay input bytes changed after execution")
        per_role = replay.feedback_turns
        roles = tuple(
            ReferenceRoleInput(
                tuple(batch.evidence.prompts[0].output_ids),
                ids if per_role else (),
                seed(batch),
            )
            for batch, ids in zip(role_batches, role_ids)
        )
        result.append(ReferencePromptInput(key, roles, role_ids[0]))
    return pairs, tuple(result), entropy


def trajectory_rows(lifecycle: object):
    from goldsplit.eval.crossover_runtime import ResidentMarginalLifecycleEvidence

    if type(lifecycle) is not ResidentMarginalLifecycleEvidence:
        raise QualificationError("trajectory lifecycle is not typed")
    return marginal_workload_digest(lifecycle.prepared.baseline_session_plan), selected_frames(lifecycle)


def validate_controls(evidence, plan, stock_arm):
    """Reopen source joins and all three selected rollouts from retained host evidence."""
    replay = plan.baseline.session_plan.replay
    pool = prompt_pool(replay)
    pairs = evidence.prompt_pairs
    if tuple(key for key, _, _ in pairs) != tuple(sorted(pool)):
        raise QualificationError("replay quality prompt pairs differ from the committed source pool")
    stock, control = stock_rollouts(evidence)
    rows = (stock.session.batches, evidence.candidate_execution.session.batches)
    for role, arm in enumerate((stock_arm, plan.candidate)):
        timed = {index for load in quality_loads(replay) for index in range(
            _window_start(arm, replay, load),
            _window_start(arm, replay, load) + replay.turns_at(load))}
        if {pair[role + 1] for pair in pairs} != timed:
            raise QualificationError("replay source pairs do not cover the timed requests exactly")
    joined = {key: (rows[0][b], rows[1][c]) for key, b, c in pairs}
    for key, (baseline, candidate) in joined.items():
        if (not baseline.input_ids_sha256
            or (not replay.feedback_turns and baseline.input_ids_sha256 != candidate.input_ids_sha256)
            or (replay.feedback_turns and not candidate.input_ids_sha256)
            or any(len(row.evidence.prompts[0].output_ids) != pool[key] for row in (baseline, candidate))):
            raise QualificationError("replay source inputs or output budgets differ")
    keys = tuple(row.prompt_digest for row in evidence.reference_inputs)
    if keys != tuple(sorted(set(keys))) or not set(keys) <= pool.keys():
        raise QualificationError("selected replay controls are not unique source prompts")
    seed = _role_seed(plan)
    stored = {
        (row.input_ids_sha256, tuple(row.evidence.prompts[0].output_ids), seed(row))
        for load in quality_loads(replay) for row in _timed_rows(control, stock_arm, replay, load)}
    for prompt in evidence.reference_inputs:
        baseline, candidate = joined[prompt.prompt_digest]
        base_sha = hashlib.sha256(prompt.roles[0].input_bytes or prompt.input_bytes).hexdigest()
        cand_sha = hashlib.sha256(prompt.roles[1].input_bytes or prompt.input_bytes).hexdigest()
        ctrl_sha = hashlib.sha256(prompt.roles[2].input_bytes or prompt.input_bytes).hexdigest()
        if (prompt.roles[0].output_ids != baseline.evidence.prompts[0].output_ids
            or prompt.roles[1].output_ids != candidate.evidence.prompts[0].output_ids
            or (base_sha,) != baseline.input_ids_sha256
            or (cand_sha,) != candidate.input_ids_sha256
            or (prompt.roles[0].seed, prompt.roles[1].seed) != (seed(baseline), seed(candidate))
            or ((ctrl_sha,), tuple(prompt.roles[2].output_ids), prompt.roles[2].seed) not in stored):
            raise QualificationError("selected reference inputs differ from their timed replay requests")


def _rollout(
    *,
    profile: QualificationProfile,
    role_input: ReferenceRoleInput,
    role_evidence: object,
) -> RawRolloutEvidence:
    """Retain teacher NLL evidence from pristine T."""
    from goldsplit.eval.reference_quality import RawRolloutEvidence, RawTokenEvidence, target_nll_from_f32

    tokens = []
    for position, (output_id, teacher) in enumerate(zip(
        role_input.output_ids, tuple(getattr(role_evidence, "tokens")), strict=True,
    )):
        ent_val = getattr(teacher, "teacher_entropy", None)
        ent = None if ent_val is None else target_nll_from_f32(-ent_val)
        tokens.append(RawTokenEvidence(
            position, output_id, target_nll_from_f32(teacher.target_logprob), ent,
            None if role_input.seed is None else teacher.true_argmax_token_id,
        ))
    return RawRolloutEvidence(tuple(tokens))
