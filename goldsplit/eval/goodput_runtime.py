"""Run replay engine lifetimes on one lane and grade them through the service scorer.

A stock reference campaign is measured once per lane identity and retained; each candidate
reads whole lifetimes against it, and a PASS takes its quality controls from it. Stock and
candidate are read only as the first two engine lifetimes of their own evaluator process;
a retry that reopens a retained first candidate lifetime reads the second in a new process.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import math
import os
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from pathlib import Path

from goldsplit.eval.api_revenue import ApiPriceTable, decode_p10, itl_p99_s, ttft_p95_s
from goldsplit.eval.continuation_codec import ContinuationCodec
from goldsplit.eval.scoring import CrossoverRuntimeError, SpeedupVerdict, marginal_workload_digest
from goldsplit.eval.service_capacity import (
    LoadRead, ServiceContract, ServiceVerdict, SpeedBar, TurnRecord, bar_breach, bar_point, fixed_work_rate,
)
from goldsplit.eval.speed_verdict import SpeedStageDecision
from goldsplit.stack_identity import canonical_digest, canonical_json_bytes

CANDIDATE_BOOTS = 2
ERROR_RATE = 0.125
_COMPACT_AFTER_BYTES = 32 << 20
REFERENCE_DOMAIN = "goldsplit.qualification.stock-reference"
REFERENCE_SCHEMA = "goldsplit.qualification.stock-reference.v1"
_REFERENCE_BYTES = 1 << 30
_BAR = ("bar_tps", "bar_reply_tokens", "bar_wait_s", "bar_p10_share")


@dataclass(frozen=True)
class ScheduleGrade:
    """One grade of the retained windows: the headline verdict and the settled speedup text."""

    verdict: SpeedupVerdict
    decision: SpeedStageDecision
    settled_speedup: str


@dataclass(frozen=True)
class GoodputPolicy:
    """Frozen calibration inputs for a fixed-load revenue comparison; no thresholds come from a candidate."""

    contract: ServiceContract
    required: float
    null_noise: float
    attainment_tolerance: float
    attainment_margin: float
    api_prices: ApiPriceTable
    boot_noise: float = 0.0
    futility_margin: float = 0.0
    decode_floors: tuple[tuple[int, float], ...] = ()
    load_margin: float = 0.0
    steady_span: float = 0.0
    bar_futility: float = 0.0
    cold_span: float = 0.0
    itl_bound_s: float = 0.0
    decode_p10_floors: tuple[tuple[int, float], ...] = ()
    drain_ratio: float = 0.0
    bar_tps: float = 0.0
    bar_reply_tokens: float = 0.0
    bar_wait_s: float = 0.0
    bar_p10_share: float = 0.0

    def __post_init__(self):
        bar = tuple(getattr(self, name) for name in _BAR)
        values = (self.required, self.null_noise, self.attainment_tolerance, self.attainment_margin,
                  self.boot_noise, self.futility_margin, self.load_margin, self.steady_span,
                  self.bar_futility, self.cold_span, self.itl_bound_s, self.drain_ratio, *bar)
        floors, p10_floors = self.decode_floors, self.decode_p10_floors
        if (type(self.contract) is not ServiceContract
            or type(self.api_prices) is not ApiPriceTable
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
            or self.required != 1.0
            or not 0 <= self.null_noise < 1 or not 0 <= self.boot_noise < 1
            or self.null_noise == self.boot_noise == 0
            or not 0 <= self.futility_margin < 1 or not 0 <= self.load_margin < 1 or not 0 <= self.steady_span < 1
            or not 0 <= self.attainment_tolerance <= 1 or not 0 <= self.attainment_margin < 1
            or self.bar_futility not in (0, 1) or (self.bar_futility and not self.futility_margin)
            or self.cold_span not in (0, 1) or (self.cold_span and not self.steady_span)
            or not 0 <= self.drain_ratio <= 1 or (self.drain_ratio and (not self.cold_span or self.api_prices.input_per_m))
            or self.itl_bound_s < 0
            or any(bar) and (min(bar) <= 0 or self.bar_p10_share > 1 or not self.steady_span or self.cold_span
                             or self.load_margin or self.decode_floors or self.decode_p10_floors)
            or type(floors) is not tuple
            or type(p10_floors) is not tuple
            or any(type(row) is not tuple or len(row) != 2 or type(row[0]) is not int or row[0] < 1
                   or type(row[1]) not in (int, float) or not 0 < row[1] < math.inf
                   for table in (floors, p10_floors) for row in table)
            or [row[0] for row in floors] != sorted({row[0] for row in floors})
            or [row[0] for row in p10_floors] != sorted({row[0] for row in p10_floors})):
            raise ValueError("goodput calibration inputs are invalid")
        object.__setattr__(self, "contract", ServiceContract(**{
            name: float(value) for name, value in asdict(self.contract).items()
        }))
        object.__setattr__(self, "decode_floors", tuple((load, float(floor)) for load, floor in floors))
        object.__setattr__(self, "decode_p10_floors", tuple((load, float(floor)) for load, floor in p10_floors))
        for name in self.__dataclass_fields__:
            if name not in ("contract", "decode_floors", "decode_p10_floors", "api_prices"):
                object.__setattr__(self, name, float(getattr(self, name)))

    @property
    def speed_bar(self) -> SpeedBar | None:
        """The per-user speed a load ladder is scored at, or None where every sealed load is scored."""
        return SpeedBar(*(getattr(self, name) for name in _BAR)) if self.bar_tps else None

    def floors(self, loads) -> dict[int, float]:
        """Each replayed load's per-user decode p50 floor; none under a speed bar, which replaces them."""
        if self.bar_tps:
            return {}
        floors = dict(self.decode_floors) or dict.fromkeys(loads, self.contract.decode_floor_tps)
        if set(floors) != set(loads):
            raise ValueError("sealed decode floors name other loads than the replay")
        return floors

    def p10_floors(self, loads) -> dict[int, float]:
        """Each replayed load's per-user decode p10 floor; empty when unset."""
        if not self.decode_p10_floors:
            return {}
        floors = dict(self.decode_p10_floors)
        if set(floors) != set(loads):
            raise ValueError("sealed decode p10 floors name other loads than the replay")
        return floors

    def to_dict(self):
        """Seal contract and calibration values as canonical decimal strings."""
        contract_dict = {
            key: format(value, ".17g")
            for key, value in asdict(self.contract).items()
            if key != "max_itl_s" or value
        }
        return {"contract": contract_dict,
                "api_prices": self.api_prices.to_dict(),
                **{key: format(getattr(self, key), ".17g") for key in self.__dataclass_fields__
                   if key not in ("contract", "decode_floors", "decode_p10_floors", "api_prices")
                   and (key not in ("futility_margin", "load_margin", "steady_span",
                                    "bar_futility", "cold_span", "itl_bound_s", "drain_ratio", *_BAR) or getattr(self, key))},
                **({"decode_floors": {str(load): format(floor, ".17g") for load, floor in self.decode_floors}}
                   if self.decode_floors else {}),
                **({"decode_p10_floors": {str(load): format(floor, ".17g") for load, floor in self.decode_p10_floors}}
                   if self.decode_p10_floors else {})}

    @classmethod
    def from_dict(cls, value):
        """Reopen only this exact policy type."""
        fields = set(cls.__dataclass_fields__)
        for optional in ("futility_margin", "decode_floors", "load_margin",
                         "steady_span", "bar_futility", "cold_span", "itl_bound_s",
                         "decode_p10_floors", "drain_ratio", *_BAR):
            if type(value) is dict and optional not in value:
                fields -= {optional}
        if (type(value) is not dict or set(value) != fields or type(value["contract"]) is not dict
                or type(value.get("decode_floors", {})) is not dict
                or type(value.get("decode_p10_floors", {})) is not dict):
            raise ValueError("goodput policy fields differ")
        prices = ApiPriceTable.from_dict(value["api_prices"])
        result = cls(ServiceContract(**{key: float(v) for key, v in value["contract"].items()}),
                     api_prices=prices,
                     **{key: float(v) for key, v in value.items()
                        if key not in ("contract", "decode_floors", "decode_p10_floors", "api_prices")},
                     decode_floors=tuple(sorted((int(load), float(floor))
                                                for load, floor in value.get("decode_floors", {}).items())),
                     decode_p10_floors=tuple(sorted((int(load), float(floor))
                                                    for load, floor in value.get("decode_p10_floors", {}).items())))
        if result.to_dict() != value:
            raise ValueError("goodput policy is not canonical")
        return result


@dataclass(frozen=True)
class GoodputReadSet:
    """The turn records for one replay speed witness: stock reference lifetimes and candidate lifetimes."""

    incumbent: tuple[LoadRead, ...]
    candidate: tuple[LoadRead, ...]
    expected: tuple[tuple[str, int, int], ...]
    window_limit: int
    boots: int
    reference_boots: int
    payment_bar: str = ""
    reference_lane: str = ""
    load_roots: tuple[tuple[int, tuple[str, ...]], ...] = ()

    def __post_init__(self):
        root_loads = tuple(load for load, _ in self.load_roots)
        if (not self.incumbent or not self.candidate
            or tuple(sorted(set(self.expected))) != self.expected
            or len({row[0] for row in self.expected}) != len(self.expected)
            or root_loads not in (self.loads[1:], self.loads)
            or any(not roots or tuple(sorted(set(roots))) != roots or not set(roots) <= {row[0] for row in self.expected}
                   for _, roots in self.load_roots)):
            raise ValueError("goodput reads or fixed-work authority are incomplete")
        if type(self.window_limit) is not int or not 1 <= self.window_limit <= 5:
            raise ValueError("reference read set is not whole lifetimes on one lane")
        order = [(load, window) for load in self.loads for window in range(1, self.window_limit + 1)]
        size = len(order)
        if (type(self.boots) is not int or type(self.reference_boots) is not int
            or self.boots != CANDIDATE_BOOTS or self.reference_boots != CANDIDATE_BOOTS
            or len(self.incumbent) != self.reference_boots * size
            or len(self.candidate) % size or len(self.candidate) > self.boots * size
            or any((read.load, read.window) != order[index % size] for reads in (self.incumbent, self.candidate)
                   for index, read in enumerate(reads))
            or any(read.arm != "incumbent" for read in self.incumbent)
            or any(read.arm != "candidate" for read in self.candidate)
            or len({read.lane for read in self.candidate}) != 1
            or any(read.lane != (self.reference_lane or self.candidate[0].lane)
                   for read in self.incumbent)):
            raise ValueError("reference read set is not whole lifetimes on one lane")
        for read in (*self.incumbent, *self.candidate):
            fixed_work_rate(read, self.work(read.load))

    @property
    def loads(self) -> tuple[int, ...]:
        """The sealed loads in the order every lifetime replays them."""
        return tuple(dict.fromkeys(read.load for read in self.incumbent))

    def work(self, load: int) -> dict[str, tuple[int, int]]:
        """The sealed fixed work of one load: the roots the read set names for it, every root when it names none."""
        work = {root: (main, inner) for root, main, inner in self.expected}
        roots = dict(self.load_roots).get(load)
        return work if roots is None else {root: work[root] for root in roots}

    def grade(self, policy: GoodputPolicy):
        """Call the data/scoring owner's single grade entrypoint; retain no second estimator."""
        from goldsplit.eval import service_capacity

        result = service_capacity.reference_grade(
            self.candidate, self.incumbent, policy.contract, {load: self.work(load) for load in self.loads},
            window_noise=policy.null_noise, boot_noise=policy.boot_noise, error_rate=ERROR_RATE,
            boots=self.boots, futility_margin=policy.futility_margin,
            decode_floors=policy.floors(self.loads), attainment_tolerance=policy.attainment_tolerance,
            attainment_margin=policy.attainment_margin, reference_lane=self.reference_lane,
            load_margin=policy.load_margin, steady_span=policy.steady_span, cold_span=bool(policy.cold_span),
            futility_bar=float(self.payment_bar) if policy.bar_futility and self.payment_bar else 1.0,
            prices=policy.api_prices, itl_bound_s=policy.itl_bound_s,
            decode_p10_floors=policy.p10_floors(self.loads), drain_ratio=policy.drain_ratio, speed_bar=policy.speed_bar,
        )
        if type(result) is not ServiceVerdict or not math.isfinite(result.ratio) or result.ratio <= 0:
            raise ValueError("service scorer returned another policy or result type")
        if (self.payment_bar and result.decision is SpeedStageDecision.PASS
                and Decimal(format(result.ratio, ".17g")) < Decimal(self.payment_bar)):
            result = replace(result, decision=SpeedStageDecision.FAIL, detail=(
                f"below_payment_bar: speedup {result.ratio:.4f} is below the payment bar {self.payment_bar}"))
        confident = result.decision is not SpeedStageDecision.NO_DECISION
        passed = result.decision is SpeedStageDecision.PASS
        verdict = SpeedupVerdict(
            result.ratio, result.standard_error, result.required, passed, confident,
            len(self.incumbent), result.detail, len(self.candidate),
        )
        return ScheduleGrade(verdict, result.decision, format(result.ratio, ".17g"))

    def to_dict(self):
        """Retain raw turn stamps through the existing witness codec."""
        doc = ContinuationCodec((GoodputReadSet,)).encode(self)
        # Only compact a witness that cannot fit in a single remote artifact.
        if len(canonical_json_bytes(doc)) > _COMPACT_AFTER_BYTES:
            for role in ("incumbent", "candidate"):
                for read in doc["value"][role]:
                    rows = read["records"]
                    if rows and all(row.keys() == rows[0].keys() for row in rows):
                        read["records"] = {key: [row[key] for row in rows] for key in rows[0]}
        return doc

    @classmethod
    def from_dict(cls, value):
        """Reopen fixed work and all source measurements, not a cached verdict."""
        def restore(read):
            cols = read.get("records") if type(read) is dict else None
            if type(cols) is not dict:
                return read
            if (not cols or not cols.keys() <= TurnRecord.__dataclass_fields__.keys()
                    or any(type(col) is not list for col in cols.values())):
                raise ValueError("invalid turn columns")
            rows = [dict(zip(cols, row, strict=True)) for row in zip(*cols.values(), strict=True)]
            return dict(read, records=rows)

        if type(value) is dict and type(value.get("value")) is dict:
            fields = dict(value["value"])
            for role in ("incumbent", "candidate"):
                if type(fields.get(role)) is list:
                    fields[role] = [restore(read) for read in fields[role]]
            value = dict(value, value=fields)
        result = ContinuationCodec((cls,)).decode(value)
        if type(result) is not cls:
            raise ValueError("goodput read set is not exactly typed")
        return result


def _boot(executor, arm, lane, model_mount, *, prefix, deadline):
    """Run one engine lifetime's sealed windows."""
    from goldsplit.eval.agent_replay import run_replay
    from goldsplit.eval.oci_outer_session import OuterSessionOverrunError, OuterSessionTimeoutError

    replay = replace(arm.session_plan.replay, arm=prefix, lane=lane,
                     output_directory=arm.session_plan.replay.output_directory / prefix)
    session_plan = replace(arm.session_plan, replay=replay)
    held = {}

    def drive(controller):
        gc.collect()
        gc.freeze()
        held["directory"] = replay.output_directory / controller.session_id
        read_plan = replace(replay, output_directory=held["directory"])

        async def bounded_replay():
            task = run_replay(controller, read_plan)
            return await asyncio.wait_for(task, timeout=read_plan.max_work_seconds or None)

        try:
            for _ in range(session_plan.warmup_count):
                controller.execute_next()
            asyncio.run(bounded_replay())
        except OuterSessionTimeoutError:
            raise OuterSessionOverrunError(
                "the stage's time for both boots ran out" if controller.clock() >= controller.deadline else
                f"a request had no answer after {controller.batch_timeout_s:g} s") from None
        except asyncio.TimeoutError:
            raise OuterSessionOverrunError(
                f"the replay was not finished after its sealed {read_plan.max_work_seconds} s") from None
        return controller.finish(require_all=False)

    execution = executor.execute_opened(arm.launch, arm.binding, model_mount, session_plan,
                                        deadline=deadline, driver=drive)
    return execution, executor.prove_quiescent(), held["directory"]


def _reference_pointer(plan, evidence_root) -> Path:
    boots = plan.policy.reference_boots
    identity = canonical_digest(REFERENCE_SCHEMA, {
        "boots": boots, "lane": plan.baseline_lane_digest, "launch": plan.baseline.launch.digest,
        "runtime": plan.baseline.binding.runtime_preflight_receipt.sha256,
        "workload": marginal_workload_digest(plan.baseline.session_plan),
        "pair_boots": CANDIDATE_BOOTS, "pair_processes": 1,
    })
    # A dot name can never be an evidence domain directory.
    return Path(evidence_root) / ".stock-references" / f"{identity}.json"


class _ReferenceExecutions(tuple):
    """Retained lifetimes with their original arm when explicitly imported."""

    def __new__(cls, rows, origin=""):
        result = super().__new__(cls, rows)
        result.origin = origin
        return result


def _reference_arm(plan, origin):
    """Keep imported stock launches unchanged and compare their measured envelope."""
    if not origin:
        return plan.baseline
    if plan.baseline.session_plan.engine_files:  # an entry answers for its servers only where stock's have served
        raise CrossoverRuntimeError("an 'engine_files' arena boots stock itself and cannot import a stock reference")
    from goldsplit.eval.qualification_worker_checkpoint import restore_speed_arm

    row = json.loads(origin)
    if (canonical_json_bytes(row).decode("ascii") != origin
        or set(row) != {"arm", "replacement_launch", "reference", "reference_identity", "workload", "speed_policy"}
        or row["replacement_launch"] != plan.baseline.launch.digest
        or row["workload"] != marginal_workload_digest(plan.baseline.session_plan)):
        raise CrossoverRuntimeError("stock reference import names another replacement launch")
    old, new = dict(row["speed_policy"]), plan.policy.to_dict()
    for policy in (old, new):
        policy.pop("calibration_digest")
        policy.pop("calibration_context_digest")
        # Floors, the window's scored span, where it starts and the first-lifetime bar only grade the retained
        # records; the stock measurement is unchanged.
        policy["goodput"] = {key: value for key, value in policy["goodput"].items()
                             if key not in ("decode_floors", "steady_span", "bar_futility", "cold_span", *_BAR)}
    if old != new:
        raise CrossoverRuntimeError("stock reference import changed its scoring policy")
    arm = restore_speed_arm(plan.baseline, row["arm"])
    if (arm.binding.physical_hardware.physical_gpu_ids != plan.baseline.binding.physical_hardware.physical_gpu_ids
        or arm.device_configuration_digest != plan.baseline.device_configuration_digest):
        raise CrossoverRuntimeError("stock reference import changed physical devices or configuration")
    return arm


def open_reference(plan, *, executor, model_mount, evidence_root, deadline):
    """Reopen the lane's current stock reference, or measure its campaign when none is current."""
    from goldsplit.eval.crossover_runtime import _lane_digest
    from goldsplit.eval.evidence_store import EvidenceArtifactRef, publish_evidence, reopen_evidence
    from goldsplit.eval.oci_backend import EngineExecutionEvidence

    codec = ContinuationCodec((EngineExecutionEvidence,))
    boots = plan.policy.reference_boots
    pointer = _reference_pointer(plan, evidence_root)
    lane = _lane_digest(executor, plan.baseline)

    def reopen(path):
        record = json.loads(reopen_evidence(evidence_root, EvidenceArtifactRef.from_dict(
            json.loads(path.read_text())), max_bytes=_REFERENCE_BYTES))
        if record.get("identity") != pointer.stem:
            raise CrossoverRuntimeError("stock reference names another lane identity")
        origin = record.get("reference_origin", "")
        if origin:
            source = json.loads(origin)
            _reference_arm(plan, origin)
            record = json.loads(reopen_evidence(evidence_root, EvidenceArtifactRef.from_dict(
                source["reference"]), max_bytes=_REFERENCE_BYTES))
            if record.get("identity") != source["reference_identity"] or "reference_origin" in record:
                raise CrossoverRuntimeError("stock reference import differs from its original publication")
        return _ReferenceExecutions((codec.decode(row) for row in record["executions"]), origin)

    if pointer.exists():
        executions, measured = reopen(pointer), False
    else:
        executions = tuple(_boot(executor, plan.baseline, lane, model_mount, prefix="incumbent",
                                 deadline=deadline)[0] for _ in range(CANDIDATE_BOOTS))
        measured = True
    if len(executions) != boots or any(type(row) is not EngineExecutionEvidence for row in executions):
        raise CrossoverRuntimeError("stock reference lacks its sealed lifetimes")
    reference_arm = _reference_arm(plan, getattr(executions, "origin", ""))
    _validate_replay_sessions([(row.session.replay_reads, row, reference_arm) for row in executions],
                              plan.baseline.session_plan.replay)
    if measured:
        reference = publish_evidence(evidence_root, canonical_json_bytes({
            "identity": pointer.stem, "executions": [codec.encode(row) for row in executions],
        }), domain=REFERENCE_DOMAIN, media_type="application/json", schema=REFERENCE_SCHEMA,
            max_bytes=_REFERENCE_BYTES)
        pointer.parent.mkdir(mode=0o700, exist_ok=True)
        with pointer.open("x") as handle:
            handle.write(json.dumps(reference.to_dict(), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        raise CrossoverRuntimeError("stock reference pair retained; candidates are read in a fresh evaluator process")
    from goldsplit.eval.service_capacity import decode_p50

    loads = plan.baseline.session_plan.replay.loads
    if (bar := plan.policy.goodput.speed_bar) is not None:
        work = {load: plan.baseline.session_plan.replay.work_at(load) for load in loads}
        for row in executions:
            point = bar_point(row.session.replay_reads, work, plan.policy.goodput.steady_span,
                              plan.policy.goodput.api_prices, bar, plan.policy.goodput.itl_bound_s)
            if (reason := bar_breach([point], bar, plan.policy.goodput.itl_bound_s)) or point.loads[0] == point.loads[1]:
                raise CrossoverRuntimeError(
                    f"the arena's loads are mis-sealed: stock {reason or 'still meets every limit at the heaviest load'}")
        return executions
    for load, floor in plan.policy.goodput.floors(loads).items():
        load_reads = tuple(read for row in executions for read in row.session.replay_reads if read.load == load)
        stock = decode_p50(load_reads)
        if stock < floor:
            raise CrossoverRuntimeError(f"stock reference decode p50 {stock:.1f} tok/s at {load} sessions is below "
                                        f"the sealed floor {floor:.4g}: the arena's session count is mis-sealed")
    for load, floor in plan.policy.goodput.p10_floors(loads).items():
        load_reads = tuple(read for row in executions for read in row.session.replay_reads if read.load == load)
        stock_p10 = decode_p10(load_reads)
        if stock_p10 < floor:
            raise CrossoverRuntimeError(f"stock reference decode p10 {stock_p10:.1f} tok/s at {load} sessions is below "
                                        f"the sealed tail floor {floor:.4g}: the arena's session count is mis-sealed")
    if plan.policy.goodput.itl_bound_s > 0.0:
        for load in loads:
            load_reads = tuple(read for row in executions for read in row.session.replay_reads if read.load == load)
            gap = itl_p99_s(load_reads)
            if gap is None or gap > plan.policy.goodput.itl_bound_s:
                raise CrossoverRuntimeError(
                    f"stock reference streaming ITL p99 {gap} s at {load} sessions exceeds sealed bound "
                    f"{plan.policy.goodput.itl_bound_s:.4g} s"
                )
    bound = plan.policy.goodput.contract.ttft_bound_s
    for load in loads:
        load_reads = tuple(read for row in executions for read in row.session.replay_reads if read.load == load)
        t95 = ttft_p95_s(load_reads)
        if t95 > bound:
            raise CrossoverRuntimeError(
                f"stock reference TTFT p95 {t95:.3f} s at {load} sessions exceeds sealed bound {bound:.4g} s"
            )
    return executions


def _work(replay):
    """The read set's fixed work across every sealed load: every load's own sessions, and which roots each replays."""
    work = {load: replay.work_at(load) for load in replay.loads}
    union = {root: turns for rows in work.values() for root, turns in rows.items()}
    expected = tuple(sorted((root, main, inner) for root, (main, inner) in union.items()))
    named = replay.loads[1:] if len(work[replay.loads[0]]) == len(union) else replay.loads
    return dict(expected=expected, load_roots=tuple((load, tuple(sorted(work[load]))) for load in named))


def run_reference_speed(plan, *, executor, model_mount, reference, evidence_root, deadline, clock,
                        quality_control, payment_bar="", continuation=None):
    """Read whole candidate lifetimes against the reference; a PASS draws its quality controls from it."""
    from goldsplit.eval.crossover_runtime import ResidentCrossoverEvidence, _lane_digest
    from goldsplit.eval.qualification_continuation import QualificationContinuationError
    from goldsplit.eval.qualification_worker_checkpoint import _clock_domain

    if not callable(quality_control):
        raise ValueError("the quality producer must be installed before engine launch")
    lane = _lane_digest(executor, plan.candidate)
    replay = plan.candidate.session_plan.replay
    stock = tuple(read for row in reference for read in row.session.replay_reads)
    sessions = tuple(row.session.session_id for row in reference)
    domain = None if continuation is None else _clock_domain()
    started, used, boots = float(clock()), 0.0, []

    def graded():
        reads = GoodputReadSet(stock, tuple(read for row in boots for read in row[0].session.replay_reads),
                               window_limit=replay.windows, boots=CANDIDATE_BOOTS, **_work(replay),
                               reference_boots=plan.policy.reference_boots, payment_bar=payment_bar,
                               reference_lane=stock[0].lane if getattr(reference, "origin", "") else "")
        return reads, reads.grade(plan.policy.goodput)

    try:
        retained = None if continuation is None else continuation.load_speed_first(plan.digest, domain, sessions)
        if retained is not None:
            first_started, execution, quiet = retained
            _validate_replay_sessions([(execution.session.replay_reads, execution, plan.candidate)], replay)
            used = quiet.observed_monotonic_s - first_started
            boots.append((execution, quiet, None))
            if (quiet.namespace_digest != plan.candidate.executor_namespace_digest
                    or (quiet.container_ids, quiet.lease_records, quiet.resource_entries) != ((), (), ())
                    or not first_started <= execution.session.ready_completed_at
                    <= execution.session.session_completed_at <= quiet.observed_monotonic_s <= started
                    or plan.policy.max_stage_seconds < 2 * used
                    or graded()[1].decision is not SpeedStageDecision.NO_DECISION):
                raise QualificationContinuationError("retained first speed lifetime left its stage clock, budget or rule")
    except Exception:
        logging.getLogger(__name__).exception("speed_first removed; both candidate lifetimes are measured")
        continuation.discard_speed_first(plan.digest)
        used, boots = 0.0, []
    deadline = min(deadline, started + plan.policy.max_stage_seconds - used)
    if not math.isfinite(deadline) or deadline <= started:
        raise ValueError("goodput stage has no remaining execution budget")
    while len(boots) < CANDIDATE_BOOTS:
        boots.append(_boot(executor, plan.candidate, lane, model_mount, prefix="candidate", deadline=deadline))
        reads, grade = graded()
        if grade.decision is not SpeedStageDecision.NO_DECISION:
            break
        if continuation is not None and len(boots) == 1:
            try:
                continuation.record_speed_first(plan.digest, domain, sessions, started, *boots[0][:2])
            except Exception:
                logging.getLogger(__name__).exception("speed_first was not retained")
    if continuation is not None:
        continuation.discard_speed_first(plan.digest)
    candidate, candidate_quiet, candidate_directory = boots[-1]
    pairs, controls, entropy = ((), (), None)
    if grade.decision is SpeedStageDecision.PASS:
        pairs, controls, entropy = quality_control(reference, candidate, candidate_directory, candidate_quiet)
    evidence = ResidentCrossoverEvidence(
        plan.digest, plan.selected_delta_digest, plan.policy, marginal_workload_digest(plan.baseline.session_plan),
        lane, candidate, candidate_quiet, grade.verdict,
        grade.decision, "clear_" + grade.decision.value.lower(), started, float(clock()),
        goodput=reads, prompt_pairs=pairs, reference_inputs=controls, quality_entropy=entropy,
        prior_executions=(*reference, *(row[0] for row in boots[:-1])),
        reference_origin=getattr(reference, "origin", ""),
    )
    evidence.regrade(plan)
    return evidence


def regrade_reference_speed(evidence, plan):
    """Regrade a stage from its retained lifetimes: reference and candidate boots."""
    from goldsplit.eval.crossover_runtime import _expected_lane_digest

    replay = plan.candidate.session_plan.replay
    lane = _expected_lane_digest(plan.candidate)
    boots = plan.policy.reference_boots
    reference = evidence.prior_executions[:boots]
    candidates = (*evidence.prior_executions[boots:], evidence.candidate_execution)
    reference_arm = _reference_arm(plan, evidence.reference_origin)
    quiet = evidence.quiescence
    if (evidence.plan_digest != plan.digest or evidence.policy != plan.policy
        or evidence.selected_delta_digest != plan.selected_delta_digest
        or evidence.workload_digest != marginal_workload_digest(plan.baseline.session_plan)
        or evidence.lane_digest != lane
        or len(reference) != boots or len(candidates) > CANDIDATE_BOOTS
        or quiet.namespace_digest != plan.candidate.executor_namespace_digest
        or (quiet.container_ids, quiet.lease_records, quiet.resource_entries) != ((), (), ())):
        raise CrossoverRuntimeError("reference speed evidence names another sealed plan")
    _validate_replay_sessions([
        *((row.session.replay_reads, row, reference_arm) for row in reference),
        *((row.session.replay_reads, row, plan.candidate) for row in candidates),
    ], replay)
    marks = [evidence.started_monotonic_s]
    retained = len(candidates) > 1 and candidates[0].session.session_completed_at <= evidence.started_monotonic_s
    for row, receipt in list(zip(candidates, (*(None,) * (len(candidates) - 1), quiet)))[retained:]:
        marks += [row.session.ready_completed_at, row.session.session_completed_at]
        marks += [] if receipt is None else [receipt.observed_monotonic_s]
    if marks + [evidence.completed_monotonic_s] != sorted(marks + [evidence.completed_monotonic_s]):
        raise CrossoverRuntimeError("reference speed lifetimes overlap or leave the stage clock")
    stock = tuple(read for row in reference for read in row.session.replay_reads)
    rebuilt = GoodputReadSet(stock,
                             tuple(read for row in candidates for read in row.session.replay_reads),
                             window_limit=replay.windows, boots=CANDIDATE_BOOTS, reference_boots=boots, **_work(replay),
                             payment_bar=evidence.goodput.payment_bar,
                             reference_lane=stock[0].lane if evidence.reference_origin else "")
    if rebuilt != evidence.goodput:
        raise CrossoverRuntimeError("reference speed reads differ from their engine sessions")
    for count in range(1, len(candidates) + 1):
        prefix = replace(rebuilt, incumbent=stock, candidate=rebuilt.candidate[:count * replay.windows * len(replay.loads)])
        decision = prefix.grade(plan.policy.goodput).decision
        if (decision is SpeedStageDecision.NO_DECISION) != (count < len(candidates)):
            raise CrossoverRuntimeError("reference speed did not stop where its sealed rule stops")
    grade = rebuilt.grade(plan.policy.goodput)
    if grade.verdict != evidence.verdict or grade.decision is not evidence.decision:
        raise CrossoverRuntimeError("reference speed headline does not regrade")
    if decision is SpeedStageDecision.PASS:
        if not evidence.reference_inputs or not evidence.prompt_pairs or evidence.quality_entropy is None:
            raise CrossoverRuntimeError("a passing comparison lacks its selected quality controls")
        from goldsplit.eval.qualification_trajectories import validate_controls
        validate_controls(evidence, plan, reference_arm)
    elif evidence.reference_inputs or evidence.prompt_pairs or evidence.quality_entropy is not None:
        raise CrossoverRuntimeError("quality controls exist only on a passing comparison")
    return grade.verdict


def _validate_replay_sessions(sessions, replay):
    """Bind every retained read to the host requests of the engine session that produced it."""
    from goldsplit.eval.crossover_runtime import _expected_lane_digest, _validate_execution_binding

    counts = [replay.turns_at(load) for load in replay.loads]
    for reads, execution, arm in sessions:
        _validate_execution_binding(execution, arm)
        session = execution.session
        windows, warm = arm.session_plan.replay.windows, arm.session_plan.replay.warm_windows
        if reads != session.replay_reads or len(reads) != windows * len(replay.loads):
            raise CrossoverRuntimeError("goodput reads differ from their completed engine session")
        warmup = arm.session_plan.warmup_count
        starts = [warmup + warm * counts[0]]
        for count in counts:
            starts.append(starts[-1] + windows * count)
        measured = starts[-1] - warmup
        if (len(session.batches) != warmup + measured
            or tuple(row.batch_index for row in session.batches) != tuple(range(len(session.batches)))
            or len({row.request_id for row in session.batches}) != len(session.batches)
            or len({row.nonce for row in session.batches}) != len(session.batches)):
            raise CrossoverRuntimeError("goodput host requests are incomplete or repeated")
        for index, read in enumerate(reads):
            load, window = divmod(index, windows)
            if (read.window, read.load, read.lane) != (window + 1, replay.loads[load], _expected_lane_digest(arm)):
                raise CrossoverRuntimeError("goodput read differs from its commissioned load, window or lane")
            first, count = starts[load] + window * counts[load], counts[load]
            rows = sorted(session.batches[first:first + count], key=lambda row: row.request_started_at)
            records = sorted(read.records, key=lambda row: row.request_start_ns)
            offset = records[0].request_start_ns - round(rows[0].request_started_at * 1e9)
            for row, record in zip(rows, records, strict=True):
                if len(row.evidence.prompts) != 1 or len(row.prompt_latencies) != 1 or row.audit_receipts:
                    raise CrossoverRuntimeError("goodput request lacks its canonical token and timing evidence")
                prompt = row.evidence.prompts[0]
                expected_itl = round(row.prompt_max_itl_s[0] * 1e9) if row.prompt_max_itl_s else None
                if (record.request_start_ns != offset + round(row.request_started_at * 1e9)
                    or record.first_token_ns != offset + round((row.request_started_at + row.prompt_latencies[0][0]) * 1e9)
                    or record.request_end_ns != offset + round(row.response_completed_at * 1e9)
                    or record.max_itl_ns != expected_itl
                    or (record.prompt_tokens, record.output_tokens) != (prompt.prompt_tokens, len(prompt.output_ids))
                    or row.token_numerator != record.output_tokens
                    or row.response_completed_at > session.session_completed_at):
                    raise CrossoverRuntimeError("goodput record does not regrade from its host request")
