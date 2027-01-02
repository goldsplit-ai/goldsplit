"""Service rate of one engine on a fixed agent slice, and its verdict against a retained stock reference.

Candidate and stock replay identical work at each sealed load. Controller
timestamps supply elapsed serving cost and a relative service-attainment gate;
that gate does not certify an absolute SLA. ``SpeedBar`` instead scores the heaviest
load at which one sealed speed and its limits still hold. The 2026-09-26
interpolated-capacity design was withdrawn on 2026-09-27: it crossed on the share of
turns meeting a floor, over loads of 8 and 12, and carried a 9-15% same-engine spread.
"""

from __future__ import annotations

import math
from statistics import NormalDist, median
from collections.abc import Sequence
from dataclasses import dataclass, field

from goldsplit.eval.api_revenue import (
    ApiPriceTable,
    decode_p10,
    effective_revenue_summary,
    itl_p99_s,
    percentile,
    ttft_p95_s,
)
from goldsplit.eval.speed_verdict import SpeedStageDecision

TURN_KINDS = frozenset({"main", "inner"})
TURN_STATUSES = frozenset({"ok", "error", "cancelled"})


class ServiceEvidenceError(ValueError):
    """A per-turn row, read, or bracket cannot be graded as stated."""


@dataclass(frozen=True)
class ServiceContract:
    """The promise a turn must meet: decode speed floor, queue-inclusive TTFT, and optional ITL stall bound."""

    decode_floor_tps: float
    ttft_bound_s: float
    attainment: float
    max_itl_s: float = 0.0

    def __post_init__(self) -> None:
        for name in ("decode_floor_tps", "ttft_bound_s"):
            if not _finite_positive(getattr(self, name)):
                raise ServiceEvidenceError(f"service contract {name} must be positive")
        if not _finite_positive(self.attainment) or self.attainment > 1.0:
            raise ServiceEvidenceError("service contract attainment must be in (0, 1]")
        if isinstance(self.max_itl_s, bool) or not isinstance(self.max_itl_s, (int, float)) or not math.isfinite(float(self.max_itl_s)) or float(self.max_itl_s) < 0:
            raise ServiceEvidenceError("service contract max_itl_s must be non-negative")


@dataclass(frozen=True)
class TurnRecord:
    """One attempted turn as the controller observed it.

    ``root_session_id`` is the trace the turn belongs to, for subagent inner
    requests as well as main turns, so fixed work is checked per root. Nanosecond
    stamps are the controller's; the candidate never supplies time.
    """

    root_session_id: str
    kind: str
    ordinal: int
    credit_issued_ns: int
    request_start_ns: int
    first_token_ns: int | None
    request_end_ns: int
    prompt_tokens: int
    output_tokens: int
    status: str
    cached_tokens: int | None = None
    max_itl_ns: int | None = None
    ideal_cached_tokens: int | None = None

    def __post_init__(self) -> None:
        if not self.root_session_id or self.kind not in TURN_KINDS or self.status not in TURN_STATUSES:
            raise ServiceEvidenceError("turn record identity is malformed")
        stamps = (self.credit_issued_ns, self.request_start_ns, self.request_end_ns)
        if any(type(v) is not int or v <= 0 for v in stamps) or not (
            self.credit_issued_ns <= self.request_start_ns <= self.request_end_ns
        ):
            raise ServiceEvidenceError("turn record stamps are not monotone")
        if self.first_token_ns is not None and not (
            type(self.first_token_ns) is int
            and self.request_start_ns <= self.first_token_ns <= self.request_end_ns
        ):
            raise ServiceEvidenceError("turn record first-token stamp is outside the request")
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ServiceEvidenceError("turn record ordinal must be a non-negative int")
        if any(type(v) is not int or v < 0 for v in (self.prompt_tokens, self.output_tokens)):
            raise ServiceEvidenceError("turn record token counts must be non-negative ints")
        if self.status == "ok" and self.output_tokens == 0:
            raise ServiceEvidenceError("a completed turn delivered no tokens")
        if self.max_itl_ns is not None and (type(self.max_itl_ns) is not int or self.max_itl_ns < 0):
            raise ServiceEvidenceError("turn record max_itl_ns must be a non-negative int")
        if self.ideal_cached_tokens is not None and (
            type(self.ideal_cached_tokens) is not int or not 0 <= self.ideal_cached_tokens <= self.prompt_tokens
        ):
            raise ServiceEvidenceError("turn record ideal_cached_tokens is out of range")

    @property
    def ttft_s(self) -> float:
        """Client-observed time to first token, queueing included."""
        end = self.first_token_ns if self.first_token_ns is not None else self.request_end_ns
        return (end - self.credit_issued_ns) / 1e9

    @property
    def decode_tps(self) -> float | None:
        """Per-user decode rate after the first token; undefined for one-token turns."""
        if self.output_tokens < 2 or self.first_token_ns is None:
            return None
        seconds = (self.request_end_ns - self.first_token_ns) / 1e9
        return (self.output_tokens - 1) / seconds if seconds > 0 else None

    @property
    def request_tps(self) -> float:
        """Output tokens over the whole request, host release to last token: the speed OpenRouter publishes."""
        return self.output_tokens * 1e9 / max(1, self.request_end_ns - self.credit_issued_ns)

    def meets(self, contract: ServiceContract) -> bool:
        if self.status != "ok" or self.ttft_s > contract.ttft_bound_s:
            return False
        if contract.max_itl_s > 0 and self.output_tokens > 1 and (
            self.max_itl_ns is None or self.max_itl_ns / 1e9 > contract.max_itl_s
        ):
            return False
        rate = self.decode_tps
        return rate is None or rate >= contract.decode_floor_tps


@dataclass(frozen=True)
class LoadRead:
    """Every attempted turn of one arm at one sealed load inside one window."""

    arm: str
    window: int
    lane: str
    load: int
    records: tuple[TurnRecord, ...]
    # Absolute host cutoff followed by the cumulative count delivered for each record at that instant.
    stream_credit: tuple[int, ...] = field(default=(), metadata={"omit_empty_tuple": True})

    def __post_init__(self) -> None:
        records = tuple(self.records)
        if not records or any(type(r) is not TurnRecord for r in records):
            raise ServiceEvidenceError("a load read needs typed turn records")
        if type(self.load) is not int or self.load <= 0 or self.arm not in ("incumbent", "candidate"):
            raise ServiceEvidenceError("load read identity is malformed")
        object.__setattr__(self, "records", records)
        credit = self.stream_credit
        if type(credit) is not tuple or (credit and (
            len(credit) != len(records) + 1 or any(type(v) is not int for v in credit)
            or any(not 0 <= n <= r.output_tokens
                   or (r.request_end_ns <= credit[0] and n != r.output_tokens)
                   or (n and (r.first_token_ns is None or r.first_token_ns > credit[0]))
                   for r, n in zip(records, credit[1:], strict=True))
        )):
            raise ServiceEvidenceError("host stream credit differs from turn boundaries")


@dataclass(frozen=True)
class WorkRate:
    """Warm work and the serving cost selected by the sealed measurement policy."""

    turns: int
    elapsed_s: float
    rate: float


def completed_work(read: LoadRead) -> dict[str, tuple[int, int]]:
    """Completed (main, inner) turn counts per root session."""
    counts: dict[str, list[int]] = {}
    for row in read.records:
        if row.status != "ok":
            continue
        pair = counts.setdefault(row.root_session_id, [0, 0])
        pair[0 if row.kind == "main" else 1] += 1
    return {root: (main, inner) for root, (main, inner) in counts.items()}


def fixed_work_rate(read: LoadRead, expected: dict[str, tuple[int, int]]) -> WorkRate:
    """Rate over exact warm work, charged the complete elapsed serving span.

    Cold openings populate the declared warm-cache operating point before timing.
    Wall time includes tails and client handoffs between warm turns. With fixed
    work value and GPU allocation its inverse is monotone in profit; inverse mean
    request latency under round barriers is not throughput.
    """
    done = completed_work(read)
    if done != expected:
        missing = sorted(set(expected) - set(done))
        extra = sorted(set(done) - set(expected))
        differing = sorted(r for r in set(done) & set(expected) if done[r] != expected[r])
        raise ServiceEvidenceError(
            f"completed work differs from the sealed slice: missing={missing[:3]} "
            f"extra={extra[:3]} differing={differing[:3]}"
        )
    cold = min(record.credit_issued_ns for record in read.records)
    warm = [record for record in read.records if record.credit_issued_ns != cold]
    if not warm:
        raise ServiceEvidenceError("read has no timed warm turns")
    latency = (max(r.request_end_ns for r in warm) - min(r.credit_issued_ns for r in warm)) / 1e9
    if latency <= 0:
        raise ServiceEvidenceError("read has no timed warm turns")
    return WorkRate(len(warm), latency, len(warm) / latency)


def _scored_span(read: LoadRead, expected: dict[str, tuple[int, int]], share: float,
                 from_cold_round: bool = False, seeded: bool = False) -> tuple[float, list[TurnRecord]]:
    """Return ``(duration_s, scored_records)`` for one read under the sealed span policy.

    ``seeded``: every session's first turn is a one-token seed the host waits out before it releases timed work."""
    fixed_work_rate(read, expected)
    cold = min(record.credit_issued_ns for record in read.records)
    warm = [record for record in read.records if (record.ordinal if seeded else record.credit_issued_ns != cold)]
    if not share:
        scored = list(read.records) if from_cold_round else warm
        start = cold if from_cold_round else min(r.credit_issued_ns for r in warm)
        end = max(r.request_end_ns for r in scored)
        return (end - start) / 1e9, scored
    sessions: dict[str, list[int]] = {}
    for record in read.records:
        span = sessions.setdefault(record.root_session_id, [record.credit_issued_ns, record.request_end_ns])
        span[0], span[1] = min(span[0], record.credit_issued_ns), max(span[1], record.request_end_ns)
    last_start = max(start for start, _ in sessions.values())
    end, active = max(record.request_end_ns for record in warm), 0
    for time_ns, step in sorted([(start, 1) for start, _ in sessions.values()]
                                + [(stop, -1) for _, stop in sessions.values()]):
        active += step
        if step < 0 and time_ns > last_start and active < share * read.load:
            end = time_ns
            break
    start = cold if from_cold_round else min(record.credit_issued_ns for record in warm)
    scored = [record for record in (read.records if from_cold_round else warm) if record.request_end_ns <= end]
    if end <= start or not scored:
        raise ServiceEvidenceError("read has no steady warm turns")
    return (end - start) / 1e9, scored


def steady_span_cost(read: LoadRead, expected: dict[str, tuple[int, int]], share: float,
                     from_cold_round: bool = False) -> float:
    """Seconds per warm turn until active sessions fall below ``share`` of the load after the last session starts.

    The fixed work must still complete. A closed loop holds the load until the slice runs out of sessions; the drain
    after it runs on the longest few sessions, so their tails set the whole-span cost (four GLM stock lifetimes,
    2026-11-12: per-lifetime geometric-mean spread 1.45% whole span, 0.58% at half the load).

    ``from_cold_round`` starts the span at the host's release of the cold round and counts its turns. The first warm
    credit is a candidate's: it exists once an opening finishes, so holding every opening kept the cold round off the
    clock (slot audit #1, 2026-11-23)."""
    duration_s, scored = _scored_span(read, expected, share, from_cold_round)
    return duration_s / len(scored)


def _read_cost(read: LoadRead, expected: dict[str, tuple[int, int]], *,
               steady_span: float, cold_span: bool, prices: ApiPriceTable, streamed: bool = False) -> float:
    duration_s, scored = _scored_span(read, expected, steady_span, cold_span)
    if streamed != bool(read.stream_credit):
        raise ServiceEvidenceError("host stream evidence differs from the sealed policy")
    if streamed:
        cutoff, *counts = read.stream_credit
        if (not cold_span or not steady_span or prices.input_per_m
                or cutoff != max(r.request_end_ns for r in scored)):
            raise ServiceEvidenceError("host stream cutoff differs from the sealed output-only span")
        output = sum(n for r, n in zip(read.records, counts, strict=True) if r.status == "ok")
        return 1e6 * duration_s / (output * prices.output_per_m) if output else math.inf
    return effective_revenue_summary(scored, duration_s, prices)


def attainment(read: LoadRead, contract: ServiceContract) -> float:
    """Fraction of attempted turns meeting the contract; errors and cancels are misses."""
    return sum(1 for r in read.records if r.meets(contract)) / len(read.records)


def decode_p50(reads: Sequence[LoadRead]) -> float:
    """Median per-user decode rate over every turn of ``reads`` that has one (version 20's service floor)."""
    rates = sorted(rate for read in reads for r in read.records if (rate := r.decode_tps) is not None)
    if not rates:
        raise ServiceEvidenceError("reads hold no turn with a per-user decode rate")
    middle = len(rates) // 2
    return rates[middle] if len(rates) % 2 else (rates[middle - 1] + rates[middle]) / 2


def _work_shapes(read: LoadRead):
    cold = min(r.credit_issued_ns for r in read.records)
    shapes = {(r.root_session_id, r.kind, r.ordinal):
              (r.prompt_tokens, r.output_tokens, r.status) for r in read.records}
    if len(shapes) != len(read.records):
        raise ServiceEvidenceError("replay contains duplicate turn identities")
    warm = {(r.root_session_id, r.kind, r.ordinal): shapes[r.root_session_id, r.kind, r.ordinal]
            for r in read.records if r.credit_issued_ns != cold}
    return shapes, warm


@dataclass(frozen=True)
class ServiceVerdict:
    decision: SpeedStageDecision
    ratio: float
    required: float
    detail: str
    standard_error: float = 0.0
    lower_ratio: float = 0.0


def _boot_costs(reads: Sequence[LoadRead], arm: str, expected: dict[int, dict[str, tuple[int, int]]],
                steady_span: float = 0.0, cold_span: bool = False, *,
                prices: ApiPriceTable, streamed: bool = False) -> list[dict[int, list[float]]]:
    """Split one arm's reads into engine lifetimes; a lifetime replays each load once, numbering its windows from 1."""
    boots: list[dict[int, list[float]]] = []
    for read in reads:
        lifetime = boots[-1] if boots else {}
        if read.arm != arm or (read.window != 1 and (
                not lifetime or read.load != next(reversed(lifetime)) or read.window != len(lifetime[read.load]) + 1)):
            raise ServiceEvidenceError("reference reads do not form whole engine lifetimes")
        if read.window == 1:
            if not boots or read.load in lifetime:
                boots.append({})
            boots[-1][read.load] = []
        boots[-1][read.load].append(_read_cost(
            read, expected[read.load], steady_span=steady_span, cold_span=cold_span, prices=prices, streamed=streamed))
    return boots


def _boot_term(lifetime: dict[int, list[float]], window_noise: float, boot_noise: float) -> tuple[float, float]:
    """Mean over the lifetime's loads of each load's log mean cost, and its variance.

    A stock/candidate difference of these terms is the log of the geometric mean of the per-load throughput ratios
    (one load: that load's ratio). Sealed noise bounds the log ratio; each arm carries half: a whole bound per arm
    put the sealed bar above v18's (simulated 2026-10-25). The boot offset is shared by every load of a lifetime,
    so its share is never divided by the load count."""
    terms = []
    for costs in lifetime.values():
        n, total = len(costs), math.fsum(costs)
        variance = window_noise ** 2 / (2 * n)
        if n > 1:
            deleted = [math.log((total - cost) / (n - 1)) for cost in costs]
            center = math.fsum(deleted) / n
            variance = max(variance, (n - 1) / n * math.fsum((v - center) ** 2 for v in deleted))
        terms.append((math.log(total / n), variance))
    count = len(terms)
    return (math.fsum(row[0] for row in terms) / count,
            math.fsum(row[1] for row in terms) / count ** 2 + boot_noise ** 2 / 2)


@dataclass(frozen=True)
class SpeedBar:
    """The per-user speed a ladder of loads is scored at, and the limits that have to hold with it."""

    tps: float
    reply_tokens: float
    wait_s: float
    p10_share: float


@dataclass(frozen=True)
class BarPoint:
    """The heaviest load one lifetime holds with every limit met, read between two neighbouring loads.

    ``limit`` is the first to give way there. ``loads`` starts at 0 when the lightest load already misses one, and
    names the heaviest twice when that meets them all."""

    log_cost: float
    load: float
    limit: str
    tps: float
    wait_s: float
    p10_tps: float
    itl_p99_s: float
    loads: tuple[int, int]


_BAR_LIMITS = ("service_speed_bar_not_met", "bar_first_token_not_met", "bar_slowest_tenth_not_met", "bar_stall_not_met")


def _wait_s(read: LoadRead, closed_ns: int, tps: float) -> float:
    """The average wait for a first token, each request counted by the time it was open.

    Every request sent before the window closed counts, finished or not. An engine short of time parks its longest
    prompts: at 255 open requests stock left 159 unread, and the finished ones showed 18 s where all of them took 150 s.
    Counted by the new tokens of its prompt, a short follow-up weighed nothing, so an engine could leave a third of its
    users without an answer until the window closed (outside audit, 2026-12-29). An average repeats, 2.03 and 2.06 s in
    two stock boots at 90 open. A longer pause after the first token takes its place, and so does the time a reply ends
    behind one that starts at once and runs at the bar. Guessed tokens sent every 0.9 s would otherwise have hidden it."""
    sent = [((r.request_end_ns - r.credit_issued_ns) / 1e9, r)
            for r in read.records if r.ordinal and r.credit_issued_ns < closed_ns]
    return math.fsum(open_s * max(r.ttft_s, (r.max_itl_ns or 0) / 1e9, open_s - r.output_tokens / tps)
                     for open_s, r in sent) / (math.fsum(open_s for open_s, _ in sent) or 1)


def bar_point(lifetime: Sequence[LoadRead], expected: dict[int, dict[str, tuple[int, int]]], steady_span: float,
              prices: ApiPriceTable, bar: SpeedBar, itl_bound_s: float) -> BarPoint:
    """Read one lifetime's cost at the heaviest load where the median user keeps the bar and every limit holds.

    Seconds per token and the seconds one open request takes to earn a dollar are close to straight lines in the number
    of open requests, and the waits are read on straight lines in seconds as well: between logarithms, a wait of 0.5 s at
    one load would hide one of 200 s at the next. The limit that gives way first sets the load. The cost is the lowest
    one up to there, because a node that earns more at a lighter load would be run at that load, and so an engine that is
    better at every load never scores less. A read whose replies never showed two token times has an endless stall."""
    limits = (1 / bar.tps, bar.wait_s, 1 / (bar.p10_share * bar.tps), itl_bound_s or math.inf)
    rows = []
    for read in sorted(lifetime, key=lambda read: read.load):
        duration_s, scored = _scored_span(read, expected[read.load], steady_span, seeded=True)
        speeds = [r.request_tps for r in scored if r.output_tokens >= bar.reply_tokens]
        stall = itl_p99_s([read])
        rows.append((read.load, read.load * effective_revenue_summary(scored, duration_s, prices),
                     1 / median(speeds), _wait_s(read, max(r.request_end_ns for r in scored), bar.tps),
                     1 / percentile(speeds, 0.10), math.inf if stall is None else stall))
    missed = next((i for i, row in enumerate(rows) if any(v > limit for v, limit in zip(row[2:], limits))), len(rows))
    low, high = rows[max(missed - 1, 0)], rows[min(missed, len(rows) - 1)]
    way, first = min((((limit - a) / (b - a) if low is not high else 0.0, i)
                      for i, (a, b, limit) in enumerate(zip(low[2:], high[2:], limits)) if b > limit), default=(0.0, -1))
    load, cost, median_s, wait, slow, stall = (
        a if a == b or not way else (1 - way) * a + way * b for a, b in zip(low, high))
    return BarPoint(math.log(min([cost / load, *(row[1] / row[0] for row in rows[:missed])])), load,
                    _BAR_LIMITS[first] if first >= 0 else "", 1 / median_s, wait, 1 / slow, stall,
                    (low[0] if missed else 0, high[0]))


def bar_breach(points: Sequence[BarPoint], bar: SpeedBar, itl_bound_s: float) -> str:
    """Name the limit that a lifetime misses at the lightest load, where there is no lighter one to score."""
    for point in points:
        if not point.loads[0]:
            return f"{point.limit}: at the lightest load " + dict(zip(_BAR_LIMITS, (
                f"the median user gets {point.tps:.1f} tok/s, under {bar.tps:.4g}",
                f"an open request waits {point.wait_s:.1f} s on average, over {bar.wait_s:.4g}",
                f"the slowest tenth gets {point.p10_tps:.1f} tok/s, under {bar.p10_share * bar.tps:.4g}",
                f"replies stall for {point.itl_p99_s:.2f} s, over {itl_bound_s:.4g}")))[point.limit]
    return ""


def _contrast(stock, terms) -> tuple[float, float]:
    """Stock's mean log cost minus the candidate's (the log throughput ratio) and its standard error."""
    return (math.fsum(row[0] for row in stock) / len(stock) - math.fsum(row[0] for row in terms) / len(terms),
            math.sqrt(math.fsum(row[1] for row in stock) / len(stock) ** 2
                      + math.fsum(row[1] for row in terms) / len(terms) ** 2))


def _drain_breach(candidate, reference, ratio, contract):
    """Each load must preserve throughput to the last reply and serve the long replies at the promised rate."""
    for load in sorted({read.load for read in reference}):
        def rate(arm):
            reads = [read for read in arm if read.load == load]
            elapsed = math.fsum(max(r.request_end_ns for r in read.records)
                                - min(r.credit_issued_ns for r in read.records) for read in reads)
            return 1e9 * sum(r.output_tokens for read in reads for r in read.records) / elapsed

        observed = rate(candidate) / rate(reference)
        if observed < ratio:
            return f"service_drain_regression: load {load} throughput through drain {observed:.4f} < {ratio:.4f}"
        long = [r for read in candidate if read.load == load for r in read.records if r.output_tokens > 2000]
        if long and sum(r.meets(contract) for r in long) < contract.attainment * len(long):
            return f"service_long_turns: load {load} misses the service promise on turns over 2000 tokens"
    return ""


def reference_grade(
    candidate: Sequence[LoadRead], reference: Sequence[LoadRead],
    contract: ServiceContract, expected: dict[int, dict[str, tuple[int, int]]], *,
    window_noise: float, boot_noise: float, error_rate: float, boots: int,
    attainment_tolerance: float, attainment_margin: float, prices: ApiPriceTable,
    futility_margin: float = 0.0, decode_floors: dict[int, float] | None = None, reference_lane: str = "",
    load_margin: float = 0.0, steady_span: float = 0.0, futility_bar: float = 1.0, cold_span: bool = False,
    itl_bound_s: float = 0.0, decode_p10_floors: dict[int, float] | None = None,
    drain_ratio: float = 0.0, speed_bar: SpeedBar | None = None,
) -> ServiceVerdict:
    """Grade candidate engine lifetimes against a retained stock reference campaign on the same lane."""
    if (not candidate or len(reference) < 2 or not 0 < error_rate < 0.5 or type(boots) is not int
        or not 2 <= boots <= 4 or any(not math.isfinite(v) or v < 0 for v in (window_noise, boot_noise))
        or window_noise == boot_noise == 0 or type(prices) is not ApiPriceTable):
        raise ServiceEvidenceError("reference comparison has invalid reads or uncertainty")
    every = (*reference, *candidate)
    shapes: dict[int, object] = {}
    starts = [min(row.request_start_ns for row in read.records) for read in every]
    if (len({read.lane for read in candidate}) != 1
            or any(read.lane != (reference_lane or candidate[0].lane) for read in reference)
            or len(set(starts)) != len(starts)
            or any(shapes.setdefault(read.load, shape) != shape for read in every for shape in (_work_shapes(read),))):
        raise ServiceEvidenceError("reference and candidate reads differ in lane, work or identity")
    if type(drain_ratio) not in (int, float) or not 0 <= drain_ratio <= 1:
        raise ServiceEvidenceError("invalid through-drain floor")
    lifetimes = [_boot_costs(arm, role, expected, steady_span, cold_span, prices=prices, streamed=bool(drain_ratio))
                 for arm, role in ((reference, "incumbent"), (candidate, "candidate"))]
    if any(list(lifetime) != list(lifetimes[0][0]) for rows in lifetimes for lifetime in rows):
        raise ServiceEvidenceError("reference and candidate lifetimes replay different loads")
    if any(not math.isfinite(cost) for lt in lifetimes[0] for cs in lt.values() for cost in cs):
        raise ServiceEvidenceError("stock reference earned zero effective API revenue")
    cand_zero = any(not math.isfinite(cost) for lt in lifetimes[1] for cs in lt.values() for cost in cs)
    if cand_zero:
        return ServiceVerdict(
            SpeedStageDecision.FAIL, 0.0, 1.0,
            "service_revenue_zero: candidate earned zero effective API revenue under the sealed promise",
        )
    stock, terms = ([_boot_term(costs, window_noise, boot_noise) for costs in rows] for rows in lifetimes)
    if speed_bar:
        size = len(lifetimes[0][0])
        points = [[bar_point(arm[first:first + size], expected, steady_span, prices, speed_bar, itl_bound_s)
                   for first in range(0, len(arm), size)] for arm in (reference, candidate)]
        if bar_breach(points[0], speed_bar, itl_bound_s) or any(point.loads[0] == point.loads[1] for point in points[0]):
            raise ServiceEvidenceError("stock does not reach a limit inside the sealed loads")
        spread = (window_noise ** 2 + boot_noise ** 2) / 2
        stock, terms = ([(point.log_cost, spread) for point in row] for row in points)
    look = len(terms)
    if len(stock) < 2 or look > boots:
        raise ServiceEvidenceError("reference comparison exceeds its sealed boots")
    # Pay a candidate for its slower lifetime: pristine T judges only the last lifetime's text.
    estimate, se = _contrast(stock, [max(terms)])
    share = 0.8 if look == boots else 0.1 if look == boots - 1 else 0.05
    z = NormalDist().inv_cdf(1 - error_rate * share)
    ratio, required, lower = math.exp(estimate), math.exp(z * se), math.exp(estimate - z * se)
    regressed = []
    for load in lifetimes[0][0] if load_margin and look >= 2 else ():
        e, s = _contrast(*([_boot_term({load: costs[load]}, window_noise, boot_noise) for costs in rows]
                           for rows in lifetimes))
        if (upper := math.exp(e + z * s)) < 1 - load_margin:
            regressed.append((load, upper))
    a_cand, a_ref = (sum(r.meets(contract) for read in arm for r in read.records)
                     / sum(len(read.records) for read in arm) for arm in (candidate, reference))
    floors = decode_floors or {}
    below = [(load, rate, floor) for load, floor in sorted(floors.items())
             if (rate := decode_p50([read for read in candidate if read.load == load])) < floor]
    p10_floors = decode_p10_floors or {}
    below_p10 = [(load, rate, floor) for load, floor in sorted(p10_floors.items())
                 if (rate := decode_p10([read for read in candidate if read.load == load])) < floor]
    itl_breach = []
    if itl_bound_s > 0.0 and not speed_bar:
        for load in sorted(lifetimes[0][0]):
            gap = itl_p99_s([read for read in candidate if read.load == load])
            if gap is None or gap > itl_bound_s:
                itl_breach.append((load, gap))
    ttft_breach = []
    for load in () if speed_bar else sorted(lifetimes[0][0]):
        t95 = ttft_p95_s([read for read in candidate if read.load == load])
        if t95 > contract.ttft_bound_s:
            ttft_breach.append((load, t95))
    if drain_ratio and look >= 2 and (reason := _drain_breach(candidate, reference, drain_ratio, contract)):
        decision, detail = SpeedStageDecision.FAIL, reason
    elif speed_bar and (reason := bar_breach(points[1], speed_bar, itl_bound_s)):
        decision, detail = SpeedStageDecision.FAIL, reason
    elif below:
        load, rate, floor = below[0]
        decision, detail = SpeedStageDecision.FAIL, (
            f"service_floor_not_met: candidate decode p50 {rate:.1f} tok/s"
            f"{f' at {load} sessions' if len(floors) > 1 else ''} is below the sealed floor {floor:.4g}")
    elif below_p10:
        load, rate, floor = below_p10[0]
        decision, detail = SpeedStageDecision.FAIL, (
            f"service_tail_floor_not_met: candidate decode p10 {rate:.1f} tok/s at {load} sessions "
            f"is below the sealed tail floor {floor:.4g}")
    elif ttft_breach:
        load, t95 = ttft_breach[0]
        decision, detail = SpeedStageDecision.FAIL, (
            f"service_ttft_not_met: candidate TTFT p95 {t95:.3f} s at {load} sessions "
            f"exceeds the sealed bound {contract.ttft_bound_s:.4g} s")
    elif itl_breach:
        load, gap = itl_breach[0]
        observed = "missing" if gap is None else f"{gap:.3f} s"
        decision, detail = SpeedStageDecision.FAIL, (
            f"service_itl_not_met: candidate streaming ITL p99 {observed} at {load} sessions "
            f"exceeds the sealed bound {itl_bound_s:.4g} s")
    elif look >= 2 and not speed_bar and a_cand - a_ref - attainment_margin < -attainment_tolerance:
        decision, detail = SpeedStageDecision.FAIL, (
            f"service_contract_not_met: pooled attainment {a_cand:.4f} against the reference's {a_ref:.4f} "
            f"is below the non-inferiority bound (tolerance {attainment_tolerance:.4g}, margin {attainment_margin:.4g})")
    elif regressed:
        load, upper = regressed[0]
        decision, detail = SpeedStageDecision.FAIL, (
            f"load_regression: load {load} ratio upper bound {upper:.3f} < {1 - load_margin:.4g}")
    elif look < 2 and futility_margin and estimate < math.log1p(-futility_margin):
        decision, detail = SpeedStageDecision.FAIL, "first candidate boot is slower than the sealed futility margin"
    elif look < 2 and futility_margin and estimate < math.log(futility_bar) + math.log1p(-futility_margin):
        decision, detail = SpeedStageDecision.FAIL, (
            f"below_payment_bar: first candidate boot {ratio:.4f} is more than the sealed futility margin "
            f"{futility_margin:.4g} below the payment bar {futility_bar:.6g}")
    elif look < 2:
        decision, detail = SpeedStageDecision.NO_DECISION, "two candidate boots are required"
    elif lower > 1:
        decision, detail = SpeedStageDecision.PASS, "gain over the stock reference clears the sealed statistical boundary"
    elif look == boots or estimate + z * se < 0:
        decision, detail = SpeedStageDecision.FAIL, "gain over the stock reference is not established within the sealed boots"
    else:
        decision, detail = SpeedStageDecision.NO_DECISION, "reference comparison needs its remaining sealed boots"
    return ServiceVerdict(decision, ratio, required, detail, se, lower)


def _finite_positive(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0
    )


__all__ = [
    "LoadRead",
    "ServiceContract",
    "ServiceEvidenceError",
    "ServiceVerdict",
    "TurnRecord",
    "WorkRate",
    "attainment",
    "completed_work",
    "fixed_work_rate",
    "reference_grade",
]
