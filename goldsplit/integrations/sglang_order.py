"""Serve the order of the scheduler's waiting queue from a bundle and hold the answer to a permutation.

The address ``queue_order`` names a question SGLang's scheduler asks before every
prefill batch: in which order are the waiting requests admitted. A bundle naming it
supplies ``entry(view)``. Stock orders the queue first; the view lists it in that
order, one row of plain numbers per request: tokens still to prefill, tokens the cache
serves, and prefill tokens processed since the request arrived (stock's aging clock,
equal on every rank). No token ids, request ids or output length: the replay fixes
output lengths, so a policy that saw one would read the future (audit #4). The cache
count is stock's own match, which stock runs per waiting request under a cache-aware
policy and, on an engine whose cache matches cheaply, under every policy; elsewhere it
reads zero.

The entry returns the positions of the view in the order to admit. Any permutation
yields the same tokens for every request; answers differ only in who waits. Anything
else is refused and receipted as the candidate's: nothing returns to stock's order in
a candidate's name. Stock's admission then applies the order, so this address chooses
who is next, never how much is admitted. Every TP rank asks with the same view and must
get the same answer, so the entry must be a pure function of the view.
"""

from __future__ import annotations

import functools
import sys

from goldsplit import receipts as _receipts
from goldsplit.capabilities import CallDescriptor
from goldsplit.registry import REGISTRY, KernelRegistry
from goldsplit.seams import QUEUE_ORDER as ADDRESS

_MODULE = "sglang.srt.managers.schedule_policies.planner"
_STOCK = "_goldsplit_stock_order"


def _view(queue, processed_tokens: int) -> tuple[tuple[int, int, int], ...]:
    return tuple(
        (max(0, len(req.origin_input_ids) + len(req.output_ids) - req.num_matched_prefix_tokens),
         int(req.num_matched_prefix_tokens),
         max(0, processed_tokens - getattr(req, "arrival_processed_tokens", processed_tokens)))
        for req in queue
    )


def _ordered(impl, queue, processed_tokens: int):
    """Ask the candidate for the order and apply it, refusing whatever is not a permutation."""

    if impl.prepare is not None:
        failure = TypeError(f"{ADDRESS}: an order entry takes no prepare")
        _receipts.failed(ADDRESS, failure, phase="prepare")
        raise failure
    order = _receipts.invoke(ADDRESS, impl.entry, _view(queue, processed_tokens))
    if (not isinstance(order, (list, tuple)) or len(order) != len(queue)
            or any(type(i) is not int for i in order) or sorted(order) != list(range(len(queue)))):
        failure = ValueError(f"{ADDRESS}: entry must return each of the {len(queue)} queue positions once")
        _receipts.failed(ADDRESS, failure, phase="entry")
        raise failure
    _receipts.completed(ADDRESS)
    return [queue[i] for i in order]


def install(registry: KernelRegistry = REGISTRY) -> None:
    """Wrap the planner's ordering so stock decides first and the candidate reorders its answer."""

    planner = getattr(sys.modules.get(_MODULE), "SchedulePlanner", None)
    stock = getattr(planner, "calc_priority", None)
    if stock is None or hasattr(stock, _STOCK):
        return

    @functools.wraps(stock)
    def calc_priority(self, waiting, *args, **kwargs):
        queue = stock(self, waiting, *args, **kwargs)
        impl = registry.select(ADDRESS, CallDescriptor()).impl
        if impl is None or not queue:
            return queue
        processed = kwargs.get("processed_tokens", args[1] if len(args) > 1 else 0)
        return _ordered(impl, queue, processed)

    setattr(calc_priority, _STOCK, stock)
    planner.calc_priority = calc_priority
