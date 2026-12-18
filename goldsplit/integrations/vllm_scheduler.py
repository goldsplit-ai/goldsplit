"""vLLM cache, admission and batch decisions in ``VLLM::EngineCore``.

``vllm_plugin.register()`` installs the scheduler-class hook in every process; only the
EngineCore builds a scheduler (``v1/engine/core.py:192``), so the wrapped ``Scheduler`` or
``AsyncScheduler`` and its guarded ``KVCacheManager`` run there, on the busy-loop thread.
The manager holds block ids, not KV: the content check of a cache bundle runs in the TP
workers (``vllm_cache_audit``).
"""

from __future__ import annotations

import copy
import functools
import importlib
import inspect
import os
from typing import Any, Callable, NoReturn

_STOCK_GET_SCHED = "_goldsplit_vllm_stock_get_scheduler_cls"
_KV_HANDOFFS = frozenset({
    "get_computed_blocks",
    "allocate_slots",
    "free",
    "pop_blocks_for_free",
    "reset_prefix_cache",
})
_SCHEDULER_CLASSES: dict[type, type] = {}


def _refuse_cache(message: str, *, error: type[Exception] = RuntimeError, phase: str = "entry") -> NoReturn:
    from goldsplit import receipts as _receipts

    failure = error(f"tree_cache: {message}")
    _receipts.failed("tree_cache", failure, phase=phase)
    raise failure


class _PinnedKVHandoff:
    """Prevent candidate instances from shadowing guarded KVCacheManager handoff methods."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function

    def __get__(self, obj, owner=None):
        return self.function if obj is None else self.function.__get__(obj, owner)

    def __set__(self, obj, value) -> NoReturn:
        _refuse_cache(f"it replaced {self.function.__name__} on the instance, which skips the guard")


def _bind_kv_cache_manager(cache: object, registry=None) -> object:
    """Swap a candidate ``tree_cache`` subclass onto ``KVCacheManager`` with structural guards."""
    from goldsplit import receipts as _receipts
    from goldsplit.capabilities import CallDescriptor
    from goldsplit.integrations.sglang_cache import DECLINED
    from goldsplit.registry import REGISTRY

    reg = REGISTRY if registry is None else registry
    impl = reg.select("tree_cache", CallDescriptor()).impl
    if impl is None:
        return cache
    if impl.prepare is not None:
        _refuse_cache("a cache entry takes no prepare", error=TypeError, phase="prepare")
    cls = _receipts.invoke("tree_cache", impl.entry, cache, phase="prepare")
    if cls is None:
        _receipts.not_selected("tree_cache", DECLINED, ())
        return cache
    base = type(cache)
    if not inspect.isclass(cls) or not issubclass(cls, base):
        _refuse_cache("entry must return a subclass of KVCacheManager", error=TypeError, phase="prepare")
    if inspect.isabstract(cls):
        _refuse_cache(f"entry leaves {sorted(cls.__abstractmethods__)} abstract", error=TypeError, phase="prepare")

    orig_pool = getattr(cache, "block_pool", None)
    orig_coord = getattr(cache, "coordinator", None)

    def check_owned(instance, phase: str = "entry") -> None:
        if getattr(instance, "block_pool", None) is not orig_pool or (
            getattr(instance, "coordinator", None) is not orig_coord
        ):
            _refuse_cache(
                "the cache must retain the engine's block_pool and coordinator",
                error=TypeError,
                phase=phase,
            )

    check_owned(cache, phase="prepare")

    class SealedKV(type(cls)):
        def __setattr__(klass, name, value):
            if name in _KV_HANDOFFS:
                _refuse_cache(f"it replaced {name} on its class, which skips the guard")
            super().__setattr__(name, value)

        def __delattr__(klass, name):
            if name in _KV_HANDOFFS:
                _refuse_cache(f"it replaced {name} on its class, which skips the guard")
            super().__delattr__(name)

    class GuardedKVCacheManager(cls, metaclass=SealedKV):
        def __setattr__(self, name, value):
            if name == "__class__" or name in _KV_HANDOFFS:
                _refuse_cache(f"it replaced {name} on the instance, which skips the guard")
            super().__setattr__(name, value)

        def __delattr__(self, name):
            if name == "__class__" or name in _KV_HANDOFFS:
                _refuse_cache(f"it replaced {name} on the instance, which skips the guard")
            super().__delattr__(name)

        @_PinnedKVHandoff
        def get_computed_blocks(self, request, max_cache_hit_length=None):
            check_owned(self)
            result = _receipts.invoke(
                "tree_cache", super().get_computed_blocks, request, max_cache_hit_length
            )
            if not isinstance(result, tuple) or len(result) < 2:
                _refuse_cache("get_computed_blocks returned a malformed tuple")
            num_computed = result[1]
            if type(num_computed) is not int or num_computed < 0:
                _refuse_cache("get_computed_blocks returned an invalid hit length")
            limit_fn = getattr(request, "get_max_cache_hit_length", None)
            if callable(limit_fn):
                limit = int(limit_fn(max_cache_hit_length))
                if num_computed > limit:
                    _refuse_cache(
                        f"it claimed {num_computed} cached tokens beyond limit {limit}"
                    )
            _receipts.completed("tree_cache")
            return result

        @_PinnedKVHandoff
        def allocate_slots(self, *args, **kwargs):
            check_owned(self)
            result = _receipts.invoke("tree_cache", super().allocate_slots, *args, kwargs=kwargs)
            _receipts.completed("tree_cache")
            return result

        @_PinnedKVHandoff
        def free(self, *args, **kwargs):
            check_owned(self)
            result = _receipts.invoke("tree_cache", super().free, *args, kwargs=kwargs)
            # The audit unit comes from the TP workers, which hold the KV (vllm_cache_audit).
            _receipts.completed("tree_cache")
            return result

        @_PinnedKVHandoff
        def pop_blocks_for_free(self, *args, **kwargs):
            check_owned(self)
            result = _receipts.invoke("tree_cache", super().pop_blocks_for_free, *args, kwargs=kwargs)
            _receipts.completed("tree_cache")
            return result

        @_PinnedKVHandoff
        def reset_prefix_cache(self, *args, **kwargs):
            check_owned(self)
            result = _receipts.invoke(
                "tree_cache", super().reset_prefix_cache, *args, kwargs=kwargs
            )
            cached = getattr(orig_pool, "cached_block_hash_to_block", None)
            if result and cached:
                _refuse_cache("reset_prefix_cache returned success while leaving cached blocks in block_pool")
            return result

    GuardedKVCacheManager.__name__ = cls.__name__
    GuardedKVCacheManager.__qualname__ = cls.__qualname__
    GuardedKVCacheManager.__module__ = cls.__module__
    try:
        cache.__class__ = GuardedKVCacheManager
    except TypeError as exc:
        _refuse_cache(f"KVCacheManager cannot bind guarded methods: {exc}", phase="prepare")
    for name in _KV_HANDOFFS:
        if name in vars(cache):
            _refuse_cache(f"it replaced {name} on the instance, which skips the guard", phase="prepare")
    return cache


def _reorder_waiting_queue(scheduler: object, registry=None) -> None:
    """Apply a ``queue_order`` bundle permutation to ``scheduler.waiting`` without exposing ``max_tokens``."""
    from goldsplit import receipts as _receipts
    from goldsplit.capabilities import CallDescriptor
    from goldsplit.registry import REGISTRY
    from goldsplit.seams import QUEUE_ORDER

    reg = REGISTRY if registry is None else registry
    impl = reg.select(QUEUE_ORDER, CallDescriptor()).impl
    if impl is None:
        return
    waiting = getattr(scheduler, "waiting", None)
    if not waiting or len(waiting) <= 1:
        return
    if impl.prepare is not None:
        failure = TypeError(f"{QUEUE_ORDER}: an order entry takes no prepare")
        _receipts.failed(QUEUE_ORDER, failure, phase="prepare")
        raise failure
    items = list(waiting)
    processed, arrivals = scheduler._goldsplit_processed_tokens, scheduler._goldsplit_arrival_tokens
    live_rids = {getattr(req, "request_id", id(req)) for req in items}
    for stale in list(arrivals):
        if stale not in live_rids:
            del arrivals[stale]
    view_rows: list[tuple[int, int, int]] = []
    for req in items:
        rid = getattr(req, "request_id", id(req))
        arrived = arrivals.setdefault(rid, processed)
        prompt_len = int(getattr(req, "num_prompt_tokens", 0))
        cached = int(getattr(req, "num_computed_tokens", 0))
        view_rows.append((max(0, prompt_len - cached), max(0, cached), max(0, processed - arrived)))
    order = _receipts.invoke(QUEUE_ORDER, impl.entry, tuple(view_rows))
    if (
        not isinstance(order, (list, tuple))
        or len(order) != len(items)
        or any(type(i) is not int for i in order)
        or sorted(order) != list(range(len(items)))
    ):
        failure = ValueError(
            f"{QUEUE_ORDER}: entry must return each of the {len(items)} queue positions once"
        )
        _receipts.failed(QUEUE_ORDER, failure, phase="entry")
        raise failure
    reordered = [items[i] for i in order]
    if hasattr(waiting, "clear") and hasattr(waiting, "extend"):
        waiting.clear()
        waiting.extend(reordered)
    else:
        while len(waiting):
            waiting.pop_request()
        for req in reordered:
            waiting.add_request(req)
        if list(waiting) != reordered:
            failure = RuntimeError(
                f"{QUEUE_ORDER}: waiting queue {type(waiting).__name__} rejected the bundle's order"
            )
            _receipts.failed(QUEUE_ORDER, failure, phase="entry")
            raise failure
    _receipts.completed(QUEUE_ORDER)


def _plan_batch(scheduler, entry, stock, *args, **kwargs):
    """Apply a miner's ordering and smaller budgets to exactly one stock scheduling step."""
    from goldsplit import receipts
    from goldsplit.seams import BATCH_POLICY

    running = scheduler.running
    config = scheduler.scheduler_config
    active = scheduler.max_num_active_reqs
    tokens = scheduler.max_num_scheduled_tokens
    chunk = config.long_prefill_token_threshold
    # Do not pass live requests, token IDs, sampling parameters or future work to a policy.
    view = {
        "running": tuple((r.num_prompt_tokens, r.num_computed_tokens) for r in running),
        "waiting": tuple((r.num_prompt_tokens, r.num_computed_tokens) for r in scheduler.waiting),
        "max_active": active, "tokens": tokens, "chunk": chunk,
    }
    plan = receipts.invoke(BATCH_POLICY, entry, view)
    try:
        if type(plan) is not dict or set(plan) - {"order", "max_active", "tokens", "chunk"}:
            raise ValueError("expected a batch policy dictionary with known keys")
        caps = {"tokens": tokens, "max_active": active, "chunk": min(chunk or tokens, tokens)}
        for key, limit in caps.items():
            if key in plan and (type(plan[key]) is not int or not 1 <= plan[key] <= limit):
                raise ValueError(f"{key} must be an integer from 1 through {limit}")
        if "order" in plan:
            order = plan["order"]
            if (type(order) not in (list, tuple) or any(type(i) is not int for i in order)
                    or sorted(order) != list(range(len(running)))):
                raise ValueError("order must be a permutation of the running batch")
            # vLLM visits this list head first and preempts from the tail under FCFS.
            running[:] = [running[i] for i in order]
    except ValueError as exc:
        receipts.failed(BATCH_POLICY, exc, phase="entry")
        raise
    try:
        scheduler.max_num_scheduled_tokens = plan.get("tokens", tokens)
        scheduler.max_num_active_reqs = plan.get("max_active", active)
        if "chunk" in plan:
            scheduler.scheduler_config = copy.copy(config)
            scheduler.scheduler_config.long_prefill_token_threshold = plan["chunk"]
        output = stock(*args, **kwargs)
    finally:
        scheduler.max_num_scheduled_tokens = tokens
        scheduler.max_num_active_reqs = active
        scheduler.scheduler_config = config
    receipts.completed(BATCH_POLICY)
    return output


class _GoldsplitSchedulerMixin:
    """Mixin for vLLM ``Scheduler`` and ``AsyncScheduler`` serving ``tree_cache`` and ``queue_order``."""

    def __init__(self, *args, **kwargs) -> None:
        from goldsplit.integrations import vllm_plugin

        super().__init__(*args, **kwargs)
        self._goldsplit_processed_tokens = 0
        self._goldsplit_arrival_tokens: dict[object, int] = {}
        self._goldsplit_registry = None
        self._goldsplit_guarded_kv: tuple[object, type] | None = None
        if vllm_plugin._load_bundle_for_role("scheduler"):
            from goldsplit.registry import REGISTRY

            self._goldsplit_registry = REGISTRY
            if hasattr(self, "kv_cache_manager"):
                before = type(self.kv_cache_manager)
                _bind_kv_cache_manager(self.kv_cache_manager, registry=REGISTRY)
                if type(self.kv_cache_manager) is not before:
                    self._goldsplit_guarded_kv = (self.kv_cache_manager, type(self.kv_cache_manager))

    def schedule(self, *args, **kwargs):
        if self._goldsplit_guarded_kv is not None:
            mgr, guarded_cls = self._goldsplit_guarded_kv
            if getattr(self, "kv_cache_manager", None) is not mgr or type(mgr) is not guarded_cls:
                _refuse_cache("scheduler kv_cache_manager or its guarded class was replaced")
        policy = None
        if self._goldsplit_registry is not None and self._goldsplit_registry.active:
            from goldsplit.capabilities import CallDescriptor
            from goldsplit.seams import BATCH_POLICY, QUEUE_ORDER

            if QUEUE_ORDER in self._goldsplit_registry.slots():
                _reorder_waiting_queue(self, registry=self._goldsplit_registry)
            if BATCH_POLICY in self._goldsplit_registry.slots() and (self.running or self.waiting):
                policy = self._goldsplit_registry.select(BATCH_POLICY, CallDescriptor()).impl
        stock = super().schedule
        output = (stock(*args, **kwargs) if policy is None else
                  _plan_batch(self, policy.entry, stock, *args, **kwargs))
        scheduled = getattr(output, "total_num_scheduled_tokens", 0)
        if type(scheduled) is int and scheduled > 0:
            self._goldsplit_processed_tokens += scheduled
        return output


def make_goldsplit_scheduler_class(base_cls: type, *, name: str | None = None) -> type:
    """Build and cache a Goldsplit-wrapped subclass of a vLLM scheduler class."""
    cached = _SCHEDULER_CLASSES.get(base_cls)
    if cached is not None:
        return cached
    cls_name = name or f"Goldsplit{base_cls.__name__}"
    cls = type(cls_name, (_GoldsplitSchedulerMixin, base_cls), {"__module__": __name__})
    _SCHEDULER_CLASSES[base_cls] = cls
    return cls


def _install_scheduler_cls_hook() -> None:
    """Select ``GoldsplitVllmAsyncScheduler`` or ``GoldsplitVllmScheduler`` when scheduler slots are active."""
    from vllm.config.scheduler import SchedulerConfig

    from goldsplit.integrations.vllm_plugin import _active_bundle_roles, _truthy

    if _STOCK_GET_SCHED in SchedulerConfig.__dict__:
        return
    stock_get = SchedulerConfig.get_scheduler_cls

    @functools.wraps(stock_get)
    def get_scheduler_cls(self):
        base_cls = stock_get(self)
        if not _truthy(os.environ.get("GOLDSPLIT_ACTIVE")):
            return base_cls
        if not _active_bundle_roles()[1] or issubclass(base_cls, _GoldsplitSchedulerMixin):
            return base_cls
        return make_goldsplit_scheduler_class(base_cls)

    setattr(SchedulerConfig, _STOCK_GET_SCHED, stock_get)
    SchedulerConfig.get_scheduler_cls = get_scheduler_cls


def __getattr__(name: str) -> object:
    bases = {
        "GoldsplitVllmScheduler": ("vllm.v1.core.sched.scheduler", "Scheduler"),
        "GoldsplitVllmAsyncScheduler": ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler"),
    }
    if name not in bases:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    base = getattr(importlib.import_module(bases[name][0]), bases[name][1])
    cls = globals()[name] = make_goldsplit_scheduler_class(base, name=name)
    return cls
