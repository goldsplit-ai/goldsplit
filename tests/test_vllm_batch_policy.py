"""Exercise miner admission through the scheduler and its actual completion receipts."""

from collections import deque
from types import SimpleNamespace

import pytest

from goldsplit import receipts
from goldsplit.integrations import sglang_engine
from goldsplit.integrations.vllm_scheduler import make_goldsplit_scheduler_class
from goldsplit.registry import Eligibility, KernelImpl, KernelRegistry


def _scheduler(monkeypatch, tmp_path, plan):
    class Scheduler:
        def __init__(self):
            self.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0, max_num_batched_tokens=32768)
            self.max_num_active_reqs, self.max_num_scheduled_tokens = 160, 4096
            self.max_num_running_reqs = 192
            self.requires_kv_delivery = False
            pool = SimpleNamespace(num_gpu_blocks=1300, get_num_free_blocks=lambda: 800)
            self.kv_cache_manager = SimpleNamespace(block_pool=pool, watermark_blocks=12)
            self.running = [SimpleNamespace(num_prompt_tokens=n, num_computed_tokens=80, max_tokens=123)
                            for n in (90, 10)]
            self.waiting = []

        def _request_blocks_can_be_freed(self, request):
            return True

        def _preempt_request(self, request, timestamp):
            self.waiting.insert(0, request)

        def schedule(self, fail=False):
            self.seen_reserve = self.kv_cache_manager.watermark_blocks
            if fail:
                raise RuntimeError("stock failed")
            return (self.max_num_active_reqs, self.max_num_scheduled_tokens,
                    self.scheduler_config.long_prefill_token_threshold, self.running[0].num_prompt_tokens)

    reg = KernelRegistry()
    reg.register(KernelImpl("batch_policy", "b", plan, eligibility=Eligibility()))
    reg.enable()
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))
    monkeypatch.setenv("GOLDSPLIT_ENGINE_BACKEND", "vllm")
    sglang_engine.install(reg)
    monkeypatch.setattr(receipts, "_CALLS", {})
    monkeypatch.setattr("goldsplit.integrations.vllm_plugin._load_bundle_for_role", lambda role: role == "scheduler")
    monkeypatch.setattr("goldsplit.registry.REGISTRY", reg)
    return make_goldsplit_scheduler_class(Scheduler)()


def test_sglang_refuses_vllm_policy(monkeypatch, tmp_path):
    _scheduler(monkeypatch, tmp_path, lambda view: {})
    monkeypatch.delenv("GOLDSPLIT_ENGINE_BACKEND")
    from goldsplit.registry import REGISTRY
    with pytest.raises(TypeError, match="SGLang engine objects"):
        sglang_engine.install(REGISTRY)


def test_schedule_uses_only_current_work_and_restores_caps(monkeypatch, tmp_path):
    def plan(view):
        assert view == {"running": ((90, 80), (10, 80)), "waiting": (), "max_active": 160, "tokens": 4096, "chunk": 0,
                        "token_capacity": 32768, "slot_capacity": 192, "free_blocks": 800, "block_capacity": 1300,
                        "reserve_blocks": 12, "last_scheduled": 0}
        return {"tokens": 2048, "order": [1, 0], "chunk": 256, "max_active": 96}

    scheduler = _scheduler(monkeypatch, tmp_path, plan)
    config = scheduler.scheduler_config
    assert scheduler.schedule() == (96, 2048, 256, 10)
    assert receipts.collect(tmp_path, "completed")[0]["slot"] == "batch_policy"
    assert (scheduler.max_num_active_reqs, scheduler.max_num_scheduled_tokens) == (160, 4096)
    assert scheduler.scheduler_config is config and config.long_prefill_token_threshold == 0


def test_can_use_profiled_headroom_and_reserve_kv(monkeypatch, tmp_path):
    scheduler = _scheduler(monkeypatch, tmp_path, lambda view: {
        "tokens": view["token_capacity"], "max_active": view["slot_capacity"],
        "chunk": 32768, "reserve_blocks": view["free_blocks"] // 4})
    assert scheduler.schedule() == (192, 32768, 32768, 90)
    assert scheduler.seen_reserve == 200 and scheduler.kv_cache_manager.watermark_blocks == 12
    assert (scheduler.max_num_active_reqs, scheduler.max_num_scheduled_tokens) == (160, 4096)


def test_retracts_chosen_tail_using_engine_and_defers_admission(monkeypatch, tmp_path):
    scheduler = _scheduler(monkeypatch, tmp_path, lambda view: {"order": [1, 0], "retract": 1})
    first, second = scheduler.running
    scheduler.requires_kv_delivery = True
    with pytest.raises(ValueError, match="outstanding KV"):
        scheduler.schedule()
    assert scheduler.running == [first, second]
    scheduler.requires_kv_delivery = False
    assert scheduler.schedule() == (1, 4096, 0, 10)
    assert scheduler.running == [second] and scheduler.waiting == [first]


@pytest.mark.parametrize("plan", [{"tokens": 32769}, {"chunk": 32769}, {"chunk": 0}, {"max_active": True},
                                  {"max_active": 193}, {"retract": 2}, {"reserve_blocks": -1}, {"retract": True},
                                  {"order": [0, 0]}, {"order": [0]}, {"temperature": 0}])
def test_invalid_policy_fails_before_scheduling(monkeypatch, tmp_path, plan):
    scheduler = _scheduler(monkeypatch, tmp_path, lambda view: plan)
    with pytest.raises(ValueError):
        scheduler.schedule()
    assert receipts.collect(tmp_path, "failed")[0]["slot"] == "batch_policy"
    assert not receipts.collect(tmp_path, "completed")


def test_goldsplit_vllm_scheduler_tree_cache_and_queue_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))

    class _FakeKVCacheManager:
        def __init__(self) -> None:
            self.block_pool = object()
            self.coordinator = object()

        def prefix_cache_lookup_enabled(self, request):
            return request.prefix_cache_hit_limit != 0

        def get_computed_blocks(self, request, max_cache_hit_length=None):
            return ([], 0, 0)

        def allocate_slots(self, *args, **kwargs):
            return []

        def free(self, *args, **kwargs):
            return None

        def reset_prefix_cache(self):
            return True

    class _FakeScheduler:
        def __init__(self) -> None:
            self.kv_cache_manager = _FakeKVCacheManager()
            self.waiting = deque([
                SimpleNamespace(request_id="r0", num_prompt_tokens=100, num_computed_tokens=0, max_tokens=999),
                SimpleNamespace(request_id="r1", num_prompt_tokens=20, num_computed_tokens=0, max_tokens=1),
            ])

        def schedule(self):
            return SimpleNamespace(total_num_scheduled_tokens=16)

    reg = KernelRegistry()
    kv_hits: list[int] = []
    seen_views: list[tuple] = []

    def check_view(request):
        assert not hasattr(request, "max_tokens")
        assert not hasattr(request, "sampling_params")
        assert request.get_max_cache_hit_length.__self__ is request
        assert request.get_max_cache_hit_length(3) == 3

    def cache_entry(stock_cache):
        class _Sub(type(stock_cache)):
            def get_computed_blocks(self, request, max_cache_hit_length=None):
                check_view(request)
                kv_hits.append(1)
                return ([], 8, 0)

            def allocate_slots(self, request):
                check_view(request)
                return super().allocate_slots(request)

            def prefix_cache_lookup_enabled(self, request):
                check_view(request)
                return super().prefix_cache_lookup_enabled(request)

            def free(self, request):
                check_view(request)
                return super().free(request)

        return _Sub

    def order_entry(view):
        seen_views.append(view)
        # Shortest remaining prefill first (never sees max_tokens=999 vs 1).
        return [1, 0]

    reg.register(KernelImpl("tree_cache", "b", cache_entry, eligibility=Eligibility()))
    reg.register(KernelImpl("queue_order", "b", order_entry, eligibility=Eligibility()))
    reg.enable()

    monkeypatch.setattr(
        "goldsplit.integrations.vllm_plugin._load_bundle_for_role", lambda role: role == "scheduler"
    )
    monkeypatch.setattr("goldsplit.registry.REGISTRY", reg)

    SchedCls = make_goldsplit_scheduler_class(_FakeScheduler)
    sched = SchedCls()
    req_ok = SimpleNamespace(num_tokens=17, max_tokens=999, sampling_params=object(), prefix_cache_hit_limit=None)
    assert sched.kv_cache_manager.prefix_cache_lookup_enabled(req_ok)
    _, hit, _ = sched.kv_cache_manager.get_computed_blocks(req_ok)
    assert hit == 8 and kv_hits == [1]
    sched.kv_cache_manager.allocate_slots(request=req_ok)
    sched.kv_cache_manager.free(req_ok)

    # Over-claiming cached tokens beyond request limit fails closed with receipt.
    req_short = SimpleNamespace(num_tokens=17, prefix_cache_hit_limit=4)
    with pytest.raises(RuntimeError, match="beyond limit"):
        sched.kv_cache_manager.get_computed_blocks(req_short)

    # Queue order reorders waiting queue and never exposes max_tokens.
    sched.schedule()
    assert [r.request_id for r in sched.waiting] == ["r1", "r0"]
    assert seen_views == [((100, 0, 0), (20, 0, 0))]


def test_exception_restores_caps_without_credit(monkeypatch, tmp_path):
    scheduler = _scheduler(monkeypatch, tmp_path, lambda view: {"chunk": 512, "tokens": 1024})
    with pytest.raises(RuntimeError, match="stock failed"):
        scheduler.schedule(fail=True)
    assert scheduler.max_num_scheduled_tokens == 4096 and scheduler.scheduler_config.long_prefill_token_threshold == 0
    assert not receipts.collect(tmp_path, "completed")
