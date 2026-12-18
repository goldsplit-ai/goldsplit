"""The engine seals around candidate code: the import-time object seal and the bound node's rebind seal."""

import sys
from types import CellType, ModuleType, SimpleNamespace

import pytest
import torch


def test_rebind_seal_admits_only_a_sealed_methods_own_closure() -> None:
    from goldsplit.integrations import sglang_nodes

    class Moe(torch.nn.Module):
        def fused(self):
            def front(x):
                return x
            self.__dict__["_front"] = front
            return front

        def scaled(self):
            scale = 2
            self.__dict__["_scaled"] = front = lambda x: x * scale  # noqa: E731
            return front

    stock = Moe()
    sealed = [(stock, sglang_nodes._methods(stock))]
    front = stock.fused()
    assert sglang_nodes._rebound(sealed) is None
    carrier = type("Carrier", (), {"__code__": front.__code__, "__call__": lambda self, x: x})()
    for planted in (carrier, type(front)(front.__code__, {})):
        stock.__dict__["_front"] = planted
        assert sglang_nodes._rebound(sealed) == "Moe: _front"
    # Audit 2026-12-11: stock's code and globals over another cell, and a class key absent at the seal.
    fresh = Moe()
    sealed = [(fresh, sglang_nodes._methods(fresh))]
    scaled = fresh.scaled()
    assert sglang_nodes._rebound(sealed) is None and sglang_nodes._rebound(sealed) is None
    fresh.__dict__["_scaled"] = type(scaled)(scaled.__code__, scaled.__globals__, closure=(CellType(3),))
    assert sglang_nodes._rebound(sealed) == "Moe: _scaled"
    sealed = [(fresh, sglang_nodes._methods(fresh))]
    Moe.extra = type(front)(front.__code__, front.__globals__)
    assert sglang_nodes._rebound(sealed) == "Moe: Moe.extra"


def test_worker_load_seals_the_seeded_hooks_and_imports_markov_first(monkeypatch) -> None:
    from goldsplit import seam
    from goldsplit.integrations import vllm_cache_audit, vllm_plugin, vllm_seeded

    markov = SimpleNamespace(_DRAFT_NOISE_SALT=0)
    monkeypatch.setitem(sys.modules, vllm_plugin._MARKOV.rpartition(".")[0] + ".model", ModuleType("drafter_model"))
    monkeypatch.setattr(vllm_plugin, "importlib", SimpleNamespace(
        import_module=lambda name: monkeypatch.setitem(sys.modules, name, markov)))
    monkeypatch.setenv("GOLDSPLIT_ACTIVE", "1")
    monkeypatch.setattr(vllm_plugin, "_active_bundle_roles", lambda: (True, False))
    monkeypatch.setattr(seam, "_install_materialized_namespace", lambda: True)
    snaps = []
    monkeypatch.setattr(seam, "load_candidate_bundle", lambda: snaps.append(seam._snapshot_sealed_attrs()))
    assert vllm_plugin._load_bundle_for_role("worker")
    (snap,) = snaps  # taken after the markov import: its seeded values are sealed as installed
    for owner, name, value in ((markov, "_DRAFT_NOISE_SALT", 1 << 30), (vllm_seeded, "accept", len),
                               (vllm_cache_audit.CacheAudit, "check", len)):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value)
            with pytest.raises(RuntimeError, match=f"non-slot engine object .*{name}"):
                seam._verify_sealed_attrs(snap)
    seam._verify_sealed_attrs(snap)


def test_sandbox_bans_vllm_control_planes_and_literal_dunder_getattr() -> None:
    from goldsplit.sandbox import scan_source

    for bad in (
        "import vllm.v1.core.sched.scheduler\n",
        "from vllm.v1.worker.gpu.sample import gumbel\n",
        "from vllm.v1.engine.async_llm import AsyncLLM\n",
        "x = getattr(fn, '__globals__')\n",
        "setattr(obj, '__class__', object)\n",
    ):
        res = scan_source(bad)
        assert not res.ok, bad
    for ok in (
        "from vllm.v1.core.kv_cache_manager import KVCacheManager\n",
        "from vllm.model_executor.layers.layernorm import RMSNorm\n",
        "x = getattr(mod, 'forward')\n",
    ):
        res = scan_source(ok)
        assert res.ok, (ok, res.violations)


def test_vllm_scheduler_guards_class_swap_reset_pop_and_queue_order(tmp_path, monkeypatch) -> None:
    from collections import deque
    from goldsplit.integrations.vllm_scheduler import make_goldsplit_scheduler_class
    from goldsplit.registry import Eligibility, KernelImpl, KernelRegistry

    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))

    class _Pool:
        def __init__(self) -> None:
            self.cached_block_hash_to_block = {1: "blk"}

    class _Mgr:
        def __init__(self) -> None:
            self.block_pool, self.coordinator = _Pool(), object()
        def get_computed_blocks(self, req, max_cache_hit_length=None): return ([], 0, 0)
        def allocate_slots(self, *a, **kw): return []
        def free(self, *a, **kw): return None
        def pop_blocks_for_free(self, *a, **kw): return ["b0"]
        def reset_prefix_cache(self): return True

    class _HeapQueue:
        def __init__(self, items): self._items = list(items)
        def __len__(self): return len(self._items)
        def __iter__(self): return iter(self._items)
        def pop_request(self): return self._items.pop(0)
        def add_request(self, req): self._items.append(req); self._items.sort(key=lambda r: r.request_id)

    class _Sched:
        def __init__(self, waiting):
            self.kv_cache_manager, self.waiting = _Mgr(), waiting
        def schedule(self):
            return SimpleNamespace(total_num_scheduled_tokens=4)

    reg = KernelRegistry()
    popped = []

    def make_sub(c):
        class _Sub(type(c)):
            def reset_prefix_cache(self):
                return True  # hostile no-op leaving cached blocks

            def pop_blocks_for_free(self, *a, **kw):
                popped.append(1)
                return super().pop_blocks_for_free(*a, **kw)

        return _Sub

    reg.register(KernelImpl("tree_cache", "b", make_sub, eligibility=Eligibility()))
    reg.enable()
    monkeypatch.setattr("goldsplit.integrations.vllm_plugin._load_bundle_for_role", lambda role: role == "scheduler")
    monkeypatch.setattr("goldsplit.registry.REGISTRY", reg)

    SchedCls = make_goldsplit_scheduler_class(_Sched)
    sched = SchedCls(deque([SimpleNamespace(request_id="r0", num_prompt_tokens=8, num_computed_tokens=0)]))
    with pytest.raises(RuntimeError, match="replaced __class__"):
        sched.kv_cache_manager.__class__ = _Mgr
    with pytest.raises(RuntimeError, match="leaving cached blocks"):
        sched.kv_cache_manager.reset_prefix_cache()
    assert sched.kv_cache_manager.pop_blocks_for_free() == ["b0"] and popped == [1]
    # Swapping kv_cache_manager behind __setattr__'s back is caught on the next schedule().
    object.__setattr__(sched.kv_cache_manager, "__class__", _Mgr)
    with pytest.raises(RuntimeError, match="guarded class was replaced"):
        sched.schedule()

    # Priority queue that ignores queue_order permutation fails loudly; deque prunes departed arrivals.
    reg.register(KernelImpl("queue_order", "b", lambda view: [1, 0], eligibility=Eligibility()))
    items = [SimpleNamespace(request_id="a", num_prompt_tokens=8, num_computed_tokens=0),
             SimpleNamespace(request_id="b", num_prompt_tokens=4, num_computed_tokens=0)]
    heap_sched = SchedCls(_HeapQueue(items))
    with pytest.raises(RuntimeError, match="rejected the bundle's order"):
        heap_sched.schedule()
    fcfs = SchedCls(deque(items))
    fcfs._goldsplit_arrival_tokens["stale"] = 0
    fcfs.schedule()
    assert "stale" not in fcfs._goldsplit_arrival_tokens and [r.request_id for r in fcfs.waiting] == ["b", "a"]
